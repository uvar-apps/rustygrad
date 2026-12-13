//! ONNX training graphs return the next weights and optimizer state explicitly.
use super::{Node, ops::Inputs};
use crate::{Reduction, Result, Tensor, nn::state::StateDict};

// NumPy RandomState draws a 53-bit float from two consecutive MT19937
// outputs. The reference ONNX runner resets this stream for a seeded node.
fn legacy_uniform(seed: u32, n: usize) -> Vec<f64> {
    let mut words = [0u32; 624];
    words[0] = seed;
    for i in 1..624 {
        let prev = words[i - 1];
        words[i] = 1812433253u32
            .wrapping_mul(prev ^ (prev >> 30))
            .wrapping_add(i as u32);
    }
    let mut i = 0;
    let mut next = || {
        let pair = (words[i] & 0x80000000) | (words[(i + 1) % 624] & 0x7fffffff);
        let mut v =
            words[(i + 397) % 624] ^ (pair >> 1) ^ if pair & 1 != 0 { 0x9908b0df } else { 0 };
        words[i] = v;
        i = (i + 1) % 624;
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c5680;
        v ^= (v << 15) & 0xefc60000;
        v ^ (v >> 18)
    };
    (0..n)
        .map(|_| {
            let hi = next() >> 5;
            let lo = next() >> 6;
            (hi as f64 * 67108864. + lo as f64) / 9007199254740992.
        })
        .collect()
}

impl Node {
    pub(super) fn dropout(&self, args: &Inputs, opset: i64) -> Result<Vec<Tensor>> {
        let x = args.get(0)?;
        let train = if opset <= 6 {
            self.int("is_test", 0) == 0
        } else {
            args.opt(2)
                .map(Tensor::item_as::<bool>)
                .transpose()?
                .unwrap_or(false)
        };
        let ratio = args
            .opt(1)
            .map(Tensor::item)
            .transpose()?
            .unwrap_or_else(|| self.float("ratio", 0.5));
        if !(0.0..1.0).contains(&ratio) {
            return Err("invalid Dropout ratio".into());
        }
        if !train || ratio == 0. {
            return Ok(vec![x.clone(), x.ones_like().bool()]);
        }
        let random = if let Some(seed) = self.attr("seed") {
            let values = legacy_uniform(u32::try_from(seed.int)?, x.numel());
            Tensor::from_slice(&values, x.shape())
                .cast(x.dtype())
                .to(x.device())
        } else {
            use std::{
                cell::RefCell,
                hash::{BuildHasher, RandomState},
            };
            thread_local! {static RNG:RefCell<crate::Generator>=RefCell::new(crate::Generator::new(RandomState::new().hash_one(0u32) as u32));}
            RNG.with_borrow_mut(|rng| rng.rand_like(x))
        };
        let mask = random.greater_equal(&random.scalar(ratio));
        Ok(vec![x * &mask / (1. - ratio), mask])
    }

    pub(super) fn batch_norm(&self, args: &Inputs, opset: i64) -> Result<Vec<Tensor>> {
        let (x, scale, bias, mean, var) = (
            args.get(0)?,
            args.get(1)?,
            args.get(2)?,
            args.get(3)?,
            args.get(4)?,
        );
        if x.ndim() < 2
            || [scale, bias, mean, var]
                .iter()
                .any(|v| v.shape() != [x.size(1)])
        {
            return Err("expected one batch normalization parameter per channel".into());
        }
        let eps = self.float("epsilon", 1e-5);
        let train = if opset < 14 {
            self.outputs.len() > 1 && self.int("is_test", 0) == 0
        } else {
            self.int("training_mode", 0) != 0
        };
        if !train {
            return Ok(vec![
                x.batchnorm(Some(scale), Some(bias), mean, &(var + eps).rsqrt(), 1)
                    .cast(x.dtype()),
            ]);
        }
        let momentum = self.float("momentum", 0.9);
        let axes: Vec<_> = (0..x.ndim() as isize).filter(|&i| i != 1).collect();
        let t = x.detach().cast(x.dtype().promote(crate::DType::F32));
        let center = t.mean_axes(&axes, true);
        let current_var = (&t - &center).square().mean_axes(&axes, false);
        let current_mean = center.reshape([x.size(1)]);
        let y = x.batchnorm(
            Some(scale),
            Some(bias),
            &current_mean,
            &(&current_var + eps).rsqrt(),
            1,
        );
        let next_mean = (mean * momentum + &current_mean * (1. - momentum)).cast(mean.dtype());
        let next_var = (var * momentum + &current_var * (1. - momentum)).cast(var.dtype());
        Ok(vec![
            y.cast(x.dtype()),
            next_mean,
            next_var,
            current_mean,
            current_var,
        ])
    }
}

impl Node {
    pub(super) fn training(&self, args: &Inputs, values: &StateDict) -> Result<Vec<Tensor>> {
        let op = self.op.as_str();
        if op == "Gradient" {
            let loss = values
                .get(self.text("y", "")?)
                .ok_or("missing gradient target")?;
            let grads = loss.backward_with(&loss.ones_like());
            return args
                .list()?
                .into_iter()
                .map(|t| {
                    grads
                        .get(t)
                        .cloned()
                        .ok_or_else(|| "disconnected gradient".into())
                })
                .collect();
        }
        let x = args.get(0)?;
        if matches!(op, "SoftmaxCrossEntropyLoss" | "NegativeLogLikelihoodLoss") {
            let reduction = match self.text("reduction", "mean")? {
                "mean" => Reduction::Mean,
                "sum" => Reduction::Sum,
                "none" => Reduction::None,
                _ => return Err("invalid reduction".into()),
            };
            let log = if op == "SoftmaxCrossEntropyLoss" {
                x.log_softmax(1)
            } else {
                x.clone()
            };
            let loss = log.nll_loss(
                args.get(1)?,
                args.opt(2),
                self.attr("ignore_index").map(|a| a.int),
                reduction,
            );
            return Ok(vec![loss, log]);
        }
        let rate = x.reshape([]).detach();
        let t = args.get(1)?.item_as::<i64>()?;
        let width = if op == "Adam" { 4 } else { 3 };
        if args.0.len() <= 2 || !(args.0.len() - 2).is_multiple_of(width) {
            return Err("invalid optimizer inputs".into());
        }
        let count = (args.0.len() - 2) / width;
        let mut params = vec![];
        let mut moments = vec![];
        let mut variance = vec![];
        for i in 0..count {
            let value = |k: usize| args.get(2 + k * count + i).map(Tensor::detach);
            let p = value(0)?;
            let grad = value(1)? + self.float("norm_coefficient", 0.) * &p;
            let m = value(2)?;
            let eps = self.float("epsilon", 0.);
            let alpha = self.float("alpha", 0.9);
            let beta = self.float("beta", 0.999);
            let (weight, moment) = match op {
                "Adagrad" => {
                    let next = m + grad.square();
                    let lr = &rate / (1. + t as f32 * self.float("decay_factor", 0.));
                    (p - lr * grad / (next.sqrt() + eps), next)
                }
                "Momentum" => {
                    let next = alpha * m + &grad * if t > 0 { beta } else { 1. };
                    let delta = match self.text("mode", "standard")? {
                        "standard" => next.clone(),
                        "nesterov" => grad + alpha * &next,
                        _ => return Err("invalid momentum mode".into()),
                    };
                    (p - &rate * delta, next)
                }
                "Adam" => {
                    let next = alpha * m + (1. - alpha) * &grad;
                    let v = beta * value(3)? + (1. - beta) * grad.square();
                    let correction = |decay: f32| {
                        if t == 0 {
                            1.
                        } else {
                            1. - decay.powf(t as f32)
                        }
                    };
                    let up = (&next / correction(alpha)) / ((&v / correction(beta)).sqrt() + eps);
                    variance.push(v);
                    (
                        (p - &rate * up) * (1. - self.float("norm_coefficient_post", 0.)),
                        next,
                    )
                }
                _ => return Err("unknown optimizer".into()),
            };
            params.push(weight);
            moments.push(moment);
        }
        params.extend(moments);
        params.extend(variance);
        Ok(params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    #[test]
    fn dropout_mask_and_legacy_inference() -> Result<()> {
        let node = Node::default();
        let x = Tensor::ones([128]);
        let train = Tensor::from_slice(&[true], []);
        let args = Inputs(&[Some(&x), None, Some(&train)]);
        let first = node.dropout(&args, 18)?;
        let second = node.dropout(&args, 18)?;
        assert_ne!(first[1].to_bytes()?, second[1].to_bytes()?);
        assert_eq!(first[0].to_vec()?, (first[1].float() * 2.).to_vec()?);
        let inference = node.dropout(&Inputs(&[Some(&x)]), 7)?;
        assert_eq!(inference[0].to_vec()?, x.to_vec()?);
        assert!(inference[1].all().item_as::<bool>()?);
        let bad = Tensor::from(1.);
        assert!(
            node.dropout(&Inputs(&[Some(&x), Some(&bad), Some(&train)]), 18)
                .is_err()
        );
        assert_eq!(
            legacy_uniform(0, 2),
            [0.5488135039273248, 0.7151893663724195]
        );
        Ok(())
    }

    #[test]
    fn optimizer_state_and_gradient() -> Result<()> {
        for d in [
            Device::Cpu,
            #[cfg(feature = "cuda")]
            Device::Cuda,
            #[cfg(feature = "rocm")]
            Device::Rocm,
            #[cfg(feature = "opencl")]
            Device::Cl,
        ] {
            let rate = Tensor::from([0.1]).to(d);
            let step = Tensor::from_slice(&[1i64], []).to(d);
            let p = Tensor::from([1., -2.]).to(d);
            let loss = p.square().sum();
            let graph = StateDict::from([("loss".into(), loss)]);
            let mut node = Node {
                op: "Gradient".into(),
                attributes: vec![super::super::Attribute {
                    name: "y".into(),
                    string: b"loss".to_vec(),
                    ..Default::default()
                }],
                ..Default::default()
            };
            let grad = node.training(&Inputs(&[Some(&p)]), &graph)?.remove(0);
            assert_eq!(grad.to_vec()?, [2., -4.]);
            let zero = p.zeros_like();
            let args = [
                Some(&rate),
                Some(&step),
                Some(&p),
                Some(&grad),
                Some(&zero),
                Some(&zero),
            ];
            for (op, len, expected) in [
                ("Adagrad", 5, [0.9, -1.9]),
                ("Adam", 6, [0.9, -1.9]),
                ("Momentum", 5, [0.8002, -1.6004]),
            ] {
                node.op = op.into();
                let result = node.training(&Inputs(&args[..len]), &graph)?;
                assert_eq!(result.len(), len - 3);
                for (v, r) in result[0].to_vec()?.iter().zip(expected) {
                    assert!((v - r).abs() < 1e-5, "{op} {v}");
                }
                if op == "Adagrad" {
                    assert_eq!(result[1].to_vec()?, [4., 16.]);
                }
                if op == "Adam" {
                    assert!((result[1].to_vec()?[0] - 0.2).abs() < 1e-6);
                    assert!((result[2].to_vec()?[0] - 0.004).abs() < 1e-6);
                }
            }
            assert_eq!(p.to_vec()?, [1., -2.]);
        }
        Ok(())
    }
}
