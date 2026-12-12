//! ONNX training graphs return the next weights and optimizer state explicitly.
use super::{Node, ops::Inputs};
use crate::{Reduction, Result, Tensor, nn::state::StateDict};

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
    fn optimizer_state_and_gradient() -> Result<()> {
        for d in [
            Device::Cpu,
            #[cfg(feature = "cuda")]
            Device::Cuda,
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
