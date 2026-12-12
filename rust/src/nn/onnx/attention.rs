use super::{Node, dims, dtype, ops::Inputs};
use crate::{DType, Result, Tensor, llm::model::apply_rope};

fn heads(t: &Tensor, count: i64) -> Result<Tensor> {
    if t.ndim() == 4 {
        return Ok(t.clone());
    }
    let n = usize::try_from(count)?;
    if t.ndim() != 3 || n == 0 || !t.size(-1).is_multiple_of(n) {
        return Err("invalid attention heads".into());
    }
    Ok(t.unflatten(-1, &[n, t.size(-1) / n]).transpose(1, 2))
}
impl Node {
    pub(super) fn attention(&self, args: &Inputs) -> Result<Vec<Tensor>> {
        let x = args.get(0)?;
        let ms = self.domain == "com.microsoft";
        let packed = x.ndim() == 3;
        if self.op == "RotaryEmbedding" {
            let data = heads(x, self.int("num_heads", 0))?;
            let dim = usize::try_from(self.int("rotary_embedding_dim", 0))?;
            let width = if dim == 0 { data.size(-1) } else { dim };
            if !width.is_multiple_of(2) || width > data.size(-1) {
                return Err("invalid rotation width".into());
            }
            let table = |i| -> Result<Tensor> {
                let t = args.get(i)?;
                let f = if let Some(index) = args.opt(3) {
                    t.lookup(index)
                } else if t.ndim() == 2 {
                    t.narrow(0, 0, data.size(-2))
                } else {
                    t.clone()
                };
                Ok(f.narrow(-1, 0, width / 2))
            };
            let freqs = Tensor::cat(&[&table(1)?, &table(2)?], -1);
            let out = apply_rope(&data, &freqs, self.int("interleaved", 0) != 0, false);
            return Ok(vec![if packed {
                out.transpose(1, 2).reshape(x.shape())
            } else {
                out
            }]);
        }
        let (q, mut k, mut v) = if ms {
            if self.int("do_rotary", 0) != 0 || args.opt(6).is_some() {
                return Err("unsupported fused rotary or shared buffer".into());
            }
            let h = self.int("num_heads", 0);
            let t = x.linear(args.get(1)?, args.opt(2));
            let mut sizes = dims(self.ints("qkv_hidden_sizes"))?;
            if sizes.is_empty() {
                sizes = vec![t.size(-1) / 3; 3];
            }
            if sizes.len() != 3 || sizes.iter().sum::<usize>() != t.size(-1) {
                return Err("invalid qkv widths".into());
            }
            let get = |i: usize| heads(&t.narrow(-1, sizes[..i].iter().sum(), sizes[i]), h);
            (get(0)?, get(1)?, get(2)?)
        } else {
            if args.opt(6).is_some() {
                return Err("nonpad_kv_seqlen is unsupported".into());
            }
            let h = self.int("kv_num_heads", 0);
            (
                heads(x, self.int("q_num_heads", 0))?,
                heads(args.get(1)?, h)?,
                heads(args.get(2)?, h)?,
            )
        };
        if ms {
            if let Some(past) = args.opt(4) {
                k = Tensor::cat(&[&past.select(0, 0), &k], 2);
                v = Tensor::cat(&[&past.select(0, 1), &v], 2);
            }
        } else {
            if let Some(past) = args.opt(4) {
                k = Tensor::cat(&[past, &k], 2);
            }
            if let Some(past) = args.opt(5) {
                v = Tensor::cat(&[past, &v], 2);
            }
        }
        if k.size(1) == 0 || !q.size(1).is_multiple_of(k.size(1)) {
            return Err("incompatible head counts".into());
        }
        let groups = q.size(1) / k.size(1);
        let scale = self.float("scale", 1. / (q.size(-1) as f32).sqrt());
        let raw = q.matmul(&k.repeat_interleave(groups, 1).t()) * scale;
        let mut scores = raw.clone();
        let fill = scores.scalar(if ms {
            self.float("mask_filter_value", -10000.)
        } else {
            f32::NEG_INFINITY
        });
        if self.int(if ms { "unidirectional" } else { "is_causal" }, 0) != 0 {
            let mask = scores
                .ones_like()
                .bool()
                .tril((k.size(2) as i64 - q.size(2) as i64) as i32);
            scores = mask.where_cond(&scores, &fill);
        }
        if let Some(mask) = args.opt(3) {
            if ms {
                let mut valid = if mask.ndim() == 1 {
                    let n = q.size(0);
                    if mask.numel() != n && mask.numel() != 2 * n {
                        return Err("invalid mask lengths".into());
                    }
                    let ids = Tensor::indices(k.size(2), q.device());
                    let end = ids.less(&mask.narrow(0, 0, n).unsqueeze(1));
                    if mask.numel() == n {
                        end
                    } else {
                        end.bitwise_and(&ids.greater_equal(&mask.narrow(0, n, n).unsqueeze(1)))
                    }
                } else {
                    mask.bool()
                };
                while valid.ndim() < 4 {
                    valid = valid.unsqueeze(1);
                }
                scores = valid.where_cond(&scores, &fill);
            } else if mask.dtype() == DType::Bool {
                scores = mask.where_cond(&scores, &fill);
            } else {
                scores = scores + mask;
            }
        }
        if ms && let Some(bias) = args.opt(5) {
            scores = scores + bias;
        }
        let cap = self.float("softcap", 0.);
        let capped = if cap > 0. {
            (&scores / cap).tanh() * cap
        } else {
            scores.clone()
        };
        let precision = if let Some(attr) = self.attr("softmax_precision") {
            dtype(attr.int.try_into()?)?
        } else {
            q.dtype()
        };
        let probs = capped.cast(precision).softmax(-1).cast(q.dtype());
        let mut out = probs
            .matmul(&v.repeat_interleave(groups, 1))
            .cast(q.dtype());
        if packed {
            out = out.transpose(1, 2).flatten(2);
        }
        if ms {
            let mut values = vec![out];
            if self.outputs.len() > 1 {
                values.push(Tensor::stack(&[&k, &v], 0));
            }
            return Ok(values);
        }
        let diagnostic = match self.int("qk_matmul_output_mode", 0) {
            0 => raw,
            1 => scores,
            2 => capped,
            3 => probs,
            _ => return Err("invalid score mode".into()),
        };
        Ok(vec![out, k, v, diagnostic])
    }

    pub(super) fn fused_norm(&self, args: &Inputs) -> Result<Vec<Tensor>> {
        let x = args.get(0)?;
        let eps = self.float("epsilon", 1e-12);
        if self.op == "SkipLayerNormalization" {
            let mut sum = x + args.get(1)?;
            if let Some(b) = args.opt(4) {
                sum = sum + b;
            }
            let mean = sum.mean_axes(&[-1], true);
            let inv = ((&sum - &mean).square().mean_axes(&[-1], true) + eps).rsqrt();
            let mut y = (&sum - &mean) * &inv * args.get(2)?;
            if let Some(b) = args.opt(3) {
                y = y + b;
            }
            return Ok(vec![y, mean, inv, sum]);
        }
        let positions = args
            .opt(8)
            .cloned()
            .unwrap_or_else(|| Tensor::indices(x.size(1), x.device()).expand(x.shape()));
        let mut sum = args.get(2)?.lookup(x) + args.get(3)?.lookup(&positions);
        if let Some(table) = args.opt(4) {
            sum = sum + table.lookup(args.get(1)?);
        }
        let out = sum.layernorm(&[-1], eps) * args.get(5)? + args.get(6)?;
        let mask = if let Some(mask) = args.opt(7) {
            mask.int().sum_axis(1, false)
        } else {
            Tensor::zeros([x.size(0)]).int().to(x.device())
        };
        Ok(vec![out, mask, sum])
    }
}
