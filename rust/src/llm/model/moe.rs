//! Routing and feed-forward layers for GGUF transformers.
use super::{Projection, Result, StateDict, Tensor, TransformerConfig, projection, take};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertGating {
    Softmax,
    Sigmoid,
    SoftmaxWeight,
    SqrtSoftplus,
}

#[derive(Clone, Copy, Debug)]
pub struct ExpertConfig {
    pub count: usize,
    pub used: usize,
    pub width: usize,
    pub shared_width: usize,
    pub dense_blocks: usize,
    pub normalize: bool,
    pub scale: f32,
    pub gating: ExpertGating,
    pub groups: usize,
    pub groups_used: usize,
}

pub(super) struct Dense {
    gate: Projection,
    up: Projection,
    down: Projection,
}

impl Dense {
    fn load(sd: &mut StateDict, prefix: &str, suffix: &str, d: usize, h: usize) -> Result<Self> {
        Ok(Self {
            gate: projection(sd, &format!("{prefix}.ffn_gate{suffix}"), d, h)?,
            up: projection(sd, &format!("{prefix}.ffn_up{suffix}"), d, h)?,
            down: projection(sd, &format!("{prefix}.ffn_down{suffix}"), h, d)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = (self.gate.forward(x).silu() * self.up.forward(x)).materialize()?;
        Ok(self.down.forward(&h))
    }
}

struct Weights {
    weight: Tensor,
    inverse: Option<Tensor>,
    bias: Option<Tensor>,
}

impl Weights {
    fn load(sd: &mut StateDict, key: &str, e: usize, i: usize, o: usize) -> Result<Self> {
        let weight = take(sd, format!("{key}.weight"), &[e, o, i])?;
        let bias = format!("{key}.bias");
        let bias = sd
            .contains_key(&bias)
            .then(|| take(sd, bias, &[e, o]))
            .transpose()?;
        let inverse = super::fp8::load_scale(sd, key, &weight)?;
        Ok(Self {
            weight,
            bias,
            inverse,
        })
    }

    fn forward(&self, ids: &Tensor, x: &Tensor) -> Tensor {
        let out = if let Some(inverse) = &self.inverse {
            super::fp8_matmul(
                &x.unsqueeze(-2),
                &self.weight.lookup(ids),
                &inverse.lookup(ids),
                super::fp8::BLOCK,
            )
            .squeeze(Some(-2))
        } else {
            super::expert_dot::project(x, ids, &self.weight)
        };
        match &self.bias {
            None => out,
            Some(b) => out + b.lookup(ids),
        }
    }
}

pub(super) struct Routed {
    config: ExpertConfig,
    router: Projection,
    bias: Option<Tensor>,
    gate: Weights,
    up: Option<Weights>,
    down: Weights,
    shared: Option<Dense>,
    shared_gate: Option<Tensor>,
}

pub(super) enum FeedForward {
    Dense(Dense),
    Routed(Box<Routed>),
}

impl FeedForward {
    pub(super) fn load(
        sd: &mut StateDict,
        config: &TransformerConfig,
        block: usize,
    ) -> Result<Self> {
        let prefix = format!("blk.{block}");
        let d = config.dim;
        let Some(c) = config.experts.filter(|c| block >= c.dense_blocks) else {
            return Ok(Self::Dense(Dense::load(
                sd,
                &prefix,
                "",
                d,
                config.hidden_dim,
            )?));
        };
        let (e, h) = (c.count, c.width);
        let bias = format!("{prefix}.exp_probs_b.bias");
        if e == 0
            || e > i32::MAX as usize
            || h == 0
            || c.used == 0
            || c.used > e
            || !c.scale.is_finite()
            || (c.groups > 1
                && (!e.is_multiple_of(c.groups)
                    || c.groups_used == 0
                    || c.groups_used > c.groups
                    || c.used > e / c.groups * c.groups_used
                    || (sd.contains_key(&bias) && e / c.groups < 2)))
        {
            return Err("invalid expert routing configuration".into());
        }
        let bias = sd
            .contains_key(&bias)
            .then(|| take(sd, bias, &[e]))
            .transpose()?;
        let fused = format!("{prefix}.ffn_gate_up_exps");
        let (gate, up) = if sd.contains_key(&format!("{fused}.weight")) {
            (
                Weights::load(
                    sd,
                    &fused,
                    e,
                    d,
                    h.checked_mul(2).ok_or("gate size overflow")?,
                )?,
                None,
            )
        } else {
            (
                Weights::load(sd, &format!("{prefix}.ffn_gate_exps"), e, d, h)?,
                Some(Weights::load(
                    sd,
                    &format!("{prefix}.ffn_up_exps"),
                    e,
                    d,
                    h,
                )?),
            )
        };
        let shared = (c.shared_width > 0)
            .then(|| Dense::load(sd, &prefix, "_shexp", d, c.shared_width))
            .transpose()?;
        let key = format!("{prefix}.ffn_gate_inp_shexp.weight");
        let shared_gate = sd
            .contains_key(&key)
            .then(|| take(sd, key, &[d]))
            .transpose()?;
        Ok(Self::Routed(Box::new(Routed {
            config: c,
            router: projection(sd, &format!("{prefix}.ffn_gate_inp"), d, e)?,
            bias,
            gate,
            up,
            down: Weights::load(sd, &format!("{prefix}.ffn_down_exps"), e, h, d)?,
            shared,
            shared_gate,
        })))
    }
    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(l) => l.forward(x),
            Self::Routed(l) => l.forward(x),
        }
    }
}

impl Routed {
    fn route(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let c = self.config;
        let logits = self.router.forward(x);
        let mut gating = c.gating;
        let mut normalize = c.normalize;
        if gating == ExpertGating::Softmax && normalize && self.bias.is_none() {
            gating = ExpertGating::SoftmaxWeight;
            normalize = false;
        }
        let scores = match gating {
            ExpertGating::Softmax => logits.softmax(-1),
            ExpertGating::Sigmoid => logits.sigmoid(),
            ExpertGating::SoftmaxWeight => logits,
            ExpertGating::SqrtSoftplus => logits.softplus(1.).sqrt(),
        }
        .materialize()?;
        // The correction bias affects selection only, never the output scale.
        let mut route = if let Some(b) = &self.bias {
            &scores + b
        } else {
            scores.clone()
        };
        if c.groups > 1 {
            let groups = route.unflatten(-1, &[c.groups, c.count / c.groups]);
            let k = if self.bias.is_some() { 2 } else { 1 };
            let ranked = groups.topk(k, -1, true).0.sum_axis(-1, false);
            let selected = ranked.topk(c.groups_used, -1, true).1;
            let keep = selected.one_hot(c.groups).sum_axis(-2, false).bool();
            route = keep
                .unsqueeze(-1)
                .where_cond(&groups, &groups.full_like(f32::NEG_INFINITY))
                .flatten(-2);
        }
        let ids = route
            .topk(c.used, -1, true)
            .1
            .flip(&[-1])
            .int()
            .materialize()?;
        let mut probs = scores.gather(-1, &ids);
        if gating == ExpertGating::SoftmaxWeight {
            probs = probs.softmax(-1);
        }
        if normalize {
            probs = &probs / probs.sum_axis(-1, true);
        }
        Ok((ids, (probs * c.scale).materialize()?))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (ids, probs) = self.route(x)?;
        let input = x.unsqueeze(2);
        let gate = self.gate.forward(&ids, &input);
        let (gate, up) = match &self.up {
            Some(proj) => (gate, proj.forward(&ids, &input)),
            None => {
                let w = self.config.width;
                (gate.narrow(-1, 0, w), gate.narrow(-1, w, w))
            }
        };
        let h = (gate.silu() * up).materialize()?;
        let mut out = (self.down.forward(&ids, &h) * probs.unsqueeze(-1)).sum_axis(-2, false);
        if let Some(shared) = &self.shared {
            let mut y = shared.forward(x)?;
            if let Some(w) = &self.shared_gate {
                y = y * (x * w).sum_axis(-1, true).sigmoid();
            }
            out = out + y;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DType;

    #[test]
    fn selected_expert_scales() -> Result<()> {
        let mut sd = StateDict::from([
            (
                "experts.weight".into(),
                Tensor::ones([2, 2, 4]).cast(DType::Fp8E4M3),
            ),
            (
                "experts.weight_scale_inv".into(),
                Tensor::from_slice(&[2f32, 4.], [2, 1, 1]),
            ),
        ]);
        let w = Weights::load(&mut sd, "experts", 2, 4, 2)?;
        assert!(sd.is_empty());
        let ids = Tensor::from_slice(&[1i32, 0], [1, 1, 2]);
        let out = w.forward(&ids, &Tensor::ones([1, 1, 1, 4]));
        assert_eq!(out.shape(), [1, 1, 2, 2]);
        assert_eq!(out.to_vec()?, [16., 16., 8., 8.]);
        Ok(())
    }
}
