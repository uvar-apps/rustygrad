use crate::{DType, Generator, Tensor, dtype::Scalar};

#[derive(Clone, Copy, Debug)]
pub enum Reduction {
    None,
    Sum,
    Mean,
}

#[derive(Default)]
pub struct Attention<'a> {
    pub mask: Option<&'a Tensor>,
    pub causal: bool,
    pub enable_gqa: bool,
    pub dropout: Option<(f32, &'a mut Generator)>,
}

impl Tensor {
    pub fn scaled_dot_product_attention(
        &self,
        key: &Self,
        value: &Self,
        options: Attention<'_>,
    ) -> Self {
        assert!(
            !options.causal || options.mask.is_none(),
            "causal attention excludes explicit masks"
        );
        let (key, value) = if options.enable_gqa {
            assert_eq!(key.size(-3), value.size(-3));
            assert!(self.size(-3).is_multiple_of(key.size(-3)));
            let r = self.size(-3) / key.size(-3);
            (key.repeat_interleave(r, -3), value.repeat_interleave(r, -3))
        } else {
            (key.clone(), value.clone())
        };
        let dtype = self.dtype().promote(key.dtype()).promote(DType::F32);
        let scores = self.cast(dtype).matmul(&key.t().cast(dtype)) / (self.size(-1) as f32).sqrt();
        let scores = if options.causal {
            let allowed = scores.ones_like().bool().tril(0);
            allowed.where_cond(&scores, &scores.scalar(f32::NEG_INFINITY))
        } else if let Some(mask) = options.mask {
            if mask.dtype() == DType::Bool {
                mask.where_cond(&scores, &scores.scalar(f32::NEG_INFINITY))
            } else {
                scores + mask
            }
        } else {
            scores
        };
        let mut probs = scores.cast(self.dtype()).softmax(-1);
        if let Some((p, rng)) = options.dropout {
            probs = probs.dropout(p, true, rng);
        }
        probs.matmul(&value)
    }

    fn reduce_loss(&self, mode: Reduction, weight: Option<&Self>) -> Self {
        match mode {
            Reduction::None => self.clone(),
            Reduction::Sum => self.sum(),
            Reduction::Mean => {
                if let Some(w) = weight {
                    self.sum() / w.sum()
                } else {
                    self.mean()
                }
            }
        }
    }
    pub fn binary_crossentropy(&self, y: &Self, reduction: Reduction) -> Self {
        (-y * self.log() - (1. - y) * (1. - self).log()).reduce_loss(reduction, None)
    }
    pub fn binary_crossentropy_logits(
        &self,
        y: &Self,
        pos_weight: Option<&Self>,
        reduction: Reduction,
    ) -> Self {
        let positive = -y * self.logsigmoid();
        let weighted = if let Some(w) = pos_weight {
            positive * w
        } else {
            positive
        };
        (weighted - (1. - y) * (-self).logsigmoid()).reduce_loss(reduction, None)
    }
    pub fn nll_loss(
        &self,
        labels: &Self,
        weight: Option<&Self>,
        ignore: Option<i64>,
        reduction: Reduction,
    ) -> Self {
        let axis = if self.ndim() == 1 { 0 } else { 1 };
        let weights = if let Some(w) = weight {
            w.gather(0, &labels.reshape([labels.numel()]))
                .reshape(labels.shape())
        } else {
            self.scalar(1.).expand(labels.shape())
        };
        let weights = if let Some(i) = ignore {
            weights * labels.ne(&labels.constant(Scalar::Int(i as i128)))
        } else {
            weights
        };
        let nll = -self
            .gather(axis, &labels.unsqueeze(axis))
            .squeeze(Some(axis))
            * &weights;
        nll.reduce_loss(reduction, Some(&weights))
    }
    pub fn sparse_cross_entropy(
        &self,
        labels: &Self,
        ignore: i64,
        smoothing: f32,
        reduction: Reduction,
    ) -> Self {
        assert!((0.0..=1.).contains(&smoothing));
        let (&classes, batch) = self.shape().split_last().expect("missing class axis");
        assert_eq!(labels.shape(), batch);
        let logp = self.log_softmax(-1);
        let mask = labels.ne(&labels.constant(Scalar::Int(ignore as i128)));
        let mut loss = (&logp * labels.one_hot(classes)).sum_axis(-1, false);
        if smoothing != 0. {
            loss = (1. - smoothing) * loss + smoothing * logp.mean_axes(&[-1], false);
        }
        (-mask.where_cond(&loss, &loss.scalar(0.))).reduce_loss(reduction, Some(&mask))
    }

    pub fn cross_entropy_with(&self, target: &Self, smoothing: f32, reduction: Reduction) -> Self {
        assert!((0.0..=1.).contains(&smoothing));
        let axis = if self.ndim() == 1 { 0 } else { 1 };
        let classes = self.size(axis);
        let mut t = if self.shape() == target.shape() {
            target.clone()
        } else {
            let mut order: Vec<_> = (0..target.ndim()).collect();
            order.insert(axis as usize, target.ndim());
            target.one_hot(classes).permute(order)
        };
        assert_eq!(t.shape(), self.shape());
        if smoothing != 0. {
            t = (1. - smoothing) * t + smoothing / classes as f32;
        }
        (-(self.log_softmax(axis) * t).sum_axis(axis, false)).reduce_loss(reduction, None)
    }
}
