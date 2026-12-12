//! A write consumes the destination storage and the complete new value.
//! Invert movement operations so writes through a view preserve other cells.
use crate::{Result, Tensor, tensor::Op};

impl Tensor {
    pub(crate) fn is_cuda_view(&self) -> bool {
        if !matches!(self.0.op, Op::Shrink(_)) || crate::storage::contiguous_range(self).is_err() {
            return false;
        }
        let mut t = &self.0.src[0];
        while !t.is_realized() {
            match t.0.op {
                Op::Buffer | Op::Param(_) | Op::CudaStore | Op::Copy => break,
                Op::Reshape | Op::Bitcast | Op::Detach => {}
                Op::Shrink(_) if crate::storage::contiguous_range(t).is_ok() => {}
                _ => return false,
            }
            t = &t.0.src[0];
        }
        true
    }

    pub(crate) fn cuda_assignment(&self, rhs: &Tensor) -> Result<Option<Tensor>> {
        if self.0.shards.is_some() {
            return Ok(None);
        }
        let mut base = self;
        let mut path = Vec::new();
        while matches!(
            base.0.op,
            Op::Reshape
                | Op::Bitcast
                | Op::Permute(_)
                | Op::Flip(_)
                | Op::Shrink(_)
                | Op::Detach
                | Op::Expand
                | Op::Pad(_)
                | Op::Unfold { .. }
        ) {
            path.push(base);
            base = &base.0.src[0];
        }
        // A pending expression with no storage is an initialization.
        if !(base.is_realized()
            || matches!(
                base.0.op,
                Op::Param(_) | Op::Copy | Op::CudaStore | Op::Buffer
            ))
        {
            return Ok(None);
        }
        let mut value = rhs.clone();
        for view in &path {
            let src = &view.0.src[0];
            value = match &view.0.op {
                Op::Permute(p) => {
                    let mut inverse = vec![0; p.len()];
                    for (i, &j) in p.iter().enumerate() {
                        inverse[j] = i;
                    }
                    value.permute(inverse)
                }
                Op::Reshape | Op::Detach => value.reshape(src.shape()),
                Op::Bitcast => value.bitcast(src.dtype()),
                Op::Flip(p) => value.apply(Op::Flip(p.clone()), src.shape().to_vec()),
                Op::Shrink(bounds) => {
                    let padding = bounds
                        .iter()
                        .zip(src.shape())
                        .map(|(&(start, end), &len)| (start, len - end))
                        .collect::<Vec<_>>();
                    let mask = src.scalar(1.).bool().expand(view.shape()).pad(&padding);
                    mask.where_cond(&value.pad(&padding), src)
                }
                Op::Expand if src.numel() == view.numel() => value.reshape(src.shape()),
                Op::Expand => return Err("cannot assign through a repeated expansion".into()),
                Op::Pad(padding) => {
                    let bounds = padding
                        .iter()
                        .zip(src.shape())
                        .map(|(&(lo, _), &len)| (lo, lo + len))
                        .collect::<Vec<_>>();
                    value.shrink(&bounds)
                }
                Op::Unfold { .. } => {
                    return Err("cannot assign through potentially overlapping windows".into());
                }
                _ => unreachable!(),
            };
        }
        let mut result = Self::new(
            Op::CudaStore,
            vec![base.clone(), value],
            base.shape().to_vec(),
            base.device(),
            base.dtype(),
        );
        for view in path.into_iter().rev() {
            result = Self::new(
                view.0.op.clone(),
                vec![result],
                view.shape().to_vec(),
                view.device(),
                view.dtype(),
            );
        }
        Ok(Some(result))
    }
}
