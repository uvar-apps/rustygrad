//! A write consumes the destination storage and the complete new value.
//! Invert movement operations so writes through a view preserve other cells.
use crate::{DType, Result, Tensor, tensor::Op};

impl Tensor {
    pub(crate) fn is_cuda_view(&self) -> bool {
        if !matches!(self.0.op, Op::Shrink(_)) || crate::storage::contiguous_range(self).is_err() {
            return false;
        }
        let mut t = &self.0.src[0];
        while !t.is_realized() {
            match t.0.op {
                Op::Buffer | Op::Param(_) | Op::CudaStore | Op::Copy => break,
                Op::Reshape | Op::Bounded(_) | Op::Bitcast | Op::Detach => {}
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
                | Op::Bounded(_)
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
                Op::Reshape | Op::Bounded(_) | Op::Detach => value.reshape(src.shape()),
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
                Op::Unfold {
                    axis,
                    step,
                    dilation,
                } => {
                    let (axis, step, dilation) = (*axis, *step, *dilation);
                    // Two taps alias when their position differences obey
                    // delta_window * step == delta_tap * dilation.
                    let (mut g, mut b) = (step, dilation);
                    while b != 0 {
                        (g, b) = (b, g % b);
                    }
                    if view.shape()[axis] > dilation / g && view.size(-1) > step / g {
                        return Err("cannot assign through overlapping windows".into());
                    }
                    // Fold the payload as unsigned bits to preserve signed zero
                    // and NaNs. Every covered position has just one contributor.
                    let bits = match value.element_size() {
                        1 => DType::U8,
                        2 => DType::U16,
                        4 => DType::U32,
                        8 => DType::U64,
                        _ => unreachable!(),
                    };
                    let fold =
                        |x: &Tensor| x.fold_gradient(axis, src.shape()[axis], step, dilation);
                    let mask = fold(&src.scalar(1.).cast(DType::U8).expand(view.shape())).bool();
                    let data = fold(&value.bitcast(bits)).cast(bits);
                    mask.where_cond(&data, &src.bitcast(bits))
                        .bitcast(src.dtype())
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
        crate::jit::record_cuda_store(&result);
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
