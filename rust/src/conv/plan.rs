//! Match the same NCHW window contraction for CPU and GPU kernels.
use crate::{
    Binary, DType, Tensor,
    tensor::{Op, Reduce},
};

pub(crate) struct ConvPlan {
    pub inputs: [Tensor; 2],
    pub parameters: String,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub tile: usize,
    #[cfg(feature = "clang")]
    pub grain: usize,
    #[cfg(feature = "clang")]
    pub horizontal_stride: usize,
    #[cfg(feature = "clang")]
    pub bytes: usize,
    #[cfg(feature = "clang")]
    pub work: usize,
}

pub(crate) fn lazy(t: &Tensor) -> bool {
    !t.is_realized() && t.0.shards.is_none()
}

pub(crate) fn permute<'a>(t: &'a Tensor, expected: &[usize]) -> Option<&'a Tensor> {
    if lazy(t) && matches!(&t.0.op,Op::Permute(order) if order==expected) {
        Some(&t.0.src[0])
    } else {
        None
    }
}

fn window(t: &Tensor, dim: usize) -> Option<(&Tensor, usize, usize)> {
    let Op::Unfold {
        axis,
        step,
        dilation,
    } = t.0.op
    else {
        return None;
    };
    (lazy(t) && axis == dim).then(|| (&t.0.src[0], step, dilation))
}

impl ConvPlan {
    pub fn recognize(t: &Tensor) -> Option<Self> {
        if !matches!(t.0.op, Op::Reduce(Reduce::Sum, 3))
            || t.dtype() != DType::F32
            || t.numel() == 0
            || t.numel() > u32::MAX as usize
        {
            return None;
        }
        let &[batch, groups, co, oh, ow] = t.shape() else {
            return None;
        };
        let product = permute(&t.0.src[0], &[5, 6, 7, 0, 1, 2, 3, 4])?;
        if !lazy(product) || !matches!(product.0.op, Op::Binary(Binary::Mul)) {
            return None;
        }
        let [x, w] = product.0.src.as_slice() else {
            return None;
        };
        if ![x, w]
            .iter()
            .all(|v| lazy(v) && matches!(v.0.op, Op::Expand))
        {
            return None;
        }
        let w = &w.0.src[0];
        let grouped = permute(&x.0.src[0], &[0, 1, 3, 4, 5, 2, 6, 7])?;
        if !lazy(grouped) || !matches!(grouped.0.op, Op::Reshape) {
            return None;
        }
        let windows = &grouped.0.src[0];
        let (rows, sw, dw) = window(windows, 3)?;
        let (x, sh, dh) = window(rows, 2)?;
        let &[b, channels, h, width] = x.shape() else {
            return None;
        };
        let &[_, _, y, z, kh, kw] = windows.shape() else {
            return None;
        };
        let ci = channels / groups;
        if (b, y, z) != (batch, oh, ow)
            || ci * groups != channels
            || ci == 0
            || kh * kw > 25
            || grouped.shape() != [batch, groups, ci, 1, oh, ow, kh, kw]
            || w.shape() != [1, groups, co, 1, 1, ci, kh, kw]
            || [x.numel(), w.numel(), sh, sw, dh, dw]
                .iter()
                .any(|&v| v > u32::MAX as usize)
        {
            return None;
        }
        let tile = if co.is_multiple_of(8) {
            8
        } else if co.is_multiple_of(4) {
            4
        } else {
            1
        };
        if x.dtype() != DType::F32 || w.dtype() != DType::F32 {
            return None;
        }
        Some(Self {
            inputs: [x.clone(), w.clone()],
            parameters: format!(
                "GROUPS={groups}, CI={ci}, CO={co}, H={h}, W={width}, OH={oh}, OW={ow}, KH={kh}, KW={kw}, SH={sh}, SW={sw}, DH={dh}, DW={dw}, TILE={tile}"
            ),
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            tile,
            #[cfg(feature = "clang")]
            grain: tile * oh * ow,
            #[cfg(feature = "clang")]
            horizontal_stride: sw,
            #[cfg(feature = "clang")]
            bytes: t.nbytes(),
            #[cfg(feature = "clang")]
            work: product.numel(),
        })
    }
}
