//! Select CUDA schedules for reductions whose producers and consumers
//! can share data in registers. Keep the differentiable graph intact.
use super::Program;
use crate::{
    Binary, DType, Result, Tensor,
    tensor::{Op, Reduce},
};

pub(crate) struct Fusion {
    pub label: &'static str,
    pub inputs: Vec<Tensor>,
    src: String,
    threads: usize,
    bytes: usize,
}

fn lazy(t: &Tensor) -> bool {
    !t.is_realized() && t.0.shards.is_none()
}

fn permute<'a>(t: &'a Tensor, expected: &[usize]) -> Option<&'a Tensor> {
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

impl Fusion {
    pub fn recognize(t: &Tensor) -> Option<Self> {
        if t.dtype() != DType::F32 || t.numel() == 0 || t.numel() > u32::MAX as usize {
            return None;
        }
        match t.0.op {
            Op::Reduce(Reduce::Sum, 3) => Self::conv(t),
            _ => None,
        }
    }

    pub fn compile(self) -> Result<Program> {
        Program::custom(self.src, self.threads, self.bytes)
    }

    // Check both broadcast patterns, reduction order, and the original
    // NCHW window layout before replacing index calculations with strides.
    fn conv(t: &Tensor) -> Option<Self> {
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
        let threads = t.numel() / tile;
        let src = format!(
            "constexpr unsigned GROUPS={groups}, CI={ci}, CO={co}, H={h}, W={width}, OH={oh}, OW={ow}, KH={kh}, KW={kw}, SH={sh}, SW={sw}, DH={dh}, DW={dw}, TILE={tile}, TOTAL={threads};\n{}",
            include_str!("conv.cu")
        );
        Some(Self {
            label: "conv2d",
            inputs: vec![x.clone(), w.clone()],
            src,
            threads,
            bytes: t.nbytes(),
        })
    }
}
