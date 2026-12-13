//! Select GPU schedules for reductions whose producers and consumers
//! can share data in registers. Keep the differentiable graph intact.
use crate::{
    Binary, DType, Scalar, Tensor, Unary,
    conv::plan::{ConvPlan, lazy, permute},
    tensor::{Op, Reduce},
};

pub(crate) struct Fusion {
    pub label: &'static str,
    pub inputs: Vec<Tensor>,
    pub src: String,
    pub threads: usize,
    pub bytes: usize,
}

// Follow a chain only through unmaterialized, single-input operations.
fn input(t: &Tensor, test: impl FnOnce(&Op) -> bool) -> Option<&Tensor> {
    (lazy(t) && test(&t.0.op)).then(|| &t.0.src[0])
}

fn row_reduction(t: &Tensor, op: Reduce, value: &Tensor) -> Option<()> {
    let (&width, prefix) = t.shape().split_last()?;
    if width != 1 || prefix != &value.shape()[..value.ndim() - 1] {
        return None;
    }
    let reduced = input(t, |op| matches!(op, Op::Reshape))?;
    let perm = input(reduced, |kind| matches!(kind,Op::Reduce(r,1) if *r==op))?;
    let axes = std::iter::once(prefix.len())
        .chain(0..prefix.len())
        .collect::<Vec<_>>();
    (permute(perm, &axes)?.0.id == value.0.id).then_some(())
}

impl Fusion {
    pub fn recognize(t: &Tensor) -> Option<Self> {
        if t.dtype() != DType::F32 || t.numel() == 0 || t.numel() > u32::MAX as usize {
            return None;
        }
        match t.0.op {
            Op::Reduce(Reduce::Sum, 3) => Self::conv(t),
            Op::Binary(Binary::Mul) => Self::softmax(t),
            _ => None,
        }
    }

    // Require the exact shared numerator, scale and row axes. A different
    // denominator, even one of identical shape, must use ordinary lowering.
    fn softmax(t: &Tensor) -> Option<Self> {
        let width = *t.shape().last()?;
        if t.ndim() < 2 || !(128..=4096).contains(&width) {
            return None;
        }
        let [e, inv] = t.0.src.as_slice() else {
            return None;
        };
        let scaled = input(e, |op| matches!(op, Op::Unary(Unary::Exp2)))?;
        let inv = input(inv, |op| matches!(op, Op::Expand))?;
        let total = input(inv, |op| matches!(op, Op::Unary(Unary::Recip)))?;
        row_reduction(total, Reduce::Sum, e)?;
        if !lazy(scaled) || !matches!(scaled.0.op, Op::Binary(Binary::Mul)) {
            return None;
        }
        let [shifted, scale] = scaled.0.src.as_slice() else {
            return None;
        };
        let factor = input(scale, |op| matches!(op, Op::Expand))?;
        if !matches!(factor.0.op,Op::Const(Scalar::Float(v)) if v==std::f32::consts::LOG2_E as f64)
            || !lazy(shifted)
            || !matches!(shifted.0.op, Op::Binary(Binary::Add))
        {
            return None;
        }
        let [x, shift] = shifted.0.src.as_slice() else {
            return None;
        };
        if x.shape() != t.shape() || x.dtype() != DType::F32 {
            return None;
        }
        let neg = input(shift, |op| matches!(op, Op::Expand))?;
        let detached = input(neg, |op| matches!(op, Op::Unary(Unary::Neg)))?;
        let max = input(detached, |op| matches!(op, Op::Detach))?;
        row_reduction(max, Reduce::Max, x)?;
        let src = format!(
            "constexpr unsigned WIDTH={width};\n{}\n{}",
            include_str!("../cuda/reduce.cuh"),
            include_str!("../cuda/softmax.cu")
        );
        Some(Self {
            label: "softmax",
            inputs: vec![x.clone()],
            src,
            threads: t.numel() / width * 128,
            bytes: t.nbytes(),
        })
    }

    // Check both broadcast patterns, reduction order, and the original
    // NCHW window layout before replacing index calculations with strides.
    fn conv(t: &Tensor) -> Option<Self> {
        let plan = ConvPlan::recognize(t)?;
        let tile = plan.tile;
        let threads = t.numel() / tile;
        let src = format!(
            "constexpr unsigned {}, TOTAL={threads};\n{}",
            plan.parameters,
            include_str!("../cuda/conv.cu")
        );
        Some(Self {
            label: "conv2d",
            inputs: Vec::from(plan.inputs),
            src,
            threads,
            bytes: t.nbytes(),
        })
    }
}
