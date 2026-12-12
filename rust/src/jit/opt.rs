//! Simplify views and intern pure expressions across all outputs before
//! scheduling. Run after differentiation to preserve gradient identities.
use crate::{
    Binary, Result, Scalar, Tensor, Unary,
    tensor::{Op, Reduce},
};
use std::collections::HashMap;

#[derive(PartialEq, Eq, Hash)]
enum Pure {
    Constant(ScalarBits),
    Literal(ScalarBits),
    Param(usize),
    Arange,
    Unary(Unary),
    Binary(Binary),
    Where,
    Cast,
    Bitcast,
    Reduce(Reduce, usize),
    Reshape,
    Permute(Vec<usize>),
    Expand,
    Flip(Vec<usize>),
    Shrink(Vec<(usize, usize)>),
    Pad(Vec<(usize, usize)>),
    Unfold(usize, usize, usize),
}

// Float equality would merge +0 and -0 and lose NaN payloads.
#[derive(PartialEq, Eq, Hash)]
enum ScalarBits {
    Int(i128),
    Float(u64),
}
impl From<Scalar> for ScalarBits {
    fn from(s: Scalar) -> Self {
        match s {
            Scalar::Int(n) => Self::Int(n),
            Scalar::Float(x) => Self::Float(x.to_bits()),
        }
    }
}

fn pure(op: &Op) -> Option<Pure> {
    Some(match op {
        Op::Const(s) => Pure::Constant((*s).into()),
        Op::Literal(s) => Pure::Literal((*s).into()),
        Op::Arange => Pure::Arange,
        Op::Param(i) => Pure::Param(*i),
        Op::Unary(u) => Pure::Unary(*u),
        Op::Binary(b) => Pure::Binary(*b),
        Op::Where => Pure::Where,
        Op::Cast => Pure::Cast,
        Op::Bitcast => Pure::Bitcast,
        Op::Reduce(r, n) => Pure::Reduce(*r, *n),
        Op::Reshape => Pure::Reshape,
        Op::Permute(p) => Pure::Permute(p.clone()),
        Op::Expand => Pure::Expand,
        Op::Flip(axes) => Pure::Flip(axes.clone()),
        Op::Shrink(b) => Pure::Shrink(b.clone()),
        Op::Pad(p) => Pure::Pad(p.clone()),
        Op::Unfold {
            axis,
            step,
            dilation,
        } => Pure::Unfold(*axis, *step, *dilation),
        // Preserve copies, explicit materialization and opaque kernels.
        _ => return None,
    })
}

fn simplify(t: Tensor) -> Tensor {
    if let Some(x) = t.0.src.first()
        && !x.is_realized()
        && x.0.shards.is_none()
    {
        match (&t.0.op, &x.0.op) {
            (Op::Reshape, Op::Reshape) => return x.0.src[0].reshape(t.shape()),
            (Op::Expand, Op::Expand) => return x.0.src[0].expand(t.shape()),
            (Op::Permute(p), Op::Permute(q)) => {
                return x.0.src[0].permute(p.iter().map(|&i| q[i]).collect::<Vec<_>>());
            }
            _ => {}
        }
    }
    t
}

pub(super) fn optimize(outputs: &[Tensor]) -> Result<Vec<Tensor>> {
    let mut seen = HashMap::<_, Tensor>::new();
    super::rewrite_with(
        &outputs.iter().collect::<Vec<_>>(),
        |t| Ok((t.is_realized() || t.0.shards.is_some()).then(|| t.clone())),
        |t| {
            let t = simplify(t);
            if t.is_realized() || t.0.shards.is_some() {
                return t;
            }
            let Some(op) = pure(&t.0.op) else {
                return t;
            };
            let src = t.0.src.iter().map(|s| s.0.id).collect::<Vec<_>>();
            let key = (t.device(), t.dtype(), t.shape().to_vec(), op, src);
            seen.entry(key).or_insert(t).clone()
        },
    )
}
