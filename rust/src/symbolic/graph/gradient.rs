//! Reverse mode over shape expressions. The backward pass is a normal
//! symbolic graph and shares the forward pass's input bindings.
use super::{Binary::*, Dim, HashMap, Movement, Op, Reduce, Scalar, SymbolicTensor as S, Unary::*};
use crate::DType;
use std::collections::HashSet;

impl S {
    fn scalar_like(&self, v: f64) -> Self {
        Self::constant(Scalar::Float(v), self.dtype())
    }
    fn times(&self, b: &Self) -> Self {
        self.binary(b, Mul)
    }
    fn divide(&self, b: &Self) -> Self {
        self.times(&b.unary(Recip))
    }

    /// Gradient of the sum of all output elements with respect to each input.
    pub fn gradient<const N: usize>(&self, targets: [&Self; N]) -> [Self; N] {
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = vec![(self, false)];
        while let Some((x, done)) = stack.pop() {
            if done {
                order.push(x);
            } else if seen.insert(x.id()) {
                stack.push((x, true));
                stack.extend(x.0.src.iter().map(|t| (t, false)));
            }
        }
        let mut grads = HashMap::from([(self.id(), self.scalar_like(1.).expand(self.shape()))]);
        for y in order.into_iter().rev() {
            let Some(g) = grads.get(&y.id()).cloned() else {
                continue;
            };
            let Some((x, rest)) = y.0.src.split_first() else {
                continue;
            };
            let mut add = |x: &Self, mut v: Self| {
                if !x.dtype().is_float() {
                    return;
                }
                if v.shape() != x.shape() {
                    v = v.reshape(x.shape());
                }
                let v = v.cast(x.dtype());
                grads
                    .entry(x.id())
                    .and_modify(|old| *old = old.binary(&v, Add))
                    .or_insert(v);
            };
            let zero = g.scalar_like(0.);
            let one = g.scalar_like(1.);
            let dx = match &y.0.op {
                Op::Input(_) | Op::Bitcast | Op::Scalar(_) | Op::Constant(_) | Op::Index => {
                    continue;
                }
                Op::Reshape | Op::Contiguous | Op::Cast => g,
                Op::View(_, movement) => movement.backward(x, &g),
                Op::Unary(op) => match op {
                    Neg => g.unary(Neg),
                    Recip => g.unary(Neg).times(y).times(y),
                    Exp2 => y.times(&g).times(&g.scalar_like(std::f64::consts::LN_2)),
                    Log2 => g.divide(&x.times(&g.scalar_like(std::f64::consts::LN_2))),
                    Sin => x.unary(Cos).times(&g),
                    Cos => x.unary(Sin).unary(Neg).times(&g),
                    Sqrt => g.divide(&y.times(&g.scalar_like(2.))),
                    Trunc => continue,
                },
                Op::Where => {
                    add(&rest[0], x.where_cond(&g, &zero));
                    add(&rest[1], x.where_cond(&zero, &g));
                    continue;
                }
                Op::Binary(op) => {
                    let rhs = &rest[0];
                    let (dx, dy) = match op {
                        Add => (g.clone(), g),
                        Mul => (g.times(rhs), g.times(x)),
                        Max => {
                            let tie = x
                                .binary(rhs, Equal)
                                .where_cond(&g.times(&g.scalar_like(0.5)), &zero);
                            (
                                rhs.binary(x, Less).where_cond(&g, &tie),
                                x.binary(rhs, Less).where_cond(&g, &tie),
                            )
                        }
                        Pow => {
                            let dx = rhs.binary(&zero, Equal).where_cond(
                                &zero,
                                &rhs.times(&x.binary(&rhs.binary(&one.unary(Neg), Add), Pow)),
                            );
                            let log = x.unary(Log2).times(&x.scalar_like(std::f64::consts::LN_2));
                            let dy = x.binary(&zero, Equal).where_cond(
                                &rhs.binary(&zero, Less)
                                    .where_cond(&x.scalar_like(f64::NEG_INFINITY), &zero),
                                &y.times(&log),
                            );
                            (g.times(&dx), g.times(&dy))
                        }
                        _ => continue,
                    };
                    add(rhs, dy);
                    dx
                }
                Op::Reduce(op, n) => {
                    let axes = (0..*n).collect::<Vec<_>>();
                    match op {
                        Reduce::Sum => g.expand(x.shape()),
                        Reduce::Max => {
                            let mask = x.binary(y, Equal).cast(x.dtype().sum_acc_dtype());
                            mask.divide(&mask.sum(&axes, false)).times(&g)
                        }
                        Reduce::Prod => {
                            let is_zero = x.binary(&zero, Equal);
                            let safe = is_zero.where_cond(&one, x);
                            let single = is_zero
                                .cast(DType::I32)
                                .sum(&axes, false)
                                .binary(&one.cast(DType::I32), Equal);
                            let others = single.where_cond(&safe.prod(&axes, false), &zero);
                            g.times(&is_zero.where_cond(&others, &y.divide(&safe)))
                        }
                    }
                }
            };
            add(x, dx);
        }
        targets.map(|x| {
            grads
                .get(&x.id())
                .cloned()
                .unwrap_or_else(|| x.scalar_like(0.).expand(x.shape()))
        })
    }
}

impl Movement {
    fn backward(&self, x: &S, g: &S) -> S {
        match self {
            Self::Flip(axes) => g.flip(axes),
            Self::Permute(p) => {
                let mut inverse = vec![0; p.len()];
                for (i, &j) in p.iter().enumerate() {
                    inverse[j] = i;
                }
                g.permute(&inverse)
            }
            Self::Expand => {
                let extra = g.shape().len() - x.shape().len();
                let axes = (0..g.shape().len())
                    .filter(|&i| i < extra || x.shape()[i - extra] == Dim::Fixed(1))
                    .collect::<Vec<_>>();
                g.sum(&axes, false).reshape(x.shape())
            }
            Self::Pad(pads) => g.shrink(
                &pads
                    .iter()
                    .zip(x.shape())
                    .map(|((l, _), n)| (l.clone(), l.clone() + n.clone()))
                    .collect::<Vec<_>>(),
            ),
            Self::Shrink(ranges) => g.pad(
                &ranges
                    .iter()
                    .zip(x.shape())
                    .map(|((l, r), n)| (l.clone(), n.clone() - r.clone()))
                    .collect::<Vec<_>>(),
            ),
            Self::Window {
                axis,
                width,
                step,
                dilation,
            } => fold(g, x.shape(), *axis, *width, *step, *dilation),
        }
    }
}

// Each tap contributes a strided row. Insert zeros between windows, shift
// the row by the tap offset, and add overlapping contributions.
fn fold(g: &S, shape: &[Dim], axis: usize, width: usize, step: usize, dilation: usize) -> S {
    let rank = shape.len();
    let mut select = g
        .shape()
        .iter()
        .map(|d| (0.into(), d.clone()))
        .collect::<Vec<_>>();
    let mut holes = vec![(0.into(), 0.into()); rank + 1];
    holes[axis + 1].1 = (step - 1).into();
    let mut split = g.shape()[..rank].to_vec();
    split.insert(axis + 1, 1.into());
    let mut flat = g.shape()[..rank].to_vec();
    flat[axis] = flat[axis].clone() * step;
    let mut shift = vec![(0.into(), 0.into()); rank];
    let crop = shape
        .iter()
        .map(|d| (0.into(), d.clone()))
        .collect::<Vec<_>>();
    (0..width)
        .map(|tap| {
            select[rank] = (tap.into(), (tap + 1).into());
            let offset = tap * dilation;
            shift[axis] = (
                offset.into(),
                shape[axis].clone() + step - flat[axis].clone() - offset,
            );
            g.shrink(&select)
                .reshape(&split[..])
                .pad(&holes)
                .reshape(&flat[..])
                .pad(&shift)
                .shrink(&crop)
                .reshape(shape)
        })
        .reduce(|a, b| a.binary(&b, Add))
        .unwrap()
}
