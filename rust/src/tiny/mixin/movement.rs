//! Port of `tinygrad/mixin/movement.py` at `cdabdcba`: `MovementMixin`.
//!
//! `stack` is `UOp::stack_dim`: its STACK takes UOps, which an MArg does not hold.
//! Not yet ported: `flip`, `pad_to`, `view`, `unsqueeze`, `transpose`,
//! `rearrange`, `split`, `chunk` and the view indexing helpers.

use super::super::uop::Ops;
use super::super::uop::ops::{
    MArg, SBool, Shape, Sint, align_left, broadcast_axes, resolve, sbool_eval, sint_add, sint_cmp,
    sint_floordiv, sint_neg, sint_prod, sint_sub, to_max_shape,
};

pub trait MovementMixin: Clone + Sized {
    // ** required **
    fn mop(&self, op: Ops, arg: MArg) -> Self;
    fn shape(&self) -> Shape;

    // ** great functions you get! **
    fn ndim(&self) -> usize {
        self.shape().len()
    }
    fn numel(&self) -> Sint {
        sint_prod(&self.shape())
    }
    /// The shape with every symbolic dimension replaced by its maximum.
    fn max_shape(&self) -> Vec<i128> {
        to_max_shape(&self.shape())
    }
    fn max_numel(&self) -> i128 {
        self.max_shape().iter().product()
    }
    fn resolve_dim(&self, dim: isize, extra: usize) -> usize {
        let total = (self.ndim() + extra) as isize;
        let m = total.max(1);
        if !(-m <= dim && dim < m) {
            panic!("IndexError: dim={dim} out of range [{}, {}]", -m, m - 1);
        }
        if dim < 0 {
            (dim + total) as usize
        } else {
            dim as usize
        }
    }
    /// `_broadcast_to(new_shape)`: shapes align right and a missing leading dim is a 1.
    fn broadcast_to(&self, new_shape: &[Sint]) -> Self {
        let shape = self.shape();
        if shape[..] == *new_shape {
            return self.clone();
        }
        if shape.len() > new_shape.len() {
            let aligned = align_left(&[shape.clone(), new_shape.to_vec().into()]);
            return self.broadcast_to(&aligned[1]).reshape(new_shape);
        }
        let aligned = align_left(&[shape.clone(), new_shape.to_vec().into()]);
        if !aligned[0]
            .iter()
            .zip(new_shape)
            .all(|(s, ns)| s == ns || *s == Sint::Int(1))
        {
            panic!("ValueError: cannot broadcast {shape:?} to new_shape={new_shape:?}");
        }
        // EXPAND only adds dims on the left: squeeze the 1s that expand, EXPAND on the left, permute back
        let n_left = new_shape.len() - shape.len();
        let expand_at: Vec<usize> = broadcast_axes(&shape, new_shape)
            .into_iter()
            .filter(|&i| i >= n_left)
            .map(|i| i - n_left)
            .collect();
        let kept: Vec<usize> = (0..shape.len())
            .filter(|i| !expand_at.contains(i))
            .collect();
        let squeezed = self.reshape(&kept.iter().map(|&i| shape[i].clone()).collect::<Vec<_>>());
        let mut ex: Vec<Sint> = new_shape[..n_left].to_vec();
        ex.extend(expand_at.iter().map(|&i| new_shape[n_left + i].clone()));
        let expanded = squeezed.mop(Ops::EXPAND, MArg::Shape(ex));
        let mut perm: Vec<isize> = (0..n_left as isize).collect();
        for i in 0..shape.len() {
            let p = match expand_at.iter().position(|&x| x == i) {
                Some(j) => j,
                None => expand_at.len() + kept.iter().position(|&x| x == i).unwrap(),
            };
            perm.push((n_left + p) as isize);
        }
        expanded.permute(&perm)
    }
    /// `expand(shape)`: a `-1` keeps that dimension.
    fn expand(&self, shape: &[Sint]) -> Self {
        let aligned = align_left(&[self.shape(), shape.to_vec().into()]);
        let new_shape: Vec<Sint> = aligned[0]
            .iter()
            .zip(&aligned[1])
            .map(|(from, to)| {
                if *to == Sint::Int(-1) {
                    from.clone()
                } else {
                    to.clone()
                }
            })
            .collect();
        self.broadcast_to(&new_shape)
    }
    /// `reshape(shape)`: one `-1` is inferred.
    fn reshape(&self, shape: &[Sint]) -> Self {
        let cur = self.shape();
        let c = shape.iter().filter(|s| **s == Sint::Int(-1)).count();
        if c > 1 {
            panic!("RuntimeError: only one dimension can be inferred using -1, getting {shape:?}");
        }
        let mut new_shape = shape.to_vec();
        if c == 1 {
            let inferred = sint_floordiv(&sint_neg(&sint_prod(&cur)), &sint_prod(shape));
            new_shape = shape
                .iter()
                .map(|s| {
                    if *s == Sint::Int(-1) {
                        inferred.clone()
                    } else {
                        s.clone()
                    }
                })
                .collect();
        }
        if sbool_eval(&sint_cmp(
            Ops::CMPNE,
            &sint_prod(&cur),
            &sint_prod(&new_shape),
        )) {
            panic!("ValueError: size mismatch, can't reshape ({cur:?}) -> ({new_shape:?})");
        }
        self.mop(Ops::RESHAPE, MArg::Shape(new_shape))
    }
    /// `pad(((before, after) | None, ...))`
    fn pad(&self, arg: &[Option<(Sint, Sint)>]) -> Self {
        let shape = self.shape();
        if shape.len() != arg.len() {
            panic!(
                "ValueError: self.ndim={} != len(arg)={}",
                shape.len(),
                arg.len()
            );
        }
        let pairs = arg
            .iter()
            .zip(shape.iter())
            .map(|(x, s)| match x {
                Some((b, a)) => (b.clone(), sint_add(&sint_add(s, b), a)),
                None => (Sint::Int(0), s.clone()),
            })
            .collect();
        self.mop(Ops::PAD, MArg::Pairs(pairs))
    }
    /// `shrink(((start, end) | None, ...))`
    fn shrink(&self, arg: &[Option<(Sint, Sint)>]) -> Self {
        let shape = self.shape();
        if shape.len() != arg.len() {
            panic!(
                "ValueError: self.ndim={} != len(arg)={}",
                shape.len(),
                arg.len()
            );
        }
        let pairs = arg
            .iter()
            .zip(shape.iter())
            .map(|(x, s)| match x {
                Some((b, e)) => (b.clone(), sint_sub(e, b)),
                None => (Sint::Int(0), s.clone()),
            })
            .collect();
        self.mop(Ops::SHRINK, MArg::Pairs(pairs))
    }
    /// `shrink_to(shape)`: `None` keeps a dim.
    fn shrink_to(&self, shape: &[Option<Sint>]) -> Self {
        self.shrink(
            &shape
                .iter()
                .map(|ns| ns.as_ref().map(|ns| (Sint::Int(0), ns.clone())))
                .collect::<Vec<_>>(),
        )
    }
    /// `flatten(start_dim, end_dim)`
    fn flatten(&self, start_dim: isize, end_dim: isize) -> Self {
        let (start, end) = (self.resolve_dim(start_dim, 0), self.resolve_dim(end_dim, 0));
        let shape = self.shape();
        let mut ns: Vec<Sint> = shape[..start].to_vec();
        ns.push(sint_prod(&shape[start..end + 1]));
        ns.extend_from_slice(&shape[end + 1..]);
        self.reshape(&ns)
    }
    /// `squeeze(dim)`: drop the given dims (all of them for `None`) that have size 1.
    fn squeeze(&self, dim: Option<&[isize]>) -> Self {
        let shape = self.shape();
        let dims: Vec<usize> = match dim {
            None => (0..shape.len()).collect(),
            Some(ds) => ds.iter().map(|&d| self.resolve_dim(d, 0)).collect(),
        };
        let kept: Vec<Sint> = shape
            .iter()
            .enumerate()
            .filter(|(i, s)| !dims.contains(i) || **s != Sint::Int(1))
            .map(|(_, s)| s.clone())
            .collect();
        self.reshape(&kept)
    }
    /// `unflatten(dim, sizes)`
    fn unflatten(&self, dim: isize, sizes: &[Sint]) -> Self {
        let dim = self.resolve_dim(dim, 0);
        let shape = self.shape();
        let mut ns: Vec<Sint> = shape[..dim].to_vec();
        ns.extend_from_slice(sizes);
        ns.extend_from_slice(&shape[dim + 1..]);
        self.reshape(&ns)
    }
    fn permute(&self, order: &[isize]) -> Self {
        let order_arg: Vec<usize> = order.iter().map(|&x| self.resolve_dim(x, 0)).collect();
        let mut sorted = order_arg.clone();
        sorted.sort();
        if sorted != (0..self.ndim()).collect::<Vec<_>>() {
            panic!("RuntimeError: order is not a valid permutation, getting {order_arg:?}");
        }
        self.mop(
            Ops::PERMUTE,
            MArg::Shape(
                order_arg
                    .into_iter()
                    .map(|i| Sint::Int(i as i128))
                    .collect(),
            ),
        )
    }
}

/// `resolve(x, default)` for an SBool, re-exported for the movement helpers.
pub fn resolve_sb(x: &SBool, default: bool) -> bool {
    resolve(x, default)
}
