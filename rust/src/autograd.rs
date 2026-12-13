//! Reverse-mode differentiation over the lazy graph, following
//! tinygrad/mixin/gradient.py. Derivatives are themselves ordinary tensors.
use std::collections::{HashMap, HashSet};

use crate::Tensor;
use crate::tensor::{Binary, Op, Reduce, Unary};

/// Gradients belong to one backward pass, so tensors never own a reference
/// cycle through their derivatives. Dropping this map clears the pass.
pub struct Gradients(HashMap<usize, Tensor>);

impl Gradients {
    pub fn get(&self, t: &Tensor) -> Option<&Tensor> {
        self.0.get(&t.0.id)
    }

    fn add(&mut self, t: &Tensor, value: Tensor) {
        if !t.is_floating_point() {
            return;
        }
        let value = value.cast(t.dtype());
        debug_assert_eq!(t.shape(), value.shape());
        debug_assert_eq!(t.device(), value.device());
        self.0
            .entry(t.0.id)
            .and_modify(|prev| *prev = &*prev + &value)
            .or_insert(value);
    }
}

impl Tensor {
    pub fn backward(&self) -> Gradients {
        assert!(
            self.shape().is_empty(),
            "non-scalar output requires backward_with"
        );
        self.backward_with(&self.scalar(1.))
    }

    /// Compute the vector-Jacobian product with an explicit output gradient.
    pub fn backward_with(&self, seed: &Tensor) -> Gradients {
        assert!(
            self.is_floating_point() && seed.is_floating_point(),
            "gradient requires floating point tensors"
        );
        assert_eq!(self.shape(), seed.shape(), "gradient shape mismatch");
        assert_eq!(self.device(), seed.device(), "gradient device mismatch");
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = vec![(self, false)];
        while let Some((t, visited)) = stack.pop() {
            if visited {
                order.push(t);
            } else if seen.insert(t.0.id) {
                stack.push((t, true));
                if t.is_floating_point()
                    && !matches!(
                        t.0.op,
                        Op::Detach | Op::Binary(Binary::Less | Binary::Equal)
                    )
                {
                    stack.extend(t.0.src.iter().map(|s| (s, false)));
                }
            }
        }
        let mut grads = Gradients(HashMap::new());
        grads.add(self, seed.clone());
        for t in order.into_iter().rev() {
            if let Some(g) = grads.get(t).cloned() {
                t.propagate(&g, &mut grads);
            }
        }
        grads
    }

    /// Compute derivatives with respect to the specified tensors. Unconnected
    /// inputs receive zeros, as in tinygrad's Tensor.gradient.
    pub fn gradient<const N: usize>(&self, targets: [&Tensor; N]) -> [Tensor; N] {
        assert!(
            targets.iter().all(|t| t.is_floating_point()),
            "gradient targets must be floating point"
        );
        let grads = self.backward();
        targets.map(|t| {
            grads
                .get(t)
                .cloned()
                .unwrap_or_else(|| t.scalar(0.).expand(t.shape()))
        })
    }

    fn propagate(&self, g: &Tensor, grads: &mut Gradients) {
        let Some((x, rest)) = self.0.src.split_first() else {
            return;
        };
        let dx = match &self.0.op {
            Op::Buffer
            | Op::Invalid
            | Op::Literal(_)
            | Op::Param(_)
            | Op::Const(_)
            | Op::Detach
            | Op::Bitcast
            | Op::Arange => {
                return;
            }
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Op::GpuStore => {
                grads.add(&rest[0], g.clone());
                return;
            }
            Op::Custom(kernel) => {
                let derivatives = kernel.backward(&self.0.src, g);
                assert_eq!(derivatives.len(), self.0.src.len());
                for (t, dx) in self.0.src.iter().zip(derivatives) {
                    if let Some(value) = dx {
                        grads.add(t, value);
                    }
                }
                return;
            }
            Op::Unfold {
                axis,
                step,
                dilation,
            } => g.fold_gradient(*axis, x.shape()[*axis], *step, *dilation),
            Op::Flip(axes) => g.apply(Op::Flip(axes.clone()), g.shape().to_vec()),
            Op::Cast => g.cast(x.dtype()),
            Op::FromShards(axis) => {
                for (i, part) in self.0.src.iter().enumerate() {
                    let local = match axis {
                        Some(a) => g.narrow(*a as isize, i * part.shape()[*a], part.shape()[*a]),
                        None => g.clone(),
                    };
                    grads.add(part, local.to(part.device()));
                }
                return;
            }
            Op::Copy | Op::Shard(..) => g.to(x.device()),
            Op::Gather => g.shard_like(x),
            Op::Bounded(_) | Op::Contiguous => g.clone(),
            Op::ContiguousBackward => g.contiguous(),
            Op::Reshape => g.reshape(x.shape()),
            Op::Permute(order) => {
                let mut inv = vec![0; order.len()];
                for (i, &a) in order.iter().enumerate() {
                    inv[a] = i;
                }
                g.permute(inv)
            }
            Op::Expand => {
                let leading = self.ndim() - x.ndim();
                let axes: Vec<_> = (0..self.ndim())
                    .filter(|&i| i < leading || x.shape()[i - leading] != self.shape()[i])
                    .collect();
                g.cast(g.dtype().sum_acc_dtype())
                    .reduce(Reduce::Sum, &axes, false)
                    .reshape(x.shape())
                    .cast(x.dtype())
            }
            Op::Pad(pad) => g.shrink(
                &pad.iter()
                    .zip(x.shape())
                    .map(|(&(l, _), &s)| (l, l + s))
                    .collect::<Vec<_>>(),
            ),
            Op::Shrink(bounds) => g.pad(
                &bounds
                    .iter()
                    .zip(x.shape())
                    .map(|(&(l, r), &s)| (l, s - r))
                    .collect::<Vec<_>>(),
            ),
            Op::Unary(op) => match op {
                Unary::Neg => -g,
                Unary::Trunc => g.zeros_like(),
                Unary::Recip => -g * self * self,
                Unary::Exp2 => self * g * std::f32::consts::LN_2,
                Unary::Log2 => g / (x * std::f32::consts::LN_2),
                Unary::Sin => x.cos() * g,
                Unary::Cos => -x.sin() * g,
                Unary::Sqrt => g / (self * 2.),
            },
            Op::Binary(op) => {
                let y = &rest[0];
                let (dx, dy) = match op {
                    Binary::Add => (g.clone(), g.clone()),
                    Binary::Mul => (g * y, g * x),
                    Binary::Max => {
                        let tie = x.equal(y).where_cond(&(g * 0.5), &x.scalar(0.));
                        (y.less(x).where_cond(g, &tie), x.less(y).where_cond(g, &tie))
                    }
                    Binary::Pow => {
                        let zero = x.scalar(0.);
                        let dx = y.equal(&zero).where_cond(&zero, &(y * x.pow(&(y - 1.))));
                        let dy = x.equal(&zero).where_cond(
                            &y.less(&zero)
                                .where_cond(&x.scalar(f32::NEG_INFINITY), &zero),
                            &(self * x.log()),
                        );
                        (g * dx, g * dy)
                    }
                    Binary::Less
                    | Binary::Equal
                    | Binary::Threefry
                    | Binary::And
                    | Binary::Or
                    | Binary::Xor
                    | Binary::Shl
                    | Binary::Shr
                    | Binary::TruncDiv
                    | Binary::TruncMod => return,
                };
                grads.add(y, dy);
                dx
            }
            Op::Where => {
                let zero = g.scalar(0.);
                grads.add(&rest[0], x.where_cond(g, &zero));
                grads.add(&rest[1], x.where_cond(&zero, g));
                return;
            }
            Op::Reduce(op, n) => {
                let axes = (0..*n).collect::<Vec<_>>();
                match op {
                    Reduce::Sum => g.expand(x.shape()),
                    Reduce::Max => {
                        let mask = x.equal(self).cast(x.dtype().sum_acc_dtype());
                        &mask / mask.reduce(Reduce::Sum, &axes, false) * g
                    }
                    Reduce::Prod => {
                        let zero = x.scalar(0.);
                        let one = x.scalar(1.);
                        let is_zero = x.equal(&zero);
                        let safe = is_zero.where_cond(&one, x);
                        let single = is_zero
                            .int()
                            .reduce(Reduce::Sum, &axes, false)
                            .equal(&one.int());
                        let others =
                            single.where_cond(&safe.reduce(Reduce::Prod, &axes, false), &zero);
                        g * is_zero.where_cond(&others, &(self / safe))
                    }
                }
            }
        };
        grads.add(x, dx);
    }
}
