//! A shape-polymorphic GPU graph. Movement and reduction operators carry
//! dimension expressions through lowering, including non-contiguous strides.
//! The capture closure and the compiler run once, before the first binding.
use super::{Bindings, Dim, InputSpec, bind_inputs, checked_shape};
use crate::{
    Binary, DType, Device, Result, Scalar, Tensor, Unary,
    engine::{Axis, Instr, Kernel, View},
    gpu::SymbolicProgram,
    tensor::Reduce,
};
use std::{collections::HashMap, rc::Rc};

mod gradient;

type Shape = Vec<Dim>;

fn product(shape: &[Dim]) -> Dim {
    shape.iter().cloned().fold(1.into(), |a: Dim, b| a * b)
}
fn strides(shape: &[Dim]) -> Shape {
    let mut stride = Dim::from(1);
    let mut out = vec![1.into(); shape.len()];
    for (i, d) in shape.iter().enumerate().rev() {
        out[i] = stride.clone();
        stride = stride * d.clone();
    }
    out
}

enum Movement {
    Permute(Vec<usize>),
    Expand,
    Flip(Vec<usize>),
    Shrink(Vec<(Dim, Dim)>),
    Pad(Vec<(Dim, Dim)>),
    Window {
        axis: usize,
        width: usize,
        step: usize,
        dilation: usize,
    },
}

enum Op {
    Input(usize),
    Constant(Scalar),
    Index,
    Scalar(Dim),
    Reshape,
    Bitcast,
    View(View<Dim>, Movement),
    Cast,
    Unary(Unary),
    Binary(Binary),
    Where,
    Reduce(Reduce, usize),
    Contiguous,
}
struct Node {
    op: Op,
    src: Vec<SymbolicTensor>,
    shape: Shape,
    dtype: DType,
    // Validate shape-dependent preconditions before launching any kernel.
    guards: Vec<(Dim, Dim)>,
}
/// An immutable tensor expression in a single-capture GPU graph.
#[derive(Clone)]
pub struct SymbolicTensor(Rc<Node>);
impl SymbolicTensor {
    fn new(op: Op, src: Vec<Self>, shape: Shape, dtype: DType) -> Self {
        Self(Rc::new(Node {
            op,
            src,
            shape,
            dtype,
            guards: vec![],
        }))
    }
    fn guard(mut self, lo: Dim, hi: Dim) -> Self {
        Rc::get_mut(&mut self.0).unwrap().guards.push((lo, hi));
        self
    }
    fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }
    pub fn shape(&self) -> &[Dim] {
        &self.0.shape
    }
    pub fn dtype(&self) -> DType {
        self.0.dtype
    }
    pub fn arange(n: Dim) -> Self {
        Self::new(Op::Index, vec![], vec![n], DType::I64)
    }
    pub fn scalar(d: Dim) -> Self {
        Self::new(Op::Scalar(d), vec![], vec![], DType::U64)
    }
    pub fn constant(value: Scalar, dtype: DType) -> Self {
        Self::new(Op::Constant(dtype.cast(value)), vec![], vec![], dtype)
    }
    fn apply(&self, op: Op, shape: Shape) -> Self {
        Self::new(op, vec![self.clone()], shape, self.dtype())
    }
    pub fn contiguous(&self) -> Self {
        self.apply(Op::Contiguous, self.shape().to_vec())
    }
    pub fn reshape(&self, shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        let a = product(self.shape());
        let b = product(&shape);
        self.apply(Op::Reshape, shape)
            .guard(a.clone(), b.clone())
            .guard(b, a)
    }
    fn view(
        &self,
        shape: Shape,
        offset: Dim,
        strides: Shape,
        valid: Vec<Option<(Dim, Dim)>>,
        movement: Movement,
    ) -> Self {
        let axes = strides
            .into_iter()
            .zip(self::strides(&shape))
            .enumerate()
            .map(|(i, (stride, divisor))| Axis {
                // Padding can make an otherwise empty tensor addressable. Never
                // evaluate division by zero under an invalid parent coordinate.
                divisor: divisor.max(1),
                extent: shape[i].clone().max(1),
                stride,
                reverse: matches!(&movement,Movement::Flip(axes) if axes.contains(&i)),
                valid: valid.get(i).cloned().flatten(),
            })
            .collect();
        self.apply(
            Op::View(
                View {
                    parent: 0,
                    offset,
                    axes,
                },
                movement,
            ),
            shape,
        )
    }
    pub fn permute(&self, axes: &[usize]) -> Self {
        let mut sorted = axes.to_vec();
        sorted.sort_unstable();
        assert!(
            sorted.into_iter().eq(0..self.shape().len()),
            "invalid permutation"
        );
        let order = |values: &[Dim]| axes.iter().map(|&i| values[i].clone()).collect::<Vec<_>>();
        self.view(
            order(self.shape()),
            0.into(),
            order(&strides(self.shape())),
            vec![],
            Movement::Permute(axes.to_vec()),
        )
    }
    pub fn transpose(&self, i: usize, j: usize) -> Self {
        let mut axes = (0..self.shape().len()).collect::<Vec<_>>();
        axes.swap(i, j);
        self.permute(&axes)
    }
    pub fn flip(&self, axes: &[usize]) -> Self {
        assert!(axes.iter().all(|&i| i < self.shape().len()));
        self.view(
            self.shape().to_vec(),
            0.into(),
            strides(self.shape()),
            vec![],
            Movement::Flip(axes.to_vec()),
        )
    }
    pub fn expand(&self, shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        if shape == self.shape() {
            return self.clone();
        }
        let delta = shape
            .len()
            .checked_sub(self.shape().len())
            .expect("expansion rank");
        let mut steps = vec![0.into(); shape.len()];
        for (i, stride) in strides(self.shape()).into_iter().enumerate() {
            if self.shape()[i] != Dim::Fixed(1) {
                assert_eq!(
                    self.shape()[i],
                    shape[i + delta],
                    "incompatible symbolic broadcast"
                );
                steps[i + delta] = stride;
            }
        }
        self.view(shape, 0.into(), steps, vec![], Movement::Expand)
    }
    pub fn shrink(&self, ranges: &[(Dim, Dim)]) -> Self {
        assert_eq!(ranges.len(), self.shape().len());
        let steps = strides(self.shape());
        let mut offset = Dim::from(0);
        let mut shape = vec![];
        for ((start, end), stride) in ranges.iter().zip(&steps) {
            offset = offset + start.clone() * stride.clone();
            shape.push(end.clone() - start.clone());
        }
        let mut x = self.view(
            shape,
            offset,
            steps,
            vec![],
            Movement::Shrink(ranges.to_vec()),
        );
        for ((_, end), d) in ranges.iter().zip(self.shape()) {
            x = x.guard(end.clone(), d.clone());
        }
        x
    }
    pub fn pad(&self, pads: &[(Dim, Dim)]) -> Self {
        assert_eq!(pads.len(), self.shape().len());
        let mut shape = vec![];
        let mut valid = vec![];
        for ((l, r), n) in pads.iter().zip(self.shape()) {
            shape.push(l.clone() + n.clone() + r.clone());
            valid.push(Some((l.clone(), l.clone() + n.clone())));
        }
        self.view(
            shape,
            0.into(),
            strides(self.shape()),
            valid,
            Movement::Pad(pads.to_vec()),
        )
    }
    pub fn cat(&self, rhs: &Self, axis: usize) -> Self {
        assert_eq!(self.shape().len(), rhs.shape().len());
        assert_eq!(self.dtype(), rhs.dtype());
        for (i, (a, b)) in self.shape().iter().zip(rhs.shape()).enumerate() {
            assert!(i == axis || a == b);
        }
        let mut left = vec![(0.into(), 0.into()); self.shape().len()];
        let mut right = left.clone();
        left[axis].1 = rhs.shape()[axis].clone();
        right[axis].0 = self.shape()[axis].clone();
        let mask = Self::constant(Scalar::Int(1), DType::Bool)
            .expand(self.shape())
            .pad(&left);
        mask.where_cond(&self.pad(&left), &rhs.pad(&right))
    }
    pub fn bitcast(&self, dtype: DType) -> Self {
        let mut shape = self.shape().to_vec();
        let mut guard = None;
        if self.dtype().itemsize() != dtype.itemsize() {
            let last = shape.last_mut().expect("cannot resize a scalar bitcast");
            let bytes = last.clone() * self.dtype().itemsize();
            *last = bytes.clone() / dtype.itemsize();
            guard = Some(bytes % dtype.itemsize());
        }
        let out = Self::new(Op::Bitcast, vec![self.clone()], shape, dtype);
        if let Some(rem) = guard {
            out.guard(rem, 0.into())
        } else {
            out
        }
    }
    pub fn cast(&self, dtype: DType) -> Self {
        if self.dtype() == dtype {
            return self.clone();
        }
        Self::new(Op::Cast, vec![self.clone()], self.shape().to_vec(), dtype)
    }
    pub fn unary(&self, op: Unary) -> Self {
        let x = if self.dtype().is_float() || matches!(op, Unary::Neg | Unary::Trunc) {
            self.clone()
        } else {
            self.cast(DType::F32)
        };
        x.apply(Op::Unary(op), x.shape().to_vec())
    }
    fn broadcast(&self, rhs: &Self) -> Shape {
        let mut shape = vec![Dim::Fixed(1); self.shape().len().max(rhs.shape().len())];
        for x in [self, rhs] {
            for (a, b) in shape.iter_mut().rev().zip(x.shape().iter().rev()) {
                if *a == Dim::Fixed(1) {
                    *a = b.clone();
                } else {
                    assert!(
                        a == b || *b == Dim::Fixed(1),
                        "incompatible symbolic broadcast"
                    );
                }
            }
        }
        shape
    }
    pub fn binary(&self, rhs: &Self, op: Binary) -> Self {
        let shape = self.broadcast(rhs);
        let dt = self.dtype().promote(rhs.dtype());
        let dtype = if matches!(op, Binary::Less | Binary::Equal) {
            DType::Bool
        } else {
            dt
        };
        Self::new(
            Op::Binary(op),
            vec![
                self.cast(dt).expand(&shape[..]),
                rhs.cast(dt).expand(&shape[..]),
            ],
            shape,
            dtype,
        )
    }
    pub fn where_cond(&self, a: &Self, b: &Self) -> Self {
        let v = a.expand(a.broadcast(b));
        let shape = self.broadcast(&v);
        let dtype = a.dtype().promote(b.dtype());
        Self::new(
            Op::Where,
            vec![
                self.cast(DType::Bool).expand(&shape[..]),
                a.cast(dtype).expand(&shape[..]),
                b.cast(dtype).expand(&shape[..]),
            ],
            shape,
            dtype,
        )
    }
    fn reduce(&self, op: Reduce, axes: &[usize], keepdim: bool) -> Self {
        if axes.is_empty() {
            return self.clone();
        }
        let mut order = axes.to_vec();
        order.sort_unstable();
        order.extend((0..self.shape().len()).filter(|i| !axes.contains(i)));
        let x = self.permute(&order);
        let mut y = x.apply(Op::Reduce(op, axes.len()), x.shape()[axes.len()..].to_vec());
        if keepdim {
            let mut shape = self.shape().to_vec();
            for &i in axes {
                shape[i] = 1.into();
            }
            y = y.reshape(shape);
        }
        y
    }
    pub fn sum(&self, axes: &[usize], keepdim: bool) -> Self {
        let x = self
            .cast(self.dtype().sum_acc_dtype())
            .reduce(Reduce::Sum, axes, keepdim);
        if self.dtype().is_float() {
            x.cast(self.dtype())
        } else {
            x
        }
    }
    pub fn max(&self, axes: &[usize], keepdim: bool) -> Self {
        self.reduce(Reduce::Max, axes, keepdim)
    }
    pub fn prod(&self, axes: &[usize], keepdim: bool) -> Self {
        self.reduce(Reduce::Prod, axes, keepdim)
    }
    pub fn mean(&self, axes: &[usize], keepdim: bool) -> Self {
        let count = product(
            &axes
                .iter()
                .map(|&i| self.shape()[i].clone())
                .collect::<Vec<_>>(),
        );
        let dt = if self.dtype() == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let y = self
            .cast(self.dtype().sum_acc_dtype())
            .reduce(Reduce::Sum, axes, keepdim)
            .cast(dt);
        let out = y.binary(
            &Self::scalar(count).cast(dt).unary(Unary::Recip),
            Binary::Mul,
        );
        if self.dtype().is_float() {
            out.cast(self.dtype())
        } else {
            out
        }
    }
    pub fn var(&self, axes: &[usize], keepdim: bool, correction: usize) -> Self {
        let x = if self.dtype().is_float() {
            self.clone()
        } else {
            self.cast(DType::F32)
        };
        let d = x.binary(&x.mean(axes, true).unary(Unary::Neg), Binary::Add);
        let squares = d.binary(&d, Binary::Mul).cast(x.dtype().sum_acc_dtype());
        let n = product(
            &axes
                .iter()
                .map(|&i| x.shape()[i].clone())
                .collect::<Vec<_>>(),
        );
        let denom = Self::scalar(n.max(correction) - correction).cast(squares.dtype());
        squares
            .sum(axes, keepdim)
            .binary(&denom.unary(Unary::Recip), Binary::Mul)
            .cast(x.dtype())
    }

    pub fn argmax(&self, axis: Option<usize>, keepdim: bool) -> Self {
        let Some(i) = axis else {
            return self.reshape([product(self.shape())]).argmax(Some(0), false);
        };
        let n = self.shape()[i].clone();
        let mut dims = vec![1.into(); self.shape().len()];
        dims[i] = n.clone();
        let ids = Self::arange(n.clone()).reshape(dims);
        let mask = self.binary(&self.max(&[i], true), Binary::Equal);
        mask.where_cond(&ids, &Self::scalar(n.clone()).cast(DType::I64))
            .unary(Unary::Neg)
            .max(&[i], keepdim)
            .unary(Unary::Neg)
            .cast(DType::I32)
            .guard(1.into(), n)
    }

    /// Append a strided window axis with a fixed kernel width.
    pub fn unfold(&self, axis: usize, width: usize, step: usize, dilation: usize) -> Self {
        assert!(width > 0 && step > 0 && dilation > 0);
        let mut shape = self.shape().to_vec();
        let span = (width - 1).checked_mul(dilation).unwrap();
        shape[axis] = (shape[axis].clone() - span).ceil_div(step);
        shape.push(width.into());
        let mut steps = strides(self.shape());
        steps.push(steps[axis].clone() * dilation);
        steps[axis] = steps[axis].clone() * step;
        self.view(
            shape,
            0.into(),
            steps,
            vec![],
            Movement::Window {
                axis,
                width,
                step,
                dilation,
            },
        )
    }

    /// Grouped N-dimensional convolution with fixed channel and filter sizes.
    pub fn conv<const D: usize>(&self, weight: &Self, options: crate::ConvOptions<D>) -> Self {
        assert_eq!(self.shape().len(), D + 2);
        assert_eq!(weight.shape().len(), D + 2);
        let widths = weight
            .shape()
            .iter()
            .map(|d| match d {
                Dim::Fixed(v) => *v,
                _ => panic!("filter dimensions must be constant"),
            })
            .collect::<Vec<_>>();
        let groups = options.groups;
        assert!(groups != 0 && widths[0].is_multiple_of(groups));
        let mut pads = vec![(0.into(), 0.into()); D + 2];
        for (i, &p) in options.padding.iter().enumerate() {
            pads[i + 2] = (p.into(), p.into());
        }
        let mut x = if options.padding.iter().all(|&n| n == 0) {
            self.clone()
        } else {
            self.pad(&pads)
        };
        for i in 0..D {
            x = x.unfold(i + 2, widths[i + 2], options.stride[i], options.dilation[i]);
        }
        let mut data = vec![
            x.shape()[0].clone(),
            groups.into(),
            1.into(),
            widths[1].into(),
        ];
        data.extend_from_slice(&x.shape()[2..]);
        let mut filters = vec![
            1.into(),
            groups.into(),
            (widths[0] / groups).into(),
            widths[1].into(),
        ];
        filters.extend(vec![Dim::Fixed(1); D]);
        filters.extend_from_slice(&weight.shape()[2..]);
        let mut axes = vec![3];
        axes.extend(4 + D..4 + D * 2);
        let mut out = vec![x.shape()[0].clone(), widths[0].into()];
        out.extend_from_slice(&x.shape()[2..D + 2]);
        x.reshape(data)
            .binary(&weight.reshape(filters), Binary::Mul)
            .sum(&axes, false)
            .reshape(out)
    }

    pub fn scaled_dot_product_attention(&self, key: &Self, value: &Self) -> Self {
        let n = key.shape().len();
        let dt = self.dtype();
        assert!(dt.is_float() && n >= 2);
        let factor = Self::scalar(self.shape().last().unwrap().clone())
            .cast(DType::F32)
            .unary(Unary::Sqrt)
            .unary(Unary::Recip);
        let scores = self
            .matmul(&key.transpose(n - 2, n - 1))
            .cast(DType::F32)
            .binary(&factor, Binary::Mul);
        scores
            .softmax(scores.shape().len() - 1)
            .cast(dt)
            .matmul(value)
    }

    pub fn matmul(&self, rhs: &Self) -> Self {
        let (mut a, mut b) = (self.shape().to_vec(), rhs.shape().to_vec());
        let k = b.len().saturating_sub(2);
        assert_eq!(a.last(), Some(&b[k]), "contraction dimensions differ");
        if a.len() > 1 && b.len() > 1 {
            a.insert(a.len() - 1, 1.into());
            b.insert(k, 1.into());
        }
        let w = if b.len() > 1 {
            let n = b.len();
            rhs.reshape(b).transpose(n - 2, n - 1)
        } else {
            rhs.clone()
        };
        let x = self.reshape(a).binary(&w, Binary::Mul);
        x.sum(&[x.shape().len() - 1], false).cast(x.dtype())
    }
    pub fn softmax(&self, axis: usize) -> Self {
        let shifted = self.binary(&self.max(&[axis], true).unary(Unary::Neg), Binary::Add);
        let e = shifted
            .binary(
                &Self::constant(Scalar::Float(std::f64::consts::LOG2_E), self.dtype()),
                Binary::Mul,
            )
            .unary(Unary::Exp2);
        e.binary(&e.sum(&[axis], true).unary(Unary::Recip), Binary::Mul)
    }
}

struct Lower {
    k: Kernel<Dim>,
    inputs: Vec<SymbolicTensor>,
    seen: HashMap<(usize, usize), usize>,
}
impl Lower {
    fn new(x: &SymbolicTensor) -> Self {
        let (root, reduce, count) = match x.0.op {
            Op::Reduce(op, n) => (&x.0.src[0], Some(op), product(&x.0.src[0].shape()[..n])),
            Op::Contiguous => (&x.0.src[0], None, 1.into()),
            _ => (x, None, 1.into()),
        };
        let mut out = Self {
            k: Kernel {
                dynamic: true,
                epilogue: None,
                views: vec![],
                code: vec![],
                size: product(x.shape()),
                dtype: x.dtype(),
                reduce,
                count,
            },
            inputs: vec![],
            seen: HashMap::new(),
        };
        out.emit(root, 0);
        out
    }
    fn emit(&mut self, x: &SymbolicTensor, index: usize) -> usize {
        let key = (x.id(), index);
        if let Some(&j) = self.seen.get(&key) {
            return j;
        }
        let src = &x.0.src;
        let op = match &x.0.op {
            Op::Input(_) | Op::Reduce(..) | Op::Bitcast | Op::Contiguous => {
                let slot = self
                    .inputs
                    .iter()
                    .position(|v| v.id() == x.id())
                    .unwrap_or_else(|| {
                        self.inputs.push(x.clone());
                        self.inputs.len() - 1
                    });
                Instr::Load(slot, index)
            }
            Op::Constant(v) => Instr::Const(*v),
            Op::Index => Instr::Index(index),
            Op::Scalar(d) => {
                self.k.views.push(View {
                    parent: index,
                    offset: d.clone(),
                    axes: vec![],
                });
                Instr::Index(self.k.views.len())
            }
            Op::Cast => Instr::Cast(self.emit(&src[0], index)),
            Op::Reshape => return self.emit(&src[0], index),
            Op::Unary(op) => Instr::Unary(*op, self.emit(&src[0], index)),
            Op::Binary(op) => {
                Instr::Binary(*op, self.emit(&src[0], index), self.emit(&src[1], index))
            }
            Op::Where => Instr::Where(
                self.emit(&src[0], index),
                self.emit(&src[1], index),
                self.emit(&src[2], index),
            ),
            Op::View(v, _) => {
                let view = View {
                    parent: index,
                    offset: v.offset.clone(),
                    axes: v.axes.clone(),
                };
                let id = if let Some(i) = self.k.views.iter().position(|v| *v == view) {
                    i + 1
                } else {
                    self.k.views.push(view);
                    self.k.views.len()
                };
                let value = self.emit(&src[0], id);
                if v.axes.iter().all(|a| a.valid.is_none()) {
                    return value;
                }
                Instr::Mask(id, value)
            }
        };
        let val = self.k.code.len();
        self.k.code.push((x.dtype(), op));
        self.seen.insert(key, val);
        val
    }
}

struct Step {
    program: SymbolicProgram,
    args: Vec<usize>,
}
struct Schedule {
    device: Device,
    slots: HashMap<usize, usize>,
    steps: Vec<Step>,
    first: usize,
    uses: HashMap<usize, usize>,
}
impl Schedule {
    fn slot(&mut self, x: &SymbolicTensor) -> Result<usize> {
        if let Some(&i) = self.slots.get(&x.id()) {
            return Ok(i);
        }
        if matches!(x.0.op, Op::Input(_)) {
            return Err("foreign symbolic input".into());
        }
        if matches!(x.0.op, Op::Reshape | Op::Bitcast) {
            return self.slot(&x.0.src[0]);
        }
        let mut lower = Lower::new(x);
        // Reuse the same register epilogue as fixed-size GPU reductions.
        if lower.k.reduce.is_none()
            && crate::gpu::option("NOOPT", 0) == 0
            && let Some(acc) = lower.inputs.iter().enumerate().position(|(i, t)| {
                matches!(t.0.op, Op::Reduce(..))
                    && self.uses[&t.id()] == 1
                    && x.dtype() == t.dtype()
                    && product(t.shape()) == lower.k.size
                    && !lower
                        .k
                        .code
                        .iter()
                        .any(|(_, op)| matches!(op,Instr::Load(j,index) if i==*j && *index!=0))
            })
        {
            let mut producer = Lower::new(&lower.inputs.remove(acc));
            producer.k.epilogue = Some(Box::new(crate::cstyle::Epilogue {
                kernel: lower.k,
                acc,
                base: producer.inputs.len(),
            }));
            producer.inputs.extend(lower.inputs);
            lower = producer;
        }
        let args = lower
            .inputs
            .iter()
            .map(|t| self.slot(t))
            .collect::<Result<Vec<_>>>()?;
        let types = lower
            .inputs
            .iter()
            .map(SymbolicTensor::dtype)
            .collect::<Vec<_>>();
        let program = SymbolicProgram::compile(self.device, &lower.k, &types)?;
        let id = self.first + self.steps.len();
        self.steps.push(Step { program, args });
        self.slots.insert(x.id(), id);
        Ok(id)
    }
}

/// Compile once and rebind only launch arguments, grids and buffer sizes.
/// All inputs belong to the same local GPU device.
pub struct DynamicJit<const N: usize, const M: usize> {
    specs: [InputSpec; N],
    steps: Vec<Step>,
    outputs: Vec<(usize, InputSpec)>,
    guards: Vec<(Dim, Dim)>,
}
impl<const N: usize, const M: usize> DynamicJit<N, M> {
    pub fn capture(
        specs: [InputSpec; N],
        f: impl FnOnce([SymbolicTensor; N]) -> [SymbolicTensor; M],
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let default = Device::Cuda;
        #[cfg(not(feature = "cuda"))]
        let default = Device::Rocm;
        let device = specs.first().map_or(default, |s| s.device);
        if !device.is_native_gpu() || specs.iter().any(|s| s.device != device) {
            return Err("expected a single GPU device".into());
        }
        let mut schedule = Schedule {
            device,
            slots: HashMap::new(),
            steps: vec![],
            first: N,
            uses: HashMap::new(),
        };
        let inputs = std::array::from_fn(|i| {
            let x =
                SymbolicTensor::new(Op::Input(i), vec![], specs[i].shape.clone(), specs[i].dtype);
            schedule.slots.insert(x.id(), i);
            x
        });
        // Retain the input nodes until scheduling so an unused parameter's
        // address cannot be reused by an unrelated expression.
        let results = f(inputs.clone());
        let mut guards = std::collections::HashSet::new();
        let mut stack: Vec<_> = results.iter().collect();
        let mut seen = std::collections::HashSet::new();
        while let Some(x) = stack.pop() {
            *schedule.uses.entry(x.id()).or_default() += 1;
            if !seen.insert(x.id()) {
                continue;
            }
            if let Op::Input(i) = x.0.op
                && schedule.slots.get(&x.id()) != Some(&i)
            {
                return Err("foreign symbolic input".into());
            }
            let shape = x
                .shape()
                .iter()
                .map(Dim::maximum)
                .collect::<Result<Vec<_>>>()?;
            checked_shape(&shape)?
                .checked_mul(x.dtype().itemsize())
                .ok_or("tensor byte size overflow")?;
            guards.extend(x.0.guards.iter().cloned());
            for d in x.shape() {
                if !matches!(d, Dim::Fixed(_)) {
                    guards.insert((d.clone(), d.clone()));
                }
            }
            stack.extend(&x.0.src);
        }
        let mut outputs = vec![];
        for x in results {
            let slot = schedule.slot(&x)?;
            outputs.push((slot, InputSpec::new(x.shape(), x.dtype(), device)));
        }
        Ok(Self {
            specs,
            steps: schedule.steps,
            outputs,
            guards: guards.into_iter().collect(),
        })
    }
    pub fn kernel_count(&self) -> usize {
        self.steps.len()
    }
    pub fn run(&self, inputs: [&Tensor; N]) -> Result<[Tensor; M]> {
        self.run_with(inputs, &Bindings::default())
    }
    pub fn run_with(&self, inputs: [&Tensor; N], explicit: &Bindings) -> Result<[Tensor; M]> {
        let compiled = self.bind(inputs, explicit)?;
        Ok(Tensor::run(&compiled, &inputs)?.try_into().unwrap())
    }

    /// Resolve launch arguments and plan temporary storage for one binding.
    /// Retain the result for repeated replay via `Tensor::run` at that shape.
    pub fn bind(&self, inputs: [&Tensor; N], explicit: &Bindings) -> Result<crate::Compiled> {
        let b = bind_inputs(&self.specs, inputs, explicit)?;
        for (l, r) in &self.guards {
            if l.resolve(&b)? > r.resolve(&b)? {
                return Err("symbolic view constraint failed".into());
            }
        }
        let specs = self
            .specs
            .iter()
            .map(|s| s.resolve(&b))
            .collect::<Result<Vec<_>>>()?;
        let outputs = self
            .outputs
            .iter()
            .map(|(i, s)| Ok((*i, s.resolve(&b)?)))
            .collect::<Result<Vec<_>>>()?;
        let programs = self
            .steps
            .iter()
            .map(|s| Ok((s.program.bind(&b)?, s.args.clone())));
        crate::Compiled::bind_gpu(specs, outputs, programs)
    }
}
