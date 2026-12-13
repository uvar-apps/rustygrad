use std::cell::OnceCell;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{DType, Device, Element, Result, dtype::Scalar, engine::Buffer};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unary {
    Neg,
    Recip,
    Exp2,
    Log2,
    Sin,
    Cos,
    Sqrt,
    Trunc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    Mul,
    Max,
    Less,
    Equal,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    TruncDiv,
    TruncMod,
    Pow,
    Threefry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Reduce {
    Sum,
    Max,
    Prod,
}

impl Reduce {
    pub fn identity(self, dtype: DType) -> Scalar {
        match self {
            Self::Sum => dtype.cast(Scalar::Int(0)),
            Self::Max => dtype.min_value(),
            Self::Prod => dtype.cast(Scalar::Int(1)),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Op {
    Buffer,
    Param(usize),
    Shard(Vec<Device>, Option<usize>),
    FromShards(Option<usize>),
    Gather,
    Bounded(Vec<usize>),
    Custom(Rc<dyn crate::CustomKernel>),
    Const(Scalar),
    Literal(Scalar),
    Invalid,
    Cast,
    Bitcast,
    Arange,
    Flip(Vec<usize>),
    Copy,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    GpuStore,
    Detach,
    Contiguous,
    ContiguousBackward,
    Reshape,
    Permute(Vec<usize>),
    Expand,
    Unfold {
        axis: usize,
        step: usize,
        dilation: usize,
    },
    Pad(Vec<(usize, usize)>),
    Shrink(Vec<(usize, usize)>),
    Unary(Unary),
    Binary(Binary),
    Where,
    // Like tinygrad's REDUCE, the first n axes are reduced.
    Reduce(Reduce, usize),
}

pub(crate) struct UOp {
    pub id: usize,
    pub op: Op,
    pub src: Vec<Tensor>,
    pub shape: Vec<usize>,
    pub device: Device,
    pub dtype: DType,
    pub buffer: OnceCell<Rc<Buffer>>,
    pub shards: Option<crate::multi::Shards>,
}

/// An immutable handle to a lazy operation. Clones share the graph and storage.
#[derive(Clone)]
pub struct Tensor(pub(crate) Rc<UOp>, pub(crate) bool);

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("op", &self.0.op)
            .field("shape", &self.shape())
            .field("device", &self.device())
            .field("dtype", &self.dtype())
            .field("realized", &self.is_realized())
            .finish()
    }
}

pub(crate) fn numel(shape: &[usize]) -> usize {
    shape
        .iter()
        .rev()
        .try_fold(1usize, |n, &s| n.checked_mul(s))
        .expect("shape overflow")
}

pub(crate) fn axis_index(axis: isize, rank: usize) -> usize {
    let i = if axis < 0 { rank as isize + axis } else { axis };
    assert!(
        (0..rank as isize).contains(&i),
        "axis {axis} outside rank {rank}"
    );
    i as usize
}

pub(crate) fn broadcast(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for shape in [a, b] {
        for (dim, &s) in out.iter_mut().rev().zip(shape.iter().rev()) {
            assert!(
                *dim == s || *dim == 1 || s == 1,
                "cannot broadcast {a:?} with {b:?}"
            );
            if s != 1 {
                *dim = s;
            }
        }
    }
    out
}

impl Tensor {
    pub(crate) fn new(
        op: Op,
        src: Vec<Self>,
        shape: Vec<usize>,
        device: Device,
        dtype: DType,
    ) -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        numel(&shape);
        let shards = crate::multi::distribute(&op, &src, &shape, dtype);
        Self(
            Rc::new(UOp {
                shards,
                id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
                op,
                src,
                shape,
                device,
                dtype,
                buffer: OnceCell::new(),
            }),
            true,
        )
    }

    pub(crate) fn apply(&self, op: Op, shape: Vec<usize>) -> Self {
        Self::new(op, vec![self.clone()], shape, self.device(), self.dtype())
    }

    pub fn as_param(&self, slot: usize) -> Self {
        Self::new(
            Op::Param(slot),
            vec![],
            self.0.shape.clone(),
            self.device(),
            self.dtype(),
        )
    }

    pub(crate) fn from_buffer(
        buffer: Rc<Buffer>,
        shape: Vec<usize>,
        device: Device,
        dtype: DType,
    ) -> Self {
        let t = Self::new(Op::Buffer, vec![], shape, device, dtype);
        t.0.buffer.get_or_init(|| buffer);
        t
    }

    pub fn from_bytes(bytes: Vec<u8>, shape: impl AsRef<[usize]>, dtype: DType) -> Self {
        Self::from_blob(Rc::new(bytes), shape, dtype)
    }

    /// Share an external CPU allocation without copying. Rust retains its owner
    /// for the entire lifetime of the graph and any compiled replay.
    pub fn from_blob(bytes: Rc<Vec<u8>>, shape: impl AsRef<[usize]>, dtype: DType) -> Self {
        let expected = numel(shape.as_ref())
            .checked_mul(dtype.itemsize())
            .expect("byte size overflow");
        assert_eq!(bytes.len(), expected, "data and shape disagree");
        Self::from_buffer(
            Rc::new(Buffer::Cpu(bytes)),
            shape.as_ref().to_vec(),
            Device::Cpu,
            dtype,
        )
    }

    pub fn from_slice<T: Element>(data: &[T], shape: impl AsRef<[usize]>) -> Self {
        assert_eq!(data.len(), numel(shape.as_ref()), "data and shape disagree");
        let width = T::DTYPE.itemsize();
        let mut bytes = vec![0; data.len().checked_mul(width).expect("byte size overflow")];
        for (x, out) in data.iter().zip(bytes.chunks_exact_mut(width)) {
            x.write(out);
        }
        Self::from_bytes(bytes, shape, T::DTYPE)
    }

    pub fn from_vec(data: Vec<f32>, shape: impl AsRef<[usize]>) -> Self {
        Self::from_slice(&data, shape)
    }

    pub fn full(shape: impl AsRef<[usize]>, value: f32) -> Self {
        Self::new(
            Op::Const(Scalar::Float(value as f64)),
            vec![],
            shape.as_ref().to_vec(),
            Device::Cpu,
            DType::F32,
        )
    }

    pub fn dtype(&self) -> DType {
        self.0.dtype
    }
    pub fn element_size(&self) -> usize {
        self.dtype().itemsize()
    }
    pub fn nbytes(&self) -> usize {
        self.numel()
            .checked_mul(self.element_size())
            .expect("byte size overflow")
    }
    pub fn is_floating_point(&self) -> bool {
        self.dtype().is_float()
    }

    pub fn cast(&self, dtype: DType) -> Self {
        if let Op::Literal(v) = self.0.op {
            return Self::new(
                Op::Const(dtype.cast(v)),
                vec![],
                vec![],
                self.device(),
                dtype,
            );
        }
        if dtype == self.dtype() {
            return self.clone();
        }
        Self::new(
            Op::Cast,
            vec![self.clone()],
            self.0.shape.clone(),
            self.device(),
            dtype,
        )
    }

    /// Reinterpret the bytes. A change of width rescales the final dimension.
    pub fn bitcast(&self, dtype: DType) -> Self {
        if dtype == self.dtype() {
            return self.clone();
        }
        let mut shape = self.0.shape.clone();
        if self.element_size() != dtype.itemsize() {
            let last = shape.last_mut().expect("cannot resize a scalar bitcast");
            let bytes = last
                .checked_mul(self.element_size())
                .expect("byte size overflow");
            assert!(
                bytes.is_multiple_of(dtype.itemsize()),
                "bitcast does not preserve rows"
            );
            *last = bytes / dtype.itemsize();
        }
        Self::new(Op::Bitcast, vec![self.clone()], shape, self.device(), dtype)
    }

    pub fn float(&self) -> Self {
        self.cast(DType::F32)
    }
    pub fn half(&self) -> Self {
        self.cast(DType::F16)
    }
    pub fn bfloat16(&self) -> Self {
        self.cast(DType::BF16)
    }
    pub fn double(&self) -> Self {
        self.cast(DType::F64)
    }
    pub fn int(&self) -> Self {
        self.cast(DType::I32)
    }
    pub fn long(&self) -> Self {
        self.cast(DType::I64)
    }
    pub fn short(&self) -> Self {
        self.cast(DType::I16)
    }
    pub fn bool(&self) -> Self {
        self.cast(DType::Bool)
    }

    pub fn zeros(shape: impl AsRef<[usize]>) -> Self {
        Self::full(shape, 0.)
    }
    pub fn ones(shape: impl AsRef<[usize]>) -> Self {
        Self::full(shape, 1.)
    }

    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.; numel(&[n, n])];
        for i in 0..n {
            data[i * n + i] = 1.;
        }
        Self::from_vec(data, [n, n])
    }

    pub fn arange(n: usize) -> Self {
        Self::indices(n, Device::Cpu)
    }

    pub(crate) fn indices(n: usize, device: Device) -> Self {
        let dtype = if n <= i32::MAX as usize {
            DType::I32
        } else {
            DType::I64
        };
        Self::new(Op::Arange, vec![], vec![n], device, dtype)
    }

    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn ndim(&self) -> usize {
        self.shape().len()
    }
    pub fn numel(&self) -> usize {
        numel(self.shape())
    }
    pub fn device(&self) -> Device {
        self.0.device
    }
    pub fn is_realized(&self) -> bool {
        self.0.buffer.get().is_some()
    }

    pub fn to(&self, device: Device) -> Self {
        if let Op::Literal(v) = self.0.op {
            return Self::new(Op::Literal(v), vec![], vec![], device, self.dtype());
        }
        if self.0.shards.is_some() {
            return self
                .apply(Op::Gather, self.shape().to_vec())
                .to(device)
                .is_param_(self.is_param());
        }
        if device == self.device() {
            return self.clone();
        }
        Self::new(
            Op::Copy,
            vec![self.clone()],
            self.0.shape.clone(),
            device,
            self.dtype(),
        )
        .is_param_(self.is_param())
    }

    pub fn detach(&self) -> Self {
        self.apply(Op::Detach, self.0.shape.clone())
    }

    /// Evaluate and cache the result, preserving the graph for differentiation.
    pub fn realize(&self) -> Result<&Self> {
        self.buffer()?;
        Ok(self)
    }

    /// Return a new leaf sharing the realized buffer, releasing history when
    /// the original graph is dropped. Useful at optimizer step boundaries.
    pub fn materialize(&self) -> Result<Self> {
        let leaf = Self::from_buffer(
            self.buffer()?,
            self.0.shape.clone(),
            self.device(),
            self.dtype(),
        );
        Ok(leaf.shard_like(self).is_param_(self.is_param()))
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.buffer()?.read()
    }

    pub fn to_vec_as<T: Element>(&self) -> Result<Vec<T>> {
        if self.device() == Device::Disk && self.dtype() != T::DTYPE {
            return self.to(Device::Cpu).to_vec_as();
        }
        let bytes = self.cast(T::DTYPE).to_bytes()?;
        Ok(bytes.chunks(T::DTYPE.itemsize()).map(T::read).collect())
    }

    /// Read as float32. Use to_vec_as for exact integer and float64 values.
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        self.to_vec_as()
    }
    pub fn item_as<T: Element>(&self) -> Result<T> {
        assert_eq!(self.numel(), 1, "item requires one element");
        Ok(self.to_vec_as()?[0])
    }

    pub fn item(&self) -> Result<f32> {
        assert_eq!(self.numel(), 1, "item requires one element");
        Ok(self.to_vec()?[0])
    }

    pub(crate) fn scalar(&self, value: f32) -> Self {
        self.constant(Scalar::Float(value as f64))
    }

    pub(crate) fn constant(&self, value: Scalar) -> Self {
        Self::new(
            Op::Const(self.dtype().cast(value)),
            vec![],
            vec![],
            self.device(),
            self.dtype(),
        )
    }

    fn float_scalar(&self, value: f32) -> Self {
        self.as_float().scalar(value)
    }

    pub(crate) fn as_float(&self) -> Self {
        if self.is_floating_point() {
            self.clone()
        } else {
            self.float()
        }
    }

    pub fn reshape(&self, shape: impl AsRef<[usize]>) -> Self {
        let shape = shape.as_ref();
        assert_eq!(self.numel(), numel(shape), "reshape changes element count");
        if shape == self.shape() {
            return self.clone();
        }
        self.apply(Op::Reshape, shape.to_vec())
    }

    pub fn flatten(&self, start: isize) -> Self {
        let start = axis_index(start, self.ndim());
        let mut shape = self.shape()[..start].to_vec();
        shape.push(numel(&self.shape()[start..]));
        self.reshape(shape)
    }

    pub fn permute(&self, axes: impl AsRef<[usize]>) -> Self {
        let axes = axes.as_ref();
        let mut sorted = axes.to_vec();
        sorted.sort_unstable();
        assert!(
            sorted.iter().copied().eq(0..self.ndim()),
            "invalid permutation"
        );
        if axes == sorted {
            return self.clone();
        }
        let shape = axes.iter().map(|&i| self.shape()[i]).collect();
        self.apply(Op::Permute(axes.to_vec()), shape)
    }

    pub fn transpose(&self, a: isize, b: isize) -> Self {
        let mut axes: Vec<_> = (0..self.ndim()).collect();
        axes.swap(axis_index(a, self.ndim()), axis_index(b, self.ndim()));
        self.permute(axes)
    }

    pub fn t(&self) -> Self {
        self.transpose(-2, -1)
    }

    pub fn expand(&self, shape: impl AsRef<[usize]>) -> Self {
        let shape = shape.as_ref();
        if self.shape() == shape {
            return self.clone();
        }
        assert_eq!(broadcast(self.shape(), shape), shape, "invalid expansion");
        self.apply(Op::Expand, shape.to_vec())
    }

    pub fn pad(&self, padding: &[(usize, usize)]) -> Self {
        assert_eq!(padding.len(), self.ndim());
        if padding.iter().all(|&p| p == (0, 0)) {
            return self.clone();
        }
        let shape = self
            .shape()
            .iter()
            .zip(padding)
            .map(|(&s, &(l, r))| {
                s.checked_add(l)
                    .and_then(|v| v.checked_add(r))
                    .expect("padding overflow")
            })
            .collect();
        self.apply(Op::Pad(padding.to_vec()), shape)
    }

    /// Slice each axis with a half-open (start, end) interval.
    pub fn shrink(&self, bounds: &[(usize, usize)]) -> Self {
        assert_eq!(bounds.len(), self.ndim());
        let shape: Vec<_> = self
            .shape()
            .iter()
            .zip(bounds)
            .map(|(&s, &(l, r))| {
                assert!(l <= r && r <= s, "invalid slice");
                r - l
            })
            .collect();
        if shape == self.shape() {
            return self.clone();
        }
        self.apply(Op::Shrink(bounds.to_vec()), shape)
    }

    pub(crate) fn unary(&self, op: Unary) -> Self {
        let x = if matches!(op, Unary::Neg | Unary::Trunc) {
            self.clone()
        } else {
            self.as_float()
        };
        x.apply(Op::Unary(op), self.0.shape.clone())
    }

    pub(crate) fn binary(&self, rhs: &Self, op: Binary) -> Self {
        assert_eq!(self.device(), rhs.device(), "device mismatch");
        let shape = broadcast(self.shape(), rhs.shape());
        let common = self.common_dtype(rhs);
        let dtype = if matches!(op, Binary::Less | Binary::Equal) {
            DType::Bool
        } else {
            common
        };
        Self::new(
            Op::Binary(op),
            vec![
                self.cast(common).expand(&shape),
                rhs.cast(common).expand(&shape),
            ],
            shape,
            self.device(),
            dtype,
        )
    }

    pub fn less(&self, rhs: &Self) -> Self {
        self.binary(rhs, Binary::Less)
    }
    pub fn equal(&self, rhs: &Self) -> Self {
        self.binary(rhs, Binary::Equal)
    }
    pub fn maximum(&self, rhs: &Self) -> Self {
        self.binary(rhs, Binary::Max)
    }

    /// Select from a or b according to whether each element of self is nonzero.
    pub fn where_cond(&self, a: &Self, b: &Self) -> Self {
        assert_eq!(self.device(), a.device(), "device mismatch");
        assert_eq!(self.device(), b.device(), "device mismatch");
        let shape = broadcast(self.shape(), &broadcast(a.shape(), b.shape()));
        let dtype = a.common_dtype(b);
        Self::new(
            Op::Where,
            vec![
                self.bool().expand(&shape),
                a.cast(dtype).expand(&shape),
                b.cast(dtype).expand(&shape),
            ],
            shape,
            self.device(),
            dtype,
        )
    }

    pub fn reciprocal(&self) -> Self {
        self.unary(Unary::Recip)
    }
    pub fn exp2(&self) -> Self {
        self.unary(Unary::Exp2)
    }
    pub fn log2(&self) -> Self {
        self.unary(Unary::Log2)
    }
    pub fn exp(&self) -> Self {
        (self * std::f32::consts::LOG2_E).exp2()
    }
    pub fn log(&self) -> Self {
        self.log2() * std::f32::consts::LN_2
    }
    pub fn square(&self) -> Self {
        self * self
    }
    pub fn sqrt(&self) -> Self {
        self.unary(Unary::Sqrt)
    }
    pub fn sin(&self) -> Self {
        self.unary(Unary::Sin)
    }
    pub fn cos(&self) -> Self {
        self.unary(Unary::Cos)
    }
    pub fn sigmoid(&self) -> Self {
        (1. + (-self).exp()).reciprocal()
    }
    pub fn tanh(&self) -> Self {
        (self * 2.).sigmoid() * 2. - 1.
    }
    pub fn relu(&self) -> Self {
        let zero = self.scalar(0.);
        zero.less(self).where_cond(self, &zero)
    }

    pub(crate) fn reduce(&self, op: Reduce, axes: &[usize], keepdim: bool) -> Self {
        let mut axes = axes.to_vec();
        axes.sort_unstable();
        assert!(axes.windows(2).all(|x| x[0] != x[1]), "duplicate axis");
        let mut perm = axes.clone();
        perm.extend((0..self.ndim()).filter(|i| !axes.contains(i)));
        let x = self.permute(perm);
        let out_shape = x.shape()[axes.len()..].to_vec();
        let reduced = if numel(&x.shape()[..axes.len()]) == 1 {
            x.reshape(out_shape)
        } else {
            x.apply(Op::Reduce(op, axes.len()), out_shape)
        };
        if !keepdim {
            return reduced;
        }
        let mut shape = self.0.shape.clone();
        for axis in axes {
            shape[axis] = 1;
        }
        reduced.reshape(shape)
    }

    fn axes(&self, axes: &[isize]) -> Vec<usize> {
        if self.ndim() == 0 && axes.iter().all(|&a| a == 0 || a == -1) {
            return vec![];
        }
        axes.iter().map(|&a| axis_index(a, self.ndim())).collect()
    }

    pub fn sum_axes(&self, axes: &[isize], keepdim: bool) -> Self {
        let sum = self.sum_axes_dtype(axes, keepdim, self.dtype().sum_acc_dtype());
        if self.is_floating_point() {
            sum.cast(self.dtype())
        } else {
            sum
        }
    }

    /// Select the accumulator and result dtype explicitly.
    pub fn sum_axes_dtype(&self, axes: &[isize], keepdim: bool, dtype: DType) -> Self {
        self.cast(dtype)
            .reduce(Reduce::Sum, &self.axes(axes), keepdim)
    }

    pub fn sum_axis(&self, axis: isize, keepdim: bool) -> Self {
        self.sum_axes(&[axis], keepdim)
    }
    pub fn sum(&self) -> Self {
        self.sum_axes(&(0..self.ndim() as isize).collect::<Vec<_>>(), false)
    }
    pub fn mean(&self) -> Self {
        self.mean_axes(&(0..self.ndim() as isize).collect::<Vec<_>>(), false)
    }

    pub fn mean_axes(&self, axes: &[isize], keepdim: bool) -> Self {
        let axes = self.axes(axes);
        let count: usize = axes.iter().map(|&a| self.shape()[a]).product();
        let dtype = self.as_float().dtype();
        let sum = self
            .cast(self.dtype().sum_acc_dtype())
            .reduce(Reduce::Sum, &axes, keepdim)
            .as_float();
        (&sum / sum.constant(Scalar::Int(count as i128))).cast(dtype)
    }

    pub fn max_axis(&self, axis: isize, keepdim: bool) -> Self {
        self.reduce(Reduce::Max, &self.axes(&[axis]), keepdim)
    }
    pub fn max(&self) -> Self {
        self.reduce(Reduce::Max, &(0..self.ndim()).collect::<Vec<_>>(), false)
    }
    pub fn prod_axis(&self, axis: isize, keepdim: bool) -> Self {
        self.reduce(Reduce::Prod, &self.axes(&[axis]), keepdim)
    }
    pub fn prod(&self) -> Self {
        self.reduce(Reduce::Prod, &(0..self.ndim()).collect::<Vec<_>>(), false)
    }

    /// Dot product, matrix product or broadcast batch matrix product.
    pub fn matmul(&self, rhs: &Self) -> Self {
        self.matmul_impl(rhs, None)
    }

    /// Accumulate the product and return the result in the supplied dtype.
    pub fn matmul_dtype(&self, rhs: &Self, dtype: DType) -> Self {
        self.matmul_impl(rhs, Some(dtype))
    }

    fn matmul_impl(&self, rhs: &Self, dtype: Option<DType>) -> Self {
        assert!(
            self.ndim() > 0 && rhs.ndim() > 0,
            "matmul requires non-scalars"
        );
        let mut a = self.0.shape.clone();
        let mut b = rhs.0.shape.clone();
        let k = b.len().saturating_sub(2);
        assert_eq!(a[a.len() - 1], b[k], "matmul contraction dimensions differ");
        if a.len() > 1 && b.len() > 1 {
            a.insert(a.len() - 1, 1);
            b.insert(k, 1);
        }
        let w = if rhs.ndim() > 1 {
            rhs.reshape(b).t()
        } else {
            rhs.clone()
        };
        let product = self.reshape(a) * w;
        match dtype {
            Some(dt) => product.sum_axes_dtype(&[-1], false, dt),
            None => product
                .sum_axis(-1, false)
                .cast(self.dtype().promote(rhs.dtype())),
        }
    }

    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> Self {
        let out = if weight.ndim() == 1 {
            self * weight
        } else {
            self.matmul(weight)
        };
        if let Some(b) = bias { out + b } else { out }
    }

    pub fn softmax(&self, axis: isize) -> Self {
        let e = (self - self.max_axis(axis, true).detach()).exp();
        &e / e.sum_axis(axis, true)
    }

    pub fn log_softmax(&self, axis: isize) -> Self {
        let m = self - self.max_axis(axis, true).detach();
        &m - m.exp().sum_axis(axis, true).log()
    }

    pub fn cross_entropy(&self, target: &Self) -> Self {
        self.cross_entropy_with(target, 0., crate::Reduction::Mean)
    }

    pub fn sparse_categorical_crossentropy(&self, labels: &[usize]) -> Self {
        let (&classes, batch) = self.shape().split_last().expect("missing class axis");
        assert!(
            labels.iter().all(|&l| l < classes),
            "class index out of range"
        );
        let ids: Vec<_> = labels.iter().map(|&l| i32::try_from(l).unwrap()).collect();
        self.sparse_cross_entropy(
            &Self::from_slice(&ids, batch).to(self.device()),
            -1,
            0.,
            crate::Reduction::Mean,
        )
    }
}

impl From<f32> for Tensor {
    fn from(value: f32) -> Self {
        Self::full([], value)
    }
}

impl<const N: usize> From<[f32; N]> for Tensor {
    fn from(data: [f32; N]) -> Self {
        Self::from_vec(data.to_vec(), [N])
    }
}

impl<const M: usize, const N: usize> From<[[f32; N]; M]> for Tensor {
    fn from(data: [[f32; N]; M]) -> Self {
        Self::from_vec(data.as_flattened().to_vec(), [M, N])
    }
}

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        if self.dtype() == DType::Bool {
            self.logical_not()
        } else {
            self.unary(Unary::Neg)
        }
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        -&self
    }
}

macro_rules! binary_op {
    ($trait:ident, $method:ident, $impl:expr) => {
        impl $trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                ($impl)(self, rhs)
            }
        }
        impl $trait<Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                self.$method(&rhs)
            }
        }
        impl $trait<&Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                (&self).$method(rhs)
            }
        }
        impl $trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                (&self).$method(&rhs)
            }
        }
        impl $trait<f32> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: f32) -> Tensor {
                self.$method(&self.float_scalar(rhs))
            }
        }
        impl $trait<f32> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: f32) -> Tensor {
                (&self).$method(rhs)
            }
        }
        impl $trait<&Tensor> for f32 {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                rhs.float_scalar(self).$method(rhs)
            }
        }
        impl $trait<Tensor> for f32 {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                self.$method(&rhs)
            }
        }
    };
}

binary_op!(Add, add, |a: &Tensor, b: &Tensor| a.binary(b, Binary::Add));
binary_op!(Mul, mul, |a: &Tensor, b: &Tensor| a.binary(b, Binary::Mul));
binary_op!(Sub, sub, |a: &Tensor, b: &Tensor| {
    let dtype = a.common_dtype(b);
    a.cast(dtype) + (-b.cast(dtype))
});
binary_op!(Div, div, |a: &Tensor, b: &Tensor| {
    let t = a.common_dtype(b);
    let dtype = if t.is_float() { t } else { DType::F32 };
    a.cast(dtype) * b.cast(dtype).reciprocal()
});

impl Tensor {
    /// Create an independent contiguous allocation, preserving gradients.
    pub fn contiguous(&self) -> Self {
        self.apply(Op::Contiguous, self.shape().to_vec())
    }
    pub fn contiguous_backward(&self) -> Self {
        self.apply(Op::ContiguousBackward, self.shape().to_vec())
    }
    /// Rust handles share immutable graphs. A replacement affects this handle only.
    pub fn replace(&mut self, value: &Self) -> &mut Self {
        assert_eq!(self.shape(), value.shape());
        self.0 = value.0.clone();
        self
    }
    pub fn assign(&mut self, value: &Self) -> &mut Self {
        self.try_assign(value).expect("tensor assignment")
    }

    pub fn try_assign(&mut self, value: &Self) -> Result<&mut Self> {
        if self.dtype() != value.dtype() || self.device() != value.device() {
            return Err("assignment requires matching device and dtype".into());
        }
        if self.0.id == value.0.id {
            return Ok(self);
        }
        if value.ndim() > self.ndim()
            || value
                .shape()
                .iter()
                .rev()
                .zip(self.shape().iter().rev())
                .any(|(&v, &dst)| v != 1 && v != dst)
        {
            return Err("assignment does not broadcast to the destination shape".into());
        }
        let value = value.expand(self.shape());
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if self.device().is_native_gpu()
            && let Some(write) = self.gpu_assignment(&value)?
        {
            return Ok(self.replace(&write));
        }
        Ok(self.replace(&value))
    }
    pub fn to_(&mut self, device: Device) -> &mut Self {
        self.replace(&self.to(device))
    }
    /// Reserve fresh storage, initialized to zero for memory safety.
    pub fn empty(shape: impl AsRef<[usize]>, dtype: DType, device: Device) -> Self {
        Self::zeros(shape).cast(dtype).to(device).contiguous()
    }
    pub fn empty_like(&self) -> Self {
        Self::empty(self.shape(), self.dtype(), self.device())
    }
    pub fn is_param(&self) -> bool {
        self.1
    }
    pub fn is_param_(mut self, value: bool) -> Self {
        self.1 = value;
        self
    }
    pub fn clone_to(&self, device: Device) -> Self {
        self.to(device).contiguous().is_param_(self.is_param())
    }
    /// Upper bounds on an annotated input or symbolic reshape.
    pub fn max_shape(&self) -> &[usize] {
        if let Op::Bounded(shape) = &self.0.op {
            return shape;
        }
        self.shape()
    }
    pub fn max_numel(&self) -> usize {
        numel(self.max_shape())
    }
    pub fn const_like(&self, value: f32) -> Self {
        self.full_like(value)
    }
    pub fn sequential(&self, layers: &[&dyn Fn(&Self) -> Self]) -> Self {
        layers.iter().fold(self.clone(), |x, f| f(&x))
    }
    pub fn usum(&self, values: &[&Self]) -> Self {
        values.iter().fold(self.clone(), |a, &b| a + b)
    }
    pub fn uprod(&self, values: &[&Self]) -> Self {
        values.iter().fold(self.clone(), |a, &b| a * b)
    }
    pub fn uand(&self, values: &[&Self]) -> Self {
        values.iter().fold(self.clone(), |a, &b| a.bitwise_and(b))
    }
}

impl Tensor {
    /// Insert a device kernel into the graph. Inputs must share a device.
    pub fn custom_kernel(
        inputs: &[&Self],
        shape: impl AsRef<[usize]>,
        dtype: DType,
        kernel: impl crate::CustomKernel + 'static,
    ) -> Self {
        let device = inputs[0].device();
        assert!(inputs.iter().all(|t| t.device() == device));
        Self::new(
            Op::Custom(Rc::new(kernel)),
            inputs.iter().copied().cloned().collect(),
            shape.as_ref().to_vec(),
            device,
            dtype,
        )
    }
}

/// Public arithmetic operations accepted by the graph builder.
#[derive(Clone, Copy, Debug)]
pub enum Alu {
    Unary(Unary),
    Binary(Binary),
    Where,
}

pub enum Operand {
    Value(Scalar),
    Tensor(Tensor),
}
impl From<Scalar> for Operand {
    fn from(v: Scalar) -> Self {
        Self::Value(v)
    }
}
impl From<&Tensor> for Operand {
    fn from(t: &Tensor) -> Self {
        Self::Tensor(t.clone())
    }
}
impl From<Tensor> for Operand {
    fn from(t: Tensor) -> Self {
        Self::Tensor(t)
    }
}
macro_rules! operands {
    ($kind:ident, $($t:ty),*) => {$(
        impl From<$t> for Operand {
            fn from(v:$t)->Self{Self::Value(Scalar::$kind(v.into()))}
        }
    )*};
}
operands!(Int, u8, i8, u16, i16, u32, i32, u64, i64, i128);
operands!(Float, f32, f64);

impl Tensor {
    /// An untyped numeric literal retains its source precision until cast
    /// or combined with a typed operand. Use r#const for the Rust keyword.
    pub fn r#const(value: Scalar, dtype: Option<DType>) -> Self {
        let (op, dt) = match dtype {
            Some(dt) => (Op::Const(dt.cast(value)), dt),
            None => (
                Op::Literal(value),
                match value {
                    Scalar::Int(i) => DType::commit_int(i, i, None),
                    Scalar::Float(_) => DType::F32,
                },
            ),
        };
        Self::new(op, vec![], vec![], Device::Cpu, dt)
    }
    pub fn commit_dtype(&self, default_int: Option<DType>) -> DType {
        match self.0.op {
            Op::Literal(Scalar::Int(i)) => DType::commit_int(i, i, default_int),
            _ => self.dtype(),
        }
    }
    fn common_dtype(&self, rhs: &Self) -> DType {
        let weak = |literal: &Self, strong: &Self| match literal.0.op {
            Op::Literal(Scalar::Int(_)) if strong.dtype() != DType::Bool => Some(strong.dtype()),
            Op::Literal(Scalar::Float(_)) if strong.is_floating_point() => Some(strong.dtype()),
            _ => None,
        };
        if !matches!(rhs.0.op, Op::Literal(_))
            && let Some(dt) = weak(self, rhs)
        {
            return dt;
        }
        if !matches!(self.0.op, Op::Literal(_))
            && let Some(dt) = weak(rhs, self)
        {
            return dt;
        }
        self.dtype().promote(rhs.dtype())
    }
    pub fn ufix(&self, arg: impl Into<Operand>) -> Self {
        match arg.into() {
            Operand::Value(v) => Self::r#const(v, None).to(self.device()),
            Operand::Tensor(t) => t,
        }
    }
    /// An anonymous result slot. Reading it before assignment is an error.
    pub fn invalids(shape: impl AsRef<[usize]>, dtype: DType, device: Device) -> Self {
        Self::new(Op::Invalid, vec![], shape.as_ref().to_vec(), device, dtype)
    }
    pub fn alu(&self, op: Alu, src: &[&Self]) -> Self {
        match (op, src) {
            (Alu::Unary(u), []) => self.unary(u),
            (Alu::Binary(Binary::Threefry), [rhs]) => self.threefry(rhs),
            (Alu::Binary(b), [rhs]) => {
                if matches!(
                    b,
                    Binary::Shl
                        | Binary::Shr
                        | Binary::And
                        | Binary::Or
                        | Binary::Xor
                        | Binary::TruncDiv
                        | Binary::TruncMod
                ) {
                    assert!(
                        !self.common_dtype(rhs).is_float(),
                        "expected integer operands"
                    );
                }
                self.binary(rhs, b)
            }
            (Alu::Where, [a, b]) => self.where_cond(a, b),
            _ => panic!("wrong operand count for {op:?}"),
        }
    }
}
