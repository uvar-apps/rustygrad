//! Bounded tensor input dimensions and shape-specialized graph replay.
use crate::{DType, Device, Result, Tensor, TensorSpec, TinyJit, tensor::Op};
use std::{
    collections::{BTreeMap, HashMap, hash_map::Entry},
    ops::{Add, Div, Mul, Rem, Sub},
    rc::Rc,
};

/// Variables with the same name are unified across all arguments of a call.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Variable {
    name: Rc<str>,
    min: usize,
    max: usize,
}
impl Variable {
    pub fn new(name: &str, min: usize, max: usize) -> Self {
        assert!(min <= max && !name.is_empty());
        Self {
            name: name.into(),
            min,
            max,
        }
    }
    pub fn bind(&self, value: usize) -> Result<Bound> {
        if !(self.min..=self.max).contains(&value) {
            return Err(
                format!("{}={value} outside {}..={}", self.name, self.min, self.max).into(),
            );
        }
        Ok(Bound {
            variable: self.clone(),
            value,
        })
    }
    pub fn dim(&self) -> Dim {
        Dim::Variable(self.clone())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Bound {
    pub variable: Variable,
    value: usize,
}
impl Bound {
    pub fn value(&self) -> usize {
        self.value
    }
    /// Keep scalar data out of the generated code so replay can vary it
    /// without changing the input specification.
    pub fn tensor(&self, device: Device) -> Tensor {
        let dtype = DType::commit_int(self.variable.min as i128, self.variable.max as i128, None);
        Tensor::from_slice(&[self.value as u64], [])
            .cast(dtype)
            .to(device)
    }
}

#[derive(Default, Debug, Clone, PartialEq, Eq, Hash)]
pub struct Bindings(BTreeMap<Rc<str>, Bound>);
impl Bindings {
    pub fn new(values: impl IntoIterator<Item = Bound>) -> Result<Self> {
        let mut out = Self::default();
        for b in values {
            out.insert(b)?;
        }
        Ok(out)
    }
    pub fn insert(&mut self, b: Bound) -> Result<()> {
        b.variable.bind(b.value)?;
        if let Some(prev) = self.0.get(&b.variable.name)
            && (prev.variable != b.variable || prev.value != b.value)
        {
            return Err(format!("conflicting binding for {}", b.variable.name).into());
        }
        self.0.insert(b.variable.name.clone(), b);
        Ok(())
    }
    pub fn get(&self, v: &Variable) -> Result<usize> {
        Ok(self
            .0
            .get(&v.name)
            .filter(|b| b.variable == *v)
            .ok_or_else(|| format!("unbound dimension {}", v.name))?
            .value)
    }
}

/// Checked nonnegative shape and index expressions. Interval bounds are
/// conservative when two operands depend on the same variable.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    Fixed(usize),
    Variable(Variable),
    Add(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Div(Box<Self>, usize),
    Sub(Box<Self>, Box<Self>),
    Rem(Box<Self>, usize),
    CeilDiv(Box<Self>, usize),
    Min(Box<Self>, Box<Self>),
    Max(Box<Self>, Box<Self>),
}
impl From<usize> for Dim {
    fn from(n: usize) -> Self {
        Self::Fixed(n)
    }
}
impl<T: Into<Dim>> Add<T> for Dim {
    type Output = Self;
    fn add(self, b: T) -> Self {
        match (self, b.into()) {
            (Self::Fixed(0), b) | (b, Self::Fixed(0)) => b,
            (Self::Fixed(a), Self::Fixed(b)) if a.checked_add(b).is_some() => Self::Fixed(a + b),
            (a, b) => Self::Add(Box::new(a), Box::new(b)),
        }
    }
}
impl<T: Into<Dim>> Mul<T> for Dim {
    type Output = Self;
    fn mul(self, b: T) -> Self {
        match (self, b.into()) {
            (Self::Fixed(1), b) | (b, Self::Fixed(1)) => b,
            (Self::Fixed(a), Self::Fixed(b)) if a.checked_mul(b).is_some() => Self::Fixed(a * b),
            (a, b) => Self::Mul(Box::new(a), Box::new(b)),
        }
    }
}
impl Div<usize> for Dim {
    type Output = Self;
    fn div(self, b: usize) -> Self {
        if b == 1 {
            self
        } else {
            Self::Div(Box::new(self), b)
        }
    }
}
impl<T: Into<Dim>> Sub<T> for Dim {
    type Output = Self;
    fn sub(self, b: T) -> Self {
        match (self, b.into()) {
            (a, Self::Fixed(0)) => a,
            (Self::Fixed(a), Self::Fixed(b)) if a >= b => Self::Fixed(a - b),
            (a, b) => Self::Sub(Box::new(a), Box::new(b)),
        }
    }
}
impl Rem<usize> for Dim {
    type Output = Self;
    fn rem(self, b: usize) -> Self {
        Self::Rem(Box::new(self), b)
    }
}
impl Dim {
    pub fn ceil_div(self, rhs: usize) -> Self {
        Self::CeilDiv(Box::new(self), rhs)
    }
    pub fn min(self, rhs: impl Into<Dim>) -> Self {
        Self::Min(Box::new(self), Box::new(rhs.into()))
    }
    pub fn max(self, rhs: impl Into<Dim>) -> Self {
        match (self, rhs.into()) {
            (Self::Fixed(a), Self::Fixed(b)) => Self::Fixed(a.max(b)),
            (a, Self::Fixed(n)) if a.minimum().is_ok_and(|m| m >= n) => a,
            (a, b) => Self::Max(Box::new(a), Box::new(b)),
        }
    }

    fn interval(&self, bindings: Option<&Bindings>) -> Result<(usize, usize)> {
        let eval = |d: &Dim| d.interval(bindings);
        Ok(match self {
            Self::Fixed(n) => (*n, *n),
            Self::Variable(v) => match bindings {
                Some(b) => {
                    let n = b.get(v)?;
                    (n, n)
                }
                None => (v.min, v.max),
            },
            Self::Add(a, b)
            | Self::Mul(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::Sub(a, b) => {
                let (al, ah) = eval(a)?;
                let (bl, bh) = eval(b)?;
                match self {
                    Self::Add(..) => (
                        al.checked_add(bl).ok_or("dimension overflow")?,
                        ah.checked_add(bh).ok_or("dimension overflow")?,
                    ),
                    Self::Mul(..) => (
                        al.checked_mul(bl).ok_or("dimension overflow")?,
                        ah.checked_mul(bh).ok_or("dimension overflow")?,
                    ),
                    Self::Min(..) => (al.min(bl), ah.min(bh)),
                    Self::Max(..) => (al.max(bl), ah.max(bh)),
                    _ if a == b => (0, 0),
                    _ => (
                        al.saturating_sub(bh),
                        ah.checked_sub(bl).ok_or("negative dimension")?,
                    ),
                }
            }
            Self::Div(a, b) | Self::CeilDiv(a, b) | Self::Rem(a, b) => {
                let (l, h) = eval(a)?;
                if *b == 0 {
                    return Err("zero shape divisor".into());
                }
                match self {
                    Self::Div(..) => (l / b, h / b),
                    Self::CeilDiv(..) => (l.div_ceil(*b), h.div_ceil(*b)),
                    _ if l / b == h / b => (l % b, h % b),
                    _ => (0, b - 1),
                }
            }
        })
    }
    pub fn resolve(&self, bindings: &Bindings) -> Result<usize> {
        Ok(self.interval(Some(bindings))?.0)
    }
    pub fn minimum(&self) -> Result<usize> {
        Ok(self.interval(None)?.0)
    }
    pub fn maximum(&self) -> Result<usize> {
        Ok(self.interval(None)?.1)
    }

    // Invert only one-to-one constraints. A floor division or remainder may
    // have many solutions, so require another dimension or an explicit value.
    fn infer(&self, n: usize, b: &mut Bindings) -> Result<()> {
        match self {
            Self::Variable(v) => b.insert(v.bind(n)?)?,
            Self::Add(l, r) | Self::Sub(l, r) | Self::Mul(l, r) => {
                let (known, unknown, left) = match (l.resolve(b), r.resolve(b)) {
                    (Ok(k), Err(_)) => (k, r, true),
                    (Err(_), Ok(k)) => (k, l, false),
                    _ => return Ok(()),
                };
                let value = match self {
                    Self::Add(..) => n.checked_sub(known),
                    Self::Sub(..) if left => known.checked_sub(n),
                    Self::Sub(..) => n.checked_add(known),
                    _ if known == 0 => return Ok(()),
                    _ if n.is_multiple_of(known) => Some(n / known),
                    _ => None,
                }
                .ok_or("unsatisfiable dimension")?;
                unknown.infer(value, b)?;
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct InputSpec {
    pub shape: Vec<Dim>,
    pub device: Device,
    pub dtype: DType,
}
impl InputSpec {
    pub fn new(shape: impl Into<Vec<Dim>>, dtype: DType, device: Device) -> Self {
        Self {
            shape: shape.into(),
            device,
            dtype,
        }
    }
    pub fn max_shape(&self) -> Result<Vec<usize>> {
        let shape = self
            .shape
            .iter()
            .map(Dim::maximum)
            .collect::<Result<Vec<_>>>()?;
        checked_shape(&shape)?;
        Ok(shape)
    }
    pub fn resolve(&self, b: &Bindings) -> Result<TensorSpec> {
        Ok(TensorSpec {
            shape: self
                .shape
                .iter()
                .map(|s| s.resolve(b))
                .collect::<Result<_>>()?,
            dtype: self.dtype,
            device: self.device,
        })
    }
    fn bind(&self, x: &Tensor, bindings: &mut Bindings) -> Result<()> {
        if x.ndim() != self.shape.len() || x.device() != self.device || x.dtype() != self.dtype {
            return Err("input rank, device or dtype mismatch".into());
        }
        for (dim, &n) in self.shape.iter().zip(x.shape()) {
            if let Dim::Variable(v) = dim {
                bindings.insert(v.bind(n)?)?;
            }
        }
        Ok(())
    }
}

fn checked_shape(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .rev()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| "symbolic shape overflow".into())
}
impl Tensor {
    /// Half-open slices. A bound relative to the end can be expressed as
    /// `width.dim() - k` and is checked before any GPU work is submitted.
    pub fn shrink_symbolic(&self, bounds: &[(Dim, Dim)], bindings: &Bindings) -> Result<Self> {
        if bounds.len() != self.ndim() {
            return Err("symbolic slice rank mismatch".into());
        }
        let mut ranges = Vec::new();
        let mut maxima = Vec::new();
        for ((l, h), &size) in bounds.iter().zip(self.shape()) {
            let (start, end) = (l.resolve(bindings)?, h.resolve(bindings)?);
            if start > end || end > size {
                return Err("invalid symbolic slice".into());
            }
            ranges.push((start, end));
            maxima.push((h.clone() - l.clone()).maximum()?);
        }
        checked_shape(&maxima)?;
        let x = self.shrink(&ranges);
        Ok(x.apply(Op::Bounded(maxima), x.shape().to_vec()))
    }
    pub fn pad_symbolic(&self, padding: &[(Dim, Dim)], bindings: &Bindings) -> Result<Self> {
        if padding.len() != self.ndim() {
            return Err("symbolic padding rank mismatch".into());
        }
        let mut pads = Vec::new();
        let mut maxima = Vec::new();
        for ((l, r), &n) in padding.iter().zip(self.max_shape()) {
            pads.push((l.resolve(bindings)?, r.resolve(bindings)?));
            maxima.push((l.clone() + n + r.clone()).maximum()?);
        }
        checked_shape(&maxima)?;
        let x = self.pad(&pads);
        Ok(x.apply(Op::Bounded(maxima), x.shape().to_vec()))
    }
    pub fn expand_symbolic(&self, shape: &[Dim], bindings: &Bindings) -> Result<Self> {
        let values = shape
            .iter()
            .map(|s| s.resolve(bindings))
            .collect::<Result<Vec<_>>>()?;
        let maxima = shape.iter().map(Dim::maximum).collect::<Result<Vec<_>>>()?;
        checked_shape(&maxima)?;
        if values.len() < self.ndim()
            || self
                .shape()
                .iter()
                .rev()
                .zip(values.iter().rev())
                .any(|(&a, &b)| a != 1 && a != b)
        {
            return Err("invalid symbolic expansion".into());
        }
        Ok(self.expand(&values).apply(Op::Bounded(maxima), values))
    }
    pub fn reshape_symbolic(&self, shape: &[Dim], bindings: &Bindings) -> Result<Self> {
        let values = shape
            .iter()
            .map(|s| s.resolve(bindings))
            .collect::<Result<Vec<_>>>()?;
        let maxima = shape.iter().map(Dim::maximum).collect::<Result<Vec<_>>>()?;
        checked_shape(&maxima)?;
        if checked_shape(&values)? != self.numel() {
            return Err("symbolic reshape changes element count".into());
        }
        Ok(self.reshape(&values).apply(Op::Bounded(maxima), values))
    }
}

/// Compile on the first occurrence of each valid concrete shape tuple.
/// Values and parameter buffers are rebound on every call.
pub struct SymbolicJit<F, const N: usize, const M: usize> {
    specs: [InputSpec; N],
    capture: F,
    cache: HashMap<Bindings, TinyJit<N, M>>,
}
impl<F, const N: usize, const M: usize> SymbolicJit<F, N, M>
where
    F: FnMut([Tensor; N], &Bindings) -> Result<[Tensor; M]>,
{
    pub fn new(specs: [InputSpec; N], capture: F) -> Self {
        Self {
            specs,
            capture,
            cache: HashMap::new(),
        }
    }
    pub fn specializations(&self) -> usize {
        self.cache.len()
    }
    /// Count distinct live driver functions, including any optimized variants.
    #[cfg(feature = "cuda")]
    pub fn cuda_function_count(&self) -> usize {
        self.gpu_function_count()
    }
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn gpu_function_count(&self) -> usize {
        self.cache
            .values()
            .flat_map(TinyJit::gpu_functions)
            .collect::<std::collections::HashSet<_>>()
            .len()
    }
    pub fn clear(&mut self) {
        self.cache.clear();
    }
    pub fn run(&mut self, inputs: [&Tensor; N]) -> Result<[Tensor; M]> {
        self.run_with(inputs, &Bindings::default())
    }
    /// Bind values that do not appear directly in an input shape, including
    /// slice offsets and scalars. They participate in the trace cache key.
    pub fn run_with(&mut self, inputs: [&Tensor; N], explicit: &Bindings) -> Result<[Tensor; M]> {
        let bindings = bind_inputs(&self.specs, inputs, explicit)?;
        let key = bindings.clone();
        let schedule = match self.cache.entry(key) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(TinyJit::capture_with(
                inputs,
                |mut params| {
                    for (t, s) in params.iter_mut().zip(&self.specs) {
                        *t = t.apply(Op::Bounded(s.max_shape()?), t.shape().to_vec());
                    }
                    (self.capture)(params, &bindings)
                },
                true,
            )?),
        };
        schedule.run(inputs)
    }
}

fn bind_inputs<const N: usize>(
    specs: &[InputSpec; N],
    inputs: [&Tensor; N],
    explicit: &Bindings,
) -> Result<Bindings> {
    let mut bindings = explicit.clone();
    for (t, s) in inputs.iter().zip(specs) {
        s.bind(t, &mut bindings)?;
    }
    loop {
        let before = bindings.0.len();
        for (t, s) in inputs.iter().zip(specs) {
            for (d, &n) in s.shape.iter().zip(t.shape()) {
                d.infer(n, &mut bindings)?;
            }
        }
        if bindings.0.len() == before {
            break;
        }
    }
    for (&t, s) in inputs.iter().zip(specs) {
        if s.resolve(&bindings)?.shape != t.shape() {
            return Err("input shape constraint failed".into());
        }
    }
    Ok(bindings)
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod graph;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use graph::{DynamicJit, SymbolicTensor};
