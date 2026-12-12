//! Bounded tensor input dimensions and shape-specialized graph replay.
use crate::{DType, Device, Result, Tensor, TensorSpec, TinyJit, tensor::Op};
use std::{
    collections::{BTreeMap, HashMap, hash_map::Entry},
    ops::{Add, Div, Mul},
    rc::Rc,
};

/// Variables with the same name are unified across all arguments of a call.
#[derive(Debug, Clone, PartialEq, Eq)]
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

#[derive(Debug, Clone)]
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

#[derive(Default)]
pub struct Bindings(BTreeMap<Rc<str>, Bound>);
impl Bindings {
    pub fn insert(&mut self, b: Bound) -> Result<()> {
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

/// Nonnegative, monotonic shape expressions. Bind each variable on a bare
/// input dimension before using it in a derived dimension.
#[derive(Clone, Debug)]
pub enum Dim {
    Fixed(usize),
    Variable(Variable),
    Add(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Div(Box<Self>, usize),
}
impl From<usize> for Dim {
    fn from(n: usize) -> Self {
        Self::Fixed(n)
    }
}
impl<T: Into<Dim>> Add<T> for Dim {
    type Output = Self;
    fn add(self, b: T) -> Self {
        Self::Add(Box::new(self), Box::new(b.into()))
    }
}
impl<T: Into<Dim>> Mul<T> for Dim {
    type Output = Self;
    fn mul(self, b: T) -> Self {
        Self::Mul(Box::new(self), Box::new(b.into()))
    }
}
impl Div<usize> for Dim {
    type Output = Self;
    fn div(self, b: usize) -> Self {
        assert!(b > 0);
        Self::Div(Box::new(self), b)
    }
}
impl Dim {
    fn evaluate(&self, bindings: Option<&Bindings>) -> Result<usize> {
        Ok(match self {
            Self::Fixed(n) => *n,
            Self::Variable(v) => match bindings {
                Some(b) => b.get(v)?,
                None => v.max,
            },
            Self::Add(a, b) => a
                .evaluate(bindings)?
                .checked_add(b.evaluate(bindings)?)
                .ok_or("dimension overflow")?,
            Self::Mul(a, b) => a
                .evaluate(bindings)?
                .checked_mul(b.evaluate(bindings)?)
                .ok_or("dimension overflow")?,
            Self::Div(a, b) => a
                .evaluate(bindings)?
                .checked_div(*b)
                .ok_or("zero shape divisor")?,
        })
    }
    pub fn resolve(&self, bindings: &Bindings) -> Result<usize> {
        self.evaluate(Some(bindings))
    }
    pub fn maximum(&self) -> Result<usize> {
        self.evaluate(None)
    }
}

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
        self.shape.iter().map(Dim::maximum).collect()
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

impl Tensor {
    pub fn reshape_symbolic(&self, shape: &[Dim], bindings: &Bindings) -> Result<Self> {
        let values = shape
            .iter()
            .map(|s| s.resolve(bindings))
            .collect::<Result<Vec<_>>>()?;
        let maxima = shape.iter().map(Dim::maximum).collect::<Result<Vec<_>>>()?;
        Ok(self.reshape(&values).apply(Op::Bounded(maxima), values))
    }
}

/// Compile on the first occurrence of each valid concrete shape tuple.
/// Values and parameter buffers are rebound on every call.
pub struct SymbolicJit<F, const N: usize, const M: usize> {
    specs: [InputSpec; N],
    capture: F,
    cache: HashMap<[Vec<usize>; N], TinyJit<N, M>>,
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
    pub fn clear(&mut self) {
        self.cache.clear();
    }
    pub fn run(&mut self, inputs: [&Tensor; N]) -> Result<[Tensor; M]> {
        let mut bindings = Bindings::default();
        for (t, s) in inputs.iter().zip(&self.specs) {
            s.bind(t, &mut bindings)?;
        }
        for (&t, s) in inputs.iter().zip(&self.specs) {
            if s.resolve(&bindings)?.shape != t.shape() {
                return Err("input shape constraint failed".into());
            }
        }
        let key = inputs.map(|t| t.shape().to_vec());
        let schedule = match self.cache.entry(key) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(TinyJit::capture(inputs, |mut params| {
                for (t, s) in params.iter_mut().zip(&self.specs) {
                    *t = t.apply(Op::Bounded(s.max_shape()?), t.shape().to_vec());
                }
                (self.capture)(params, &bindings)
            })?),
        };
        schedule.run(inputs)
    }
}
