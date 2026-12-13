//! Graph export, scheduling, device compilation, linking and repeated execution.
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod fuse;
mod memory;
mod opt;
use crate::{
    DType, Device, Result, Tensor,
    engine::{Buffer, Plan, Program},
    tensor::Op,
};
use std::{collections::HashMap, rc::Rc};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub shape: Vec<usize>,
    pub device: Device,
    pub dtype: DType,
}
impl From<&Tensor> for TensorSpec {
    fn from(t: &Tensor) -> Self {
        Self {
            shape: t.shape().to_vec(),
            device: t.device(),
            dtype: t.dtype(),
        }
    }
}
impl TensorSpec {
    fn check(&self, t: &Tensor) -> Result<()> {
        if self != &Self::from(t) {
            return Err(format!("expected {self:?}, got {t:?}").into());
        }
        Ok(())
    }
}

/// A pure graph with numbered, typed inputs substituted for realized tensors.
pub struct Export {
    specs: Vec<TensorSpec>,
    outputs: Vec<Tensor>,
}

enum Step<P> {
    Fixed(Rc<Buffer>),
    Copy(usize, Device),
    Run(P, Vec<usize>),
}

struct Linear<P> {
    specs: Vec<TensorSpec>,
    steps: Vec<Step<P>>,
    outputs: Vec<(usize, TensorSpec)>,
}

/// A sequence of fused kernels and copies prior to device compilation.
pub struct Schedule(Linear<Plan>);
/// Bound to device types, reusable across input buffers.
pub struct Compiled {
    linear: Linear<Program>,
    last_use: Vec<usize>,
    reuse: Vec<Option<usize>>,
}
pub struct Linked<'a> {
    compiled: &'a Compiled,
    inputs: Vec<Rc<Buffer>>,
}

// Postorder substitution preserves shared subexpressions across all outputs.
// A replacement cuts off traversal into the old node's dependencies.
fn rewrite(
    outputs: &[&Tensor],
    replace: impl FnMut(&Tensor) -> Result<Option<Tensor>>,
) -> Result<Vec<Tensor>> {
    rewrite_with(outputs, replace, std::convert::identity)
}

fn rewrite_with(
    outputs: &[&Tensor],
    mut replace: impl FnMut(&Tensor) -> Result<Option<Tensor>>,
    mut finish: impl FnMut(Tensor) -> Tensor,
) -> Result<Vec<Tensor>> {
    let mut stack: Vec<_> = outputs.iter().rev().map(|&t| (t, false)).collect();
    let mut done = HashMap::<usize, Tensor>::new();
    while let Some((t, visited)) = stack.pop() {
        if done.contains_key(&t.0.id) {
            continue;
        }
        if visited {
            let value = if t.0.src.iter().all(|v| done[&v.0.id].0.id == v.0.id) {
                t.clone()
            } else {
                let src = t.0.src.iter().map(|v| done[&v.0.id].clone()).collect();
                Tensor::new(
                    t.0.op.clone(),
                    src,
                    t.shape().to_vec(),
                    t.device(),
                    t.dtype(),
                )
            };
            done.insert(t.0.id, finish(value));
        } else if let Some(replacement) = replace(t)? {
            done.insert(t.0.id, replacement);
        } else {
            stack.push((t, true));
            stack.extend(t.0.src.iter().rev().map(|s| (s, false)));
        }
    }
    Ok(outputs.iter().map(|t| done[&t.0.id].clone()).collect())
}

impl Tensor {
    /// Substitute graph parameters with input tensors, keeping the resulting
    /// computation differentiable with respect to each supplied input.
    pub fn call(&self, inputs: &[&Tensor]) -> Result<Self> {
        let mut outputs = rewrite(&[self], |t| {
            if let Op::Param(i) = t.0.op {
                let x = inputs.get(i).ok_or("missing call argument")?;
                TensorSpec::from(t).check(x)?;
                Ok(Some((*x).clone()))
            } else if t.is_realized() {
                Ok(Some(t.clone()))
            } else {
                Ok(None)
            }
        })?;
        Ok(outputs.pop().unwrap())
    }
    /// Extract an unbound graph and the input handles in slot order.
    pub fn export(outputs: &[&Tensor]) -> Result<(Export, Vec<Tensor>)> {
        let mut inputs = Vec::new();
        let outputs = rewrite(outputs, |t| {
            if matches!(t.0.op, Op::Param(_)) {
                return Err("bind parameters with call before exporting".into());
            }
            if t.is_realized() {
                let slot = inputs.len();
                inputs.push(t.clone());
                Ok(Some(t.as_param(slot)))
            } else {
                Ok(None)
            }
        })?;
        let specs = inputs.iter().map(TensorSpec::from).collect();
        Ok((Export { specs, outputs }, inputs))
    }
    pub fn linear_with_externs(outputs: &[&Tensor]) -> Result<(Schedule, Vec<Tensor>)> {
        let (graph, inputs) = Self::export(outputs)?;
        Ok((graph.schedule()?, inputs))
    }
    pub fn schedule_linear(outputs: &[&Tensor]) -> Result<Schedule> {
        Self::linear_with_externs(outputs).map(|(schedule, _)| schedule)
    }
    pub fn compile(graph: Export) -> Result<Compiled> {
        graph.schedule()?.compile()
    }
    pub fn link<'a>(compiled: &'a Compiled, inputs: &[&Tensor]) -> Result<Linked<'a>> {
        if inputs.len() != compiled.linear.specs.len() {
            return Err("wrong number of graph inputs".into());
        }
        for (t, spec) in inputs.iter().zip(&compiled.linear.specs) {
            spec.check(t)?;
        }
        let inputs = inputs
            .iter()
            .map(|t| t.buffer())
            .collect::<Result<Vec<_>>>()?;
        Ok(Linked { compiled, inputs })
    }
    pub fn run(compiled: &Compiled, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        Self::link(compiled, inputs)?.run()
    }
}

impl Export {
    pub(crate) fn from_params(params: &[Tensor], outputs: Vec<Tensor>) -> Self {
        Self {
            specs: params.iter().map(TensorSpec::from).collect(),
            outputs,
        }
    }
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.specs
    }
    pub fn schedule(self) -> Result<Schedule> {
        self.schedule_with_effects(Vec::new(), false)
    }
    fn schedule_with_effects(self, effects: Vec<Tensor>, symbolic: bool) -> Result<Schedule> {
        let mut linear = Linear {
            specs: self.specs,
            steps: vec![],
            outputs: vec![],
        };
        let mut slots = HashMap::new();
        // Preserve the order of explicit writes, including assignments whose
        // result isn't returned. Interning pure reads across a store is invalid.
        let outputs = if effects.is_empty() {
            opt::optimize(&self.outputs)?
        } else {
            for write in effects {
                linear.slot(&write, &mut slots, symbolic)?;
            }
            self.outputs
        };
        for out in outputs {
            let slot = linear.slot(&out, &mut slots, symbolic)?;
            linear.outputs.push((slot, TensorSpec::from(&out)));
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        fuse::reductions(&mut linear);
        Ok(Schedule(linear))
    }
}

impl Linear<Plan> {
    fn slot(
        &mut self,
        t: &Tensor,
        slots: &mut HashMap<usize, usize>,
        symbolic: bool,
    ) -> Result<usize> {
        if let Some(&i) = slots.get(&t.0.id) {
            return Ok(i);
        }
        let step = match &t.0.op {
            _ if t.is_realized() => Step::Fixed(t.buffer()?),
            _ if t.0.shards.is_some() => {
                let i = self.slot(&t.0.shards.as_ref().unwrap().gather(), slots, symbolic)?;
                slots.insert(t.0.id, i);
                return Ok(i);
            }
            Op::Param(i) => {
                self.specs.get(*i).ok_or("invalid input slot")?.check(t)?;
                return Ok(*i);
            }
            Op::Invalid => return Err("unassigned tensor in graph".into()),
            Op::Buffer => return Err("unbound buffer".into()),
            Op::Gather
            | Op::Bounded(_)
            | Op::Reshape
            | Op::Detach
            | Op::ContiguousBackward
            | Op::Bitcast => {
                return self.slot(&t.0.src[0], slots, symbolic);
            }
            Op::Copy => Step::Copy(self.slot(&t.0.src[0], slots, symbolic)?, t.device()),
            _ => {
                let plan = Plan::lower(t, symbolic);
                let inputs = plan
                    .inputs()
                    .iter()
                    .map(|arg| self.slot(arg, slots, symbolic))
                    .collect::<Result<_>>()?;
                Step::Run(plan, inputs)
            }
        };
        let slot = self.specs.len() + self.steps.len();
        self.steps.push(step);
        slots.insert(t.0.id, slot);
        Ok(slot)
    }
}

impl Schedule {
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.0.specs
    }
    pub fn kernel_count(&self) -> usize {
        self.0
            .steps
            .iter()
            .filter(|s| matches!(s, Step::Run(..)))
            .count()
    }
    pub fn compile(self) -> Result<Compiled> {
        Compiled::build(self.0, Plan::compile)
    }
}

impl Compiled {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn bind_gpu(
        specs: Vec<TensorSpec>,
        outputs: Vec<(usize, TensorSpec)>,
        kernels: impl Iterator<Item = Result<(Program, Vec<usize>)>>,
    ) -> Result<Self> {
        let steps = kernels
            .map(|pair| pair.map(|(program, indices)| Step::Run(program, indices)))
            .collect::<Result<Vec<_>>>()?;
        Self::build(
            Linear {
                specs,
                steps,
                outputs,
            },
            Ok,
        )
    }
    fn build<P>(linear: Linear<P>, compile: impl Fn(P) -> Result<Program>) -> Result<Self> {
        let Linear {
            specs,
            steps,
            outputs,
        } = linear;
        let mut last_use = vec![0; specs.len() + steps.len()];
        let mut programs = Vec::with_capacity(steps.len());
        for (n, step) in steps.into_iter().enumerate() {
            programs.push(match step {
                Step::Fixed(b) => Step::Fixed(b),
                Step::Copy(i, d) => {
                    last_use[i] = n;
                    Step::Copy(i, d)
                }
                Step::Run(plan, indices) => {
                    for &i in &indices {
                        last_use[i] = n;
                    }
                    Step::Run(compile(plan)?, indices)
                }
            });
        }
        for &(slot, _) in &outputs {
            last_use[slot] = programs.len();
        }
        let reuse = memory::plan(&programs, specs.len(), &mut last_use);
        Ok(Compiled {
            linear: Linear {
                specs,
                steps: programs,
                outputs,
            },
            last_use,
            reuse,
        })
    }
}

impl Compiled {
    /// Number of kernel outputs assigned to a previous temporary's storage.
    pub fn planned_reuses(&self) -> usize {
        self.reuse.iter().flatten().count()
    }
}

impl Linked<'_> {
    pub fn run(&self) -> Result<Vec<Tensor>> {
        let compiled = self.compiled;
        let mut slots: Vec<_> = self.inputs.iter().cloned().map(Some).collect();
        let mut args = Vec::new();
        for (n, step) in compiled.linear.steps.iter().enumerate() {
            let mut get = |i: usize| {
                if compiled.last_use[i] == n {
                    slots[i].take().unwrap()
                } else {
                    slots[i].as_ref().unwrap().clone()
                }
            };
            let buffer = match step {
                Step::Fixed(b) => b.clone(),
                Step::Copy(i, d) => Rc::new(get(*i).copy_to(*d)?),
                Step::Run(program, indices) => {
                    // The same buffer can supply multiple arguments, e.g. through
                    // views. Only release it once every argument is bound.
                    args.extend(indices.iter().map(|&i| slots[i].as_ref().unwrap().clone()));
                    let storage = compiled.reuse[n]
                        .and_then(|slot| slots[slot].take())
                        .and_then(|b| Rc::try_unwrap(b).ok());
                    let out = program.run_into(&args, storage)?;
                    args.clear();
                    for &i in indices {
                        if compiled.last_use[i] == n {
                            slots[i] = None;
                        }
                    }
                    out
                }
            };
            slots.push(Some(buffer));
        }
        Ok(compiled
            .linear
            .outputs
            .iter()
            .map(|(slot, spec)| {
                Tensor::from_buffer(
                    slots[*slot].as_ref().unwrap().clone(),
                    spec.shape.clone(),
                    spec.device,
                    spec.dtype,
                )
            })
            .collect())
    }
}

/// Capture a pure computation once, then replay it with compatible input
/// buffers. Captured weights stay fixed. Build derivatives inside capture.
///
/// ```
/// use rustygrad::{Tensor,TinyJit};
/// let x = Tensor::from([1., 2.]);
/// let jit = TinyJit::capture([&x], |[a]| Ok([a.square().sum()]))?;
/// let [out] = jit.run([&Tensor::from([3., 4.])])?;
/// assert_eq!(out.item()?, 25.);
/// # Ok::<(), rustygrad::Error>(())
/// ```
pub struct TinyJit<const N: usize, const M: usize>(Compiled);

#[cfg(any(feature = "cuda", feature = "rocm"))]
thread_local! {
    static STORES: std::cell::RefCell<Vec<Vec<Tensor>>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn record_gpu_store(write: &Tensor) {
    STORES.with_borrow_mut(|stack| {
        if let Some(writes) = stack.last_mut() {
            writes.push(write.clone());
        }
    });
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn capture_stores<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, Vec<Tensor>)> {
    // A nested capture or an early return must leave the outer trace intact.
    struct Trace;
    impl Drop for Trace {
        fn drop(&mut self) {
            STORES.with_borrow_mut(|stack| stack.pop());
        }
    }
    STORES.with_borrow_mut(|stack| stack.push(Vec::new()));
    let _trace = Trace;
    let outputs = f()?;
    Ok((
        outputs,
        STORES.with_borrow_mut(|stack| std::mem::take(stack.last_mut().unwrap())),
    ))
}

impl<const N: usize, const M: usize> TinyJit<N, M> {
    pub fn capture(
        examples: [&Tensor; N],
        f: impl FnOnce([Tensor; N]) -> Result<[Tensor; M]>,
    ) -> Result<Self> {
        Self::capture_with(examples, f, false)
    }
    pub(crate) fn capture_with(
        examples: [&Tensor; N],
        f: impl FnOnce([Tensor; N]) -> Result<[Tensor; M]>,
        symbolic: bool,
    ) -> Result<Self> {
        let inputs = std::array::from_fn(|i| examples[i].as_param(i));
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let (outputs, effects) = capture_stores(|| f(inputs))?;
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        let (outputs, effects) = (f(inputs)?, Vec::new());
        let graph = Export {
            specs: examples.into_iter().map(TensorSpec::from).collect(),
            outputs: outputs.into(),
        };
        Ok(Self(
            graph.schedule_with_effects(effects, symbolic)?.compile()?,
        ))
    }
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn gpu_functions(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.linear.steps.iter().flat_map(|step| match step {
            Step::Run(p, _) => p.gpu_functions(),
            _ => Vec::new(),
        })
    }

    pub fn run(&self, inputs: [&Tensor; N]) -> Result<[Tensor; M]> {
        Ok(Tensor::run(&self.0, &inputs)?.try_into().unwrap())
    }
}
