//! Capture and replay fixed-shape kernel schedules without rebuilding the graph.
use std::{collections::HashMap, rc::Rc};

use crate::{
    DType, Device, Result, Tensor,
    engine::{Buffer, Program},
    tensor::Op,
};

type Spec = (Vec<usize>, Device, DType);

enum Step {
    Fixed(Rc<Buffer>),
    Copy(usize, Device),
    Run(Program, Vec<usize>),
}

struct Capture {
    slots: HashMap<usize, usize>,
    steps: Vec<Step>,
    inputs: usize,
}

impl Capture {
    fn slot(&mut self, t: &Tensor) -> Result<usize> {
        if let Some(&slot) = self.slots.get(&t.0.id) {
            return Ok(slot);
        }
        let step = match &t.0.op {
            _ if t.is_realized() => Step::Fixed(t.buffer()?),
            Op::Buffer => return Err("unbound JIT input".into()),
            Op::Reshape | Op::Detach | Op::ContiguousBackward | Op::Bitcast => {
                return self.slot(&t.0.src[0]);
            }
            Op::Copy => Step::Copy(self.slot(&t.0.src[0])?, t.device()),
            _ => {
                let (program, args) = Program::lower(t)?;
                let inputs = args
                    .iter()
                    .map(|arg| self.slot(arg))
                    .collect::<Result<_>>()?;
                Step::Run(program, inputs)
            }
        };
        let slot = self.inputs + self.steps.len();
        self.steps.push(step);
        self.slots.insert(t.0.id, slot);
        Ok(slot)
    }
}

/// A compiled, pure computation with N inputs and M outputs. Capture runs
/// the Rust closure once with symbolic inputs. Captured weights stay fixed.
/// Outputs are new leaves. To replay derivatives, build them inside capture.
///
/// ```
/// use rustygrad::{Tensor, TinyJit};
/// let x = Tensor::from([1., 2.]);
/// let jit = TinyJit::capture([&x], |[a]| Ok([a.square().sum()]))?;
/// let [out] = jit.run([&Tensor::from([3., 4.])])?;
/// assert_eq!(out.item()?, 25.);
/// # Ok::<(), rustygrad::Error>(())
/// ```
pub struct TinyJit<const N: usize, const M: usize> {
    specs: [Spec; N],
    steps: Vec<Step>,
    outputs: [(usize, Spec); M],
}

impl<const N: usize, const M: usize> TinyJit<N, M> {
    pub fn capture(
        examples: [&Tensor; N],
        f: impl FnOnce([Tensor; N]) -> Result<[Tensor; M]>,
    ) -> Result<Self> {
        let inputs = examples.map(Tensor::placeholder);
        let mut capture = Capture {
            slots: inputs
                .iter()
                .enumerate()
                .map(|(i, t)| (t.0.id, i))
                .collect(),
            steps: Vec::new(),
            inputs: N,
        };
        let result = f(inputs)?;
        let mut outputs = Vec::with_capacity(M);
        for t in result {
            outputs.push((
                capture.slot(&t)?,
                (t.shape().to_vec(), t.device(), t.dtype()),
            ));
        }
        Ok(Self {
            specs: examples.map(|t| (t.shape().to_vec(), t.device(), t.dtype())),
            steps: capture.steps,
            outputs: outputs.try_into().unwrap(),
        })
    }

    pub fn run(&self, inputs: [&Tensor; N]) -> Result<[Tensor; M]> {
        let mut slots = Vec::with_capacity(N + self.steps.len());
        for (t, (shape, device, dtype)) in inputs.into_iter().zip(&self.specs) {
            if t.shape() != shape || t.device() != *device || t.dtype() != *dtype {
                return Err(
                    format!("JIT expected {dtype:?} {shape:?} on {device:?}, got {t:?}").into(),
                );
            }
            slots.push(t.buffer()?);
        }
        let mut args = Vec::new();
        for step in &self.steps {
            let buffer = match step {
                Step::Fixed(b) => b.clone(),
                Step::Copy(i, device) => Rc::new(slots[*i].copy_to(*device)?),
                Step::Run(program, indices) => {
                    args.clear();
                    args.extend(indices.iter().map(|&i| slots[i].clone()));
                    program.run(&args)?
                }
            };
            slots.push(buffer);
        }
        Ok(self
            .outputs
            .each_ref()
            .map(|(slot, (shape, device, dtype))| {
                Tensor::from_buffer(slots[*slot].clone(), shape.clone(), *device, *dtype)
            }))
    }
}
