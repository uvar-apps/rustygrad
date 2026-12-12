//! Lower a graph to scalar instructions for one output element. A kernel can
//! include one reduction and all the elementwise and view operations feeding it.
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::tensor::{Binary, Op, Reduce, Unary, numel};
use crate::{Device, Result, Tensor};

pub(crate) enum Buffer {
    Cpu(Vec<f32>),
    #[cfg(feature = "cuda")]
    Cuda(cudarc::driver::CudaSlice<f32>),
}

impl Buffer {
    pub fn read(&self) -> Result<Vec<f32>> {
        match self {
            Self::Cpu(data) => Ok(data.clone()),
            #[cfg(feature = "cuda")]
            Self::Cuda(data) => Ok(data.stream().clone_dtoh(data)?),
        }
    }

    pub(crate) fn copy_to(&self, device: Device) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Cpu(self.read()?)),
            #[cfg(feature = "cuda")]
            Device::Cuda => {
                let Self::Cpu(data) = self else {
                    unreachable!()
                };
                Ok(Self::Cuda(crate::cuda::upload(data)?))
            }
        }
    }
}

impl Tensor {
    pub(crate) fn buffer(&self) -> Result<Rc<Buffer>> {
        if let Some(buffer) = self.0.buffer.get() {
            return Ok(buffer.clone());
        }
        let buffer = match self.0.op {
            Op::Reshape | Op::Detach => self.0.src[0].buffer()?,
            Op::Copy => Rc::new(self.0.src[0].buffer()?.copy_to(self.device())?),
            Op::Buffer => return Err("cannot read a JIT input during capture".into()),
            _ => {
                let (program, inputs) = Program::lower(self)?;
                let args = inputs
                    .iter()
                    .map(Tensor::buffer)
                    .collect::<Result<Vec<_>>>()?;
                program.run(&args)?
            }
        };
        Ok(self.0.buffer.get_or_init(|| buffer).clone())
    }
}

// A view maps a flat index in the output to an index in its source. Index
// zero always denotes the kernel's iteration variable, including reduction axes.
pub(crate) struct View {
    pub parent: usize,
    pub offset: usize,
    pub axes: Vec<Axis>,
}

pub(crate) struct Axis {
    pub divisor: usize,
    pub extent: usize,
    pub stride: usize,
    pub valid: Option<(usize, usize)>,
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut stride = 1;
    let mut out = vec![0; shape.len()];
    for (i, &s) in shape.iter().enumerate().rev() {
        out[i] = stride;
        stride *= s;
    }
    out
}

impl View {
    fn new(t: &Tensor, parent: usize) -> Self {
        let src = &t.0.src[0];
        let strides_in = strides(src.shape());
        let mut axes: Vec<Axis> = vec![];
        let mut offset = 0;
        for (i, divisor) in strides(t.shape()).into_iter().enumerate() {
            let mut valid = None;
            let stride = match &t.0.op {
                Op::Permute(order) => strides_in[order[i]],
                Op::Expand => {
                    let Some(j) = i.checked_sub(t.ndim() - src.ndim()) else {
                        continue;
                    };
                    if src.shape()[j] == 1 {
                        continue;
                    }
                    strides_in[j]
                }
                Op::Shrink(bounds) => {
                    offset += bounds[i].0 * strides_in[i];
                    strides_in[i]
                }
                Op::Pad(padding) => {
                    if padding[i] != (0, 0) {
                        let left = padding[i].0;
                        valid = Some((left, left + src.shape()[i]));
                    }
                    strides_in[i]
                }
                _ => unreachable!(),
            };
            let extent = t.shape()[i];
            if extent <= 1 {
                continue;
            }
            // Adjacent dimensions contiguous on both sides are one index.
            if let Some(last) = axes.last_mut()
                && last.valid.is_none()
                && valid.is_none()
                && last.divisor == divisor * extent
                && last.stride == stride * extent
            {
                last.divisor = divisor;
                last.extent *= extent;
                last.stride = stride;
            } else {
                axes.push(Axis {
                    divisor,
                    extent,
                    stride,
                    valid,
                });
            }
        }
        Self {
            parent,
            offset,
            axes,
        }
    }

    fn index(&self, i: usize) -> (usize, bool) {
        let mut index = self.offset;
        for axis in &self.axes {
            let mut coord = i / axis.divisor % axis.extent;
            if let Some((lo, hi)) = axis.valid {
                if !(lo..hi).contains(&coord) {
                    return (0, false);
                }
                coord -= lo;
            }
            index += coord * axis.stride;
        }
        (index, true)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Instr {
    Load(usize, usize),
    Const(f32),
    Unary(Unary, usize),
    Binary(Binary, usize, usize),
    Where(usize, usize, usize),
    Mask(usize, usize),
}

pub(crate) struct Kernel {
    pub views: Vec<View>,
    pub code: Vec<Instr>,
    pub size: usize,
    pub reduce: Option<Reduce>,
    pub count: usize,
}

#[derive(Default)]
struct Lowering {
    inputs: Vec<Tensor>,
    staged: HashSet<usize>,
    seen: HashMap<(usize, usize), usize>,
}

impl Lowering {
    fn load(&mut self, t: &Tensor, index: usize) -> Instr {
        let slot = self
            .inputs
            .iter()
            .position(|b| b.0.id == t.0.id)
            .unwrap_or_else(|| {
                self.inputs.push(t.clone());
                self.inputs.len() - 1
            });
        Instr::Load(slot, index)
    }
}

pub(crate) enum Program {
    Cpu(Kernel),
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::Program),
}

impl Program {
    pub fn lower(t: &Tensor) -> Result<(Self, Vec<Tensor>)> {
        let (kernel, inputs) = Kernel::lower(t);
        let program = match t.device() {
            Device::Cpu => Self::Cpu(kernel),
            #[cfg(feature = "cuda")]
            Device::Cuda => Self::Cuda(crate::cuda::Program::new(&kernel, inputs.len())?),
        };
        Ok((program, inputs))
    }

    pub fn run(&self, inputs: &[Rc<Buffer>]) -> Result<Rc<Buffer>> {
        Ok(Rc::new(match self {
            Self::Cpu(kernel) => Buffer::Cpu(kernel.run_cpu(inputs)),
            #[cfg(feature = "cuda")]
            Self::Cuda(program) => Buffer::Cuda(program.run(inputs)?),
        }))
    }
}

impl Kernel {
    fn lower(t: &Tensor) -> (Self, Vec<Tensor>) {
        let (root, reduce, count) = match t.0.op {
            Op::Reduce(op, n) => {
                let x = &t.0.src[0];
                (x, Some(op), numel(&x.shape()[..n]))
            }
            _ => (t, None, 1),
        };
        let mut kernel = Self {
            views: vec![],
            code: vec![],
            size: t.numel(),
            reduce,
            count,
        };
        // Empty reductions only need the identity, and never read their source.
        let mut ctx = Lowering::default();
        if kernel.size != 0 && count != 0 {
            kernel.emit(root, 0, &mut ctx);
        }
        (kernel, ctx.inputs)
    }

    fn emit(&mut self, t: &Tensor, index: usize, ctx: &mut Lowering) -> usize {
        let key = (t.0.id, index);
        if let Some(&val) = ctx.seen.get(&key) {
            return val;
        }
        let src = &t.0.src;
        let instr = match &t.0.op {
            // Reductions and copies are boundaries between kernels.
            Op::Buffer | Op::Reduce(..) | Op::Copy => ctx.load(t, index),
            _ if t.is_realized() || ctx.staged.contains(&t.0.id) => ctx.load(t, index),
            Op::Const(c) => Instr::Const(*c),
            Op::Reshape | Op::Detach => return self.emit(&src[0], index, ctx),
            Op::Pad(_) if src[0].numel() == 0 => Instr::Const(0.),
            Op::Expand | Op::Permute(_) | Op::Shrink(_) | Op::Pad(_) => {
                let mapping = View::new(t, index);
                if mapping.offset == 0
                    && matches!(
                        &mapping.axes[..],
                        [Axis {
                            divisor: 1,
                            stride: 1,
                            valid: None,
                            ..
                        }]
                    )
                    && t.numel() == src[0].numel()
                {
                    return self.emit(&src[0], index, ctx);
                }
                self.views.push(mapping);
                let view = self.views.len();
                // Compute an expression once before broadcasting it across
                // a contraction. Keep the view itself fused into the consumer.
                if matches!(t.0.op, Op::Expand) && t.numel() > src[0].numel() {
                    let mut base = &src[0];
                    while matches!(base.0.op, Op::Reshape | Op::Permute(_)) && !base.is_realized() {
                        base = &base.0.src[0];
                    }
                    if matches!(base.0.op, Op::Where | Op::Binary(_)) {
                        ctx.staged.insert(base.0.id);
                    }
                }
                let val = self.emit(&src[0], view, ctx);
                if !matches!(t.0.op, Op::Pad(_)) {
                    ctx.seen.insert(key, val);
                    return val;
                }
                Instr::Mask(view, val)
            }
            Op::Unary(op) => Instr::Unary(*op, self.emit(&src[0], index, ctx)),
            Op::Binary(op) => Instr::Binary(
                *op,
                self.emit(&src[0], index, ctx),
                self.emit(&src[1], index, ctx),
            ),
            Op::Where => Instr::Where(
                self.emit(&src[0], index, ctx),
                self.emit(&src[1], index, ctx),
                self.emit(&src[2], index, ctx),
            ),
        };
        let val = self.code.len();
        self.code.push(instr);
        ctx.seen.insert(key, val);
        val
    }

    fn run_cpu(&self, inputs: &[Rc<Buffer>]) -> Vec<f32> {
        let mut out = vec![self.reduce.map_or(0., Reduce::identity); self.size];
        let mut indices = vec![(0, true); self.views.len() + 1];
        let mut v = vec![0.; self.code.len()];
        for (gid, result) in out.iter_mut().enumerate() {
            for r in 0..self.count {
                indices[0].0 = r * self.size + gid;
                for (j, view) in self.views.iter().enumerate() {
                    indices[j + 1] = view.index(indices[view.parent].0);
                }
                for (j, &instr) in self.code.iter().enumerate() {
                    v[j] = match instr {
                        Instr::Load(arg, idx) => match &*inputs[arg] {
                            Buffer::Cpu(data) => data[indices[idx].0],
                            #[cfg(feature = "cuda")]
                            Buffer::Cuda(_) => unreachable!(),
                        },
                        Instr::Const(c) => c,
                        Instr::Unary(op, a) => match op {
                            Unary::Neg => -v[a],
                            Unary::Recip => v[a].recip(),
                            Unary::Exp2 => v[a].exp2(),
                            Unary::Log2 => v[a].log2(),
                            Unary::Sin => v[a].sin(),
                            Unary::Sqrt => v[a].sqrt(),
                        },
                        Instr::Binary(op, a, b) => match op {
                            Binary::Add => v[a] + v[b],
                            Binary::Mul => v[a] * v[b],
                            Binary::Max => v[a].max(v[b]),
                            Binary::Less => (v[a] < v[b]) as u8 as f32,
                            Binary::Equal => (v[a] == v[b]) as u8 as f32,
                        },
                        Instr::Where(c, a, b) => {
                            if v[c] != 0. {
                                v[a]
                            } else {
                                v[b]
                            }
                        }
                        Instr::Mask(idx, a) => {
                            if indices[idx].1 {
                                v[a]
                            } else {
                                0.
                            }
                        }
                    };
                }
                let x = *v.last().unwrap();
                *result = match self.reduce {
                    None => x,
                    Some(Reduce::Sum) => *result + x,
                    Some(Reduce::Max) => result.max(x),
                    Some(Reduce::Prod) => *result * x,
                };
            }
        }
        out
    }
}
