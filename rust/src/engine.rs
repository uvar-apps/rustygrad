//! Lower a graph to scalar instructions for one output element. A kernel can
//! include one reduction and all the elementwise and view operations feeding it.
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::tensor::{Binary, Op, Reduce, Unary, numel};
use crate::{DType, Device, Result, Tensor, dtype::Scalar};

pub(crate) enum Buffer {
    Cpu(Rc<Vec<u8>>),
    Disk(crate::storage::Disk),
    Null,
    #[cfg(feature = "webgpu")]
    WebGpu(crate::webgpu::Allocation),
    #[cfg(feature = "opencl")]
    Cl(crate::opencl::Allocation),
    #[cfg(feature = "rocm")]
    Rocm(crate::rocm::RocmBuffer),
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::CudaBuffer),
}

impl Buffer {
    pub fn read(&self) -> Result<Vec<u8>> {
        match self {
            Self::Cpu(data) => Ok(data.as_ref().clone()),
            Self::Disk(d) => d.read(),
            Self::Null => Err("NULL has no readable storage".into()),
            #[cfg(feature = "webgpu")]
            Self::WebGpu(data) => data.read(),
            #[cfg(feature = "opencl")]
            Self::Cl(data) => data.read(),
            #[cfg(feature = "rocm")]
            Self::Rocm(data) => data.read(),
            #[cfg(feature = "cuda")]
            Self::Cuda(data) => data.read(),
        }
    }

    pub(crate) fn copy_to(&self, device: Device) -> Result<Self> {
        match device {
            Device::Cpu | Device::Npy | Device::Python(_) => match self {
                Self::Cpu(data) => Ok(Self::Cpu(data.clone())),
                _ => Ok(Self::Cpu(Rc::new(self.read()?))),
            },
            Device::Disk => Ok(Self::Disk(crate::storage::Disk::temporary(&self.read()?)?)),
            Device::Null => Ok(Self::Null),
            #[cfg(feature = "webgpu")]
            Device::WebGpu => Ok(Self::WebGpu(match self {
                Self::Cpu(data) => crate::webgpu::Allocation::upload(data)?,
                _ => crate::webgpu::Allocation::upload(&self.read()?)?,
            })),
            #[cfg(feature = "opencl")]
            Device::Cl => Ok(Self::Cl(match self {
                Self::Cpu(data) => crate::opencl::Allocation::upload(data)?,
                _ => crate::opencl::Allocation::upload(&self.read()?)?,
            })),
            #[cfg(feature = "rocm")]
            Device::Rocm | Device::RocmOn(_) => Ok(Self::Rocm(match self {
                Self::Rocm(data) => data.copy_to(device.rocm_target()?)?,
                Self::Cpu(data) => crate::rocm::RocmBuffer::upload(device.rocm_target()?, data)?,
                _ => crate::rocm::RocmBuffer::upload(device.rocm_target()?, &self.read()?)?,
            })),
            #[cfg(feature = "cuda")]
            Device::Cuda | Device::CudaOn(_) => Ok(Self::Cuda(match self {
                Self::Cuda(data) => data.copy_to(device.cuda_target()?)?,
                Self::Cpu(data) => crate::cuda::CudaBuffer::upload(device.cuda_target()?, data)?,
                _ => crate::cuda::CudaBuffer::upload(device.cuda_target()?, &self.read()?)?,
            })),
        }
    }
}

impl Tensor {
    pub(crate) fn buffer(&self) -> Result<Rc<Buffer>> {
        if let Some(buffer) = self.0.buffer.get() {
            return Ok(buffer.clone());
        }
        let buffer = match self.0.op {
            _ if self.0.shards.is_some() => self.0.shards.as_ref().unwrap().gather().buffer()?,
            Op::Gather => self.0.src[0].buffer()?,
            Op::Bounded(_) | Op::Reshape | Op::Detach | Op::ContiguousBackward | Op::Bitcast => {
                self.0.src[0].buffer()?
            }
            Op::Copy => Rc::new(self.0.src[0].buffer()?.copy_to(self.device())?),
            Op::Invalid => return Err("read of an invalid tensor".into()),
            Op::Buffer | Op::Param(_) => {
                return Err("cannot read a JIT input during capture".into());
            }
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
#[derive(PartialEq, Eq)]
pub(crate) struct View<D = usize> {
    pub parent: usize,
    pub offset: D,
    pub axes: Vec<Axis<D>>,
}

#[derive(PartialEq, Eq, Clone)]
pub(crate) struct Axis<D = usize> {
    pub divisor: D,
    pub extent: D,
    pub stride: D,
    pub reverse: bool,
    pub valid: Option<(D, D)>,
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
    fn new(t: &Tensor, parent: usize, dynamic: bool) -> Self {
        let src = &t.0.src[0];
        let strides_in = strides(src.shape());
        let mut axes: Vec<Axis> = vec![];
        let mut offset = 0;
        for (i, divisor) in strides(t.shape()).into_iter().enumerate() {
            let mut valid = None;
            let stride = match &t.0.op {
                Op::Permute(order) => strides_in[order[i]],
                Op::Flip(_) => strides_in[i],
                Op::Unfold {
                    axis,
                    step,
                    dilation,
                } => {
                    if !dynamic && t.shape()[i] <= 1 {
                        continue;
                    }
                    if i == *axis {
                        strides_in[*axis] * step
                    } else if i == src.ndim() {
                        strides_in[*axis] * dilation
                    } else {
                        strides_in[i]
                    }
                }
                Op::Expand => {
                    let Some(j) = i.checked_sub(t.ndim() - src.ndim()) else {
                        continue;
                    };
                    if src.shape()[j] == 1 {
                        if !dynamic {
                            continue;
                        }
                        0
                    } else {
                        strides_in[j]
                    }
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
            let reverse = matches!(&t.0.op, Op::Flip(axes) if axes.contains(&i));
            if !dynamic && extent <= 1 {
                continue;
            }
            // Adjacent dimensions contiguous on both sides are one index.
            if !dynamic
                && let Some(last) = axes.last_mut()
                && last.reverse == reverse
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
                    reverse,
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
            if axis.reverse {
                coord = axis.extent - 1 - coord;
            }
            index += coord * axis.stride;
        }
        (index, true)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Instr {
    Load(usize, usize),
    Const(Scalar),
    Cast(usize),
    Index(usize),
    Unary(Unary, usize),
    Binary(Binary, usize, usize),
    Where(usize, usize, usize),
    Mask(usize, usize),
}

pub(crate) struct Kernel<D = usize> {
    pub dynamic: bool,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub epilogue: Option<Box<crate::cstyle::Epilogue<D>>>,
    pub views: Vec<View<D>>,
    pub code: Vec<(DType, Instr)>,
    pub dtype: DType,
    pub size: D,
    pub reduce: Option<Reduce>,
    pub count: D,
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

pub(crate) struct Program {
    executable: Executable,
    label: &'static str,
    device: Device,
}

enum Executable {
    Cpu(Kernel),
    Python(Kernel),
    EmulateMma(crate::mma::Layout),
    #[cfg(feature = "clang")]
    Clang(crate::clang::Program),
    DiskRange(usize, usize),
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    GpuRange(usize, usize),
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    GpuStore,
    Null,
    Custom(Rc<dyn crate::CustomKernel>, usize),
    #[cfg(feature = "webgpu")]
    WebGpu(crate::webgpu::Program),
    #[cfg(feature = "opencl")]
    Cl(crate::opencl::Program),
    #[cfg(feature = "rocm")]
    Rocm(crate::rocm::Program),
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::Program),
}

/// Kernel selection and fusion happen before compilation or device access.
pub(crate) enum Plan {
    Mma(crate::mma::Mma),
    #[cfg(feature = "clang")]
    CpuConv(crate::conv::plan::ConvPlan),
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    Fusion(crate::gpu::Fusion),
    Custom(Tensor),
    Disk(Tensor),
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    GpuMemory(Tensor),
    Scalar(Kernel, Device, Vec<Tensor>),
}

// A single block cannot saturate the GPU for a long reduction. Partition
// its input into contiguous ranges, then reduce the small partial tensor.
// The ordinary scheduler handles both kernels, including buffer lifetimes.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn split_reduction(t: &Tensor) -> Option<Tensor> {
    let Op::Reduce(op @ (Reduce::Sum | Reduce::Max), n) = t.0.op else {
        return None;
    };
    let size = t.numel();
    if !(1..=32).contains(&size) {
        return None;
    }
    let x = &t.0.src[0];
    let count = numel(&x.shape()[..n]);
    use crate::gpu::option;
    if option("SPLIT_REDUCEOP", 1) == 0 || count < option("REDUCEOP_SPLIT_THRESHOLD", 32768) {
        return None;
    }
    let cap = 1usize.checked_shl(option("REDUCEOP_SPLIT_SIZE", 22).try_into().ok()?)? / size;
    let parts = (count / 2048).min(1024 / size).next_power_of_two().min(cap);
    if parts < 2 {
        return None;
    }
    let width = count.div_ceil(parts);
    let pad = width.checked_mul(parts)?.checked_sub(count)?;
    // A zero-filled tail is only neutral for sums.
    if pad != 0 && matches!(op, Reduce::Max) {
        return None;
    }
    let source = x.reshape([count, size]).pad(&[(0, pad), (0, 0)]);
    let partial = source.reshape([parts, width, size]).reduce(op, &[1], false);
    Some(partial.reduce(op, &[0], false))
}

impl Plan {
    pub fn lower(t: &Tensor, symbolic: bool) -> Self {
        if t.device() == Device::Disk {
            return Self::Disk(t.clone());
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if t.device().is_native_gpu() && (matches!(t.0.op, Op::GpuStore) || t.is_gpu_view()) {
            return Self::GpuMemory(t.clone());
        }
        if matches!(t.0.op, Op::Custom(_)) {
            return Self::Custom(t.clone());
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let optimize_gpu = t.device().is_native_gpu() && crate::gpu::option("NOOPT", 0) == 0;
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if optimize_gpu && let Some(fusion) = crate::gpu::Fusion::recognize(t) {
            return Self::Fusion(fusion);
        }
        #[cfg(feature = "clang")]
        let optimize_cpu = t.device() == Device::Cpu
            && matches!(t.0.op, Op::Reduce(Reduce::Sum, 1 | 3))
            && crate::clang::use_avx512();
        #[cfg(feature = "clang")]
        if optimize_cpu
            && let Some(plan) = crate::conv::plan::ConvPlan::recognize(t)
            && plan.horizontal_stride == 1
        {
            return Self::CpuConv(plan);
        }
        let supports_mma = match t.device() {
            #[cfg(feature = "clang")]
            Device::Cpu => optimize_cpu,
            #[cfg(feature = "rocm")]
            Device::Rocm | Device::RocmOn(_) => optimize_gpu,
            #[cfg(feature = "cuda")]
            Device::Cuda | Device::CudaOn(_) => optimize_gpu,
            Device::Python(crate::PythonTarget::Sm75) => true,
            _ => false,
        };
        if supports_mma && let Some(mma) = crate::mma::Mma::recognize(t) {
            return Self::Mma(mma);
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let split = if optimize_gpu {
            split_reduction(t)
        } else {
            None
        };
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let t = split.as_ref().unwrap_or(t);
        let (kernel, inputs) = Kernel::lower(t, symbolic);
        Self::Scalar(kernel, t.device(), inputs)
    }

    pub fn inputs(&self) -> &[Tensor] {
        match self {
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::GpuMemory(t) => &t.0.src,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::Fusion(f) => &f.inputs,
            Self::Mma(mma) => &mma.inputs,
            #[cfg(feature = "clang")]
            Self::CpuConv(plan) => &plan.inputs,
            Self::Custom(t) | Self::Disk(t) => &t.0.src,
            Self::Scalar(_, _, inputs) => inputs,
        }
    }

    pub fn compile(self) -> Result<Program> {
        let (label, device) = match &self {
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::GpuMemory(t) => (
                if matches!(t.0.op, Op::GpuStore) {
                    t.device().gpu_label("cuda_store", "rocm_store")
                } else {
                    t.device().gpu_label("cuda_view", "rocm_view")
                },
                t.device(),
            ),
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::Fusion(f) => (f.label, f.inputs[0].device()),
            #[cfg(feature = "clang")]
            Self::CpuConv(_) => ("cpu_avx512_conv2d", Device::Cpu),
            Self::Scalar(k, d, _) => (
                match k.reduce {
                    Some(Reduce::Sum) => "reduce_sum",
                    Some(Reduce::Max) => "reduce_max",
                    Some(Reduce::Prod) => "reduce_prod",
                    None => "elementwise",
                },
                *d,
            ),
            Self::Mma(mma) => (
                if mma.inputs[0].device() == Device::Cpu {
                    "cpu_avx512_gemm"
                } else if mma.inputs[0].dtype() == DType::F32 {
                    "matmul_f32"
                } else {
                    "mma_m16n8k8"
                },
                mma.inputs[0].device(),
            ),
            Self::Custom(t) => ("custom", t.device()),
            Self::Disk(_) => ("disk_range", Device::Disk),
        };
        let executable = match self {
            #[cfg(feature = "clang")]
            Self::CpuConv(plan) => Executable::Clang(crate::clang::Program::conv(plan)?),
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::GpuMemory(t) => {
                if matches!(t.0.op, Op::GpuStore) {
                    Executable::GpuStore
                } else {
                    let (start, len) = crate::storage::contiguous_range(&t)?;
                    Executable::GpuRange(start, len)
                }
            }
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::Fusion(f) => match device {
                #[cfg(feature = "cuda")]
                Device::Cuda | Device::CudaOn(_) => Executable::Cuda(crate::cuda::Program::custom(
                    device.cuda_target()?,
                    f.src,
                    f.threads,
                    f.bytes,
                )?),
                #[cfg(feature = "rocm")]
                Device::Rocm | Device::RocmOn(_) => Executable::Rocm(crate::rocm::Program::custom(
                    device.rocm_target()?,
                    f.src,
                    f.threads,
                    f.bytes,
                )?),
                _ => unreachable!(),
            },
            #[cfg(feature = "rocm")]
            Self::Mma(mma) if device.is_rocm() => Executable::Rocm(crate::rocm::Program::gemm(
                device.rocm_target()?,
                mma.layout,
                mma.inputs[0].dtype(),
            )?),
            #[cfg(feature = "cuda")]
            Self::Mma(mma) if device.is_cuda() => Executable::Cuda(
                mma.layout
                    .compile(device.cuda_target()?, mma.inputs[0].dtype())?,
            ),
            #[cfg(feature = "clang")]
            Self::Mma(mma) if device == Device::Cpu => {
                Executable::Clang(crate::clang::Program::gemm(mma.layout, &mma.inputs)?)
            }
            Self::Mma(mma) => Executable::EmulateMma(mma.layout),
            Self::Disk(t) => {
                let (start, len) = crate::storage::contiguous_range(&t)?;
                Executable::DiskRange(start, len)
            }
            Self::Custom(t) => {
                let Op::Custom(kernel) = &t.0.op else {
                    unreachable!()
                };
                match t.device() {
                    Device::Null => Executable::Null,
                    Device::Disk => unreachable!(),
                    Device::Cpu | Device::Npy | Device::Python(_) => {
                        Executable::Custom(kernel.clone(), t.nbytes())
                    }
                    #[cfg(feature = "webgpu")]
                    Device::WebGpu => {
                        let (src, threads) = kernel.webgpu(&t.0.src, &t)?;
                        Executable::WebGpu(crate::webgpu::Program::custom(
                            src,
                            threads,
                            t.nbytes(),
                        )?)
                    }
                    #[cfg(feature = "opencl")]
                    Device::Cl => {
                        let (src, threads) = kernel.opencl(&t.0.src, &t)?;
                        Executable::Cl(crate::opencl::Program::compile(
                            src,
                            threads,
                            128,
                            t.nbytes(),
                        )?)
                    }
                    #[cfg(feature = "rocm")]
                    Device::Rocm | Device::RocmOn(_) => {
                        let (src, threads) = kernel.hip(&t.0.src, &t)?;
                        Executable::Rocm(crate::rocm::Program::custom(
                            device.rocm_target()?,
                            src,
                            threads,
                            t.nbytes(),
                        )?)
                    }
                    #[cfg(feature = "cuda")]
                    Device::Cuda | Device::CudaOn(_) => {
                        let (src, threads) = kernel.cuda(&t.0.src, &t)?;
                        Executable::Cuda(crate::cuda::Program::custom(
                            device.cuda_target()?,
                            src,
                            threads,
                            t.nbytes(),
                        )?)
                    }
                }
            }
            Self::Scalar(kernel, device, _inputs) => {
                match device {
                    Device::Null => Executable::Null,
                    Device::Disk => unreachable!(),
                    #[cfg(feature = "clang")]
                    Device::Cpu if std::env::var("RUSTYGRAD_CPU").as_deref() == Ok("clang") => {
                        Executable::Clang(crate::clang::Program::new(&kernel, &_inputs)?)
                    }
                    Device::Cpu | Device::Npy => Executable::Cpu(kernel),
                    Device::Python(_) => Executable::Python(kernel),
                    #[cfg(feature = "webgpu")]
                    Device::WebGpu => {
                        Executable::WebGpu(crate::webgpu::Program::new(&kernel, &_inputs)?)
                    }
                    #[cfg(feature = "opencl")]
                    Device::Cl => Executable::Cl(crate::opencl::Program::new(&kernel, &_inputs)?),
                    #[cfg(feature = "rocm")]
                    Device::Rocm | Device::RocmOn(_) => Executable::Rocm(
                        crate::rocm::Program::new(device.rocm_target()?, &kernel, &_inputs)?,
                    ),
                    #[cfg(feature = "cuda")]
                    Device::Cuda | Device::CudaOn(_) => Executable::Cuda(if kernel.dynamic {
                        crate::cuda::Program::dynamic(device.cuda_target()?, &kernel, &_inputs)?
                    } else {
                        crate::cuda::Program::new(device.cuda_target()?, &kernel, &_inputs)?
                    }),
                }
            }
        };
        #[cfg(feature = "rocm")]
        let label = match &executable {
            Executable::Rocm(p) if label == "mma_m16n8k8" => p.matrix_label(),
            _ => label,
        };
        Ok(Program {
            executable,
            label,
            device,
        })
    }
}

impl Program {
    #[cfg(feature = "rocm")]
    pub fn from_rocm(program: crate::rocm::Program, device: Device) -> Self {
        Self {
            executable: Executable::Rocm(program),
            device,
            label: "symbolic_rocm",
        }
    }
    #[cfg(feature = "cuda")]
    pub fn from_cuda(program: crate::cuda::Program, device: Device) -> Self {
        Self {
            executable: Executable::Cuda(program),
            device,
            label: "symbolic_cuda",
        }
    }

    pub fn lower(t: &Tensor) -> Result<(Self, Vec<Tensor>)> {
        let plan = Plan::lower(t, false);
        let inputs = plan.inputs().to_vec();
        Ok((plan.compile()?, inputs))
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn gpu_functions(&self) -> Vec<usize> {
        match &self.executable {
            #[cfg(feature = "rocm")]
            Executable::Rocm(p) => p.functions(),
            #[cfg(feature = "cuda")]
            Executable::Cuda(p) => p.functions(),
            _ => vec![],
        }
    }

    pub fn storage(&self) -> Option<(Device, usize)> {
        let bytes = match &self.executable {
            Executable::Null | Executable::DiskRange(..) => return None,
            Executable::EmulateMma(layout) => layout.bytes().ok()?,
            Executable::Cpu(kernel) | Executable::Python(kernel) => {
                kernel.size.checked_mul(kernel.dtype.itemsize())?
            }
            Executable::Custom(_, size) => *size,
            #[cfg(feature = "clang")]
            Executable::Clang(p) => p.bytes,
            #[cfg(feature = "webgpu")]
            Executable::WebGpu(p) => p.bytes,
            #[cfg(feature = "opencl")]
            Executable::Cl(p) => p.bytes,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Executable::GpuRange(..) | Executable::GpuStore => return None,
            #[cfg(feature = "rocm")]
            Executable::Rocm(p) => p.size,
            #[cfg(feature = "cuda")]
            Executable::Cuda(p) => p.size,
        };
        Some((self.device, bytes))
    }

    pub fn run(&self, inputs: &[Rc<Buffer>]) -> Result<Rc<Buffer>> {
        self.run_into(inputs, None)
    }

    pub fn run_into(&self, inputs: &[Rc<Buffer>], reuse: Option<Buffer>) -> Result<Rc<Buffer>> {
        if !crate::profile::enabled() {
            return self.executable.run_into(inputs, reuse);
        }
        let bytes = self.storage().map_or(0, |(_, n)| n);
        crate::profile::measure(self.device, self.label, bytes, reuse.is_some(), || {
            self.executable.run_into(inputs, reuse)
        })
    }
}

impl Executable {
    fn run_into(&self, inputs: &[Rc<Buffer>], reuse: Option<Buffer>) -> Result<Rc<Buffer>> {
        // A CPU copy to NPY may still share the underlying byte vector.
        fn cpu(reuse: Option<Buffer>, size: usize) -> Vec<u8> {
            if let Some(Buffer::Cpu(data)) = reuse
                && data.len() == size
                && let Ok(data) = Rc::try_unwrap(data)
            {
                return data;
            }
            vec![0; size]
        }
        Ok(Rc::new(match self {
            Self::Null => Buffer::Null,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::GpuRange(start, len) => match inputs[0].as_ref() {
                #[cfg(feature = "cuda")]
                Buffer::Cuda(b) => Buffer::Cuda(b.view(*start, *len)?),
                #[cfg(feature = "rocm")]
                Buffer::Rocm(b) => Buffer::Rocm(b.view(*start, *len)?),
                _ => return Err("expected GPU storage".into()),
            },
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::GpuStore => {
                match (inputs[0].as_ref(), inputs[1].as_ref()) {
                    #[cfg(feature = "cuda")]
                    (Buffer::Cuda(dst), Buffer::Cuda(src)) => dst.copy_from(src)?,
                    #[cfg(feature = "rocm")]
                    (Buffer::Rocm(dst), Buffer::Rocm(src)) => dst.copy_from(src)?,
                    _ => return Err("expected matching GPU storage".into()),
                }
                return Ok(inputs[0].clone());
            }
            Self::DiskRange(start, len) => {
                let Buffer::Disk(file) = inputs[0].as_ref() else {
                    return Err("expected disk storage".into());
                };
                Buffer::Disk(file.slice(*start, *len)?)
            }
            #[cfg(feature = "clang")]
            Self::Clang(program) => {
                Buffer::Cpu(Rc::new(program.run(inputs, cpu(reuse, program.bytes))?))
            }
            Self::EmulateMma(layout) => {
                let mut output = cpu(reuse, layout.bytes()?);
                layout.emulate(inputs, &mut output)?;
                Buffer::Cpu(Rc::new(output))
            }
            Self::Cpu(kernel) | Self::Python(kernel) => {
                let size = kernel
                    .size
                    .checked_mul(kernel.dtype.itemsize())
                    .ok_or("output too large")?;
                let mut output = cpu(reuse, size);
                if matches!(self, Self::Python(_)) {
                    kernel.interpret::<32>(inputs, &mut output);
                } else {
                    kernel.interpret::<1>(inputs, &mut output);
                }
                Buffer::Cpu(Rc::new(output))
            }
            Self::Custom(kernel, size) => {
                let bytes: Vec<_> = inputs
                    .iter()
                    .map(|b| match b.as_ref() {
                        Buffer::Cpu(v) => v.as_slice(),
                        _ => unreachable!(),
                    })
                    .collect();
                let mut output = cpu(reuse, *size);
                output.fill(0);
                kernel.cpu(&bytes, &mut output)?;
                Buffer::Cpu(Rc::new(output))
            }
            #[cfg(feature = "webgpu")]
            Self::WebGpu(program) => Buffer::WebGpu(program.run(inputs, reuse)?),
            #[cfg(feature = "opencl")]
            Self::Cl(program) => Buffer::Cl(program.run(inputs, reuse)?),
            #[cfg(feature = "rocm")]
            Self::Rocm(program) => Buffer::Rocm(program.run(inputs, reuse)?),
            #[cfg(feature = "cuda")]
            Self::Cuda(program) => Buffer::Cuda(program.run(inputs, reuse)?),
        }))
    }
}

impl Kernel {
    fn lower(t: &Tensor, dynamic: bool) -> (Self, Vec<Tensor>) {
        let (root, reduce, count) = match t.0.op {
            Op::Reduce(op, n) => {
                let x = &t.0.src[0];
                (x, Some(op), numel(&x.shape()[..n]))
            }
            Op::Contiguous => (&t.0.src[0], None, 1),
            _ => (t, None, 1),
        };
        let mut kernel = Self {
            dynamic,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            epilogue: None,
            views: vec![],
            code: vec![],
            size: t.numel(),
            dtype: t.dtype(),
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
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Op::GpuStore => ctx.load(t, index),
            Op::Buffer
            | Op::Invalid
            | Op::FromShards(_)
            | Op::Shard(..)
            | Op::Param(_)
            | Op::Custom(_)
            | Op::Contiguous
            | Op::Reduce(..)
            | Op::Copy
            | Op::Bitcast => ctx.load(t, index),
            _ if t.0.shards.is_some() || t.is_realized() || ctx.staged.contains(&t.0.id) => {
                ctx.load(t, index)
            }
            Op::Const(c) => Instr::Const(*c),
            Op::Literal(c) => Instr::Const(t.dtype().cast(*c)),
            Op::Arange => Instr::Index(index),
            Op::Cast => Instr::Cast(self.emit(&src[0], index, ctx)),
            Op::Gather | Op::Bounded(_) | Op::Reshape | Op::Detach | Op::ContiguousBackward => {
                return self.emit(&src[0], index, ctx);
            }
            Op::Pad(_) if src[0].numel() == 0 => Instr::Const(t.dtype().cast(Scalar::Int(0))),
            Op::Expand
            | Op::Permute(_)
            | Op::Shrink(_)
            | Op::Pad(_)
            | Op::Flip(_)
            | Op::Unfold { .. } => {
                let mapping = View::new(t, index, self.dynamic);
                if !self.dynamic
                    && mapping.offset == 0
                    && matches!(
                        &mapping.axes[..],
                        [Axis {
                            divisor: 1,
                            stride: 1,
                            valid: None,
                            reverse: false,
                            ..
                        }]
                    )
                    && t.numel() == src[0].numel()
                {
                    return self.emit(&src[0], index, ctx);
                }
                // Only merge statically identical coordinates. Dynamic axes
                // can coincide at a single binding and differ at another.
                let view = if !self.dynamic
                    && let Some(id) = self.views.iter().position(|v| *v == mapping)
                {
                    id + 1
                } else {
                    self.views.push(mapping);
                    self.views.len()
                };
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
        self.code.push((t.dtype(), instr));
        ctx.seen.insert(key, val);
        val
    }

    // A scalar CPU evaluates one element at a time. The PYTHON target
    // instead steps a whole warp through each instruction in lockstep.
    fn interpret<const W: usize>(&self, inputs: &[Rc<Buffer>], out: &mut [u8]) {
        let size = self.dtype.itemsize();
        let mut indices = vec![[(0, true); W]; self.views.len() + 1];
        let mut v = vec![[Scalar::Int(0); W]; self.code.len()];
        let identity = self
            .reduce
            .map_or(Scalar::Int(0), |op| op.identity(self.dtype));
        for (warp, dest) in out.chunks_mut(W * size).enumerate() {
            let active = dest.len() / size;
            let mut acc = [identity; W];
            for r in 0..self.count {
                for (lane, idx) in indices[0][..active].iter_mut().enumerate() {
                    idx.0 = r * self.size + warp * W + lane;
                }
                for (j, view) in self.views.iter().enumerate() {
                    let (parents, child) = indices.split_at_mut(j + 1);
                    for (idx, parent) in child[0][..active].iter_mut().zip(&parents[view.parent]) {
                        *idx = view.index(parent.0);
                    }
                }
                for (j, &(dt, instr)) in self.code.iter().enumerate() {
                    for lane in 0..active {
                        v[j][lane] = match instr {
                            Instr::Load(arg, idx) => match &*inputs[arg] {
                                Buffer::Cpu(data) => {
                                    dt.decode(&data[indices[idx][lane].0 * dt.itemsize()..])
                                }
                                _ => unreachable!(),
                            },
                            Instr::Const(c) => c,
                            Instr::Index(i) => Scalar::Int(indices[i][lane].0 as i128),
                            Instr::Cast(a) => dt.cast(v[a][lane]),
                            Instr::Unary(op, a) => dt.cast(eval_unary(op, v[a][lane])),
                            Instr::Binary(op, a, b) => {
                                dt.cast(eval_binary(op, v[a][lane], v[b][lane]))
                            }
                            Instr::Where(c, a, b) => {
                                if v[c][lane].truth() {
                                    v[a][lane]
                                } else {
                                    v[b][lane]
                                }
                            }
                            Instr::Mask(idx, a) => {
                                if indices[idx][lane].1 {
                                    v[a][lane]
                                } else {
                                    dt.cast(Scalar::Int(0))
                                }
                            }
                        };
                    }
                }
                for (val, &x) in acc[..active].iter_mut().zip(v.last().unwrap()) {
                    *val = match self.reduce {
                        None => x,
                        Some(op) => self.dtype.cast(eval_binary(op.binary(), *val, x)),
                    };
                }
            }
            for (x, result) in acc.iter().zip(dest.chunks_exact_mut(size)) {
                self.dtype.encode(*x, result);
            }
        }
    }
}

impl Reduce {
    pub(crate) fn binary(self) -> Binary {
        match self {
            Self::Sum => Binary::Add,
            Self::Max => Binary::Max,
            Self::Prod => Binary::Mul,
        }
    }
}

fn eval_unary(op: Unary, a: Scalar) -> Scalar {
    if let Scalar::Int(i) = a {
        return Scalar::Int(match op {
            Unary::Neg => -i,
            Unary::Trunc => i,
            _ => unreachable!(),
        });
    }
    let x = a.float();
    Scalar::Float(match op {
        Unary::Neg => -x,
        Unary::Recip => x.recip(),
        Unary::Exp2 => x.exp2(),
        Unary::Log2 => x.log2(),
        Unary::Sin => x.sin(),
        Unary::Cos => x.cos(),
        Unary::Sqrt => x.sqrt(),
        Unary::Trunc => x.trunc(),
    })
}

fn eval_binary(op: Binary, a: Scalar, b: Scalar) -> Scalar {
    use Binary::*;
    use Scalar::*;
    match (a, b) {
        (Int(x), Int(y)) => Int(match op {
            Add => x + y,
            Mul => x.wrapping_mul(y),
            Max => x.max(y),
            Less => i128::from(x < y),
            Equal => i128::from(x == y),
            And => x & y,
            Or => x | y,
            Xor => x ^ y,
            Shl => {
                if (0..64).contains(&y) {
                    x << y
                } else {
                    0
                }
            }
            Shr => x >> y.clamp(0, 64),
            TruncDiv => x.checked_div(y).unwrap_or(0),
            TruncMod => x.checked_rem(y).unwrap_or(x),
            Threefry => {
                let [lo, hi] = crate::rng::threefry(
                    [x as u32, (x >> 32) as u32],
                    [y as u32, (y >> 32) as u32],
                );
                lo as i128 | ((hi as i128) << 32)
            }
            Pow if y < 0 => {
                if x == 1 {
                    1
                } else if x == -1 {
                    1 - 2 * (y & 1)
                } else {
                    0
                }
            }
            Pow => {
                let (mut a, mut b, mut res) = (x, y, 1i128);
                while b != 0 {
                    if b & 1 != 0 {
                        res = res.wrapping_mul(a);
                    }
                    a = a.wrapping_mul(a);
                    b >>= 1;
                }
                res
            }
        }),
        (Float(x), Float(y)) => Float(match op {
            Add => x + y,
            Mul => x * y,
            Max => x.max(y),
            Less => u8::from(x < y) as f64,
            Equal => u8::from(x == y) as f64,
            Pow => x.powf(y),
            _ => unreachable!(),
        }),
        _ => unreachable!("unpromoted operands"),
    }
}
