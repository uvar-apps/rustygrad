//! CUDA C rendering, NVRTC compilation and launch on indexed devices.
mod buffer;
mod cache;
mod store;
pub use buffer::CudaBuffer;
mod queue;
mod runtime;
pub use queue::{Queue, Signal, Timestamp};
pub use runtime::{DeviceInfo, Renderer, Target, device_count};
mod fusion;
pub(crate) use fusion::Fusion;
mod compiler;
mod ptx;
mod search;
pub use compiler::{Arg, Kernel, assemble_ptx, disassemble};
use compiler::{Source, compile};
pub use cudarc::driver::LaunchConfig;
pub(crate) use search::option;
use search::{Candidate, Launch};
use std::rc::Rc;

use cudarc::driver::PushKernelArg;

use crate::engine::{Buffer, Kernel as ScalarKernel};
use crate::{Result, Tensor};

pub(crate) struct Program {
    target: Target,
    launch: Option<Launch>,
    parameters: Box<[u64]>,
    pub(crate) size: usize,
}

impl Program {
    pub fn custom(target: Target, src: String, threads: usize, size: usize) -> Result<Self> {
        if size == 0 {
            return Ok(Self {
                target,
                launch: None,
                parameters: Box::default(),
                size,
            });
        }
        if threads == 0 {
            return Err("custom kernel needs a nonempty launch".into());
        }
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(threads)?.div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        Ok(Self {
            target,
            parameters: Box::default(),
            launch: Some(Launch::Fixed(Candidate(
                compile(target, Source::Cuda(src))?,
                cfg,
            ))),
            size,
        })
    }

    pub fn new(target: Target, kernel: &ScalarKernel, inputs: &[Tensor]) -> Result<Self> {
        if kernel.size == 0 {
            return Ok(Self {
                target,
                launch: None,
                parameters: Box::default(),
                size: 0,
            });
        }
        Ok(Self {
            target,
            parameters: Box::default(),
            launch: Some(Launch::scalar(target, kernel, inputs)?),
            size: kernel
                .size
                .checked_mul(kernel.dtype.itemsize())
                .ok_or("byte size overflow")?,
        })
    }

    pub fn dynamic(target: Target, kernel: &ScalarKernel, inputs: &[Tensor]) -> Result<Self> {
        if kernel.size == 0 {
            return Self::new(target, kernel, inputs);
        }
        let parallel = kernel.reduce.is_some() && option("NOOPT", 0) == 0 && kernel.size <= 4096;
        let (src, parameters) = crate::cstyle::render_dynamic(kernel, parallel, inputs);
        // The portable CUDA kernel parameter budget is 4 KiB. Large graphs
        // still have a legal shape-specialized lowering.
        if 1 + inputs.len() + parameters.len() > 512 {
            return Self::new(target, kernel, inputs);
        }
        let n = u32::try_from(kernel.size)?;
        let threads = if parallel {
            128
        } else {
            crate::cstyle::THREADS
        };
        let cfg = LaunchConfig {
            grid_dim: (if parallel { n } else { n.div_ceil(threads) }, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        Ok(Self {
            target,
            launch: Some(Launch::Fixed(Candidate(
                compile(target, Source::Cuda(src))?,
                cfg,
            ))),
            parameters: parameters.into_boxed_slice(),
            size: kernel
                .size
                .checked_mul(kernel.dtype.itemsize())
                .ok_or("byte size overflow")?,
        })
    }

    pub fn functions(&self) -> Vec<usize> {
        let id = |c: &Candidate| c.0.cu_function() as usize;
        match &self.launch {
            Some(Launch::Fixed(c)) => vec![id(c)],
            Some(Launch::Search { choices, .. }) => choices.iter().map(id).collect(),
            None => vec![],
        }
    }

    pub fn run(&self, inputs: &[Rc<Buffer>], reuse: Option<Buffer>) -> Result<CudaBuffer> {
        let stream = self.target.compute()?;
        let Some(launch) = &self.launch else {
            return CudaBuffer::zeros(self.target, 0);
        };
        // Offset views can satisfy scalar alignment yet break vector loads,
        // including after a size-changing bitcast. Stage just those inputs.
        if inputs
            .iter()
            .any(|v| matches!(v.as_ref(),Buffer::Cuda(b) if b.ptr%16!=0))
        {
            let aligned = inputs
                .iter()
                .map(|v| match v.as_ref() {
                    Buffer::Cuda(b) if b.ptr % 16 != 0 => {
                        Ok(Rc::new(Buffer::Cuda(b.copy_to(self.target)?)))
                    }
                    _ => Ok(v.clone()),
                })
                .collect::<Result<Vec<_>>>()?;
            return self.run(&aligned, reuse);
        }
        // SAFETY: generated and custom kernels must initialize the full output.
        let out = match reuse {
            Some(Buffer::Cuda(data)) if data.reusable(self.target, self.size) => data,
            _ => CudaBuffer::uninit(self.target, self.size)?,
        };
        launch.issue(stream, |Candidate(func, cfg)| {
            let mut args = stream.launch_builder(func);
            args.arg(&out.ptr);
            for input in inputs {
                let Buffer::Cuda(data) = &**input else {
                    unreachable!()
                };
                if data.target().ordinal != self.target.ordinal {
                    return Err("cross-device CUDA kernel argument".into());
                }
                args.arg(&data.ptr);
            }
            for p in &self.parameters {
                args.arg(p);
            }
            // SAFETY: generated code uses the checked shapes and buffer order.
            // Custom kernels uphold the equivalent CustomKernel contract.
            unsafe {
                args.launch(*cfg)?;
            }
            Ok(())
        })?;
        Ok(out)
    }
}

/// One compiled function with an argument layout independent of all bindings.
pub(crate) struct SymbolicProgram {
    target: Target,
    function: cudarc::driver::CudaFunction,
    params: Vec<crate::Dim>,
    size: crate::Dim,
    itemsize: usize,
    parallel: bool,
}
impl SymbolicProgram {
    pub fn compile(
        target: Target,
        k: &ScalarKernel<crate::Dim>,
        inputs: &[crate::DType],
    ) -> Result<Self> {
        let parallel = k.reduce.is_some() && option("NOOPT", 0) == 0 && k.size.maximum()? <= 4096;
        let (source, params) = crate::cstyle::render_symbolic(k, parallel, inputs);
        if 1 + inputs.len() + params.len() > 512 {
            return Err("symbolic kernel exceeds CUDA argument budget".into());
        }
        Ok(Self {
            target,
            function: compile(target, Source::Cuda(source))?,
            params,
            size: k.size.clone(),
            itemsize: k.dtype.itemsize(),
            parallel,
        })
    }
    pub fn bind(&self, b: &crate::Bindings) -> Result<Program> {
        let n = u32::try_from(self.size.resolve(b)?)?;
        let threads = if self.parallel {
            128
        } else {
            crate::cstyle::THREADS
        };
        let grid = if self.parallel {
            n
        } else {
            n.div_ceil(threads)
        };
        if grid > i32::MAX as u32 {
            return Err("symbolic grid overflow".into());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let parameters = self
            .params
            .iter()
            .map(|d| Ok(d.resolve(b)? as u64))
            .collect::<Result<_>>()?;
        Ok(Program {
            target: self.target,
            launch: (n != 0).then(|| Launch::Fixed(Candidate(self.function.clone(), cfg))),
            parameters,
            size: (n as usize)
                .checked_mul(self.itemsize)
                .ok_or("symbolic size overflow")?,
        })
    }
}
