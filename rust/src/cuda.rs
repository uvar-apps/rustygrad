//! CUDA C rendering, NVRTC compilation and launch on indexed devices.
mod buffer;
pub use buffer::CudaBuffer;
mod queue;
mod runtime;
pub use queue::{Queue, Signal, Timestamp};
pub use runtime::{DeviceInfo, Renderer, Target, device_count};
mod fusion;
pub(crate) use fusion::Fusion;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{LazyLock, Mutex};

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::engine::{Buffer, Kernel};
use crate::{Result, Tensor};

use crate::cstyle::{CUDA, THREADS, render};

fn compile(target: Target, src: String) -> Result<CudaFunction> {
    static CACHE: LazyLock<Mutex<HashMap<(Target, String), CudaFunction>>> =
        LazyLock::new(Default::default);
    let mut cache = CACHE.lock().unwrap();
    let key = (target, src);
    if let Some(f) = cache.get(&key) {
        return Ok(f.clone());
    }
    let src = &key.1;
    let ctx = target.compute()?.context();
    let (major, minor) = ctx.compute_capability()?;
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
        ..Default::default()
    };
    if std::env::var("DEBUG")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
        >= 4
    {
        eprintln!("{src}");
    }
    let ptx = compile_ptx_with_opts(&src, opts)?;
    let f = ctx.load_module(ptx)?.load_function("run")?;
    // Bound module residency for programs that continually change shapes.
    if cache.len() >= 256 {
        cache.clear();
    }
    cache.insert(key, f.clone());
    Ok(f)
}

pub(crate) struct Program {
    target: Target,
    launch: Option<(CudaFunction, LaunchConfig)>,
    pub(crate) size: usize,
}

impl Program {
    pub fn custom(target: Target, src: String, threads: usize, size: usize) -> Result<Self> {
        if size == 0 {
            return Ok(Self {
                target,
                launch: None,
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
            launch: Some((compile(target, src)?, cfg)),
            size,
        })
    }

    pub fn new(target: Target, kernel: &Kernel, inputs: &[Tensor]) -> Result<Self> {
        if kernel.size == 0 {
            return Ok(Self {
                target,
                launch: None,
                size: 0,
            });
        }
        let n = u32::try_from(kernel.size)?;
        let parallel = kernel.count >= 128 && n <= 4096;
        let cfg = LaunchConfig {
            grid_dim: (if parallel { n } else { n.div_ceil(THREADS) }, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = compile(target, render(kernel, parallel, inputs, CUDA, false))?;
        Ok(Self {
            target,
            launch: Some((func, cfg)),
            size: kernel
                .size
                .checked_mul(kernel.dtype.itemsize())
                .ok_or("byte size overflow")?,
        })
    }

    pub fn run(&self, inputs: &[Rc<Buffer>], reuse: Option<Buffer>) -> Result<CudaBuffer> {
        let stream = self.target.compute()?;
        let Some((func, cfg)) = &self.launch else {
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
        // SAFETY: generated code uses the checked shapes and buffer order.
        // Custom kernels uphold the equivalent CustomKernel contract.
        unsafe {
            args.launch(*cfg)?;
        }
        Ok(out)
    }
}
