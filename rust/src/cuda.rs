//! CUDA C rendering, NVRTC compilation and launch on device zero.
mod fusion;
pub(crate) use fusion::Fusion;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::engine::{Buffer, Kernel};
use crate::{Result, Tensor};

use crate::cstyle::{CUDA, THREADS, render};

pub(crate) fn stream() -> Result<&'static Arc<CudaStream>> {
    static STREAM: OnceLock<std::result::Result<Arc<CudaStream>, DriverError>> = OnceLock::new();
    let stream = STREAM
        .get_or_init(|| CudaContext::new(0).map(|ctx| ctx.default_stream()))
        .as_ref()
        .map_err(|e| *e)?;
    stream.context().bind_to_thread()?;
    Ok(stream)
}

pub(crate) fn upload(data: &[u8]) -> Result<CudaSlice<u8>> {
    Ok(stream()?.clone_htod(data)?)
}

fn compile(src: String) -> Result<CudaFunction> {
    static CACHE: LazyLock<Mutex<HashMap<String, CudaFunction>>> = LazyLock::new(Default::default);
    let mut cache = CACHE.lock().unwrap();
    if let Some(f) = cache.get(&src) {
        return Ok(f.clone());
    }
    let ctx = stream()?.context();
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
    cache.insert(src, f.clone());
    Ok(f)
}

pub(crate) struct Program {
    launch: Option<(CudaFunction, LaunchConfig)>,
    pub(crate) size: usize,
}

impl Program {
    pub fn custom(src: String, threads: usize, size: usize) -> Result<Self> {
        if size == 0 {
            return Ok(Self { launch: None, size });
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
            launch: Some((compile(src)?, cfg)),
            size,
        })
    }

    pub fn new(kernel: &Kernel, inputs: &[Tensor]) -> Result<Self> {
        if kernel.size == 0 {
            return Ok(Self {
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
        let func = compile(render(kernel, parallel, inputs, CUDA, false))?;
        Ok(Self {
            launch: Some((func, cfg)),
            size: kernel
                .size
                .checked_mul(kernel.dtype.itemsize())
                .ok_or("byte size overflow")?,
        })
    }

    pub fn run(&self, inputs: &[Rc<Buffer>], reuse: Option<Buffer>) -> Result<CudaSlice<u8>> {
        let stream = stream()?;
        let Some((func, cfg)) = &self.launch else {
            return Ok(stream.null()?);
        };
        // SAFETY: generated and custom kernels must initialize the full output.
        let mut out = match reuse {
            Some(Buffer::Cuda(data)) if data.len() == self.size => data,
            _ => unsafe { stream.alloc::<u8>(self.size)? },
        };
        let mut args = stream.launch_builder(func);
        args.arg(&mut out);
        for input in inputs {
            let Buffer::Cuda(data) = &**input else {
                unreachable!()
            };
            args.arg(data);
        }
        // SAFETY: generated code uses the checked shapes and buffer order.
        // Custom kernels uphold the equivalent CustomKernel contract.
        unsafe {
            args.launch(*cfg)?;
        }
        Ok(out)
    }
}
