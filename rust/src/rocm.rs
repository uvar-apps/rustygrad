//! ROCm backend for local AMD GPUs via HIP, HIPRTC and rocBLAS.
mod buffer;
mod compiler;
mod ffi;
mod gemm;
mod queue;
mod runtime;
mod search;
use crate::engine::{Buffer, Kernel as ScalarKernel};
use crate::gpu::option;
use crate::{Result, Tensor};
pub use buffer::RocmBuffer;
use compiler::compile;
pub use compiler::{Arg, Kernel, LaunchConfig, compile_freestanding, disassemble};
pub(crate) use queue::Event;
pub use queue::{Queue, Signal, Timestamp};
pub use runtime::{DeviceInfo, Renderer, Target, device_count};
use search::{Candidate, Launch};
use std::rc::Rc;

pub(crate) struct Program {
    target: Target,
    launch: Option<Launch>,
    gemm: Option<gemm::Gemm>,
    parameters: Box<[u64]>,
    pub(crate) size: usize,
}

impl Program {
    pub fn gemm(target: Target, layout: crate::mma::Layout, dtype: crate::DType) -> Result<Self> {
        use crate::mma::Layout;
        let Layout {
            m,
            n,
            k,
            batch,
            shared_rhs,
            transposed,
        } = layout;
        if dtype == crate::DType::F32
            && !transposed
            && m.is_multiple_of(64)
            && n.is_multiple_of(64)
            && k.is_multiple_of(16)
            && crate::mma::fits_u32(batch, m, n, k)
            && target.runtime()?.arch.starts_with("gfx11")
            && option("ROCM_SGEMM", 1) != 0
        {
            let src = format!(
                "constexpr unsigned M={m},N={n},K={k},SHARED_RHS={};\n{}",
                shared_rhs as usize,
                include_str!("rocm/sgemm.hip")
            );
            return Self::launch_1d(target, src, batch * m * n / 64, 64, layout.bytes()?);
        }
        // RDNA3 has a 32-lane WMMA instruction. Keep rocBLAS for tails,
        // small products and other architectures.
        let (tm, tn) = if transposed { (4, 2) } else { (2, 4) };
        if dtype == crate::DType::F16
            && target.runtime()?.arch.starts_with("gfx11")
            && m.is_multiple_of(32 * tm)
            && n.is_multiple_of(32 * tn)
            && k.is_multiple_of(32)
            && crate::mma::fits_u32(batch, m, n, k)
            && option("ROCM_WMMA", 1) != 0
        {
            let src = format!(
                "constexpr unsigned M={m},N={n},K={k},TRANSPOSED={},SHARED_RHS={},TM={tm},TN={tn},BK=32,PAD=8;\n{}",
                transposed as usize,
                shared_rhs as usize,
                include_str!("rocm/wmma.hip")
            );
            let blocks = batch * m * n / (1024 * tm * tn);
            return Self::custom(target, src, blocks * 128, layout.bytes()?);
        }
        Ok(Self {
            target,
            launch: None,
            gemm: Some(gemm::Gemm::new(target, layout, dtype)?),
            parameters: Box::default(),
            size: layout.bytes()?,
        })
    }
    pub fn matrix_label(&self) -> &'static str {
        if self.gemm.is_none() {
            "wmma_f32_16x16x16"
        } else {
            "rocblas_gemm"
        }
    }
    pub fn custom(target: Target, src: String, threads: usize, size: usize) -> Result<Self> {
        Self::launch_1d(target, src, threads, 128, size)
    }
    fn launch_1d(
        target: Target,
        src: String,
        threads: usize,
        block: u32,
        size: usize,
    ) -> Result<Self> {
        if size == 0 {
            return Ok(Self {
                target,
                gemm: None,
                launch: None,
                parameters: Box::default(),
                size,
            });
        }
        if threads == 0 {
            return Err("custom kernel needs a nonempty launch".into());
        }
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(threads)?.div_ceil(block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        Ok(Self {
            target,
            parameters: Box::default(),
            gemm: None,
            launch: Some(Launch::Fixed(Candidate(compile(target, src)?, cfg))),
            size,
        })
    }

    pub fn new(target: Target, kernel: &ScalarKernel, inputs: &[Tensor]) -> Result<Self> {
        if kernel.dynamic && kernel.size != 0 {
            return Self::dynamic(target, kernel, inputs);
        }
        if option("NOOPT", 0) == 0
            && let Some(src) = crate::cstyle::tiled_transpose(kernel, inputs)
        {
            return Self::custom(target, src, kernel.size / 8, kernel.size * 4);
        }
        Self::fixed(target, kernel, inputs)
    }
    fn fixed(target: Target, kernel: &ScalarKernel, inputs: &[Tensor]) -> Result<Self> {
        if kernel.size == 0 {
            return Ok(Self {
                target,
                gemm: None,
                launch: None,
                parameters: Box::default(),
                size: 0,
            });
        }
        Ok(Self {
            target,
            parameters: Box::default(),
            gemm: None,
            launch: Some(Launch::scalar(target, kernel, inputs)?),
            size: kernel
                .size
                .checked_mul(kernel.dtype.itemsize())
                .ok_or("byte size overflow")?,
        })
    }

    pub fn dynamic(target: Target, kernel: &ScalarKernel, inputs: &[Tensor]) -> Result<Self> {
        if kernel.size == 0 {
            return Self::fixed(target, kernel, inputs);
        }
        let parallel = kernel.reduce.is_some() && option("NOOPT", 0) == 0 && kernel.size <= 4096;
        let (src, parameters) = crate::cstyle::render_dynamic(kernel, parallel, inputs);
        // The portable HIP kernel parameter budget is 4 KiB. Large graphs
        // still have a legal shape-specialized lowering.
        if 1 + inputs.len() + parameters.len() > 512 {
            return Self::fixed(target, kernel, inputs);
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
            gemm: None,
            launch: Some(Launch::Fixed(Candidate(compile(target, src)?, cfg))),
            parameters: parameters.into_boxed_slice(),
            size: kernel
                .size
                .checked_mul(kernel.dtype.itemsize())
                .ok_or("byte size overflow")?,
        })
    }

    pub fn functions(&self) -> Vec<usize> {
        let id = |c: &Candidate| c.0.handle() as usize;
        match &self.launch {
            Some(Launch::Fixed(c)) => vec![id(c)],
            Some(Launch::Search { choices, .. }) => choices.iter().map(id).collect(),
            None => vec![],
        }
    }

    pub fn run(&self, inputs: &[Rc<Buffer>], reuse: Option<Buffer>) -> Result<RocmBuffer> {
        if self.size == 0 {
            return RocmBuffer::zeros(self.target, 0);
        };
        // Offset views can satisfy scalar alignment yet break vector loads,
        // including after a size-changing bitcast. Stage just those inputs.
        if inputs
            .iter()
            .any(|v| matches!(v.as_ref(),Buffer::Rocm(b) if b.device_ptr()%16!=0))
        {
            let aligned = inputs
                .iter()
                .map(|v| match v.as_ref() {
                    Buffer::Rocm(b) if b.device_ptr() % 16 != 0 => {
                        Ok(Rc::new(Buffer::Rocm(b.copy_to(self.target)?)))
                    }
                    _ => Ok(v.clone()),
                })
                .collect::<Result<Vec<_>>>()?;
            return self.run(&aligned, reuse);
        }
        // SAFETY: generated and custom kernels must initialize the full output.
        let out = match reuse {
            Some(Buffer::Rocm(data)) if data.reusable(self.target, self.size) => data,
            _ => RocmBuffer::uninit(self.target, self.size)?,
        };
        let mut args = Vec::with_capacity(1 + inputs.len() + self.parameters.len());
        args.push(out.device_ptr());
        for input in inputs {
            let Buffer::Rocm(b) = input.as_ref() else {
                return Err("expected ROCm buffer".into());
            };
            if b.target().ordinal != self.target.ordinal {
                return Err("cross-device HIP kernel argument".into());
            }
            args.push(b.device_ptr());
        }
        if let Some(gemm) = &self.gemm {
            gemm.run(&args)?;
        } else if let Some(launch) = &self.launch {
            args.extend_from_slice(&self.parameters);
            launch.issue(self.target, |Candidate(func, cfg)| {
                // SAFETY: generated code uses the checked shapes and buffer order.
                // Custom kernels uphold the equivalent CustomKernel contract.
                unsafe { func.issue(*cfg, &args) }
            })?;
        } else {
            return Err("missing HIP dispatch".into());
        }
        Ok(out)
    }
}

/// One compiled function with an argument layout independent of all bindings.
pub(crate) struct SymbolicProgram {
    target: Target,
    function: Kernel,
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
            return Err("symbolic kernel exceeds HIP argument budget".into());
        }
        Ok(Self {
            target,
            function: compile(target, source)?,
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
            gemm: None,
            launch: (n != 0).then(|| Launch::Fixed(Candidate(self.function.clone(), cfg))),
            parameters,
            size: (n as usize)
                .checked_mul(self.itemsize)
                .ok_or("symbolic size overflow")?,
        })
    }
}
