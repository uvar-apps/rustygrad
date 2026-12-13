//! Measure generated scalar kernels with the actual inputs on the target GPU.
//! Never probe user kernels, stores or transfers, which may have side effects.
use super::{LaunchConfig, Renderer, Source, Target, compile, ptx};
use crate::{
    Result, Tensor,
    cstyle::{CUDA, THREADS, render},
    engine::Kernel,
};
use cudarc::driver::{CudaFunction, CudaStream, sys::CUevent_flags::CU_EVENT_DEFAULT};
use std::sync::Arc;

use crate::gpu::option;

pub(super) struct Candidate(pub CudaFunction, pub LaunchConfig);
pub(super) type Launch = crate::gpu::Launch<Candidate>;
impl Launch {
    pub fn scalar(target: Target, kernel: &Kernel, inputs: &[Tensor]) -> Result<Self> {
        let n = u32::try_from(kernel.size)?;
        let optimize = option("NOOPT", 0) == 0;
        let parallel = optimize && kernel.count >= 128 && n <= 4096;
        let width = if optimize { option("BEAM", 0) } else { 0 };
        let candidate = |parallel: bool, threads: u32| -> Result<Candidate> {
            let generated = if target.renderer == Renderer::Ptx && kernel.epilogue.is_none() {
                ptx::render(kernel, parallel, inputs.len(), threads)
            } else {
                None
            };
            let src = generated
                .map(Source::Ptx)
                .unwrap_or_else(|| Source::Cuda(render(kernel, parallel, inputs, CUDA, false)));
            let cfg = LaunchConfig {
                grid_dim: (if parallel { n } else { n.div_ceil(threads) }, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            Ok(Candidate(compile(target, src)?, cfg))
        };
        let vector = |lanes: u32| -> Result<Option<Candidate>> {
            if !optimize || target.renderer == Renderer::Ptx {
                return Ok(None);
            }
            let Some(src) = crate::cstyle::vectorized(kernel, inputs, lanes as usize) else {
                return Ok(None);
            };
            let cfg = LaunchConfig {
                grid_dim: ((n / lanes).div_ceil(THREADS), 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            Ok(Some(Candidate(compile(target, Source::Cuda(src))?, cfg)))
        };
        Self::choose(kernel, parallel, width, candidate, vector)
    }

    pub fn issue(
        &self,
        stream: &Arc<CudaStream>,
        run: impl Fn(&Candidate) -> Result<()>,
    ) -> Result<()> {
        self.submit(
            "CUDA",
            run,
            || Ok(stream.record_event(Some(CU_EVENT_DEFAULT))?),
            |start, end| Ok(start.elapsed_ms(end)?),
            |c| format!("{:?}", c.1),
        )
    }
}
