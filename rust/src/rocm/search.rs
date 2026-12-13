//! Measure generated scalar kernels with the actual inputs on the target GPU.
//! Never probe user kernels, stores or transfers, which may have side effects.
use super::{Event, Kernel as HipKernel, LaunchConfig, Queue, Target, compiler::compile};
use crate::{
    Result, Tensor,
    cstyle::{CUDA, THREADS, render},
    engine::Kernel,
};

use crate::gpu::option;

pub(super) struct Candidate(pub HipKernel, pub LaunchConfig);
pub(super) type Launch = crate::gpu::Launch<Candidate>;
impl Launch {
    pub fn scalar(target: Target, kernel: &Kernel, inputs: &[Tensor]) -> Result<Self> {
        let n = u32::try_from(kernel.size)?;
        let optimize = option("NOOPT", 0) == 0;
        let parallel = optimize && kernel.count >= 128 && n <= 4096;
        let width = if optimize { option("BEAM", 0) } else { 0 };
        let candidate = |parallel: bool, threads: u32| -> Result<Candidate> {
            let src = render(kernel, parallel, inputs, CUDA, false);
            let cfg = LaunchConfig {
                grid_dim: (if parallel { n } else { n.div_ceil(threads) }, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            Ok(Candidate(compile(target, src)?, cfg))
        };
        let vector = |lanes: u32| -> Result<Option<Candidate>> {
            if !optimize {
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
            Ok(Some(Candidate(compile(target, src)?, cfg)))
        };
        Self::choose(kernel, parallel, width, candidate, vector)
    }

    pub fn issue(&self, target: Target, run: impl Fn(&Candidate) -> Result<()>) -> Result<()> {
        self.submit(
            "ROCm",
            run,
            || Event::record(target, Queue::Compute),
            |start, end| Ok(start.elapsed(end)?.as_secs_f32() * 1000.),
            |c| format!("{:?}", c.1),
        )
    }
}
