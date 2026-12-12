//! Measure generated scalar kernels with the actual inputs on the target GPU.
//! Never probe user kernels, stores or transfers, which may have side effects.
use super::{LaunchConfig, Renderer, Source, Target, compile, ptx};
use crate::{
    Result, Tensor,
    cstyle::{CUDA, THREADS, render},
    engine::Kernel,
};
use cudarc::driver::{CudaFunction, CudaStream, sys::CUevent_flags::CU_EVENT_DEFAULT};
use std::{cell::Cell, sync::Arc};

pub(crate) fn option(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

pub(super) struct Candidate(pub CudaFunction, pub LaunchConfig);
pub(super) enum Launch {
    Fixed(Candidate),
    Search {
        choices: Vec<Candidate>,
        width: usize,
        winner: Cell<Option<usize>>,
    },
}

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
        if width == 0 {
            return Ok(Self::Fixed(candidate(parallel, THREADS)?));
        }
        let mut choices = Vec::new();
        // The shared reduction array holds THREADS items. Every candidate
        // uses whole warps and a power of two matching the reduction tree.
        for threads in [THREADS, 128, 64, 32] {
            choices.push(candidate(parallel, threads)?);
        }
        for lanes in [2, 4] {
            if let Some(v) = vector(lanes)? {
                choices.push(v);
            }
        }
        if kernel.reduce.is_some() && (32..=4096).contains(&kernel.count) && n <= 65536 {
            for threads in [128, 64] {
                choices.push(candidate(!parallel, threads)?);
            }
        }
        Ok(Self::Search {
            choices,
            width,
            winner: Cell::new(None),
        })
    }

    pub fn issue(
        &self,
        stream: &Arc<CudaStream>,
        run: impl Fn(&Candidate) -> Result<()>,
    ) -> Result<()> {
        let Self::Search {
            choices,
            width,
            winner,
        } = self
        else {
            let Self::Fixed(c) = self else { unreachable!() };
            return run(c);
        };
        if let Some(i) = winner.get() {
            return run(&choices[i]);
        }
        let measure = |i: usize, repeats: u32| -> Result<f32> {
            let start = stream.record_event(Some(CU_EVENT_DEFAULT))?;
            for _ in 0..repeats {
                run(&choices[i])?;
            }
            let end = stream.record_event(Some(CU_EVENT_DEFAULT))?;
            Ok(start.elapsed_ms(&end)? / repeats as f32)
        };
        let mut scores = Vec::new();
        for (i, choice) in choices.iter().enumerate() {
            run(choice)?; // resolve lazy module loading before timing
            scores.push((i, measure(i, 2)?));
        }
        scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        scores.truncate(*width);
        if scores.len() > 1 {
            for (i, score) in &mut scores {
                let mut samples = [measure(*i, 4)?, measure(*i, 4)?, measure(*i, 4)?];
                samples.sort_by(f32::total_cmp);
                *score = samples[1];
            }
            scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        }
        let (i, ms) = scores[0];
        if option("DEBUG", 0) >= 2 {
            eprintln!(
                "CUDA tested {} schedules, selected {:?} at {:.2} us",
                choices.len(),
                choices[i].1,
                ms * 1000.
            );
        }
        winner.set(Some(i));
        run(&choices[i])
    }
}
