//! Generate and time alternative launch schedules on the selected device.
//! Custom kernels, stores and transfers are excluded from probing.
use super::option;
use crate::{Result, cstyle::THREADS, engine::Kernel};
use std::cell::Cell;
pub(crate) enum Launch<C> {
    Fixed(C),
    Search {
        choices: Vec<C>,
        width: usize,
        winner: Cell<Option<usize>>,
    },
}

impl<C> Launch<C> {
    pub(crate) fn choose(
        kernel: &Kernel,
        parallel: bool,
        width: usize,
        candidate: impl Fn(bool, u32) -> Result<C>,
        vector: impl Fn(u32) -> Result<Option<C>>,
    ) -> Result<Self> {
        let n = u32::try_from(kernel.size)?;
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

    pub(crate) fn submit<T>(
        &self,
        name: &str,
        run: impl Fn(&C) -> Result<()>,
        record: impl Fn() -> Result<T>,
        elapsed_ms: impl Fn(&T, &T) -> Result<f32>,
        config: impl Fn(&C) -> String,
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
            let start = record()?;
            for _ in 0..repeats {
                run(&choices[i])?;
            }
            let end = record()?;
            Ok(elapsed_ms(&start, &end)? / repeats as f32)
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
                "{name} tested {} schedules, selected {} at {:.2} us",
                choices.len(),
                config(&choices[i]),
                ms * 1000.
            );
        }
        winner.set(Some(i));
        run(&choices[i])
    }
}
