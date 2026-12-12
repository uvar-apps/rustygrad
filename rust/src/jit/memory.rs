//! Reuse whole, equal-sized allocations. An in-order device queue makes
//! the next write safe after the previous owner's last consuming kernel.
use super::{Device, Program, Step};
use std::collections::HashMap;

#[derive(Default)]
struct Pool {
    live: usize,
    peak: usize,
    allocated: usize,
    free: HashMap<usize, Vec<usize>>,
}

pub(super) fn plan(
    steps: &[Step<Program>],
    inputs: usize,
    last_use: &mut [usize],
) -> Vec<Option<usize>> {
    let mut reuse = vec![None; steps.len()];
    if std::env::var("NO_MEMORY_PLANNER").as_deref() == Ok("1") {
        return reuse;
    }
    // Only kernels produce private, writable buffers. Copies can alias
    // their sources and fixed buffers can be visible to another graph.
    let storage: Vec<_> = steps
        .iter()
        .map(|step| match step {
            Step::Run(p, _) => p.storage().filter(|&(_, bytes)| bytes > 0),
            _ => None,
        })
        .collect();
    let mut pools = HashMap::<Device, Pool>::new();
    let mut retire = vec![Vec::new(); steps.len() + 1];
    for (n, request) in storage.iter().enumerate() {
        if let Some(&(device, bytes)) = request.as_ref() {
            let pool = pools.entry(device).or_default();
            pool.live += bytes;
            pool.peak = pool.peak.max(pool.live);
            let slot = inputs + n;
            // Output slots have a sentinel lifetime through steps.len().
            retire[last_use[slot]].push((device, bytes, slot));
        }
        for &(device, bytes, _) in &retire[n] {
            pools.get_mut(&device).unwrap().live -= bytes;
        }
    }
    for pool in pools.values_mut() {
        pool.live = 0;
    }
    for (n, request) in storage.into_iter().enumerate() {
        if let Some((device, bytes)) = request {
            let pool = pools.get_mut(&device).unwrap();
            pool.live += bytes;
            if let Some(old) = pool.free.get_mut(&bytes).and_then(Vec::pop) {
                reuse[n] = Some(old);
                // Keep ownership until the new writer takes the buffer.
                last_use[old] = n;
            } else if bytes > pool.peak - pool.allocated {
                // Never keep idle buffers across a peak that would exceed
                // the original schedule's live storage on this device.
                pool.free.clear();
                pool.allocated = pool.live;
            } else {
                pool.allocated += bytes;
            }
        }
        for &(device, bytes, slot) in &retire[n] {
            let pool = pools.get_mut(&device).unwrap();
            pool.live -= bytes;
            pool.free.entry(bytes).or_default().push(slot);
        }
    }
    reuse
}
