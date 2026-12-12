//! CUDA queue primitives corresponding to native wait, store and timestamp.
use super::{CudaBuffer, Target};
use crate::Result;
use cudarc::driver::{CudaEvent, CudaStream, sys};
use std::{
    ffi::c_void,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Queue {
    Compute,
    Copy,
}

impl Target {
    pub(super) fn stream(self, q: Queue) -> Result<&'static Arc<CudaStream>> {
        let rt = self.runtime()?;
        Ok(match q {
            Queue::Compute => &rt.compute,
            Queue::Copy => &rt.copy,
        })
    }
    /// Opaque handle for CUDA consumers. The runtime retains ownership.
    pub fn stream_handle(self, q: Queue) -> Result<*mut c_void> {
        Ok(self.stream(q)?.cu_stream().cast())
    }
    pub fn synchronize_queue(self, q: Queue) -> Result<()> {
        Ok(self.stream(q)?.synchronize()?)
    }
    /// Order future work on `q` after all work submitted to `previous`.
    pub fn join(self, q: Queue, previous: Queue) -> Result<()> {
        Ok(self.stream(q)?.join(self.stream(previous)?)?)
    }
    /// Enqueue a monotonic host timestamp, ordered with GPU work.
    pub fn timestamp(self, q: Queue) -> Result<Timestamp> {
        let stream = self.stream(q)?;
        let value = Arc::new(OnceLock::new());
        let ptr = Arc::into_raw(value.clone()).cast_mut().cast();
        // SAFETY: CUDA owns one strong reference until the callback runs.
        if let Err(e) =
            unsafe { sys::cuLaunchHostFunc(stream.cu_stream(), Some(stamp), ptr).result() }
        {
            // Launch failed so the callback will never consume the reference.
            unsafe {
                drop(Arc::from_raw(ptr.cast::<OnceLock<Instant>>()));
            }
            return Err(e.into());
        }
        Ok(Timestamp {
            value,
            ready: stream.record_event(None)?,
        })
    }
}

unsafe extern "C" fn stamp(p: *mut c_void) {
    // SAFETY: Target::timestamp gives the callback exactly one Arc.
    let slot = unsafe { Arc::from_raw(p.cast::<OnceLock<Instant>>()) };
    let _ = slot.set(Instant::now());
}

pub struct Timestamp {
    ready: CudaEvent,
    value: Arc<OnceLock<Instant>>,
}

impl Timestamp {
    pub fn get(&self) -> Result<Instant> {
        self.ready.synchronize()?;
        self.value
            .get()
            .copied()
            .ok_or_else(|| "CUDA timestamp callback failed".into())
    }
}

/// A host-visible 32-bit CUDA timeline. Every queued wait must have a
/// matching producer. Destruction drains both queues before freeing memory.
pub struct Signal {
    memory: CudaBuffer,
}
impl Signal {
    pub fn new(target: Target, initial: u32) -> Result<Self> {
        let memory = CudaBuffer::pinned(target, 4)?;
        let s = Self { memory };
        s.store_host(initial);
        Ok(s)
    }
    fn word(&self) -> &AtomicU32 {
        // SAFETY: CUDA host allocations are page aligned. This private
        // region is accessed only as one atomic word and CUDA stream memops.
        unsafe { &*self.memory.host_ptr().unwrap().cast::<AtomicU32>() }
    }
    pub fn load(&self) -> u32 {
        self.word().load(Ordering::Acquire)
    }
    pub fn store_host(&self, value: u32) {
        self.word().store(value, Ordering::Release);
    }
    pub fn store(&self, q: Queue, value: u32) -> Result<()> {
        let stream = self.memory.target().stream(q)?;
        // SAFETY: Drop drains both streams before unmapping the word.
        unsafe {
            sys::cuStreamWriteValue32_v2(stream.cu_stream(), self.memory.ptr, value, 0).result()?;
        }
        Ok(())
    }
    /// Wait for a greater or equal value using CUDA's signed wraparound comparison.
    pub fn wait(&self, q: Queue, value: u32) -> Result<()> {
        let stream = self.memory.target().stream(q)?;
        // SAFETY: the word is aligned and pinned through completion.
        unsafe {
            sys::cuStreamWaitValue32_v2(stream.cu_stream(), self.memory.ptr, value, 0).result()?;
        }
        Ok(())
    }
    pub fn wait_host(&self, value: u32, timeout: Duration) -> Result<()> {
        let start = Instant::now();
        while (self.load().wrapping_sub(value) as i32) < 0 {
            if start.elapsed() >= timeout {
                return Err("CUDA signal timed out".into());
            }
            std::thread::yield_now();
        }
        Ok(())
    }
}
impl Drop for Signal {
    fn drop(&mut self) {
        if let Ok(rt) = self.memory.target().runtime() {
            rt.copy.context().record_err(rt.copy.synchronize());
        }
    }
}
