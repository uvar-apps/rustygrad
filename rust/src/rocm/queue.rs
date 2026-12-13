//! Event dependencies, GPU timings and host-visible queue operations.
use super::{
    RocmBuffer, Target,
    ffi::{Ptr, hip},
};
use crate::Result;
use std::{
    ptr::null_mut,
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
    pub fn stream_handle(self, q: Queue) -> Result<Ptr> {
        let rt = self.runtime()?;
        Ok(match q {
            Queue::Compute => rt.compute,
            Queue::Copy => rt.copy,
        })
    }
    pub fn synchronize_queue(self, q: Queue) -> Result<()> {
        self.runtime()?.sync(self.stream_handle(q)?)
    }
    pub fn join(self, q: Queue, previous: Queue) -> Result<()> {
        let ev = Event::record(self, previous)?;
        let h = hip()?;
        // SAFETY: HIP retains the event dependency after hipEventDestroy.
        unsafe { h.check((h.hipStreamWaitEvent)(self.stream_handle(q)?, ev.ptr, 0)) }
    }
    pub fn timestamp(self, q: Queue) -> Result<Timestamp> {
        let value = Arc::new(OnceLock::new());
        let stream = self.stream_handle(q)?;
        let h = hip()?;
        let ptr = Arc::into_raw(value.clone()).cast_mut().cast();
        // SAFETY: exactly one strong reference is transferred on success.
        unsafe {
            if let Err(e) = h.check((h.hipLaunchHostFunc)(stream, stamp, ptr)) {
                drop(Arc::from_raw(ptr.cast::<OnceLock<Instant>>()));
                return Err(e);
            }
        }
        Ok(Timestamp {
            value,
            ready: Event::record(self, q)?,
        })
    }
}
unsafe extern "C" fn stamp(ptr: Ptr) {
    // SAFETY: the caller transferred one Arc reference to this callback.
    let _ = unsafe { Arc::from_raw(ptr.cast::<OnceLock<Instant>>()) }.set(Instant::now());
}
pub struct Timestamp {
    ready: Event,
    value: Arc<OnceLock<Instant>>,
}
impl Timestamp {
    pub fn get(&self) -> Result<Instant> {
        self.ready.wait()?;
        self.value
            .get()
            .copied()
            .ok_or_else(|| "HIP timestamp unavailable".into())
    }
}

pub(crate) struct Event {
    ptr: Ptr,
    target: Target,
    recorded: Instant,
}
impl Event {
    pub fn record(target: Target, q: Queue) -> Result<Self> {
        let stream = target.stream_handle(q)?;
        let h = hip()?;
        let mut ptr = null_mut();
        // SAFETY: initialize the handle before recording on this target's stream.
        unsafe {
            h.check((h.hipEventCreate)(&mut ptr))?;
            let event = Self {
                ptr,
                target,
                recorded: Instant::now(),
            };
            h.check((h.hipEventRecord)(ptr, stream))?;
            Ok(event)
        }
    }
    fn wait(&self) -> Result<()> {
        let h = self.target.activate()?;
        // SAFETY: the handle is live until drop.
        unsafe { h.check((h.hipEventSynchronize)(self.ptr)) }
    }
    pub fn elapsed(&self, end: &Self) -> Result<Duration> {
        end.wait()?;
        let h = hip()?;
        let mut ms = 0.;
        // SAFETY: both events are live and the result points to an f32.
        unsafe {
            h.check((h.hipEventElapsedTime)(&mut ms, self.ptr, end.ptr))?;
        }
        // HIP can report a negative interval even for ordered events. The
        // end event has completed, so the host interval includes all work.
        Ok(event_duration(ms, self.recorded.elapsed()))
    }
}

fn event_duration(ms: f32, host: Duration) -> Duration {
    Duration::try_from_secs_f64(f64::from(ms) / 1000.).unwrap_or_else(|_| {
        if crate::gpu::option("DEBUG", 0) >= 2 {
            eprintln!("ROCm reported {ms} ms for ordered events, using host time {host:?}");
        }
        host
    })
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(h) = self.target.activate() {
            // SAFETY: each event is destroyed once.
            unsafe {
                (h.hipEventDestroy)(self.ptr);
            }
        }
    }
}

/// A mapped 32-bit timeline. Every queued wait needs a matching producer.
pub struct Signal {
    memory: RocmBuffer,
}
impl Signal {
    pub fn new(target: Target, initial: u32) -> Result<Self> {
        let memory = RocmBuffer::pinned(target, 4)?;
        let s = Self { memory };
        s.store_host(initial);
        Ok(s)
    }
    fn word(&self) -> &AtomicU32 {
        // SAFETY: the private mapped word is page aligned, coherent and pinned.
        unsafe { &*self.memory.host_ptr().unwrap().cast::<AtomicU32>() }
    }
    pub fn load(&self) -> u32 {
        self.word().load(Ordering::Acquire)
    }
    pub fn store_host(&self, value: u32) {
        self.word().store(value, Ordering::Release)
    }
    pub fn store(&self, q: Queue, value: u32) -> Result<()> {
        let stream = self.memory.target().stream_handle(q)?;
        let h = hip()?;
        // SAFETY: storage drop drains both streams before releasing this word.
        unsafe { h.check((h.hipStreamWriteValue32)(stream, self.memory.ptr, value, 0)) }
    }
    pub fn wait(&self, q: Queue, value: u32) -> Result<()> {
        let stream = self.memory.target().stream_handle(q)?;
        let h = hip()?;
        // SAFETY: same lifetime as store. GTE compares every bit of the word.
        unsafe {
            h.check((h.hipStreamWaitValue32)(
                stream,
                self.memory.ptr,
                value,
                0,
                u32::MAX,
            ))
        }
    }
    pub fn wait_host(&self, value: u32, timeout: Duration) -> Result<()> {
        let start = Instant::now();
        while self.load() < value {
            if start.elapsed() >= timeout {
                return Err("ROCm signal timed out".into());
            }
            std::thread::yield_now();
        }
        Ok(())
    }
}

#[test]
fn invalid_hip_intervals_fall_back_to_host_time() {
    let host = Duration::from_millis(3);
    assert_eq!(event_duration(0., host), Duration::ZERO);
    assert_eq!(event_duration(1.25, host), Duration::from_micros(1250));
    for ms in [-0.001, f32::NAN, f32::INFINITY, f32::MAX] {
        assert_eq!(event_duration(ms, host), host);
    }
}
