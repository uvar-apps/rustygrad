//! Opt-in, thread-local kernel profiling for eager and compiled execution.
use crate::{Device, Result};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[derive(Debug, Clone)]
pub struct Event {
    pub device: Device,
    pub name: &'static str,
    pub start: Duration,
    pub duration: Duration,
    pub output_bytes: usize,
    pub planned_reuse: bool,
}

#[derive(Debug, Default)]
pub struct Profile {
    pub events: Vec<Event>,
    pub markers: Vec<(Duration, String)>,
    pub duration: Duration,
}

thread_local! {
    static ACTIVE:RefCell<Option<(Instant,Profile)>>=const{RefCell::new(None)};
}

pub(crate) fn enabled() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

/// Record this thread's kernels. Only profiling runs introduce extra device
/// waits. Reset the recording state even if the closure fails or unwinds.
pub fn capture<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, Profile)> {
    if enabled() {
        return Err("nested profiling on the same thread".into());
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            ACTIVE.take();
        }
    }
    let _guard = Guard;
    ACTIVE.set(Some((Instant::now(), Profile::default())));
    let value = f()?;
    let (start, mut profile) = ACTIVE.take().unwrap();
    profile.duration = start.elapsed();
    Ok((value, profile))
}

pub fn marker(name: impl Into<String>) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some((start, p)) = active {
            p.markers.push((start.elapsed(), name.into()));
        }
    });
}

pub(crate) fn measure<T>(
    device: Device,
    name: &'static str,
    output_bytes: usize,
    planned_reuse: bool,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    device.synchronize()?;
    #[cfg(feature = "cuda")]
    let gpu = if device.is_cuda() {
        Some(
            device
                .cuda_target()?
                .compute()?
                .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?,
        )
    } else {
        None
    };
    #[cfg(feature = "rocm")]
    let hip = if device.is_rocm() {
        Some(crate::rocm::Event::record(
            device.rocm_target()?,
            crate::rocm::Queue::Compute,
        )?)
    } else {
        None
    };
    let start = Instant::now();
    let value = f()?;
    let host = || -> Result<Duration> {
        #[cfg(feature = "rocm")]
        if let Some(begin) = hip {
            return begin.elapsed(&crate::rocm::Event::record(
                device.rocm_target()?,
                crate::rocm::Queue::Compute,
            )?);
        }
        device.synchronize()?;
        Ok(start.elapsed())
    };
    #[cfg(feature = "cuda")]
    let duration = if let Some(begin) = gpu {
        let end = device
            .cuda_target()?
            .compute()?
            .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        Duration::from_secs_f64(begin.elapsed_ms(&end)? as f64 / 1000.)
    } else {
        host()?
    };
    #[cfg(not(feature = "cuda"))]
    let duration = host()?;
    ACTIVE.with_borrow_mut(|active| {
        if let Some((epoch, p)) = active {
            p.events.push(Event {
                device,
                name,
                start: start.duration_since(*epoch),
                duration,
                output_bytes,
                planned_reuse,
            });
        }
    });
    Ok(value)
}

fn label(device: Device) -> String {
    match device {
        Device::Cpu => "CPU",
        Device::Npy => "NPY",
        Device::Python(crate::PythonTarget::Generic) => "PYTHON",
        Device::Python(crate::PythonTarget::Sm75) => "PYTHON::sm_75",
        Device::Null => "NULL",
        Device::Disk => "DISK",
        #[cfg(feature = "cuda")]
        Device::Cuda => "CUDA",
        #[cfg(feature = "rocm")]
        Device::Rocm => "ROCM",
        #[cfg(feature = "rocm")]
        Device::RocmOn(target) => return format!("ROCM:{}", target.ordinal),
        #[cfg(feature = "cuda")]
        Device::CudaOn(target) => return format!("CUDA:{}", target.ordinal),
        #[cfg(feature = "opencl")]
        Device::Cl => "CL",
        #[cfg(feature = "webgpu")]
        Device::WebGpu => "WEBGPU",
    }
    .to_owned()
}
fn micros(d: Duration) -> f64 {
    d.as_secs_f64() * 1_000_000.
}

impl Profile {
    /// Chrome trace event format, also readable by Perfetto.
    pub fn trace_json(&self) -> Value {
        let mut trace: Vec<_> = self
            .events
            .iter()
            .map(|e| {
                json!({
                    "name":e.name,"ph":"X","pid":1,"tid":label(e.device),
                    "ts":micros(e.start),"dur":micros(e.duration),
                    "args":{"output_bytes":e.output_bytes,"planned_reuse":e.planned_reuse},
                })
            })
            .collect();
        trace.extend(self.markers.iter().map(|(ts, name)| {
            json!({
                "name":name,"ph":"i","s":"g","pid":1,"tid":"MARKER","ts":micros(*ts),
            })
        }));
        json!({"traceEvents":trace})
    }

    /// Range and marker layout accepted by tinygrad.viz.cli.decode_profile.
    /// No allocation events are collected, so the memory peak field is zero.
    pub fn tinygrad_timeline(&self) -> Result<Vec<u8>> {
        let mut devices = BTreeMap::<_, Vec<_>>::new();
        for event in &self.events {
            devices.entry(label(event.device)).or_default().push(event);
        }
        let markers = self
            .markers
            .iter()
            .map(|(ts, name)| json!({"ts":ts.as_micros() as u64,"name":name}))
            .collect::<Vec<_>>();
        let mut strings = Vec::<String>::new();
        let mut ids = BTreeMap::new();
        let mut intern = |s: String| -> Result<u32> {
            if let Some(&i) = ids.get(&s) {
                return Ok(i);
            }
            let id = u32::try_from(strings.len())?;
            ids.insert(s.clone(), id);
            strings.push(s);
            Ok(id)
        };
        let mut payload = Vec::new();
        for (device, events) in &devices {
            payload.push(u8::try_from(device.len())?);
            payload.extend(device.as_bytes());
            payload.push(0);
            payload.extend(u32::try_from(events.len())?.to_le_bytes());
            for e in events {
                let name = intern(e.name.into())?;
                let fmt = intern(
                    json!({"B":e.output_bytes,"planned_reuse":e.planned_reuse}).to_string(),
                )?;
                for word in [
                    name,
                    0,
                    0,
                    u32::try_from(e.start.as_micros())?,
                    (micros(e.duration) as f32).to_bits(),
                    fmt,
                ] {
                    payload.extend(word.to_le_bytes());
                }
            }
        }
        let index = serde_json::to_vec(&json!({"strings":strings,"markers":markers}))?;
        let mut data = Vec::new();
        data.extend(u32::try_from(self.duration.as_micros())?.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        data.extend(u32::try_from(index.len())?.to_le_bytes());
        data.extend(u32::try_from(devices.len())?.to_le_bytes());
        data.extend(index);
        data.extend(payload);
        Ok(data)
    }
}
