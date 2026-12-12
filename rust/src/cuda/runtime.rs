//! Contexts and non-blocking queues are shared by all compilers targeting
//! the same physical device. Device selection is explicit, including in JITs.
use crate::{Device, Result};
use cudarc::driver::{CudaContext, CudaStream, DriverError};
use std::{
    str::FromStr,
    sync::{Arc, OnceLock},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Renderer {
    #[default]
    Nvrtc,
    Nvcc,
    Ptx,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Target {
    pub ordinal: usize,
    pub renderer: Renderer,
}
impl Target {
    pub const fn new(ordinal: usize) -> Self {
        Self {
            ordinal,
            renderer: Renderer::Nvrtc,
        }
    }
    pub fn device(self) -> Device {
        if self == Self::default() {
            Device::Cuda
        } else {
            Device::CudaOn(self)
        }
    }
    pub fn info(self) -> Result<DeviceInfo> {
        let ctx = self.compute()?.context();
        let (major, minor) = ctx.compute_capability()?;
        let (free, total) = ctx.mem_get_info()?;
        Ok(DeviceInfo {
            ordinal: self.ordinal,
            name: ctx.name()?,
            arch: format!("sm_{major}{minor}"),
            free_bytes: free,
            total_bytes: total,
        })
    }
    pub(crate) fn runtime(self) -> Result<&'static Runtime> {
        let slot = runtimes()?
            .get(self.ordinal)
            .ok_or_else(|| format!("CUDA device {} is unavailable", self.ordinal))?;
        let rt = slot
            .get_or_init(|| Runtime::new(self.ordinal))
            .as_ref()
            .map_err(|e| *e)?;
        rt.compute.context().bind_to_thread()?;
        Ok(rt)
    }
    pub(crate) fn compute(self) -> Result<&'static Arc<CudaStream>> {
        Ok(&self.runtime()?.compute)
    }
    /// Borrow the primary context for external CUDA command submission.
    pub fn context_handle(self) -> Result<*mut std::ffi::c_void> {
        Ok(self.compute()?.context().cu_ctx().cast())
    }
    pub fn synchronize(self) -> Result<()> {
        let rt = self.runtime()?;
        rt.compute.synchronize()?;
        rt.copy.synchronize()?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub arch: String,
    pub free_bytes: usize,
    pub total_bytes: usize,
}

impl FromStr for Target {
    type Err = crate::Error;
    fn from_str(value: &str) -> Result<Self> {
        let mut fields = value.split(':').peekable();
        if fields.next() != Some("CUDA") {
            return Err("expected CUDA device".into());
        }
        let mut target = Self::default();
        if let Some(&s) = fields.peek()
            && !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_digit())
        {
            target.ordinal = s.parse()?;
            fields.next();
        }
        target.renderer = match fields.next() {
            None | Some("" | "CUDA" | "NVRTC") => Renderer::Nvrtc,
            Some("NVCC") => Renderer::Nvcc,
            Some("PTX") => Renderer::Ptx,
            Some(other) => return Err(format!("unknown CUDA renderer {other}").into()),
        };
        if let Some(arch) = fields.next()
            && !arch.is_empty()
            && arch != target.info()?.arch
        {
            return Err(format!(
                "requested {arch} does not match CUDA device {}",
                target.ordinal
            )
            .into());
        }
        if fields.next().is_some() {
            return Err("unexpected CUDA device option".into());
        }
        Ok(target)
    }
}

impl Device {
    pub fn cuda(ordinal: usize) -> Self {
        Target::new(ordinal).device()
    }
    pub fn cuda_target(self) -> Result<Target> {
        match self {
            Self::Cuda => Ok(Target::default()),
            Self::CudaOn(t) => Ok(t),
            _ => Err("expected a CUDA device".into()),
        }
    }
    pub fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda | Self::CudaOn(_))
    }
}

pub(crate) struct Runtime {
    pub compute: Arc<CudaStream>,
    pub copy: Arc<CudaStream>,
}
impl Runtime {
    fn new(index: usize) -> std::result::Result<Self, DriverError> {
        let ctx = CudaContext::new(index)?;
        let compute = ctx.new_stream()?;
        let copy = ctx.new_stream()?;
        Ok(Self { compute, copy })
    }
}

type Slot = OnceLock<std::result::Result<Runtime, DriverError>>;
fn runtimes() -> Result<&'static [Slot]> {
    static RUNTIMES: OnceLock<std::result::Result<Vec<Slot>, DriverError>> = OnceLock::new();
    let slots = RUNTIMES
        .get_or_init(|| CudaContext::device_count().map(|n| (0..n).map(|_| Slot::new()).collect()))
        .as_ref()
        .map_err(|e| *e)?;
    Ok(slots)
}
pub fn device_count() -> Result<usize> {
    Ok(runtimes()?.len())
}
