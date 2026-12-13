use super::ffi::{Hip, Ptr, hip};
use crate::{Device, Result};
use std::{ptr::null_mut, str::FromStr, sync::OnceLock};
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Renderer {
    #[default]
    Hiprtc,
    Hipcc,
    Amdgcn,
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
            renderer: Renderer::Hiprtc,
        }
    }
    pub fn device(self) -> Device {
        if self == Self::default() {
            Device::Rocm
        } else {
            Device::RocmOn(self)
        }
    }

    pub(super) fn activate(self) -> Result<&'static Hip> {
        let h = hip()?;
        // SAFETY: selects the HIP device on the calling thread.
        unsafe {
            h.check((h.hipSetDevice)(self.ordinal.try_into()?))?;
        }
        Ok(h)
    }
    pub(super) fn runtime(self) -> Result<&'static Runtime> {
        static DEVICES: OnceLock<Vec<OnceLock<std::result::Result<Runtime, String>>>> =
            OnceLock::new();
        if DEVICES.get().is_none() {
            let n = device_count()?;
            DEVICES.get_or_init(|| (0..n).map(|_| OnceLock::new()).collect());
        }
        let slot = DEVICES
            .get()
            .unwrap()
            .get(self.ordinal)
            .ok_or("ROCm device unavailable")?;
        let h = self.activate()?;
        slot.get_or_init(|| Runtime::new(h, self.ordinal).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| e.clone().into())
    }
    /// Borrow HIP's current context for external queue submission.
    pub fn context_handle(self) -> Result<Ptr> {
        let h = self.runtime()?.h;
        let mut context = null_mut();
        // SAFETY: runtime selected this device and initialized its streams.
        unsafe {
            h.check((h.hipCtxGetCurrent)(&mut context))?;
        }
        Ok(context)
    }
    pub fn info(self) -> Result<DeviceInfo> {
        let r = self.runtime()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: both outputs are writable size_t values.
        unsafe {
            r.h.check((r.h.hipMemGetInfo)(&mut free, &mut total))?;
        }
        Ok(DeviceInfo {
            ordinal: self.ordinal,
            name: r.name.clone(),
            arch: r.arch.clone(),
            free_bytes: free,
            total_bytes: total,
        })
    }
    pub fn synchronize(self) -> Result<()> {
        let rt = self.runtime()?;
        rt.sync(rt.compute)?;
        rt.sync(rt.copy)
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
        if !matches!(fields.next(), Some("ROCM" | "HIP")) {
            return Err("expected ROCM device".into());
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
            None | Some("" | "ROCM" | "HIPRTC") => Renderer::Hiprtc,
            Some("HIPCC") => Renderer::Hipcc,
            Some("AMDGCN") => Renderer::Amdgcn,
            Some(other) => return Err(format!("unknown ROCM renderer {other}").into()),
        };
        if let Some(arch) = fields.next()
            && !arch.is_empty()
            && arch != target.info()?.arch
        {
            return Err(format!(
                "requested {arch} does not match ROCM device {}",
                target.ordinal
            )
            .into());
        }
        if fields.next().is_some() {
            return Err("unexpected ROCM device option".into());
        }
        Ok(target)
    }
}

impl Device {
    pub fn rocm(ordinal: usize) -> Self {
        Target::new(ordinal).device()
    }
    pub fn rocm_target(self) -> Result<Target> {
        match self {
            Self::Rocm => Ok(Target::default()),
            Self::RocmOn(t) => Ok(t),
            _ => Err("expected a ROCM device".into()),
        }
    }
    pub fn is_rocm(self) -> bool {
        matches!(self, Self::Rocm | Self::RocmOn(_))
    }
}

pub fn device_count() -> Result<usize> {
    let h = hip()?;
    let mut count = 0;
    // SAFETY: writable integer for the visible device count.
    unsafe {
        h.check((h.hipGetDeviceCount)(&mut count))?;
    }
    Ok(count.try_into()?)
}

pub(super) struct Runtime {
    pub h: &'static Hip,
    pub compute: Ptr,
    pub copy: Ptr,
    pub arch: String,
    name: String,
}
// SAFETY: HIP stream handles support concurrent submission and live until
// process exit. Target::runtime binds their device on every calling thread.
unsafe impl Sync for Runtime {}
unsafe impl Send for Runtime {}
impl Runtime {
    fn new(h: &'static Hip, ordinal: usize) -> Result<Self> {
        // hipDeviceProp_tR0600 on 64-bit Linux, versioned symbol only.
        #[repr(C, align(8))]
        struct Properties {
            name: [u8; 256],
            reserved: [u8; 904],
            arch: [u8; 256],
            tail: [u8; 56],
        }
        let mut props = std::mem::MaybeUninit::<Properties>::zeroed();
        let (mut compute, mut copy) = (null_mut(), null_mut());
        // SAFETY: correctly sized R0600 return storage and separate stream slots.
        let props = unsafe {
            h.check((h.hipGetDevicePropertiesR0600)(
                props.as_mut_ptr().cast(),
                ordinal.try_into()?,
            ))?;
            h.check((h.hipStreamCreateWithFlags)(&mut compute, 1))?;
            if let Err(e) = h.check((h.hipStreamCreateWithFlags)(&mut copy, 1)) {
                (h.hipStreamDestroy)(compute);
                return Err(e);
            }
            props.assume_init()
        };
        let text =
            |s: &[u8]| String::from_utf8_lossy(s.split(|&c| c == 0).next().unwrap()).into_owned();
        Ok(Self {
            h,
            compute,
            copy,
            arch: text(&props.arch),
            name: text(&props.name),
        })
    }
    pub fn sync(&self, q: Ptr) -> Result<()> {
        // SAFETY: both queues live for the runtime lifetime.
        unsafe { self.h.check((self.h.hipStreamSynchronize)(q)) }
    }
}
