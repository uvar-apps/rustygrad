//! Shared GPU scheduling, view assignment and symbolic graph dispatch.
pub(crate) mod cache;
mod fusion;
mod store;
use crate::{
    Bindings, Device, Result,
    engine::{Kernel, Program},
};
pub(crate) use fusion::Fusion;

pub(crate) fn option(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
impl Device {
    pub(crate) fn is_native_gpu(self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Device::Cuda | Device::CudaOn(_) => true,
            #[cfg(feature = "rocm")]
            Device::Rocm | Device::RocmOn(_) => true,
            _ => false,
        }
    }
    pub(crate) fn gpu_label(self, _cuda: &'static str, _rocm: &'static str) -> &'static str {
        match self {
            #[cfg(feature = "cuda")]
            Device::Cuda | Device::CudaOn(_) => _cuda,
            #[cfg(feature = "rocm")]
            Device::Rocm | Device::RocmOn(_) => _rocm,
            _ => unreachable!(),
        }
    }
}

pub(crate) enum SymbolicProgram {
    #[cfg(feature = "cuda")]
    Cuda(Device, crate::cuda::SymbolicProgram),
    #[cfg(feature = "rocm")]
    Rocm(Device, crate::rocm::SymbolicProgram),
}
impl SymbolicProgram {
    pub fn compile(
        device: Device,
        k: &Kernel<crate::Dim>,
        inputs: &[crate::DType],
    ) -> Result<Self> {
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda | Device::CudaOn(_) => Ok(Self::Cuda(
                device,
                crate::cuda::SymbolicProgram::compile(device.cuda_target()?, k, inputs)?,
            )),
            #[cfg(feature = "rocm")]
            Device::Rocm | Device::RocmOn(_) => Ok(Self::Rocm(
                device,
                crate::rocm::SymbolicProgram::compile(device.rocm_target()?, k, inputs)?,
            )),
            _ => Err("expected a GPU target".into()),
        }
    }
    pub fn bind(&self, b: &Bindings) -> Result<Program> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d, p) => Ok(Program::from_cuda(p.bind(b)?, *d)),
            #[cfg(feature = "rocm")]
            Self::Rocm(d, p) => Ok(Program::from_rocm(p.bind(b)?, *d)),
        }
    }
}
