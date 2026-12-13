//! Shared GPU scheduling, view assignment and symbolic graph dispatch.
pub(crate) mod cache;
mod fusion;
mod search;
mod store;
use crate::{
    Bindings, Device, Result,
    engine::{Kernel, Program},
};
pub(crate) use fusion::Fusion;
pub(crate) use search::Launch;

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

/// A single function and launch ABI for all bindings of a symbolic kernel.
enum Function {
    #[cfg(feature = "cuda")]
    Cuda(cudarc::driver::CudaFunction),
    #[cfg(feature = "rocm")]
    Rocm(crate::rocm::Kernel),
}
pub(crate) struct SymbolicProgram {
    device: Device,
    function: Function,
    params: Vec<crate::Dim>,
    size: crate::Dim,
    itemsize: usize,
    parallel: bool,
}
impl SymbolicProgram {
    pub fn compile(
        device: Device,
        k: &Kernel<crate::Dim>,
        inputs: &[crate::DType],
    ) -> Result<Self> {
        let parallel = k.reduce.is_some() && option("NOOPT", 0) == 0 && k.size.maximum()? <= 4096;
        let (src, params) = crate::cstyle::render_symbolic(k, parallel, inputs);
        if 1 + inputs.len() + params.len() > 512 {
            return Err("symbolic kernel exceeds GPU argument budget".into());
        }
        let function = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda | Device::CudaOn(_) => {
                Function::Cuda(crate::cuda::compile_symbolic(device.cuda_target()?, src)?)
            }
            #[cfg(feature = "rocm")]
            Device::Rocm | Device::RocmOn(_) => {
                Function::Rocm(crate::rocm::compile_symbolic(device.rocm_target()?, src)?)
            }
            _ => return Err("expected GPU device".into()),
        };
        Ok(Self {
            device,
            function,
            params,
            size: k.size.clone(),
            itemsize: k.dtype.itemsize(),
            parallel,
        })
    }
    pub fn bind(&self, b: &Bindings) -> Result<Program> {
        let n = u32::try_from(self.size.resolve(b)?)?;
        let block = if self.parallel {
            128
        } else {
            crate::cstyle::THREADS
        };
        let grid = if self.parallel { n } else { n.div_ceil(block) };
        if grid > i32::MAX as u32 {
            return Err("symbolic grid overflow".into());
        }
        let parameters = self
            .params
            .iter()
            .map(|d| Ok(d.resolve(b)? as u64))
            .collect::<Result<_>>()?;
        let size = (n as usize)
            .checked_mul(self.itemsize)
            .ok_or("symbolic size overflow")?;
        let d = self.device;
        Ok(match &self.function {
            #[cfg(feature = "cuda")]
            Function::Cuda(f) => Program::from_cuda(
                crate::cuda::Program::bind(
                    d.cuda_target()?,
                    f.clone(),
                    grid,
                    block,
                    parameters,
                    size,
                ),
                d,
            ),
            #[cfg(feature = "rocm")]
            Function::Rocm(f) => Program::from_rocm(
                crate::rocm::Program::bind(
                    d.rocm_target()?,
                    f.clone(),
                    grid,
                    block,
                    parameters,
                    size,
                ),
                d,
            ),
        })
    }
}
