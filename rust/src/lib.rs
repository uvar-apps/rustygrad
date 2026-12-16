//! Lazy typed tensor graphs, differentiation and execution on CPU, CUDA or ROCm.
//!
//! ```
//! use rustygrad::Tensor;
//! let x = Tensor::from([1., 2., 3.]);
//! let loss = x.square().sum();
//! let [dx] = loss.gradient([&x]);
//! assert_eq!(dx.to_vec()?, [2., 4., 6.]);
//! # Ok::<(), rustygrad::Error>(())
//! ```

mod autograd;
#[cfg(feature = "clang")]
mod clang;
mod conv;
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "opencl",
    feature = "clang"
))]
mod cstyle;
#[cfg(feature = "cuda")]
pub mod cuda;
mod custom;
mod dtype;
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod gpu;
#[cfg(feature = "opencl")]
mod opencl;
#[cfg(feature = "rocm")]
pub mod rocm;
pub use custom::{CustomKernel, Keccak};
mod engine;
mod formula;
#[cfg(feature = "hevc")]
pub mod hevc;
mod indexing;
mod jit;
mod linalg;
pub mod llm;
mod mma;
mod movement;
mod multi;
pub mod nn;
mod ops;
mod rng;
mod storage;
mod symbolic;
pub use symbolic::{Bindings, Bound, Dim, InputSpec, SymbolicJit, Variable};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use symbolic::{DynamicJit, SymbolicTensor};
mod tensor;
pub mod tiny;
mod training;
#[cfg(feature = "webgpu")]
pub mod webgpu;
pub use training::{Attention, Reduction};

pub use autograd::Gradients;
pub use conv::{Conv1dOptions, Conv2dOptions, ConvOptions, Interpolation};
pub use dtype::{DType, Element, Scalar};
pub use indexing::ScatterReduce;
pub use jit::{Compiled, Export, Linked, Schedule, TensorSpec, TinyJit};
pub use rng::Generator;
pub use tensor::{Alu, Binary, Operand, Tensor, Unary};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

/// Instruction interpreter targets corresponding to tinygrad's PYTHON device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PythonTarget {
    #[default]
    Generic,
    Sm75,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Device {
    #[default]
    Cpu,
    Disk,
    Npy,
    Python(PythonTarget),
    Null,
    #[cfg(feature = "opencl")]
    Cl,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "cuda")]
    CudaOn(cuda::Target),
    #[cfg(feature = "rocm")]
    Rocm,
    #[cfg(feature = "rocm")]
    RocmOn(rocm::Target),
    #[cfg(feature = "webgpu")]
    WebGpu,
}

impl Device {
    /// Select CPU by default or respect an explicit DEV setting.
    pub fn from_env() -> Result<Self> {
        match std::env::var("DEV") {
            Err(std::env::VarError::NotPresent) => Ok(Self::Cpu),
            Ok(name) if name == "CPU" => Ok(Self::Cpu),
            #[cfg(feature = "opencl")]
            Ok(name) if name == "CL" => Ok(Self::Cl),
            #[cfg(feature="webgpu")]
            Ok(name) if name == "WEBGPU" => Ok(Self::WebGpu),
            Ok(name) if name == "NULL" => Ok(Self::Null),
            Ok(name) if name == "NPY" => Ok(Self::Npy),
            Ok(name) if name == "PYTHON" => Ok(Self::Python(PythonTarget::Generic)),
            Ok(name) if name == "PYTHON::sm_75" => Ok(Self::Python(PythonTarget::Sm75)),
            #[cfg(feature = "cuda")]
            Ok(name) if name == "CUDA" || name.starts_with("CUDA:") => Ok(name.parse::<cuda::Target>()?.device()),
            #[cfg(feature = "rocm")]
            Ok(name) if matches!(name.split(':').next(),Some("ROCM"|"HIP")) => Ok(name.parse::<rocm::Target>()?.device()),
            _ => Err(
                "use DEV=CPU, PYTHON, PYTHON::sm_75, NPY, NULL, or enable the opencl, cuda, rocm or webgpu feature for CL, CUDA, ROCM/HIP or WEBGPU"
                    .into(),
            ),
        }
    }
}

pub mod profile;

impl Device {
    /// Wait for pending kernels on the device queue.
    pub fn synchronize(self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda | Self::CudaOn(_) => self.cuda_target()?.synchronize(),
            #[cfg(feature = "rocm")]
            Self::Rocm | Self::RocmOn(_) => self.rocm_target()?.synchronize(),
            #[cfg(feature = "opencl")]
            Self::Cl => crate::opencl::synchronize(),
            #[cfg(feature = "webgpu")]
            Self::WebGpu => crate::webgpu::synchronize(),
            Self::Cpu | Self::Python(_) | Self::Npy | Self::Disk | Self::Null => Ok(()),
        }
    }
}
