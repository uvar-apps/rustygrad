//! A file-for-file port of tinygrad at commit `cdabdcba` (the commit ugollm pins).
//!
//! Each module names the tinygrad file it ports. The rest of the crate keeps working
//! while this tree grows; once it covers tinygrad, the crate's Tensor API moves onto it.

pub mod codegen;
#[cfg(any(feature = "rocm", feature = "clang"))]
pub mod device;
pub mod dtype;
pub mod helpers;
pub mod mixin;
pub mod renderer;
#[cfg(any(feature = "rocm", feature = "clang"))]
pub mod runtime;
pub mod uop;
