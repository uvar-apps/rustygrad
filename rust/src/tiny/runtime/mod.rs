//! Port of `tinygrad/runtime`. So far: the compilers and the ELF loader in `runtime/support`, the CPU device
//! (`ops_cpu`) and the AMD program image (`ops_amd`).

pub mod ops_amd;
pub mod ops_cpu;
pub mod support;
