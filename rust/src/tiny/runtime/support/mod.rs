//! Port of `tinygrad/runtime/support`: the shared-library loader (`c.py`'s `DLL`), the compilers the CPU and AMD
//! renderers use, and the ELF loader.

pub mod c;
pub mod compiler_amd;
pub mod compiler_cpu;
pub mod compiler_llvm;
pub mod elf;
#[cfg(test)]
pub(crate) mod elf_tests;
#[cfg(test)]
mod oracle_tests;
