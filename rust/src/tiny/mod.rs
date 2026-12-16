//! A file-for-file port of tinygrad at commit `cdabdcba` (the commit ugollm pins).
//!
//! Each module names the tinygrad file it ports. The rest of the crate keeps working
//! while this tree grows; once it covers tinygrad, the crate's Tensor API moves onto it.

// `UOp` compares and hashes by the identity of its node (`Rc::ptr_eq`, the address), as tinygrad's hash-consed UOps
// do; its `OnceCell` caches never change a key. So maps and sets keyed by it are sound, and the lint is a false positive.
#![allow(clippy::mutable_key_type)]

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

/// The dump an oracle test reads, from the environment variable `var`. Without it the test is skipped: the oracle
/// tests are ignored by default, and `--include-ignored` runs everywhere, not only where tinygrad's dumps exist.
#[cfg(test)]
pub(crate) fn oracle_env(var: &str) -> Option<String> {
    let v = std::env::var(var).ok().filter(|v| !v.is_empty());
    if v.is_none() {
        eprintln!("skipped: {var} is not set (a dump from the pinned tinygrad)");
    }
    v
}
