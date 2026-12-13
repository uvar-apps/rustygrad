//! Cache generated CUDA sources and PTX under the user's cache directory.
//! The file name is only an index. Compare the complete key on every hit.
use super::{
    Renderer,
    compiler::{command, toolkit},
    option,
};
use crate::Result;
use crate::gpu::cache::Entry;
use std::{env, sync::OnceLock};
fn version(renderer: Renderer) -> Option<&'static str> {
    static NVCC: OnceLock<Option<String>> = OnceLock::new();
    static NVRTC: OnceLock<Option<String>> = OnceLock::new();
    match renderer {
        Renderer::Ptx => Some("ptx"),
        Renderer::Nvcc => NVCC
            .get_or_init(|| String::from_utf8(command(toolkit("nvcc").arg("--version")).ok()?).ok())
            .as_deref(),
        Renderer::Nvrtc => NVRTC
            .get_or_init(|| {
                let (mut major, mut minor) = (0, 0);
                // SAFETY: both outputs are writable integers.
                unsafe {
                    cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor)
                        .result()
                        .ok()?;
                }
                Some(format!("{major}.{minor}"))
            })
            .as_deref(),
    }
}

impl Renderer {
    /// Reuse PTX across runs. A missing or read-only cache never prevents
    /// normal compilation. ASSERT_COMPILE=1 explicitly requires a cache hit.
    pub fn compile_cached(self, arch: &str, src: &str) -> Result<String> {
        let entry = version(self).and_then(|v| {
            Entry::new(
                "cuda",
                &format!("{self:?}\0{arch}\0{v}\0{:?}", env::var_os("CUDA_PATH")),
                src,
            )
        });
        if let Some(ptx) = entry
            .as_ref()
            .and_then(Entry::read)
            .and_then(|p| String::from_utf8(p).ok())
        {
            return Ok(ptx);
        }
        if option("ASSERT_COMPILE", 0) != 0 {
            return Err("CUDA compiler cache miss with ASSERT_COMPILE set".into());
        }
        let ptx = self.compile(arch, src)?;
        if let Some(entry) = entry {
            let _ = entry.write(ptx.as_bytes());
        }
        Ok(ptx)
    }
}
