//! Cache generated CUDA sources and PTX under the user's cache directory.
//! The file name is only an index. Compare the complete key on every hit.
use super::{
    Renderer,
    compiler::{command, toolkit},
    option,
};
use crate::Result;
use std::{
    env, fs,
    hash::{DefaultHasher, Hash, Hasher},
    io::Write,
    path::PathBuf,
    sync::OnceLock,
};

fn fingerprint(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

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

struct Entry {
    path: PathBuf,
    key: String,
}

impl Entry {
    fn new(renderer: Renderer, arch: &str, src: &str) -> Option<Self> {
        // External headers can change independently of the source.
        if option("CCACHE", 1) == 0
            || option("CACHELEVEL", 2) == 0
            || src.lines().any(|line| {
                line.trim_start()
                    .strip_prefix('#')
                    .is_some_and(|rest| rest.trim_start().starts_with("include"))
            })
        {
            return None;
        }
        let root = env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| {
                env::var_os("HOME")
                    .map(|s| PathBuf::from(s).join(".cache"))
                    .filter(|p| p.is_absolute())
            })?;
        let version = version(renderer)?;
        let cuda = env::var_os("CUDA_PATH");
        // Bump the version when compiler flags or PTX substitutions change.
        let key = format!("v1\0{renderer:?}\0{arch}\0{version}\0{cuda:?}\0{src}\0");
        let path = root
            .join("rustygrad/cuda")
            .join(format!("{:016x}", fingerprint(key.as_bytes())));
        Some(Self { path, key })
    }
    fn read(&self) -> Option<String> {
        let data = fs::read(&self.path).ok()?;
        let payload = data.strip_prefix(self.key.as_bytes())?;
        let (sum, ptx) = payload.split_at_checked(8)?;
        if sum != fingerprint(ptx).to_le_bytes() {
            return None;
        }
        String::from_utf8(ptx.to_vec()).ok()
    }
    fn write(&self, ptx: &str) -> std::io::Result<()> {
        let dir = self.path.parent().unwrap();
        fs::create_dir_all(dir)?;
        let mut f = tempfile::NamedTempFile::new_in(dir)?;
        f.write_all(self.key.as_bytes())?;
        f.write_all(&fingerprint(ptx.as_bytes()).to_le_bytes())?;
        f.write_all(ptx.as_bytes())?;
        f.persist(&self.path)?;
        Ok(())
    }
}

impl Renderer {
    /// Reuse PTX across runs. A missing or read-only cache never prevents
    /// normal compilation. ASSERT_COMPILE=1 explicitly requires a cache hit.
    pub fn compile_cached(self, arch: &str, src: &str) -> Result<String> {
        let entry = Entry::new(self, arch, src);
        if let Some(ptx) = entry.as_ref().and_then(Entry::read) {
            return Ok(ptx);
        }
        if option("ASSERT_COMPILE", 0) != 0 {
            return Err("CUDA compiler cache miss with ASSERT_COMPILE set".into());
        }
        let ptx = self.compile(arch, src)?;
        if let Some(entry) = entry {
            let _ = entry.write(&ptx);
        }
        Ok(ptx)
    }
}

#[test]
fn validates_source_and_payload() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut entry = Entry {
        path: dir.path().join("cache"),
        key: "code one".to_owned(),
    };
    entry.write("ptx")?;
    assert_eq!(entry.read().as_deref(), Some("ptx"));
    entry.key = "code two".to_owned();
    assert!(entry.read().is_none());
    entry.write("new")?;
    let mut data = fs::read(&entry.path)?;
    data.pop();
    fs::write(&entry.path, data)?;
    assert!(entry.read().is_none());
    Ok(())
}
