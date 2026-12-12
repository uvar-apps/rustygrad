//! CUDA C compilation, PTX specialization, module loading and native launches.
use super::{CudaBuffer, Renderer, Target};
use crate::Result;
use cudarc::{
    driver::{CudaFunction, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts},
};
use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    process::Command,
    sync::{LazyLock, Mutex},
};

fn command(cmd: &mut Command) -> Result<Vec<u8>> {
    let out = cmd
        .output()
        .map_err(|e| format!("could not run {:?}: {e}", cmd.get_program()))?;
    if !out.status.success() {
        return Err(format!(
            "{:?} failed\n{}",
            cmd.get_program(),
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    Ok(out.stdout)
}

fn toolkit(name: &str) -> Command {
    Command::new(std::env::var_os("CUDA_PATH").map_or_else(
        || PathBuf::from(name),
        |p| PathBuf::from(p).join("bin").join(name),
    ))
}

impl Target {
    pub(super) fn arch(self) -> Result<String> {
        let (major, minor) = self.compute()?.context().compute_capability()?;
        Ok(format!("sm_{major}{minor}"))
    }
    /// Compile CUDA C to PTX. CUDA C custom kernels on the PTX target
    /// also take this route when they provide no native PTX implementation.
    pub fn compile_cuda(self, src: &str) -> Result<String> {
        if src.as_bytes().contains(&0) {
            return Err("embedded NUL in CUDA C".into());
        }
        let arch = self.arch()?;
        if self.renderer == Renderer::Nvcc {
            let dir = tempfile::tempdir()?;
            let input = dir.path().join("kernel.cu");
            let output = dir.path().join("kernel.ptx");
            fs::write(&input, src)?;
            command(
                toolkit("nvcc")
                    .arg(format!("-arch={arch}"))
                    .arg("--ptx")
                    .arg(&input)
                    .arg("-o")
                    .arg(&output),
            )?;
            return Ok(fs::read_to_string(output)?);
        }
        let mut includes = vec![
            "/opt/cuda/include".into(),
            "/usr/local/cuda/include".into(),
            "/usr/include".into(),
        ];
        if let Ok(root) = std::env::var("CUDA_PATH") {
            includes.insert(0, format!("{root}/include"));
        }
        let opts = CompileOptions {
            options: vec![format!(
                "--gpu-architecture={}",
                arch.replace("sm_", "compute_")
            )],
            include_paths: includes,
            ..Default::default()
        };
        Ok(compile_ptx_with_opts(src, opts)?.to_src())
    }

    pub fn specialize_ptx(self, src: &str) -> Result<String> {
        let arch = self.arch()?;
        let capability: u32 = arch[3..].parse()?;
        let version = match capability {
            120.. => "8.7",
            89.. => "7.8",
            _ => "7.5",
        };
        Ok(src.replace("TARGET", &arch).replace("VERSION", version))
    }

    pub fn assemble(self, ptx: &str) -> Result<Vec<u8>> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("kernel.ptx");
        let output = dir.path().join("kernel.cubin");
        fs::write(&input, self.specialize_ptx(ptx)?)?;
        command(
            toolkit("ptxas")
                .arg(format!("-arch={}", self.arch()?))
                .arg(&input)
                .arg("-o")
                .arg(&output),
        )?;
        Ok(fs::read(output)?)
    }

    pub fn load_ptx(self, ptx: &str, entry: &str) -> Result<Kernel> {
        let ptx = self.specialize_ptx(ptx.trim_end_matches('\0'))?;
        if ptx.as_bytes().contains(&0) {
            return Err("embedded NUL in PTX".into());
        }
        self.load(Ptx::from_src(ptx), entry)
    }

    /// # Safety
    /// The input must be a complete, trusted CUDA binary. The driver reads
    /// its length from the image header.
    pub unsafe fn load_cubin(self, cubin: &[u8], entry: &str) -> Result<Kernel> {
        if !cubin.starts_with(b"\x7fELF") || cubin.len() < 64 {
            return Err("invalid cubin header".into());
        }
        self.load(Ptx::from_binary(cubin.to_vec()), entry)
    }

    fn load(self, image: Ptx, entry: &str) -> Result<Kernel> {
        if entry.is_empty() || entry.as_bytes().contains(&0) {
            return Err("invalid kernel name".into());
        }
        let function = self
            .compute()?
            .context()
            .load_module(image)?
            .load_function(entry)?;
        Ok(Kernel {
            target: self,
            function,
        })
    }
}

pub fn disassemble(cubin: &[u8]) -> Result<String> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("kernel.cubin");
    fs::write(&input, cubin)?;
    Ok(String::from_utf8(command(toolkit("nvdisasm").arg(input))?)?)
}

/// Arguments are passed in declaration order, with the declared C ABI widths.
pub enum Arg<'a> {
    Buffer(&'a CudaBuffer),
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
}

#[derive(Clone)]
pub struct Kernel {
    target: Target,
    pub(super) function: CudaFunction,
}

impl Kernel {
    /// Launch a function on the target's compute queue.
    /// # Safety
    /// The argument list must match the function signature exactly. The
    /// kernel must obey allocation bounds, synchronization and initialization
    /// requirements for the supplied dimensions. It may not retain pointers.
    pub unsafe fn launch(&self, config: LaunchConfig, arguments: &[Arg<'_>]) -> Result<()> {
        let (x, y, z) = config.block_dim;
        let (gx, gy, gz) = config.grid_dim;
        if [x, y, z, gx, gy, gz].contains(&0)
            || x.saturating_mul(y).saturating_mul(z) > 1024
            || z > 64
            || gx > i32::MAX as u32
            || gy > 65535
            || gz > 65535
        {
            return Err("invalid CUDA launch dimensions".into());
        }
        let stream = self.target.compute()?;
        let mut launch = stream.launch_builder(&self.function);
        for arg in arguments {
            match arg {
                Arg::Buffer(buf) => {
                    if buf.target().ordinal != self.target.ordinal {
                        return Err("CUDA argument belongs to another device".into());
                    }
                    launch.arg(&buf.ptr)
                }
                Arg::U8(v) => launch.arg(v),
                Arg::I8(v) => launch.arg(v),
                Arg::U16(v) => launch.arg(v),
                Arg::I16(v) => launch.arg(v),
                Arg::U32(v) => launch.arg(v),
                Arg::I32(v) => launch.arg(v),
                Arg::U64(v) => launch.arg(v),
                Arg::I64(v) => launch.arg(v),
                Arg::F32(v) => launch.arg(v),
                Arg::F64(v) => launch.arg(v),
            };
        }
        // SAFETY: argument types and kernel contracts are the caller's responsibility.
        unsafe {
            launch.launch(config)?;
        }
        Ok(())
    }
}

#[derive(Hash, Eq, PartialEq)]
pub(super) enum Source {
    Cuda(String),
    Ptx(String),
}
type Cache = HashMap<(Target, Source), CudaFunction>;
pub(super) fn compile(target: Target, src: Source) -> Result<CudaFunction> {
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Default::default);
    let key = (target, src);
    if let Some(f) = CACHE.lock().unwrap().get(&key) {
        return Ok(f.clone());
    }
    let debug = std::env::var("DEBUG")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let ptx = match &key.1 {
        Source::Cuda(s) => {
            if debug >= 4 {
                eprintln!("{s}");
            }
            target.compile_cuda(s)?
        }
        Source::Ptx(s) => target.specialize_ptx(s)?,
    };
    if debug >= 5 || (debug >= 4 && matches!(&key.1, Source::Ptx(_))) {
        eprintln!("{ptx}");
    }
    let f = match target.load_ptx(&ptx, "run") {
        Ok(k) => k.function,
        Err(e) if matches!(key.1, Source::Ptx(_)) => {
            if let Err(detail) = target.assemble(&ptx) {
                return Err(format!("{e}\n{detail}\n{ptx}").into());
            }
            return Err(e);
        }
        Err(e) => return Err(e),
    };
    let mut cache = CACHE.lock().unwrap();
    if cache.len() >= 256 {
        cache.clear();
    }
    cache.insert(key, f.clone());
    Ok(f)
}
