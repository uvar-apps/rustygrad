//! HIPRTC and hipcc produce native AMDGPU code objects for the same launch ABI.
use super::{
    Renderer, RocmBuffer, Target,
    ffi::{Ptr, hip, root, rtc},
};
use crate::{
    Result,
    gpu::{cache::Entry, option},
};
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::CString,
    fs,
    process::Command,
    ptr::{null, null_mut},
    rc::Rc,
};

fn check(status: i32) -> Result<()> {
    if status != 0 {
        return Err(format!("HIPRTC error {status}").into());
    }
    Ok(())
}
struct Source(Ptr);
impl Drop for Source {
    fn drop(&mut self) {
        // SAFETY: created successfully and destroyed exactly once.
        unsafe {
            (rtc().unwrap().hiprtcDestroyProgram)(&mut self.0);
        }
    }
}
fn compile_rtc(arch: &str, src: &str) -> Result<Vec<u8>> {
    let r = rtc()?;
    let mut program = null_mut();
    let src = CString::new(src)?;
    let arch = CString::new(format!("--gpu-architecture={arch}"))?;
    let flags = [arch.as_ptr(), c"--std=c++17".as_ptr(), c"-O3".as_ptr()];
    // SAFETY: NUL terminated inputs live until after compilation. HIPRTC
    // reports byte lengths for both outputs before writing into the vectors.
    unsafe {
        check((r.hiprtcCreateProgram)(
            &mut program,
            src.as_ptr(),
            c"rustygrad.hip".as_ptr(),
            0,
            null(),
            null(),
        ))?;
        let program = Source(program);
        let status = (r.hiprtcCompileProgram)(program.0, flags.len() as i32, flags.as_ptr());
        let mut len = 0;
        if status != 0 {
            check((r.hiprtcGetProgramLogSize)(program.0, &mut len))?;
            let mut log = vec![0; len];
            check((r.hiprtcGetProgramLog)(program.0, log.as_mut_ptr()))?;
            return Err(format!("HIPRTC error {status}: {}", String::from_utf8_lossy(&log)).into());
        }
        check((r.hiprtcGetCodeSize)(program.0, &mut len))?;
        let mut code = vec![0; len];
        check((r.hiprtcGetCode)(program.0, code.as_mut_ptr()))?;
        Ok(code)
    }
}
fn command(cmd: &mut Command) -> Result<Vec<u8>> {
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(format!("{cmd:?}: {}", String::from_utf8_lossy(&out.stderr)).into());
    }
    Ok(out.stdout)
}
fn validate_arch(arch: &str) -> Result<()> {
    if !arch.starts_with("gfx")
        || !arch
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || ":+-".contains(c))
    {
        return Err("invalid GPU architecture".into());
    }
    Ok(())
}
fn llvm(tool: &str) -> std::path::PathBuf {
    ["lib/llvm/bin", "llvm/bin"]
        .into_iter()
        .map(|p| root().join(p).join(tool))
        .find(|p| p.exists())
        .unwrap_or_else(|| tool.into())
}

enum HipccOutput {
    Code,
    Assembly,
    Freestanding,
}
fn hipcc(arch: &str, src: &str, output: HipccOutput) -> Result<Vec<u8>> {
    validate_arch(arch)?;
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("kernel.hip");
    let result = dir.path().join("kernel.out");
    let mut cmd = Command::new(root().join("bin/hipcc"));
    cmd.args(["-O3", "-std=c++17", "--genco", "--no-gpu-bundle-output"])
        .arg(format!("--offload-arch={arch}"));
    if matches!(output, HipccOutput::Freestanding) {
        fs::write(&input, src)?;
        cmd.args(["-nogpuinc", "-mcumode", "-D__HIPCC_RTC__"]);
    } else {
        fs::write(&input, format!("#include <hip/hip_runtime.h>\n{src}"))?;
        if matches!(output, HipccOutput::Assembly) {
            cmd.arg("-S");
        }
    }
    command(cmd.arg(input).arg("-o").arg(&result))?;
    Ok(fs::read(result)?)
}

/// Assemble and link AMDGPU ISA text including its HSA kernel descriptors.
pub fn assemble_amdgpu(arch: &str, src: &str) -> Result<Vec<u8>> {
    validate_arch(arch)?;
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("kernel.s");
    let object = dir.path().join("kernel.o");
    let output = dir.path().join("kernel.hsaco");
    fs::write(&input, src)?;
    command(
        Command::new(llvm("llvm-mc"))
            .args(["-triple=amdgcn-amd-amdhsa", "-filetype=obj"])
            .arg(format!("-mcpu={arch}"))
            .arg(input)
            .arg("-o")
            .arg(&object),
    )?;
    command(
        Command::new(llvm("ld.lld"))
            .arg("-shared")
            .arg(object)
            .arg("-o")
            .arg(&output),
    )?;
    Ok(fs::read(output)?)
}

/// tinygrad's HIP renderer declares its own vector types and builtins.
pub fn compile_freestanding(arch: &str, src: &str) -> Result<Vec<u8>> {
    if src.trim_start().starts_with(".text") || src.trim_start().starts_with(".amdgcn_target") {
        return assemble_amdgpu(arch, src);
    }
    hipcc(arch, src, HipccOutput::Freestanding)
}
impl Renderer {
    pub fn compile(self, arch: &str, src: &str) -> Result<Vec<u8>> {
        match self {
            Self::Hiprtc => {
                validate_arch(arch)?;
                compile_rtc(arch, src)
            }
            Self::Hipcc => hipcc(arch, src, HipccOutput::Code),
            Self::Amdgcn => assemble_amdgpu(
                arch,
                &String::from_utf8(hipcc(arch, src, HipccOutput::Assembly)?)?,
            ),
        }
    }
    pub fn compile_cached(self, arch: &str, src: &str) -> Result<Vec<u8>> {
        let version = match self {
            Self::Hiprtc => {
                let (mut a, mut b) = (0, 0);
                // SAFETY: both version outputs are writable integers.
                unsafe {
                    check((rtc()?.hiprtcVersion)(&mut a, &mut b))?;
                }
                format!("{a}.{b}")
            }
            Self::Hipcc | Self::Amdgcn => String::from_utf8(command(
                Command::new(root().join("bin/hipcc")).arg("--version"),
            )?)?,
        };
        let mut runtime = 0;
        // SAFETY: writable integer for the HIP runtime version.
        unsafe {
            let h = hip()?;
            h.check((h.hipRuntimeGetVersion)(&mut runtime))?;
        }
        let id = format!("v2\0{self:?}\0{arch}\0{version}\0{runtime}\0{:?}", root());
        let entry = Entry::new("rocm", &id, src);
        if let Some(code) = entry.as_ref().and_then(Entry::read) {
            return Ok(code);
        }
        if option("ASSERT_COMPILE", 0) != 0 {
            return Err("ROCm compiler cache miss with ASSERT_COMPILE set".into());
        }
        let code = self.compile(arch, src)?;
        if let Some(entry) = entry {
            let _ = entry.write(&code);
        }
        Ok(code)
    }
}
pub fn disassemble(code: &[u8]) -> Result<String> {
    let tmp = tempfile::NamedTempFile::new()?;
    fs::write(tmp.path(), code)?;
    let tool = llvm("llvm-objdump");
    Ok(String::from_utf8(command(
        Command::new(tool).arg("-d").arg(tmp.path()),
    )?)?)
}
struct Module {
    target: Target,
    handle: Ptr,
}
impl Drop for Module {
    fn drop(&mut self) {
        if let Ok(rt) = self.target.runtime() {
            let _ = rt.sync(rt.compute);
            // SAFETY: releases the module after its last kernel and dispatch.
            unsafe {
                (rt.h.hipModuleUnload)(self.handle);
            }
        }
    }
}
#[derive(Clone)]
pub struct Kernel {
    module: Rc<Module>,
    function: Ptr,
}
impl Target {
    pub fn emit_assembly(self, src: &str) -> Result<String> {
        Ok(String::from_utf8(hipcc(
            &self.runtime()?.arch,
            src,
            HipccOutput::Assembly,
        )?)?)
    }
    pub fn assemble(self, src: &str) -> Result<Vec<u8>> {
        assemble_amdgpu(&self.runtime()?.arch, src)
    }
    pub fn compile_hip(self, src: &str) -> Result<Vec<u8>> {
        self.renderer.compile(&self.runtime()?.arch, src)
    }
    /// # Safety
    /// The supplied object must be a valid trusted AMDGPU code object for this device.
    pub unsafe fn load_code(self, code: &[u8], entry: &str) -> Result<Kernel> {
        if !code.starts_with(b"\x7fELF") {
            return Err("expected an ELF code object".into());
        }
        let entry = CString::new(entry)?;
        let h = self.runtime()?.h;
        let (mut handle, mut function) = (null_mut(), null_mut());
        // SAFETY: object validity is the caller's contract. The module is
        // retained by all kernels loaded from it.
        unsafe {
            h.check((h.hipModuleLoadData)(
                &mut handle,
                code.as_ptr().cast_mut().cast(),
            ))?;
            let module = Rc::new(Module {
                target: self,
                handle,
            });
            h.check((h.hipModuleGetFunction)(
                &mut function,
                handle,
                entry.as_ptr(),
            ))?;
            Ok(Kernel { module, function })
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}
pub enum Arg<'a> {
    Buffer(&'a RocmBuffer),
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
impl Kernel {
    pub fn handle(&self) -> Ptr {
        self.function
    }
    /// # Safety
    /// Match the kernel signature and launch geometry. All accesses must
    /// be in bounds, race free and ordered on the target's compute stream.
    pub unsafe fn launch(&self, config: LaunchConfig, arguments: &[Arg<'_>]) -> Result<()> {
        let mut words = Vec::with_capacity(arguments.len());
        for arg in arguments {
            words.push(match *arg {
                Arg::Buffer(b) => {
                    if b.target().ordinal != self.module.target.ordinal {
                        return Err("foreign HIP buffer".into());
                    }
                    b.device_ptr()
                }
                Arg::U8(v) => v as u64,
                Arg::I8(v) => v as u64,
                Arg::U16(v) => v as u64,
                Arg::I16(v) => v as u64,
                Arg::U32(v) => v as u64,
                Arg::I32(v) => v as u64,
                Arg::U64(v) => v,
                Arg::I64(v) => v as u64,
                Arg::F32(v) => v.to_bits() as u64,
                Arg::F64(v) => v.to_bits(),
            });
        }
        // SAFETY: the caller guarantees ABI and memory validity.
        unsafe { self.issue(config, &words) }
    }
    pub(super) unsafe fn issue(&self, cfg: LaunchConfig, args: &[u64]) -> Result<()> {
        let rt = self.module.target.runtime()?;
        let (gx, gy, gz) = cfg.grid_dim;
        let (bx, by, bz) = cfg.block_dim;
        if [gx, gy, gz, bx, by, bz].contains(&0) {
            return Err("empty HIP launch dimension".into());
        }
        let mut params: Vec<Ptr> = args
            .iter()
            .map(|v| std::ptr::from_ref(v).cast_mut().cast())
            .collect();
        // SAFETY: HIP copies each scalar from its little-endian argument slot
        // before returning. Buffers are retained or freed in stream order.
        unsafe {
            rt.h.check((rt.h.hipModuleLaunchKernel)(
                self.function,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                cfg.shared_mem_bytes,
                rt.compute,
                params.as_mut_ptr(),
                null_mut(),
            ))
        }
    }
}
pub(super) fn compile(target: Target, source: String) -> Result<Kernel> {
    thread_local! {static MODULES:RefCell<HashMap<(Target,String),Kernel>>=RefCell::new(HashMap::new());}
    let key = (target, source);
    if let Some(k) = MODULES.with_borrow(|m| m.get(&key).cloned()) {
        return Ok(k);
    }
    if option("DEBUG", 0) >= 4 {
        eprintln!("{}", key.1)
    }
    let code = target
        .renderer
        .compile_cached(&target.runtime()?.arch, &key.1)?;
    if option("DEBUG", 0) >= 5 {
        eprintln!("{}", disassemble(&code)?)
    }
    // SAFETY: produced by the selected compiler for this device.
    let k = unsafe { target.load_code(&code, "run")? };
    MODULES.with_borrow_mut(|m| {
        if m.len() >= 512 {
            m.clear()
        }
        m.insert(key, k.clone());
    });
    Ok(k)
}
