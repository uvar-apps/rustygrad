//! Port of `tinygrad/runtime/support/compiler_amd.py`: HIP source (or `.text` assembly) to an AMD code
//! object through comgr, with tinygrad's options. `HIPCCCompiler` (the `hipcc` subprocess) is not ported.

use std::ffi::{CStr, CString, c_char};
use std::sync::OnceLock;

use libloading::Library;

use super::super::super::renderer::{CompileError, Compiler};
use super::c::{dll, rocm_path};

/// `amd_comgr_status_t`
type Status = i32;
/// `amd_comgr_data_t`, `amd_comgr_data_set_t` and `amd_comgr_action_info_t`: `struct { uint64_t handle; }`, by value
type Handle = u64;

/// The enum values tinygrad takes from `autogen/comgr.py`, or from `autogen/comgr_3.py` when comgr's major
/// version is 3 or more (comgr 3 renumbered them).
struct Enums {
    language_hip: u32,
    data_kind_source: u32,
    data_kind_log: u32,
    data_kind_executable: u32,
    action_assemble_source_to_relocatable: u32,
    action_compile_source_with_device_libs_to_bc: u32,
    action_codegen_bc_to_relocatable: u32,
    action_link_relocatable_to_executable: u32,
}

const COMGR_2: Enums = Enums {
    language_hip: 4,
    data_kind_source: 1,
    data_kind_log: 5,
    data_kind_executable: 8,
    action_assemble_source_to_relocatable: 10,
    action_compile_source_with_device_libs_to_bc: 15,
    action_codegen_bc_to_relocatable: 6,
    action_link_relocatable_to_executable: 9,
};

const COMGR_3: Enums = Enums {
    language_hip: 3,
    data_kind_source: 1,
    data_kind_log: 5,
    data_kind_executable: 8,
    action_assemble_source_to_relocatable: 8,
    action_compile_source_with_device_libs_to_bc: 12,
    action_codegen_bc_to_relocatable: 4,
    action_link_relocatable_to_executable: 7,
};

macro_rules! comgr_api {
    ($($name:ident: fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        struct Comgr {
            $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
            enums: &'static Enums,
            _lib: Library,
        }
        fn load() -> Result<Comgr, String> {
            let path = format!("{}/lib/libamd_comgr.so", rocm_path());
            let lib = dll("comgr", &[&path, "amd_comgr"])?;
            // SAFETY: the documented C ABI of amd_comgr.h; the Library is kept alive beside the symbols
            unsafe {
                let get_version: unsafe extern "C" fn(*mut usize, *mut usize) =
                    *lib.get(b"amd_comgr_get_version").map_err(|e| e.to_string())?;
                let (mut major, mut minor) = (0usize, 0usize);
                get_version(&mut major, &mut minor);
                Ok(Comgr {
                    $($name: *lib.get(stringify!($name).as_bytes()).map_err(|e| e.to_string())?,)*
                    enums: if major >= 3 { &COMGR_3 } else { &COMGR_2 },
                    _lib: lib,
                })
            }
        }
    };
}

comgr_api! {
    amd_comgr_status_string: fn(Status, *mut *const c_char) -> Status;
    amd_comgr_create_action_info: fn(*mut Handle) -> Status;
    amd_comgr_action_info_set_language: fn(Handle, u32) -> Status;
    amd_comgr_action_info_set_isa_name: fn(Handle, *const c_char) -> Status;
    amd_comgr_action_info_set_logging: fn(Handle, bool) -> Status;
    amd_comgr_action_info_set_option_list: fn(Handle, *const *const c_char, usize) -> Status;
    amd_comgr_create_data_set: fn(*mut Handle) -> Status;
    amd_comgr_create_data: fn(u32, *mut Handle) -> Status;
    amd_comgr_set_data: fn(Handle, usize, *const c_char) -> Status;
    amd_comgr_set_data_name: fn(Handle, *const c_char) -> Status;
    amd_comgr_data_set_add: fn(Handle, Handle) -> Status;
    amd_comgr_do_action: fn(u32, Handle, Handle, Handle) -> Status;
    amd_comgr_action_data_get_data: fn(Handle, u32, usize, *mut Handle) -> Status;
    amd_comgr_get_data: fn(Handle, *mut usize, *mut c_char) -> Status;
    amd_comgr_release_data: fn(Handle) -> Status;
    amd_comgr_destroy_data_set: fn(Handle) -> Status;
    amd_comgr_destroy_action_info: fn(Handle) -> Status;
}

/// `comgr.dll`, loaded once; `Err` holds tinygrad's `emsg`.
fn comgr() -> Result<&'static Comgr, String> {
    static COMGR: OnceLock<Result<Comgr, String>> = OnceLock::new();
    COMGR.get_or_init(load).as_ref().map_err(Clone::clone)
}

impl Comgr {
    /// `check(status)`
    fn check(&self, status: Status) -> Result<(), String> {
        if status == 0 {
            return Ok(());
        }
        let mut s: *const c_char = std::ptr::null();
        // SAFETY: comgr returns a static string for any status
        let msg = unsafe {
            (self.amd_comgr_status_string)(status, &mut s);
            if s.is_null() {
                String::new()
            } else {
                CStr::from_ptr(s).to_string_lossy().into_owned()
            }
        };
        Err(format!("comgr fail {status}, {msg}"))
    }

    /// `_get_comgr_data(data_set, data_type)`
    fn get_data(&self, data_set: Handle, kind: u32) -> Result<Vec<u8>, String> {
        let mut data: Handle = 0;
        let mut sz = 0usize;
        // SAFETY: comgr fills `data` and `sz`; the buffer is `sz` bytes long
        unsafe {
            self.check((self.amd_comgr_action_data_get_data)(
                data_set, kind, 0, &mut data,
            ))?;
            self.check((self.amd_comgr_get_data)(
                data,
                &mut sz,
                std::ptr::null_mut(),
            ))?;
            let mut buf = vec![0u8; sz];
            self.check((self.amd_comgr_get_data)(
                data,
                &mut sz,
                buf.as_mut_ptr().cast(),
            ))?;
            self.check((self.amd_comgr_release_data)(data))?;
            Ok(buf)
        }
    }

    /// `set_options(action_info, options)`: the options split on single spaces, as a list
    fn set_options(&self, action_info: Handle, options: &str) -> Result<(), String> {
        let list: Vec<CString> = options
            .split(' ')
            .map(|o| CString::new(o).unwrap())
            .collect();
        let ptrs: Vec<*const c_char> = list.iter().map(|c| c.as_ptr()).collect();
        // SAFETY: `ptrs` points into `list`, which outlives the call
        self.check(unsafe {
            (self.amd_comgr_action_info_set_option_list)(action_info, ptrs.as_ptr(), ptrs.len())
        })
    }
}

/// `compile_hip(prg, arch, asm)`: HIP source, or assembly when `asm`, to an executable code object.
pub fn compile_hip(prg: &str, arch: &str, asm: bool) -> Result<Vec<u8>, String> {
    let c = comgr()?;
    let e = c.enums;
    let mut action_info: Handle = 0;
    let (mut data_set_src, mut data_set_bc, mut data_set_reloc, mut data_set_exec): (
        Handle,
        Handle,
        Handle,
        Handle,
    ) = (0, 0, 0, 0);
    let mut data_src: Handle = 0;
    let isa = CString::new(format!("amdgcn-amd-amdhsa--{arch}")).unwrap();
    // SAFETY: each handle is created by comgr before use and released below
    unsafe {
        c.check((c.amd_comgr_create_action_info)(&mut action_info))?;
        c.check((c.amd_comgr_action_info_set_language)(
            action_info,
            e.language_hip,
        ))?;
        c.check((c.amd_comgr_action_info_set_isa_name)(
            action_info,
            isa.as_ptr(),
        ))?;
        c.check((c.amd_comgr_action_info_set_logging)(action_info, true))?;

        c.check((c.amd_comgr_create_data_set)(&mut data_set_src))?;
        c.check((c.amd_comgr_create_data_set)(&mut data_set_bc))?;
        c.check((c.amd_comgr_create_data_set)(&mut data_set_reloc))?;
        c.check((c.amd_comgr_create_data_set)(&mut data_set_exec))?;

        c.check((c.amd_comgr_create_data)(e.data_kind_source, &mut data_src))?;
        c.check((c.amd_comgr_set_data)(
            data_src,
            prg.len(),
            prg.as_ptr().cast(),
        ))?;

        if asm {
            c.check((c.amd_comgr_set_data_name)(data_src, c"<null>.s".as_ptr()))?;
            c.check((c.amd_comgr_data_set_add)(data_set_src, data_src))?;
            let status = (c.amd_comgr_do_action)(
                e.action_assemble_source_to_relocatable,
                action_info,
                data_set_src,
                data_set_reloc,
            );
            if status != 0 {
                println!(
                    "{}",
                    String::from_utf8_lossy(&c.get_data(data_set_reloc, e.data_kind_log)?)
                );
                return Err("assemble failed".into());
            }
        } else {
            c.check((c.amd_comgr_set_data_name)(data_src, c"<null>".as_ptr()))?;
            c.check((c.amd_comgr_data_set_add)(data_set_src, data_src))?;
            // -include hiprtc_runtime.h was removed
            let options = [
                "-O3",
                "-mcumode",
                "--hip-version=6.0.32830",
                "-DHIP_VERSION_MAJOR=6",
                "-DHIP_VERSION_MINOR=0",
                "-DHIP_VERSION_PATCH=32830",
                "-D__HIPCC_RTC__",
                "-std=c++14",
                "-nogpuinc",
                "-Wno-gnu-line-marker",
                "-Wno-missing-prototypes",
                &format!("--offload-arch={arch}"),
                "-I/opt/rocm/include",
                "-Xclang -disable-llvm-passes",
                "-Xclang -aux-triple",
                "-Xclang x86_64-unknown-linux-gnu",
            ];
            c.set_options(action_info, &options.join(" "))?;
            let status = (c.amd_comgr_do_action)(
                e.action_compile_source_with_device_libs_to_bc,
                action_info,
                data_set_src,
                data_set_bc,
            );
            if status != 0 {
                println!(
                    "{}",
                    String::from_utf8_lossy(&c.get_data(data_set_bc, e.data_kind_log)?)
                );
                return Err("compile failed".into());
            }
            c.set_options(action_info, "-O3 -mllvm -amdgpu-internalize-symbols")?;
            c.check((c.amd_comgr_do_action)(
                e.action_codegen_bc_to_relocatable,
                action_info,
                data_set_bc,
                data_set_reloc,
            ))?;
        }

        c.set_options(action_info, "")?;
        c.check((c.amd_comgr_do_action)(
            e.action_link_relocatable_to_executable,
            action_info,
            data_set_reloc,
            data_set_exec,
        ))?;
        let ret = c.get_data(data_set_exec, e.data_kind_executable)?;
        c.check((c.amd_comgr_release_data)(data_src))?;
        for x in [data_set_src, data_set_bc, data_set_reloc, data_set_exec] {
            c.check((c.amd_comgr_destroy_data_set)(x))?;
        }
        c.check((c.amd_comgr_destroy_action_info)(action_info))?;
        Ok(ret)
    }
}

/// `HIPCompiler(arch)`
pub struct HIPCompiler {
    pub arch: String,
    cachekey: String,
}

impl HIPCompiler {
    /// Fails as tinygrad's assert does when comgr cannot be loaded.
    pub fn new(arch: &str) -> HIPCompiler {
        if let Err(emsg) = comgr() {
            panic!("AssertionError: comgr not available: {emsg}");
        }
        HIPCompiler {
            arch: arch.to_string(),
            cachekey: format!("compile_hip_{arch}"),
        }
    }
}

impl Compiler for HIPCompiler {
    fn cachekey(&self) -> Option<&str> {
        Some(&self.cachekey)
    }
    fn compile(&self, src: &str) -> Result<Vec<u8>, CompileError> {
        compile_hip(
            src,
            &self.arch,
            src.split('\n').next().unwrap_or("").trim() == ".text",
        )
        .map_err(CompileError)
    }
}
