//! Port of `tinygrad/runtime/support/compiler_llvm.py`: LLVM IR to an object file through libLLVM's C API,
//! loaded at run time as tinygrad's ctypes bindings load it. `LLVMCompiler` and `CPULLVMCompiler`;
//! `AMDLLVMCompiler` is not ported.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::OnceLock;

use libloading::Library;

use super::super::super::renderer::{CompileError, Compiler};
use super::c::dll;

type Ref = *mut c_void;
type LLVMBool = i32;

/// `LLVMCodeGenLevelDefault`, `LLVMRelocPIC`, `LLVMCodeModelDefault`, `LLVMObjectFile`,
/// `LLVMReturnStatusAction` and `LLVMDSError`
const CODEGEN_LEVEL_DEFAULT: u32 = 2;
const RELOC_PIC: u32 = 2;
const CODE_MODEL_DEFAULT: u32 = 0;
const OBJECT_FILE: u32 = 1;
const RETURN_STATUS_ACTION: u32 = 2;
const DS_ERROR: u32 = 0;

type DiagnosticHandler = unsafe extern "C" fn(Ref, *mut c_void);

macro_rules! llvm_api {
    ($($name:ident: fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        #[allow(non_snake_case)]
        pub(crate) struct Llvm {
            $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
            lib: Library,
        }
        fn load() -> Result<Llvm, String> {
            let lib = dll("llvm", &["LLVM-21", "LLVM-20", "LLVM-19", "LLVM-18", "LLVM-17", "LLVM-16", "LLVM-15", "LLVM-14", "LLVM"])?;
            // SAFETY: the documented llvm-c ABI; the Library is kept alive beside the symbols
            unsafe {
                Ok(Llvm {
                    $($name: *lib.get(stringify!($name).as_bytes()).map_err(|e| e.to_string())?,)*
                    lib,
                })
            }
        }
    };
}

llvm_api! {
    LLVMGetTargetFromTriple: fn(*const c_char, *mut Ref, *mut *mut c_char) -> LLVMBool;
    LLVMCreateTargetMachine: fn(Ref, *const c_char, *const c_char, *const c_char, u32, u32, u32) -> Ref;
    LLVMCreatePassBuilderOptions: fn() -> Ref;
    LLVMPassBuilderOptionsSetLoopUnrolling: fn(Ref, LLVMBool);
    LLVMPassBuilderOptionsSetLoopVectorization: fn(Ref, LLVMBool);
    LLVMPassBuilderOptionsSetSLPVectorization: fn(Ref, LLVMBool);
    LLVMPassBuilderOptionsSetVerifyEach: fn(Ref, LLVMBool);
    LLVMDisposePassBuilderOptions: fn(Ref);
    LLVMContextCreate: fn() -> Ref;
    LLVMContextDispose: fn(Ref);
    LLVMContextSetDiagnosticHandler: fn(Ref, DiagnosticHandler, *mut c_void);
    LLVMGetDiagInfoSeverity: fn(Ref) -> u32;
    LLVMGetDiagInfoDescription: fn(Ref) -> *mut c_char;
    LLVMDisposeMessage: fn(*mut c_char);
    LLVMCreateMemoryBufferWithMemoryRangeCopy: fn(*const c_char, usize, *const c_char) -> Ref;
    LLVMParseIRInContext: fn(Ref, Ref, *mut Ref, *mut *mut c_char) -> LLVMBool;
    LLVMCreateTargetDataLayout: fn(Ref) -> Ref;
    LLVMSetModuleDataLayout: fn(Ref, Ref);
    LLVMDisposeTargetData: fn(Ref);
    LLVMVerifyModule: fn(Ref, u32, *mut *mut c_char) -> LLVMBool;
    LLVMRunPasses: fn(Ref, *const c_char, Ref, Ref) -> Ref;
    LLVMTargetMachineEmitToMemoryBuffer: fn(Ref, Ref, u32, *mut *mut c_char, *mut Ref) -> LLVMBool;
    LLVMDisposeModule: fn(Ref);
    LLVMGetBufferStart: fn(Ref) -> *const c_char;
    LLVMGetBufferSize: fn(Ref) -> usize;
    LLVMDisposeMemoryBuffer: fn(Ref);
    LLVMGetHostCPUName: fn() -> *mut c_char;
    LLVMGetHostCPUFeatures: fn() -> *mut c_char;
}

/// `llvm.dll`, loaded once.
pub(crate) fn llvm() -> &'static Llvm {
    static LLVM: OnceLock<Result<Llvm, String>> = OnceLock::new();
    LLVM.get_or_init(load)
        .as_ref()
        .unwrap_or_else(|e| panic!("llvm not available: {e}"))
}

impl Llvm {
    /// A message LLVM allocated, as a String, disposed.
    fn take_message(&self, m: *mut c_char) -> String {
        if m.is_null() {
            return String::new();
        }
        // SAFETY: a NUL-terminated message from LLVM, freed with LLVMDisposeMessage
        unsafe {
            let s = CStr::from_ptr(m).to_string_lossy().into_owned();
            (self.LLVMDisposeMessage)(m);
            s
        }
    }

    /// `expect(x, err)` with an out-parameter error message
    fn expect(&self, failed: LLVMBool, err: *mut c_char) -> Result<(), String> {
        if failed != 0 {
            Err(self.take_message(err))
        } else {
            Ok(())
        }
    }

    /// `LLVMInitialize<target><component>()`, looked up by name as tinygrad's `getattr` does
    fn initialize(&self, target: &str, component: &str) {
        let name = format!("LLVMInitialize{target}{component}");
        // SAFETY: the target initializers take and return nothing
        unsafe {
            let f: libloading::Symbol<unsafe extern "C" fn()> = self
                .lib
                .get(name.as_bytes())
                .unwrap_or_else(|e| panic!("AttributeError: {name}: {e}"));
            f();
        }
    }
}

/// `handle_diag`: keeps the error-severity diagnostics in the compiler's list
unsafe extern "C" fn handle_diag(diag: Ref, arg: *mut c_void) {
    let l = llvm();
    // SAFETY: `arg` is the compiler's boxed message list, alive while its context is
    unsafe {
        if (l.LLVMGetDiagInfoSeverity)(diag) == DS_ERROR {
            let msg = l.take_message((l.LLVMGetDiagInfoDescription)(diag));
            (*(arg as *const RefCell<Vec<String>>))
                .borrow_mut()
                .push(msg);
        }
    }
}

/// `LLVMCompiler(arch, processor, feats, cache_key)`
pub struct LLVMCompiler {
    target_machine: Ref,
    pbo: Ref,
    passes: CString,
    context: Ref,
    diag_msgs: Box<RefCell<Vec<String>>>,
    cachekey: String,
}

impl LLVMCompiler {
    pub fn new(
        arch: &str,
        processor: &str,
        feats: &str,
        cache_key: Option<String>,
    ) -> LLVMCompiler {
        let l = llvm();
        let target_name = match arch {
            "arm64" => "AArch64",
            "x86_64" => "X86",
            "riscv64" => "riscv64",
            _ => "AMDGPU",
        };
        for component in [
            "Target",
            "TargetInfo",
            "TargetMC",
            "AsmParser",
            "AsmPrinter",
        ] {
            l.initialize(target_name, component);
        }
        let triple: &CStr = match arch {
            "arm64" => c"aarch64-none-unknown-elf",
            "x86_64" => c"x86_64-none-unknown-elf",
            "AMDGPU" => c"amdgcn-amd-amdhsa",
            _ => panic!("KeyError: {arch:?}"),
        };
        let (processor_c, feats_c) = (
            CString::new(processor).unwrap(),
            CString::new(feats).unwrap(),
        );
        let opt = super::super::super::helpers::getenv_int("LLVMOPT", 1);
        // SAFETY: LLVM C API calls on objects this compiler owns
        unsafe {
            let mut target: Ref = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            l.expect(
                (l.LLVMGetTargetFromTriple)(triple.as_ptr(), &mut target, &mut err),
                err,
            )
            .unwrap_or_else(|e| panic!("RuntimeError: {e}"));
            let target_machine = (l.LLVMCreateTargetMachine)(
                target,
                triple.as_ptr(),
                processor_c.as_ptr(),
                feats_c.as_ptr(),
                CODEGEN_LEVEL_DEFAULT,
                RELOC_PIC,
                CODE_MODEL_DEFAULT,
            );
            let pbo = (l.LLVMCreatePassBuilderOptions)();
            let passes = if opt != 0 {
                (l.LLVMPassBuilderOptionsSetLoopUnrolling)(pbo, 1);
                (l.LLVMPassBuilderOptionsSetLoopVectorization)(pbo, 1);
                (l.LLVMPassBuilderOptionsSetSLPVectorization)(pbo, 1);
                (l.LLVMPassBuilderOptionsSetVerifyEach)(pbo, 1);
                c"default<O2>".to_owned()
            } else {
                c"default<O0>".to_owned()
            };
            // a per-instance context instead of the global one, so parallel compilers share no state
            let context = (l.LLVMContextCreate)();
            let diag_msgs: Box<RefCell<Vec<String>>> = Box::default();
            (l.LLVMContextSetDiagnosticHandler)(
                context,
                handle_diag,
                &*diag_msgs as *const RefCell<Vec<String>> as *mut c_void,
            );
            let cachekey = cache_key.unwrap_or_else(|| {
                format!(
                    "compile_llvm_{processor}_{feats}{}",
                    if opt != 0 { "_opt" } else { "" }
                )
            });
            LLVMCompiler {
                target_machine,
                pbo,
                passes,
                context,
                diag_msgs,
                cachekey,
            }
        }
    }

    fn compile_ir(&self, src: &str) -> Result<Vec<u8>, String> {
        let l = llvm();
        self.diag_msgs.borrow_mut().clear();
        // SAFETY: LLVM C API calls; the module and buffers are disposed after use
        unsafe {
            let src_buf = (l.LLVMCreateMemoryBufferWithMemoryRangeCopy)(
                src.as_ptr().cast(),
                src.len(),
                c"src".as_ptr(),
            );
            let mut module: Ref = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            l.expect(
                (l.LLVMParseIRInContext)(self.context, src_buf, &mut module, &mut err),
                err,
            )?;
            let layout = (l.LLVMCreateTargetDataLayout)(self.target_machine);
            (l.LLVMSetModuleDataLayout)(module, layout);
            (l.LLVMDisposeTargetData)(layout);
            let mut err: *mut c_char = std::ptr::null_mut();
            let failed = (l.LLVMVerifyModule)(module, RETURN_STATUS_ACTION, &mut err);
            if failed != 0 {
                return Err(l.take_message(err));
            }
            l.take_message(err);
            if !(l.LLVMRunPasses)(module, self.passes.as_ptr(), self.target_machine, self.pbo)
                .is_null()
            {
                return Err("failed to run passes".into());
            }
            let mut obj_buf: Ref = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            l.expect(
                (l.LLVMTargetMachineEmitToMemoryBuffer)(
                    self.target_machine,
                    module,
                    OBJECT_FILE,
                    &mut err,
                    &mut obj_buf,
                ),
                err,
            )?;
            (l.LLVMDisposeModule)(module);
            let obj = std::slice::from_raw_parts(
                (l.LLVMGetBufferStart)(obj_buf).cast::<u8>(),
                (l.LLVMGetBufferSize)(obj_buf),
            )
            .to_vec();
            (l.LLVMDisposeMemoryBuffer)(obj_buf);
            let diags = self.diag_msgs.borrow();
            if !diags.is_empty() {
                return Err(format!("llvm diagnostic: {}", diags.join("\n")));
            }
            Ok(obj)
        }
    }
}

impl Drop for LLVMCompiler {
    fn drop(&mut self) {
        let l = llvm();
        // SAFETY: both were created by this compiler and are not used after it
        unsafe {
            (l.LLVMDisposePassBuilderOptions)(self.pbo);
            (l.LLVMContextDispose)(self.context);
        }
    }
}

impl Compiler for LLVMCompiler {
    fn cachekey(&self) -> Option<&str> {
        Some(&self.cachekey)
    }
    /// tinygrad's `LLVMCompiler.compile` raises RuntimeError, not CompileError; the CPU renderer is never
    /// searched by BEAM, which is what tells the two apart.
    fn compile(&self, src: &str) -> Result<Vec<u8>, CompileError> {
        Ok(self
            .compile_ir(src)
            .unwrap_or_else(|e| panic!("RuntimeError: {e}")))
    }
}

/// `CPULLVMCompiler(arch, cache_key)`, from the target's `<arch>,<cpu>[,<feats>...]`. A `native` cpu is the
/// host's name, with the host's features appended.
pub fn cpu_llvm_compiler(arch: &[&str], cache_key: Option<String>) -> LLVMCompiler {
    assert!(
        arch.len() >= 2,
        "invalid arch string: {:?}, expected '<arch>,<cpu>,[<feats>]' (eg. 'x86_64,znver2')",
        arch.join(",")
    );
    let (a, mut cpu, feats) = (arch[0], arch[1].to_string(), &arch[2..]);
    let mut featstr = feats
        .iter()
        .map(|f| {
            if f.starts_with('-') {
                f.to_string()
            } else {
                format!("+{f}")
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    if cpu == "native" {
        let l = llvm();
        // SAFETY: both return messages LLVM allocated
        unsafe {
            cpu = l.take_message((l.LLVMGetHostCPUName)());
            let host = l.take_message((l.LLVMGetHostCPUFeatures)());
            featstr = if featstr.is_empty() {
                host
            } else {
                format!("{featstr},{host}")
            };
        }
    }
    // +reserve-x18 here does the same thing as -ffixed-x18 in ClangCompiler
    let feats = format!(
        "{}{featstr}",
        if a == "arm64" { "+reserve-x18," } else { "" }
    );
    LLVMCompiler::new(a, &cpu, &feats, cache_key)
}
