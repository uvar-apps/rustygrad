//! Port of `tinygrad/runtime/ops_cpu.py`: a CPU program loaded into executable host memory (`CPUProgram`) and the
//! CPU device (`CPUDevice`), with `engine/realize.py`'s `get_runtime` for it until `Device` and the engine are ported.
//!
//! Not ported: the remote CPU (`CPU:host:port`), the profiler events, and `Compiled`'s timeline (`synchronize`
//! has nothing to wait for while every program runs synchronously).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::OnceLock;

use libloading::Library;

use super::super::device::{BufferSpec, BufferStorage, HostAllocator};
use super::super::dtype::DType;
use super::super::renderer::{SigEntry, TinyELF};
use super::super::uop::Ops;
use super::super::uop::ops::UOp;
use super::support::c;
use super::support::elf::jit_loader;

/// `CPUProgram.rt_lib, CPUProgram.libm` and the libc `autogen/libc.py` loads: tinygrad loads them when `ops_cpu` is
/// imported, and they join `DLL._loaded_`, which resolves the programs' external symbols.
fn class_libs() -> &'static (Option<&'static Library>, Option<&'static Library>) {
    static LIBS: OnceLock<(Option<&'static Library>, Option<&'static Library>)> = OnceLock::new();
    LIBS.get_or_init(|| {
        let _ = c::load("libc", &["c"]);
        (c::load("rt", &["gcc_s"]).ok(), c::load("m", &["m"]).ok())
    })
}

/// `CPUProgram`
pub struct CPUProgram {
    pub name: String,
    pub signature: Vec<SigEntry>,
    pub profile_key: Option<[u8; 32]>,
    pub links: BTreeMap<String, Rc<CPUProgram>>,
    lvp: bool,
    /// where the program is loaded, `self.buf`
    pub buf: BufferStorage,
    fxn: unsafe extern "C" fn(*mut u8),
}

impl CPUProgram {
    /// `_load(lib, base)`: an object file relocated to run at `base`, against the loaded libraries and the linked
    /// programs; anything else is already code.
    fn load(lib: &[u8], base: u64, links: &BTreeMap<String, Rc<CPUProgram>>) -> Vec<u8> {
        if lib.len() < 4 || &lib[..4] != b"\x7fELF" {
            return lib.to_vec();
        }
        let libs: Vec<&Library> = c::loaded().into_iter().map(|(_, l)| l).collect();
        let link_syms = |n: &str| links.get(n).map(|p| p.buf.buf);
        jit_loader(lib, base, &libs, Some(&link_syms))
    }

    /// `CPUProgram(dev, obj, links)`
    pub fn new(
        dev: &CPUDevice,
        obj: &TinyELF,
        links: BTreeMap<String, Rc<CPUProgram>>,
    ) -> CPUProgram {
        let (rt_lib, _) = class_libs();
        let buf = dev.allocator.alloc(
            obj.lib.len(),
            &BufferSpec {
                nolru: true,
                ..Default::default()
            },
        );
        let loaded = Self::load(&obj.lib, buf.buf, &links);
        buf.host.expect("host memory").write(0, &loaded);

        // RWX pages are unrepresentable on apple silicon, so flip the written pages to R-X
        // SAFETY: the pages are this program's, just written
        if unsafe {
            libc::mprotect(
                buf.buf as *mut libc::c_void,
                obj.lib.len(),
                libc::PROT_READ | libc::PROT_EXEC,
            )
        } != 0
        {
            panic!("OSError: mprotect: {}", std::io::Error::last_os_error());
        }
        // __clear_cache is a compiler support routine, in libgcc_s on linux; msync is the POSIX fallback
        match c::loaded()
            .iter()
            .any(|(n, _)| n == "rt")
            .then_some(*rt_lib)
            .flatten()
        {
            Some(rt) => {
                // SAFETY: __clear_cache(begin, end) only flushes the instruction cache over the range
                let f = unsafe {
                    rt.get::<unsafe extern "C" fn(*mut libc::c_void, *mut libc::c_void)>(
                        b"__clear_cache",
                    )
                }
                .unwrap_or_else(|e| panic!("AttributeError: __clear_cache: {e}"));
                unsafe {
                    f(
                        buf.buf as *mut libc::c_void,
                        (buf.buf + loaded.len() as u64) as *mut libc::c_void,
                    )
                };
            }
            // SAFETY: the range is mapped
            None => unsafe {
                libc::msync(
                    buf.buf as *mut libc::c_void,
                    loaded.len(),
                    libc::MS_SYNC | libc::MS_INVALIDATE,
                );
            },
        }
        // SAFETY: the loaded code starts with the program's entry point, which takes the packed arguments
        let fxn = unsafe {
            std::mem::transmute::<usize, unsafe extern "C" fn(*mut u8)>(buf.buf as usize)
        };
        CPUProgram {
            name: obj.name.clone(),
            signature: obj.signature.clone(),
            profile_key: obj.profile_key,
            links,
            lvp: obj.target.renderer == "LVP",
            buf,
            fxn,
        }
    }

    /// `__call__(*args, global_size, local_size, wait)`: the arguments packed at their `iter_sig` offsets (a
    /// buffer's address, or an ALU argument's value), then one call. With `wait`, the seconds it took.
    ///
    /// # Safety
    /// The program reads and writes whatever memory its arguments point to.
    pub unsafe fn call(
        &self,
        args: &[i128],
        _global_size: [usize; 3],
        _local_size: [usize; 3],
        wait: bool,
    ) -> Option<f64> {
        let hdr = if self.lvp { 12 } else { 0 };
        let mut kernargs = vec![0u8; hdr + args.len() * 8];
        if self.lvp {
            let a = kernargs.as_ptr() as u64 + hdr as u64;
            kernargs[0..4].copy_from_slice(&(a as u32).to_le_bytes());
            kernargs[4..8].copy_from_slice(&((a >> 32) as u32).to_le_bytes());
            kernargs[8..12].copy_from_slice(&((args.len() * 2) as u32).to_le_bytes());
        }
        assert_eq!(
            args.len(),
            self.signature.len(),
            "struct.error: pack_into expected {} items for packing (got {})",
            self.signature.len(),
            args.len()
        );
        for ((off, dt), &v) in TinyELF::iter_sig(&self.signature, 0).into_iter().zip(args) {
            let b = pack(dt, v);
            kernargs[hdr + off..hdr + off + b.len()].copy_from_slice(&b);
        }
        let st = std::time::Instant::now();
        // SAFETY: the caller's
        unsafe { (self.fxn)(kernargs.as_mut_ptr()) };
        wait.then(|| st.elapsed().as_secs_f64())
    }
}

/// `struct.pack(dt.fmt, v)`, native byte order (little-endian here)
fn pack(dt: DType, v: i128) -> Vec<u8> {
    let fmt = dt
        .fmt()
        .unwrap_or_else(|| panic!("{dt} has no struct format"));
    let range = |lo: i128, hi: i128| {
        assert!(
            lo <= v && v <= hi,
            "struct.error: '{fmt}' format requires {lo} <= number <= {hi}"
        );
        v
    };
    match fmt {
        '?' => vec![(v != 0) as u8],
        'b' => (range(i8::MIN as i128, i8::MAX as i128) as i8)
            .to_le_bytes()
            .to_vec(),
        'B' => (range(0, u8::MAX as i128) as u8).to_le_bytes().to_vec(),
        'h' => (range(i16::MIN as i128, i16::MAX as i128) as i16)
            .to_le_bytes()
            .to_vec(),
        'H' => (range(0, u16::MAX as i128) as u16).to_le_bytes().to_vec(),
        'i' => (range(i32::MIN as i128, i32::MAX as i128) as i32)
            .to_le_bytes()
            .to_vec(),
        'I' => (range(0, u32::MAX as i128) as u32).to_le_bytes().to_vec(),
        'q' => (range(i64::MIN as i128, i64::MAX as i128) as i64)
            .to_le_bytes()
            .to_vec(),
        'Q' => (range(0, u64::MAX as i128) as u64).to_le_bytes().to_vec(),
        'f' => (v as f32).to_le_bytes().to_vec(),
        'd' => (v as f64).to_le_bytes().to_vec(),
        f => panic!("packing a '{f}' argument is not ported yet"),
    }
}

/// `CPUDevice`
pub struct CPUDevice {
    pub device: String,
    pub arch: String,
    pub allocator: HostAllocator,
}

impl CPUDevice {
    /// `CPUDevice(device)`: the arch is the machine (`x86_64`, `arm64`, ...) and `native`.
    pub fn new(device: &str) -> CPUDevice {
        if device.split(':').count() == 3 {
            panic!("the remote CPU device ({device}) is not ported yet");
        }
        class_libs();
        let m = std::env::consts::ARCH;
        let machine = match m {
            "x86_64" => "x86_64",
            "aarch64" => "arm64",
            other => other,
        };
        CPUDevice {
            device: device.to_string(),
            arch: format!("{machine},native"),
            allocator: HostAllocator,
        }
    }

    /// `Compiled.runtime(obj, links)`
    pub fn runtime(
        &self,
        obj: &TinyELF,
        links: BTreeMap<String, Rc<CPUProgram>>,
    ) -> Rc<CPUProgram> {
        Rc::new(CPUProgram::new(self, obj, links))
    }
}

/// `engine/realize.py`'s `runtime_cache`, keyed by (the PROGRAM's key, the device)
type RuntimeCache = HashMap<([u8; 32], String), Rc<CPUProgram>>;

thread_local! {
    static RUNTIME_CACHE: RefCell<RuntimeCache> = RefCell::new(HashMap::new());
}

/// `get_runtime(device, ast, cache)` from `engine/realize.py`, for the CPU device: the program loaded with the
/// programs its LINEAR calls linked in, each loaded first.
pub fn get_runtime(dev: &CPUDevice, ast: &UOp, cache: bool) -> Rc<CPUProgram> {
    let key = (ast.key(), dev.device.clone());
    if let Some(r) = RUNTIME_CACHE.with(|c| c.borrow().get(&key).cloned()) {
        return r;
    }
    let links: BTreeMap<String, Rc<CPUProgram>> = ast.src()[1]
        .src()
        .iter()
        .filter(|call| call.op() == Ops::CALL && call.src()[0].op() == Ops::PROGRAM)
        .map(|call| {
            (
                call.src()[0].src()[0].arg().as_kernel().function_name(),
                get_runtime(dev, &call.src()[0], cache),
            )
        })
        .collect();
    let runtime = dev.runtime(&TinyELF::from_program(ast), links);
    if cache {
        RUNTIME_CACHE.with(|c| c.borrow_mut().insert(key, runtime.clone()));
    }
    runtime
}
