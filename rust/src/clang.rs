//! Native CPU execution of fused kernels using the host Clang toolchain.
use crate::{
    Result, Tensor,
    cstyle::render,
    engine::{Buffer, Kernel},
};
use libloading::Library;
use std::{
    collections::HashMap,
    process::Command,
    rc::Rc,
    sync::{Arc, LazyLock, Mutex},
};

const HEADER: &str = r#"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef unsigned long long u64;
typedef long long i64;
#define DEVICE static inline
DEVICE float __uint_as_float(unsigned x) { float v; memcpy(&v,&x,4); return v; }
DEVICE double __longlong_as_double(u64 x) { double v; memcpy(&v,&x,8); return v; }
DEVICE i64 __double_as_longlong(double x) { i64 v; memcpy(&v,&x,8); return v; }
DEVICE unsigned __double2uint_rn(double x) { return (unsigned)nearbyint(x); }
DEVICE unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
"#;

type Run = unsafe extern "C" fn(*mut u8, *const *const u8, u64, u64);
struct Compiled {
    _library: Library,
    run: Run,
}

fn compile(source: String) -> Result<Arc<Compiled>> {
    static CACHE: LazyLock<Mutex<HashMap<String, Arc<Compiled>>>> = LazyLock::new(Default::default);
    if let Some(existing) = CACHE.lock().unwrap().get(&source) {
        return Ok(existing.clone());
    }
    if std::env::var("DEBUG")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
        >= 4
    {
        eprintln!("{source}");
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("kernel.c");
    let output = dir.path().join("kernel.so");
    std::fs::write(&path, &source)?;
    let status = Command::new("clang")
        .args([
            "-std=c11",
            "-O2",
            "-march=native",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
        ])
        .arg(&path)
        .args(["-lm", "-o"])
        .arg(&output)
        .output()?;
    if !status.status.success() {
        return Err(String::from_utf8_lossy(&status.stderr).into_owned().into());
    }
    // SAFETY: only the internal renderer supplies code. The temporary directory
    // is private, the symbol matches the generated C signature, and the loaded
    // library is retained for the lifetime of the function pointer.
    let compiled = unsafe {
        let library = Library::new(&output)?;
        let run = *library.get::<Run>(b"run\0")?;
        Arc::new(Compiled {
            _library: library,
            run,
        })
    };
    let mut cache = CACHE.lock().unwrap();
    if cache.len() >= 256 {
        cache.clear();
    }
    cache.insert(source, compiled.clone());
    Ok(compiled)
}

pub(crate) struct Program {
    compiled: Option<Arc<Compiled>>,
    pub(crate) bytes: usize,
    itemsize: usize,
    sizes: Vec<usize>,
    work: usize,
}
impl Program {
    pub fn new(kernel: &Kernel, inputs: &[Tensor]) -> Result<Self> {
        let itemsize = kernel.dtype.itemsize();
        let bytes = kernel
            .size
            .checked_mul(itemsize)
            .ok_or("byte count overflow")?;
        let compiled = if bytes == 0 {
            None
        } else {
            Some(compile(render(kernel, false, inputs, HEADER, true))?)
        };
        Ok(Self {
            compiled,
            bytes,
            itemsize,
            sizes: inputs.iter().map(|t| t.nbytes()).collect(),
            work: kernel.size.saturating_mul(kernel.count),
        })
    }
    pub fn run(&self, inputs: &[Rc<Buffer>], mut output: Vec<u8>) -> Result<Vec<u8>> {
        assert_eq!(output.len(), self.bytes);
        let Some(code) = &self.compiled else {
            return Ok(output);
        };
        let sources = inputs
            .iter()
            .map(|b| match b.as_ref() {
                Buffer::Cpu(data) => Ok(data.as_slice()),
                _ => Err("expected CPU storage"),
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if sources
            .iter()
            .map(|s| s.len())
            .ne(self.sizes.iter().copied())
        {
            return Err("incompatible CPU storage sizes".into());
        }
        let execute = |dest: &mut [u8], start: usize| {
            let ptrs: Vec<_> = sources.iter().map(|s| s.as_ptr()).collect();
            let end = start + dest.len() / self.itemsize;
            // SAFETY: input lengths match the compiled view bounds. Generated
            // code uses unaligned storage types and indexes output relative
            // to start. All callers supply disjoint mutable output chunks.
            unsafe {
                (code.run)(dest.as_mut_ptr(), ptrs.as_ptr(), start as u64, end as u64);
            }
        };
        let count = self.bytes / self.itemsize;
        let threads = if self.work < 262144 {
            1
        } else {
            std::thread::available_parallelism()?.get().min(count)
        };
        if threads <= 1 {
            execute(&mut output, 0);
        } else {
            let chunk = count.div_ceil(threads);
            std::thread::scope(|scope| {
                for (i, dest) in output.chunks_mut(chunk * self.itemsize).enumerate() {
                    let run = &execute;
                    scope.spawn(move || run(dest, i * chunk));
                }
            });
        }
        Ok(output)
    }
}
