//! Native CPU execution of fused kernels using the host Clang toolchain.
use crate::{
    DType, Result, Tensor,
    cstyle::render,
    engine::{Buffer, Kernel},
    mma::Layout,
};
use libloading::Library;
use rayon::prelude::*;
use std::{
    collections::HashMap,
    process::Command,
    rc::Rc,
    sync::{Arc, LazyLock, Mutex},
};

pub(crate) fn use_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::env::var("RUSTYGRAD_CPU").as_deref() == Ok("clang")
        && std::env::var("NOOPT").as_deref() != Ok("1")
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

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
    // Chunk boundaries preserve complete rows for GEMM and planes for convolution.
    grain: usize,
}
impl Program {
    pub fn conv(plan: crate::conv::plan::ConvPlan) -> Result<Self> {
        let source = format!(
            "#include <immintrin.h>\nenum {{ {} }};\n{}",
            plan.parameters,
            include_str!("clang/conv.c")
        );
        Ok(Self {
            compiled: Some(compile(source)?),
            bytes: plan.bytes,
            itemsize: 4,
            sizes: plan.inputs.iter().map(Tensor::nbytes).collect(),
            work: plan.work,
            grain: plan.grain,
        })
    }

    pub fn gemm(layout: Layout, inputs: &[Tensor; 2]) -> Result<Self> {
        let Layout {
            m,
            n,
            k,
            batch,
            shared_rhs,
            transposed,
        } = layout;
        let dtype = inputs[0].dtype();
        let sizes = vec![
            batch * m * k * dtype.itemsize(),
            (if shared_rhs { 1 } else { batch }) * k * n * dtype.itemsize(),
        ];
        if !matches!(dtype, DType::F16 | DType::F32)
            || inputs.iter().any(|x| x.dtype() != dtype)
            || inputs.iter().map(Tensor::nbytes).ne(sizes.iter().copied())
        {
            return Err("invalid CPU matrix layout".into());
        }
        let source = format!(
            "#include <immintrin.h>\n#define M {m}ULL\n#define N {n}ULL\n#define K {k}ULL\n#define SHARED {}\n#define TRANSPOSED {}\n#define HALF {}\n{}",
            shared_rhs as u8,
            transposed as u8,
            (dtype == DType::F16) as u8,
            include_str!("clang/gemm.c")
        );
        Ok(Self {
            compiled: Some(compile(source)?),
            bytes: layout.bytes()?,
            itemsize: 4,
            sizes,
            work: (batch * m * n).saturating_mul(k),
            grain: 8 * n,
        })
    }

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
            grain: 1,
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
        if self.work < 262_144 || count <= self.grain {
            execute(&mut output, 0);
        } else {
            // Rayon reuses workers across kernels and JIT replays. Only slices
            // cross the thread boundary, never the graph's Rc handles.
            let chunk = count
                .div_ceil(rayon::current_num_threads())
                .next_multiple_of(self.grain);
            output
                .par_chunks_mut(chunk * self.itemsize)
                .enumerate()
                .for_each(|(i, dest)| execute(dest, i * chunk));
        }
        Ok(output)
    }
}
