//! CUDA C rendering, NVRTC compilation and launch on device zero.
use std::collections::HashMap;
use std::fmt::Write;
use std::rc::Rc;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::Result;
use crate::engine::{Buffer, Instr, Kernel};
use crate::tensor::{Binary, Reduce, Unary};

const THREADS: u32 = 256;

fn stream() -> Result<&'static Arc<CudaStream>> {
    static STREAM: OnceLock<std::result::Result<Arc<CudaStream>, DriverError>> = OnceLock::new();
    let stream = STREAM
        .get_or_init(|| CudaContext::new(0).map(|ctx| ctx.default_stream()))
        .as_ref()
        .map_err(|e| *e)?;
    stream.context().bind_to_thread()?;
    Ok(stream)
}

pub(crate) fn upload(data: &[f32]) -> Result<CudaSlice<f32>> {
    Ok(stream()?.clone_htod(data)?)
}

fn compile(src: String) -> Result<CudaFunction> {
    static CACHE: LazyLock<Mutex<HashMap<String, CudaFunction>>> = LazyLock::new(Default::default);
    let mut cache = CACHE.lock().unwrap();
    if let Some(f) = cache.get(&src) {
        return Ok(f.clone());
    }
    let ctx = stream()?.context();
    let (major, minor) = ctx.compute_capability()?;
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
        ..Default::default()
    };
    if std::env::var("DEBUG")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
        >= 4
    {
        eprintln!("{src}");
    }
    let ptx = compile_ptx_with_opts(&src, opts)?;
    let f = ctx.load_module(ptx)?.load_function("run")?;
    // Bound module residency for programs that continually change shapes.
    if cache.len() >= 256 {
        cache.clear();
    }
    cache.insert(src, f.clone());
    Ok(f)
}

fn literal(value: f32) -> String {
    format!("__uint_as_float({}U)", value.to_bits())
}

fn combine(op: Reduce, a: &str, b: &str) -> String {
    match op {
        Reduce::Sum => format!("{a} + {b}"),
        Reduce::Max => format!("fmaxf({a}, {b})"),
        Reduce::Prod => format!("{a} * {b}"),
    }
}

fn expression(instr: Instr) -> String {
    match instr {
        Instr::Load(slot, i) => format!("in{slot}[i{i}]"),
        Instr::Const(c) => literal(c),
        Instr::Unary(op, a) => match op {
            Unary::Neg => format!("-v{a}"),
            Unary::Recip => format!("1.0f / v{a}"),
            Unary::Exp2 => format!("exp2f(v{a})"),
            Unary::Log2 => format!("log2f(v{a})"),
            Unary::Sin => format!("sinf(v{a})"),
            Unary::Sqrt => format!("sqrtf(v{a})"),
        },
        Instr::Binary(op, a, b) => match op {
            Binary::Add => format!("v{a} + v{b}"),
            Binary::Mul => format!("v{a} * v{b}"),
            Binary::Max => format!("fmaxf(v{a}, v{b})"),
            Binary::Less => format!("v{a} < v{b}"),
            Binary::Equal => format!("v{a} == v{b}"),
        },
        Instr::Where(c, a, b) => format!("v{c} ? v{a} : v{b}"),
        Instr::Mask(idx, a) => format!("valid{idx} ? v{a} : 0.0f"),
    }
}

fn render(kernel: &Kernel, parallel: bool, inputs: usize) -> String {
    let mut src = String::from("extern \"C\" __global__ void run(float *out");
    for i in 0..inputs {
        write!(src, ", const float *in{i}").unwrap();
    }
    src.push_str(") {\n  using idx = unsigned long long;\n  const idx tid = threadIdx.x;\n");
    if parallel {
        src.push_str("  const idx gid = blockIdx.x;\n");
    } else {
        src.push_str("  const idx gid = (idx)blockIdx.x * blockDim.x + tid;\n");
        writeln!(src, "  if (gid >= {}ULL) return;", kernel.size).unwrap();
    }
    let init = kernel.reduce.map_or(0., Reduce::identity);
    writeln!(src, "  float acc = {};", literal(init)).unwrap();
    if kernel.count != 0 {
        let (start, step) = if parallel {
            ("tid", "blockDim.x")
        } else {
            ("0", "1")
        };
        if kernel.count > 1 {
            src.push_str("  #pragma unroll 1\n");
        }
        writeln!(
            src,
            "  for (idx r = {start}; r < {}ULL; r += {step}) {{",
            kernel.count
        )
        .unwrap();
        writeln!(src, "    const idx i0 = r * {}ULL + gid;", kernel.size).unwrap();
        for (j, view) in kernel.views.iter().enumerate() {
            let id = j + 1;
            let mut index = format!("{}ULL", view.offset);
            let mut checks = vec![];
            for axis in &view.axes {
                let coord = format!(
                    "(i{} / {}ULL % {}ULL)",
                    view.parent, axis.divisor, axis.extent
                );
                let coord = if let Some((lo, hi)) = axis.valid {
                    checks.push(format!("{coord} >= {lo}ULL && {coord} < {hi}ULL"));
                    format!("({coord} - {lo}ULL)")
                } else {
                    coord
                };
                write!(index, " + {coord} * {}ULL", axis.stride).unwrap();
            }
            if !checks.is_empty() {
                writeln!(src, "    const bool valid{id} = {};", checks.join(" && ")).unwrap();
                // A padded coordinate must never issue an out-of-bounds load.
                index = format!("valid{id} ? {index} : 0");
            }
            writeln!(src, "    const idx i{id} = {index};").unwrap();
        }
        for (j, &op) in kernel.code.iter().enumerate() {
            writeln!(src, "    const float v{j} = {};", expression(op)).unwrap();
        }
        let last = format!("v{}", kernel.code.len() - 1);
        let value = match kernel.reduce {
            Some(op) => combine(op, "acc", &last),
            None => last,
        };
        writeln!(src, "    acc = {value};\n  }}").unwrap();
    }
    if parallel {
        let op = kernel.reduce.unwrap();
        writeln!(src, "  __shared__ float tmp[{THREADS}];").unwrap();
        src.push_str("  tmp[tid] = acc;\n  for (idx s = blockDim.x / 2; s > 0; s /= 2) {\n    __syncthreads();\n");
        writeln!(
            src,
            "    if (tid < s) tmp[tid] = {};",
            combine(op, "tmp[tid]", "tmp[tid+s]")
        )
        .unwrap();
        src.push_str("  }\n  if (tid == 0) out[gid] = tmp[0];\n");
    } else {
        src.push_str("  out[gid] = acc;\n");
    }
    src.push_str("}\n");
    src
}

pub(crate) struct Program {
    launch: Option<(CudaFunction, LaunchConfig)>,
    size: usize,
}

impl Program {
    pub fn new(kernel: &Kernel, inputs: usize) -> Result<Self> {
        if kernel.size == 0 {
            return Ok(Self {
                launch: None,
                size: 0,
            });
        }
        let n = u32::try_from(kernel.size)?;
        let parallel = kernel.count >= 128 && n <= 4096;
        let cfg = LaunchConfig {
            grid_dim: (if parallel { n } else { n.div_ceil(THREADS) }, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = compile(render(kernel, parallel, inputs))?;
        Ok(Self {
            launch: Some((func, cfg)),
            size: kernel.size,
        })
    }

    pub fn run(&self, inputs: &[Rc<Buffer>]) -> Result<CudaSlice<f32>> {
        let stream = stream()?;
        let Some((func, cfg)) = &self.launch else {
            return Ok(stream.null()?);
        };
        // SAFETY: each gid writes exactly one f32 before the buffer is returned.
        let mut out = unsafe { stream.alloc::<f32>(self.size)? };
        let mut args = stream.launch_builder(func);
        args.arg(&mut out);
        for input in inputs {
            let Buffer::Cuda(data) = &**input else {
                unreachable!()
            };
            args.arg(data);
        }
        // SAFETY: render uses this same ordered list of f32 buffers, with a
        // distinct output. All kernel indices derive from checked tensor shapes.
        unsafe {
            args.launch(*cfg)?;
        }
        Ok(out)
    }
}
