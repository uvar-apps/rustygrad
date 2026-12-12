//! CUDA C rendering, NVRTC compilation and launch on device zero.
use std::collections::HashMap;
use std::fmt::Write;
use std::rc::Rc;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::engine::{Buffer, Instr, Kernel};
use crate::tensor::{Binary, Unary};
use crate::{DType, Result, Tensor, dtype::Scalar};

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

pub(crate) fn upload(data: &[u8]) -> Result<CudaSlice<u8>> {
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

fn storage_type(dt: DType) -> &'static str {
    use DType::*;
    match dt {
        Bool | U8 | Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => "unsigned char",
        I8 => "signed char",
        I16 => "short",
        U16 | F16 | BF16 => "unsigned short",
        I32 => "int",
        U32 => "unsigned int",
        I64 => "long long",
        U64 => "unsigned long long",
        F32 => "float",
        F64 => "double",
    }
}

fn value_type(dt: DType) -> &'static str {
    match dt {
        DType::Bool => "bool",
        t if t.compact().is_some() => "float",
        _ => storage_type(dt),
    }
}

fn literal(value: Scalar, dt: DType) -> String {
    match value {
        Scalar::Int(i) => format!("({}){}ULL", value_type(dt), i as u64),
        Scalar::Float(x) if dt == DType::F64 => format!("__longlong_as_double({}ULL)", x.to_bits()),
        Scalar::Float(x) => format!("__uint_as_float({}U)", (x as f32).to_bits()),
    }
}

fn convert(dt: DType, op: &str, expr: String) -> String {
    if let Some(fmt) = dt.compact() {
        format!(
            "{op}<{},{},{},{},{}>({expr})",
            fmt.mantissa, fmt.bias, fmt.sign, fmt.inf, fmt.fnuz
        )
    } else {
        expr
    }
}

fn round(dt: DType, expr: String) -> String {
    convert(dt, "unpack", convert(dt, "pack", expr))
}

fn binary(op: Binary, dt: DType, a: &str, b: &str) -> String {
    use Binary::*;
    let suffix = if dt == DType::F64 { "" } else { "f" };
    match op {
        Add if dt == DType::Bool => format!("{a} || {b}"),
        Mul if dt == DType::Bool => format!("{a} && {b}"),
        Add | Mul if dt.is_int() => {
            let operator = if matches!(op, Add) { "+" } else { "*" };
            format!("(unsigned long long){a} {operator} (unsigned long long){b}")
        }
        Add => format!("{a} + {b}"),
        Mul => format!("{a} * {b}"),
        Max if dt.is_float() => format!("fmax{suffix}({a}, {b})"),
        Max => format!("{a} > {b} ? {a} : {b}"),
        Less => format!("{a} < {b}"),
        Equal => format!("{a} == {b}"),
        And => format!("{a} & {b}"),
        Or => format!("{a} | {b}"),
        Xor => format!("{a} ^ {b}"),
        Shl => format!("(unsigned long long){b} < 64 ? (unsigned long long){a} << {b} : 0"),
        Shr if dt.is_unsigned() => format!("{b} >= 64 ? 0ULL : ((unsigned long long){a} >> {b})"),
        Shr => format!("{b} < 0 ? {a} : ({b} >= 64 ? ((long long){a} >> 63) : ({a} >> {b}))"),
        TruncDiv if !dt.is_unsigned() => {
            format!("{b} == 0 ? 0 : ({b} == -1 ? 0ULL - (unsigned long long){a} : {a} / {b})")
        }
        TruncMod if !dt.is_unsigned() => format!("{b} == 0 ? {a} : ({b} == -1 ? 0 : {a} % {b})"),
        TruncDiv => format!("{b} == 0 ? 0 : ({a} / {b})"),
        TruncMod => format!("{b} == 0 ? {a} : ({a} % {b})"),
        Threefry => format!("threefry({a}, {b})"),
        Pow if dt.is_int() && !dt.is_unsigned() => {
            format!("{b}<0 ? ({a}==1 ? 1 : ({a}==-1 ? 1-2*({b}&1) : 0)) : intpow({a}, {b})")
        }
        Pow if dt.is_int() => format!("intpow({a}, {b})"),
        Pow => format!("pow{suffix}({a}, {b})"),
    }
}

fn expression(instr: Instr, dt: DType, code: &[(DType, Instr)]) -> String {
    let suffix = if dt == DType::F64 { "" } else { "f" };
    let expr = match instr {
        Instr::Load(slot, i) => return convert(dt, "unpack", format!("in{slot}[i{i}]")),
        Instr::Const(c) => return literal(c, dt),
        Instr::Index(i) => return format!("i{i}"),
        Instr::Cast(a) if code[a].0.is_float() && dt.is_int() => {
            let low = literal(dt.min_value(), dt);
            let high = literal(
                Scalar::Int(dt.int_min() + (1i128 << (8 * dt.itemsize())) - 1),
                dt,
            );
            let ty = value_type(dt);
            format!(
                "isnan(v{a}) ? 0 : (isinf(v{a}) ? (v{a}<0 ? {low} : {high}) : ({ty})(v{a} < 0 ? (unsigned long long)(long long)v{a} : (unsigned long long)v{a}))"
            )
        }
        Instr::Cast(a) => format!("v{a}"),
        Instr::Unary(op, a) => match op {
            Unary::Neg if dt.is_int() => format!("0ULL - (unsigned long long)v{a}"),
            Unary::Neg => format!("-v{a}"),
            Unary::Recip => format!("1.0f / v{a}"),
            Unary::Exp2 => format!("exp2{suffix}(v{a})"),
            Unary::Log2 => format!("log2{suffix}(v{a})"),
            Unary::Sin => format!("sin{suffix}(v{a})"),
            Unary::Sqrt => format!("sqrt{suffix}(v{a})"),
            Unary::Trunc if dt.is_float() => format!("trunc{suffix}(v{a})"),
            Unary::Trunc => format!("v{a}"),
        },
        Instr::Binary(op, a, b) => binary(op, dt, &format!("v{a}"), &format!("v{b}")),
        Instr::Where(c, a, b) => return format!("v{c} ? v{a} : v{b}"),
        Instr::Mask(idx, a) => return format!("valid{idx} ? v{a} : 0"),
    };
    round(dt, expr)
}

fn render(kernel: &Kernel, parallel: bool, inputs: &[Tensor]) -> String {
    let dt = kernel.dtype;
    let ty = value_type(dt);
    let mut src = String::new();
    if kernel
        .code
        .iter()
        .any(|(_, i)| matches!(i, Instr::Binary(Binary::Threefry | Binary::Pow, ..)))
    {
        src.push_str(include_str!("integer.cuh"));
    }
    if kernel.code.iter().any(|(dt, _)| dt.compact().is_some()) || dt.compact().is_some() {
        src.push_str(include_str!("compact.cuh"));
    }
    write!(
        src,
        "extern \"C\" __global__ void run({} *out",
        storage_type(dt)
    )
    .unwrap();
    for (i, input) in inputs.iter().enumerate() {
        write!(src, ", const {} *in{i}", storage_type(input.dtype())).unwrap();
    }
    src.push_str(") {\n  using idx = unsigned long long;\n  const idx tid = threadIdx.x;\n");
    if parallel {
        src.push_str("  const idx gid = blockIdx.x;\n");
    } else {
        src.push_str("  const idx gid = (idx)blockIdx.x * blockDim.x + tid;\n");
        writeln!(src, "  if (gid >= {}ULL) return;", kernel.size).unwrap();
    }
    let init = kernel.reduce.map_or(Scalar::Int(0), |op| op.identity(dt));
    writeln!(src, "  {ty} acc = {};", literal(init, dt)).unwrap();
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
                let coord = if axis.reverse {
                    format!("({}ULL - {coord})", axis.extent - 1)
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
        for (j, &(dtype, op)) in kernel.code.iter().enumerate() {
            writeln!(
                src,
                "    const {} v{j} = {};",
                value_type(dtype),
                expression(op, dtype, &kernel.code)
            )
            .unwrap();
        }
        let last = format!("v{}", kernel.code.len() - 1);
        let value = match kernel.reduce {
            Some(op) => round(dt, binary(op.binary(), dt, "acc", &last)),
            None => last,
        };
        writeln!(src, "    acc = {value};\n  }}").unwrap();
    }
    if parallel {
        let op = kernel.reduce.unwrap();
        writeln!(src, "  __shared__ {ty} tmp[{THREADS}];").unwrap();
        src.push_str("  tmp[tid] = acc;\n  for (idx s = blockDim.x / 2; s > 0; s /= 2) {\n    __syncthreads();\n");
        writeln!(
            src,
            "    if (tid < s) tmp[tid] = {};",
            round(dt, binary(op.binary(), dt, "tmp[tid]", "tmp[tid+s]"))
        )
        .unwrap();
        writeln!(
            src,
            "  }}\n  if (tid == 0) out[gid] = {};",
            convert(dt, "pack", "tmp[0]".into())
        )
        .unwrap();
    } else {
        writeln!(src, "  out[gid] = {};", convert(dt, "pack", "acc".into())).unwrap();
    }
    src.push_str("}\n");
    src
}

pub(crate) struct Program {
    launch: Option<(CudaFunction, LaunchConfig)>,
    size: usize,
}

impl Program {
    pub fn custom(src: String, threads: usize, size: usize) -> Result<Self> {
        if size == 0 {
            return Ok(Self { launch: None, size });
        }
        if threads == 0 {
            return Err("custom kernel needs a nonempty launch".into());
        }
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(threads)?.div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        Ok(Self {
            launch: Some((compile(src)?, cfg)),
            size,
        })
    }

    pub fn new(kernel: &Kernel, inputs: &[Tensor]) -> Result<Self> {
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
            size: kernel
                .size
                .checked_mul(kernel.dtype.itemsize())
                .ok_or("byte size overflow")?,
        })
    }

    pub fn run(&self, inputs: &[Rc<Buffer>]) -> Result<CudaSlice<u8>> {
        let stream = stream()?;
        let Some((func, cfg)) = &self.launch else {
            return Ok(stream.null()?);
        };
        // SAFETY: generated and custom kernels must initialize the full output.
        let mut out = unsafe { stream.alloc::<u8>(self.size)? };
        let mut args = stream.launch_builder(func);
        args.arg(&mut out);
        for input in inputs {
            let Buffer::Cuda(data) = &**input else {
                unreachable!()
            };
            args.arg(data);
        }
        // SAFETY: generated code uses the checked shapes and buffer order.
        // Custom kernels uphold the equivalent CustomKernel contract.
        unsafe {
            args.launch(*cfg)?;
        }
        Ok(out)
    }
}
