//! Shared CUDA, HIP and OpenCL C expression and reduction renderer.
use crate::{
    DType, Tensor,
    dtype::Scalar,
    engine::{Instr, Kernel},
    tensor::{Binary, Unary},
};
use std::fmt::Write;
pub(crate) const THREADS: u32 = 256;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const CUDA: &str = r#"
typedef unsigned long long u64;
typedef long long i64;
#define KERNEL extern "C" __global__
#define DEVICE __device__
#define GLOBAL
#define CONSTANT __device__ __constant__
#define LOCAL __shared__
#define SYNC() __syncthreads()
#define LANE threadIdx.x
#define BLOCK blockIdx.x
#define BLOCK_SIZE blockDim.x
"#;
#[cfg(feature = "opencl")]
pub(crate) const OPENCL: &str = r#"
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef ulong u64;
typedef long i64;
#define KERNEL __kernel
#define DEVICE inline
#define GLOBAL __global
#define CONSTANT __constant
#define LOCAL __local
#define SYNC() barrier(CLK_LOCAL_MEM_FENCE)
#define LANE get_local_id(0)
#define BLOCK get_group_id(0)
#define BLOCK_SIZE get_local_size(0)
#define __uint_as_float(x) as_float((uint)(x))
#define __longlong_as_double(x) as_double((ulong)(x))
#define __double_as_longlong(x) as_long((double)(x))
#define __double2uint_rn convert_uint_rte
#define exp2f exp2
#define log2f log2
#define ldexpf ldexp
#define sqrtf sqrt
#define sinf sin
#define cosf cos
#define truncf trunc
#define fmaxf fmax
#define powf pow
"#;
fn storage_type(dt: DType) -> &'static str {
    use DType::*;
    match dt {
        Bool | U8 | Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => "unsigned char",
        I8 => "signed char",
        I16 => "short",
        U16 | F16 | BF16 => "unsigned short",
        I32 => "int",
        U32 => "unsigned int",
        I64 => "i64",
        U64 => "u64",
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

pub(crate) fn convert(dt: DType, op: &str, expr: String) -> String {
    if let Some(fmt) = dt.compact() {
        format!(
            "{op}({},{},{},{},{},{expr})",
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
            format!("(u64){a} {operator} (u64){b}")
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
        Shl => format!("(u64){b} < 64 ? (u64){a} << {b} : 0"),
        Shr if dt.is_unsigned() => format!("{b} >= 64 ? 0ULL : ((u64){a} >> {b})"),
        Shr => format!("{b} < 0 ? {a} : ({b} >= 64 ? ((i64){a} >> 63) : ({a} >> {b}))"),
        TruncDiv if !dt.is_unsigned() => {
            format!("{b} == 0 ? 0 : ({b} == -1 ? 0ULL - (u64){a} : {a} / {b})")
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
                "isnan(v{a}) ? 0 : (isinf(v{a}) ? (v{a}<0 ? {low} : {high}) : ({ty})(v{a} < 0 ? (u64)(i64)v{a} : (u64)v{a}))"
            )
        }
        Instr::Cast(a) => format!("v{a}"),
        Instr::Unary(op, a) => match op {
            Unary::Neg if dt.is_int() => format!("0ULL - (u64)v{a}"),
            Unary::Neg => format!("-v{a}"),
            Unary::Recip => format!("1.0f / v{a}"),
            Unary::Exp2 => format!("exp2{suffix}(v{a})"),
            Unary::Log2 => format!("log2{suffix}(v{a})"),
            Unary::Sin => format!("sin{suffix}(v{a})"),
            Unary::Cos => format!("cos{suffix}(v{a})"),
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

// Prove that the iteration space, the final loop increment and every
// intermediate address fit. A small slice can index a much larger buffer.
pub(crate) fn narrow_indices(k: &Kernel) -> bool {
    let limit = u32::MAX as usize;
    k.size.saturating_mul(k.count.max(1)) <= limit - THREADS as usize
        && k.views.iter().all(|view| {
            let mut end = view.offset;
            for axis in &view.axes {
                if axis.divisor > limit || axis.extent > limit || axis.stride > limit {
                    return false;
                }
                end = end.saturating_add((axis.extent - 1).saturating_mul(axis.stride));
            }
            end <= limit
        })
}

pub(crate) fn render(
    kernel: &Kernel,
    parallel: bool,
    inputs: &[Tensor],
    header: &str,
    host: bool,
) -> String {
    render_inner(
        kernel,
        parallel,
        &inputs.iter().map(Tensor::dtype).collect::<Vec<_>>(),
        header,
        host,
        None,
    )
}

/// The argument sequence depends on the instructions and view ranks only.
/// Never deduplicate by concrete value, since equal dimensions can diverge
/// at the next binding.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn render_dynamic(
    kernel: &Kernel,
    parallel: bool,
    inputs: &[Tensor],
) -> (String, Vec<u64>) {
    let mut args = vec![];
    let src = render_inner(
        kernel,
        parallel,
        &inputs.iter().map(Tensor::dtype).collect::<Vec<_>>(),
        CUDA,
        false,
        Some(&mut args),
    );
    (src, args)
}

/// A pointwise consumer of a single-use reduction. Its accumulator input
/// stays in a register. Other inputs follow the reduction arguments.
pub(crate) struct Epilogue<D = usize> {
    pub kernel: Kernel<D>,
    pub acc: usize,
    pub base: usize,
}

// Static kernels use literal coordinates. Shape-specialized Rust traces
// supply concrete arguments. A single-capture graph binds expressions.
trait Index: Clone {
    type Arg: PartialEq;
    const SYMBOLIC: bool;
    fn known(&self) -> Option<usize>;
    fn arg(&self) -> Self::Arg;
    fn bits(v: u64) -> Self::Arg;
    fn narrow(k: &Kernel<Self>) -> bool;
}
impl Index for usize {
    type Arg = u64;
    const SYMBOLIC: bool = false;
    fn known(&self) -> Option<usize> {
        Some(*self)
    }
    fn arg(&self) -> u64 {
        *self as u64
    }
    fn bits(v: u64) -> u64 {
        v
    }
    fn narrow(k: &Kernel<Self>) -> bool {
        narrow_indices(k)
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl Index for crate::Dim {
    type Arg = crate::Dim;
    const SYMBOLIC: bool = true;
    fn known(&self) -> Option<usize> {
        if let Self::Fixed(n) = self {
            Some(*n)
        } else {
            None
        }
    }
    fn arg(&self) -> Self {
        self.clone()
    }
    fn bits(_: u64) -> Self {
        unreachable!("literal constants stay in the program")
    }
    fn narrow(k: &Kernel<Self>) -> bool {
        let limit = u32::MAX as usize;
        let upper = |d: &Self| d.maximum().unwrap_or(usize::MAX);
        upper(&k.size).saturating_mul(upper(&k.count).max(1)) <= limit - THREADS as usize
            && k.views.iter().all(|view| {
                let mut end = upper(&view.offset);
                for a in &view.axes {
                    if upper(&a.divisor) > limit
                        || upper(&a.extent) > limit
                        || upper(&a.stride) > limit
                        || a.valid
                            .as_ref()
                            .is_some_and(|(l, h)| upper(l) > limit || upper(h) > limit)
                    {
                        return false;
                    }
                    end = end.saturating_add(
                        upper(&a.extent)
                            .saturating_sub(1)
                            .saturating_mul(upper(&a.stride)),
                    );
                }
                end <= limit
            })
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn render_symbolic(
    k: &Kernel<crate::Dim>,
    parallel: bool,
    inputs: &[DType],
) -> (String, Vec<crate::Dim>) {
    let mut dims = Vec::new();
    let src = render_inner(k, parallel, inputs, CUDA, false, Some(&mut dims));
    (src, dims)
}

/// Fuse a pointwise expression with a full tiled transpose. Each group reads
/// along the contiguous input dimension and turns the tile in local memory.
#[cfg(feature = "rocm")]
pub(crate) fn tiled_transpose(k: &Kernel, inputs: &[Tensor]) -> Option<String> {
    if k.dynamic
        || k.reduce.is_some()
        || k.epilogue.is_some()
        || k.dtype != DType::F32
        || k.size == 0
        || k.size > u32::MAX as usize
        || !<usize as Index>::narrow(k)
        || inputs.iter().any(|x| x.dtype() != DType::F32)
        || k.code.iter().any(|&(dt, op)| {
            !matches!(dt, DType::Bool | DType::F32)
                || matches!(op, Instr::Binary(Binary::Threefry | Binary::Pow, ..))
        })
    {
        return None;
    }
    let (rows, cols) = k.views.iter().find_map(|v| {
        let [r, c] = v.axes.as_slice() else {
            return None;
        };
        (v.parent == 0
            && v.offset == 0
            && r.stride == 1
            && c.stride == r.extent
            && c.divisor == 1
            && r.divisor == c.extent
            && r.extent * c.extent == k.size
            && r.extent.is_multiple_of(32)
            && c.extent.is_multiple_of(32)
            && !r.reverse
            && !c.reverse
            && r.valid.is_none()
            && c.valid.is_none())
        .then_some((r.extent, c.extent))
    })?;
    let mut src = CUDA.to_owned();
    src.push_str("KERNEL void run(float *out");
    for i in 0..inputs.len() {
        write!(src, ",const float *in{i}").unwrap();
    }
    writeln!(
        src,
        ") {{\n  using idx=unsigned;\n  constexpr idx ROWS={rows}, COLS={cols};"
    )
    .unwrap();
    src.push_str(
        r#"
  const idx tx=LANE%32, ty=LANE/32, row=BLOCK/(COLS/32)*32, col=BLOCK%(COLS/32)*32;
  LOCAL float tile[32][33];
  #pragma unroll
  for (idx y=ty; y<32; y+=4) {
    const idx i0=(row+tx)*COLS+col+y;
"#,
    );
    let value = emit_body(
        &mut src,
        k,
        &mut Arguments {
            params: None,
            suffix: "U",
        },
        None,
    );
    writeln!(src, "    tile[y][tx]={value};\n  }}").unwrap();
    src.push_str("  SYNC();\n  #pragma unroll\n  for (idx y=ty; y<32; y+=4) out[(row+y)*COLS+col+tx]=tile[tx][y];\n}\n");
    Some(src)
}
struct Arguments<'a, D: Index> {
    params: Option<&'a mut Vec<D::Arg>>,
    suffix: &'static str,
}
impl<D: Index> Arguments<'_, D> {
    fn parameter(&mut self, v: D::Arg) -> String {
        let args = self.params.as_mut().unwrap();
        if D::SYMBOLIC
            && let Some(i) = args.iter().position(|a| *a == v)
        {
            return format!("p{i}");
        }
        let name = format!("p{}", args.len());
        args.push(v);
        name
    }
    fn index(&mut self, v: &D) -> String {
        if (self.params.is_none() || D::SYMBOLIC)
            && let Some(n) = v.known()
        {
            format!("{n}{}", self.suffix)
        } else {
            format!("((idx){})", self.parameter(v.arg()))
        }
    }
}

fn emit_body<D: Index>(
    src: &mut String,
    kernel: &Kernel<D>,
    args: &mut Arguments<'_, D>,
    tail: Option<&Epilogue<D>>,
) -> String {
    let mut masked = vec![false];
    for (j, view) in kernel.views.iter().enumerate() {
        let id = j + 1;
        let mut index = args.index(&view.offset);
        let mut checks = vec![];
        if D::SYMBOLIC && masked[view.parent] {
            checks.push(format!("valid{}", view.parent));
        }
        for axis in &view.axes {
            let divisor = args.index(&axis.divisor);
            let extent = args.index(&axis.extent);
            let coord = format!("(i{} / {divisor} % {extent})", view.parent);
            let coord = if let Some((lo, hi)) = &axis.valid {
                let lo = args.index(lo);
                let hi = args.index(hi);
                checks.push(format!("{coord} >= {lo} && {coord} < {hi}"));
                format!("({coord} - {lo})")
            } else {
                coord
            };
            let coord = if axis.reverse {
                format!("({extent} - 1 - {coord})")
            } else {
                coord
            };
            write!(index, " + {coord} * {}", args.index(&axis.stride)).unwrap();
        }
        masked.push(!checks.is_empty());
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
            match op {
                Instr::Load(i, _) if tail.is_some_and(|tail| tail.acc == i) => "acc".into(),
                Instr::Load(i, index) => {
                    let slot = tail.map_or(i, |t| t.base + i - usize::from(i > t.acc));
                    let load = expression(Instr::Load(slot, index), dtype, &kernel.code);
                    if D::SYMBOLIC && masked[index] {
                        format!("valid{index} ? {load} : 0")
                    } else {
                        load
                    }
                }
                Instr::Const(c) if args.params.is_some() && !D::SYMBOLIC => match c {
                    Scalar::Int(n) => format!(
                        "({}){}",
                        value_type(dtype),
                        args.parameter(D::bits(n as u64))
                    ),
                    Scalar::Float(x) if dtype == DType::F64 => format!(
                        "__longlong_as_double({})",
                        args.parameter(D::bits(x.to_bits()))
                    ),
                    Scalar::Float(x) => format!(
                        "__uint_as_float((unsigned){})",
                        args.parameter(D::bits((x as f32).to_bits() as u64))
                    ),
                },
                _ => expression(op, dtype, &kernel.code),
            }
        )
        .unwrap();
    }
    format!("v{}", kernel.code.len() - 1)
}

fn render_inner<D: Index>(
    kernel: &Kernel<D>,
    parallel: bool,
    inputs: &[DType],
    header: &str,
    host: bool,
    params: Option<&mut Vec<D::Arg>>,
) -> String {
    let dt = kernel.dtype;
    let ty = value_type(dt);
    let mut src = header.to_owned();
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    let shuffle = parallel
        && header == CUDA
        && dt == DType::F32
        && matches!(
            kernel.reduce,
            Some(crate::tensor::Reduce::Sum | crate::tensor::Reduce::Max)
        );
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    let shuffle = false;
    if shuffle {
        src.push_str(include_str!("cuda/reduce.cuh"));
    }
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    let tail = kernel.epilogue.as_deref();
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    let tail: Option<&Epilogue<D>> = None;
    let narrow = !host && D::narrow(kernel) && tail.is_none_or(|t| D::narrow(&t.kernel));
    let suffix = if narrow { "U" } else { "ULL" };
    let instructions = kernel
        .code
        .iter()
        .chain(tail.into_iter().flat_map(|t| t.kernel.code.iter()));
    if instructions
        .clone()
        .any(|(_, i)| matches!(i, Instr::Binary(Binary::Threefry | Binary::Pow, ..)))
    {
        src.push_str(include_str!("integer.cuh"));
    }
    if instructions.clone().any(|(dt, _)| dt.compact().is_some()) || dt.compact().is_some() {
        src.push_str(include_str!("compact.cuh"));
    }
    let dynamic = params.is_some();
    let mut signature = 0;
    let mut args = Arguments { params, suffix };
    let size = args.index(&kernel.size);
    if host {
        assert!(!parallel);
        src.push_str("void run(unsigned char *dest, const unsigned char *const *inputs, u64 start, u64 end) {\n  typedef u64 idx;\n");
        writeln!(
            src,
            "  typedef {} output_t __attribute__((aligned(1),may_alias));",
            storage_type(dt)
        )
        .unwrap();
        src.push_str("  output_t *out = (output_t *)dest;\n");
        for (i, input) in inputs.iter().enumerate() {
            writeln!(
                src,
                "  typedef {} input{i}_t __attribute__((aligned(1),may_alias));",
                storage_type(*input)
            )
            .unwrap();
            writeln!(
                src,
                "  const input{i}_t *in{i} = (const input{i}_t *)inputs[{i}];"
            )
            .unwrap();
        }
        src.push_str("  for (idx gid=start; gid<end; ++gid) {\n");
    } else {
        write!(src, "KERNEL void run(GLOBAL {} *out", storage_type(dt)).unwrap();
        for (i, input) in inputs.iter().enumerate() {
            write!(src, ", GLOBAL const {} *in{i}", storage_type(*input)).unwrap();
        }
        signature = src.len();
        let index_type = if narrow { "unsigned" } else { "u64" };
        writeln!(
            src,
            ") {{\n  typedef {index_type} idx;\n  const idx tid = LANE;"
        )
        .unwrap();
        if parallel {
            src.push_str("  const idx gid = BLOCK;\n");
        } else {
            src.push_str("  const idx gid = (idx)BLOCK * BLOCK_SIZE + tid;\n");
            writeln!(src, "  if (gid >= {size}) return;").unwrap();
        }
    }
    let init = kernel.reduce.map_or(Scalar::Int(0), |op| op.identity(dt));
    writeln!(src, "  {ty} acc = {};", literal(init, dt)).unwrap();
    if kernel.count.known() != Some(0) {
        let (start, step) = if parallel {
            ("tid", "BLOCK_SIZE")
        } else {
            ("0", "1")
        };
        let count = if kernel.reduce.is_some() {
            args.index(&kernel.count)
        } else {
            format!("1{suffix}")
        };
        if kernel.count.known().is_none_or(|v| v > 1) || dynamic && kernel.reduce.is_some() {
            src.push_str("  #pragma unroll 1\n");
        }
        writeln!(src, "  for (idx r = {start}; r < {count}; r += {step}) {{").unwrap();
        writeln!(src, "    const idx i0 = r * {size} + gid;").unwrap();
        let last = emit_body(&mut src, kernel, &mut args, None);
        let value = match kernel.reduce {
            Some(op) => round(dt, binary(op.binary(), dt, "acc", &last)),
            None => last,
        };
        writeln!(src, "    acc = {value};\n  }}").unwrap();
    }
    if shuffle {
        let max = matches!(kernel.reduce, Some(crate::tensor::Reduce::Max));
        writeln!(src, "  acc = block_reduce<{max}>(acc);").unwrap();
    } else if parallel {
        let op = kernel.reduce.unwrap();
        writeln!(src, "  LOCAL {ty} tmp[{THREADS}];").unwrap();
        src.push_str(
            "  tmp[tid] = acc;\n  for (idx s = BLOCK_SIZE / 2; s > 0; s /= 2) {\n    SYNC();\n",
        );
        writeln!(
            src,
            "    if (tid < s) tmp[tid] = {};",
            round(dt, binary(op.binary(), dt, "tmp[tid]", "tmp[tid+s]"))
        )
        .unwrap();
        src.push_str("  }\n  if (tid == 0) acc = tmp[0];\n");
    }
    if parallel {
        src.push_str("  if (tid == 0) {\n");
    }
    let result = if let Some(tail) = tail {
        src.push_str("    const idx i0 = gid;\n");
        emit_body(&mut src, &tail.kernel, &mut args, Some(tail))
    } else {
        "acc".into()
    };
    let out = if host { "out[gid-start]" } else { "out[gid]" };
    writeln!(src, "  {out} = {};", convert(dt, "pack", result)).unwrap();
    if host || parallel {
        src.push_str("  }\n");
    }
    if let Some(args) = args.params {
        let mut decl = String::new();
        for i in 0..args.len() {
            write!(decl, ", u64 p{i}").unwrap();
        }
        src.insert_str(signature, &decl);
    }
    src.push_str("}\n");
    src
}

/// Pack aligned flat inputs and results into two or four FP32 lanes per
/// thread. Keep the scalar expression renderer's operation order and casts.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn vectorized(k: &Kernel, inputs: &[Tensor], width: usize) -> Option<String> {
    if !matches!(width, 2 | 4)
        || !k.size.is_multiple_of(width)
        || k.reduce.is_some()
        || k.dtype != DType::F32
        || inputs.is_empty()
        || inputs
            .iter()
            .any(|x| x.dtype() != DType::F32 || x.numel() != k.size)
        || k.code.iter().any(|&(dt, op)| {
            dt != DType::F32
                || !matches!(
                    op,
                    Instr::Load(_, 0) | Instr::Const(_) | Instr::Unary(..) | Instr::Binary(..)
                )
        })
    {
        return None;
    }
    let mut src = CUDA.to_owned();
    write!(src, "KERNEL void run(float{width} *out").unwrap();
    for i in 0..inputs.len() {
        write!(src, ",const float{width} *in{i}").unwrap();
    }
    writeln!(
        src,
        ") {{\n  const unsigned i = BLOCK * BLOCK_SIZE + LANE;\n  if (i >= {}U) return;",
        k.size / width
    )
    .unwrap();
    for i in 0..inputs.len() {
        writeln!(src, "  const float{width} x{i}=in{i}[i];").unwrap();
    }
    writeln!(src, "  float{width} result;").unwrap();
    for lane in ['x', 'y', 'z', 'w'].into_iter().take(width) {
        src.push_str("  {\n");
        for (i, &(dt, op)) in k.code.iter().enumerate() {
            let rhs = match op {
                Instr::Load(slot, _) => format!("x{slot}.{lane}"),
                _ => expression(op, dt, &k.code),
            };
            writeln!(src, "    const float v{i} = {rhs};").unwrap();
        }
        writeln!(src, "    result.{lane}=v{};\n  }}", k.code.len() - 1).unwrap();
    }
    src.push_str("  out[i]=result;\n}\n");
    Some(src)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Axis, View};

    #[test]
    fn prove_all_offsets_fit_before_narrowing() {
        let mut k = Kernel {
            dynamic: false,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            epilogue: None,
            size: 1024,
            count: 1024,
            dtype: DType::F32,
            code: vec![],
            views: vec![],
            reduce: None,
        };
        assert!(narrow_indices(&k));
        let limit = u32::MAX as usize;
        k.views.push(View {
            parent: 0,
            offset: limit - 1,
            axes: vec![Axis {
                divisor: 1,
                extent: 2,
                stride: 1,
                valid: None,
                reverse: false,
            }],
        });
        assert!(narrow_indices(&k));
        k.views[0].offset += 1;
        assert!(!narrow_indices(&k));
        k.views.clear();
        k.count = limit / 1024 + 1;
        assert!(!narrow_indices(&k));
    }
}
