//! Port of `tinygrad/renderer/llvmir.py` at `cdabdcba`: `LLVMRenderer` and `CPULLVMRenderer`.
//!
//! tinygrad's JIT compiles each batch of GPU commands (`hcq_submit`, `amd_push`, the fences) into
//! a CPU program through `CPULLVMRenderer`, so this renderer is on the AMD execution path.
//! `AMDLLVMRenderer` (WMMA and fp8 through LLVM intrinsics) is not ported: `DEV=AMD` renders
//! its kernels with `HIPRenderer`.

use std::collections::HashMap;
use std::rc::Rc;

use super::super::dtype::{AddrSpace, Const, DType, dtypes, truncate};
use super::super::helpers::Target;
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::movement::MovementMixin;
use super::super::uop::ops::UOp;
use super::super::uop::pattern::{
    Captures, PatternMatcher, StrMatcher, StrRule, UPat, rule, srule,
};
use super::super::uop::render::range_str;
use super::super::uop::{Ops, group};
use super::cstyle::{create_non_native_float_pats, pm_manual_bf16_cast};
use super::{Lang, Renderer};

/// `is_volatile(u)`: the access goes through a volatile PARAM.
fn is_volatile(u: &UOp) -> bool {
    let buf = u.buf_uop();
    matches!(buf.op(), Ops::PARAM | Ops::REFPARAM) && buf.arg().as_param().volatile
}

/// `ldt(dt, count, ptr)`: the LLVM type.
pub fn ldt(dt: DType, count: i128, ptr: bool) -> String {
    use DType::*;
    if ptr {
        return format!("{}*", ldt(dt, count, false));
    }
    if count > 1 {
        return format!("<{count} x {}>", ldt(dt, 1, false));
    }
    match dt {
        Void => "void",
        Bool => "i1",
        I8 | U8 => "i8",
        I16 | U16 => "i16",
        I32 | U32 => "i32",
        I64 | U64 => "i64",
        d if dtypes::FP8S.contains(&d) => "i8",
        F16 => "half",
        BF16 => "bfloat",
        F32 => "float",
        F64 => "double",
        d => panic!("KeyError: {d} has no LLVM type"),
    }
    .to_string()
}

/// `lparam(u)`: an external function's argument type; an index is passed by its address.
pub fn lparam(u: &UOp) -> String {
    ldt(
        u.dtype(),
        1,
        !matches!(u.addrspace(), None | Some(AddrSpace::Alu)),
    )
}

/// Python's `int(x)` of a const.
fn py_int(x: &Const) -> i128 {
    match x {
        Const::Int(i) => *i,
        Const::Bool(b) => *b as i128,
        Const::Float(f) => {
            assert!(
                f.is_finite(),
                "ValueError: cannot convert float {f} to integer"
            );
            f.trunc() as i128
        }
        c => panic!("TypeError: int() of {c:?}"),
    }
}

/// `lconst(x, dtype)`: a float as the hex of its double, truncated to the dtype first; an int as itself.
pub fn lconst(x: &Const, dtype: DType) -> String {
    if dtypes::FLOATS.contains(&dtype) {
        if dtypes::FP8S.contains(&dtype) {
            panic!("not ported yet: float_to_fp8 in lconst");
        }
        let v = truncate(dtype, Const::Float(x.as_float())).as_float();
        return format!("0x{:016x}", v.to_bits());
    }
    py_int(x).to_string()
}

/// `lcast(input_type, output_type)`: the LLVM cast instruction.
pub fn lcast(input: DType, output: DType) -> &'static str {
    if dtypes::is_float(input) {
        if dtypes::is_float(output) {
            return if output.itemsize() > input.itemsize() {
                "fpext"
            } else {
                "fptrunc"
            };
        }
        if dtypes::is_int(output) {
            return if dtypes::is_unsigned(output) {
                "fptoui"
            } else {
                "fptosi"
            };
        }
    }
    if dtypes::is_unsigned(input) || dtypes::is_bool(input) {
        if dtypes::is_float(output) {
            return "uitofp";
        }
        if dtypes::is_int(output) {
            return if output.itemsize() < input.itemsize() {
                "trunc"
            } else {
                "zext"
            };
        }
    }
    if dtypes::is_int(input) {
        if dtypes::is_float(output) {
            return "sitofp";
        }
        if dtypes::is_int(output) {
            return if output.itemsize() < input.itemsize() {
                "trunc"
            } else {
                "sext"
            };
        }
    }
    panic!("NotImplementedError: cast from {input} -> {output} not implemented")
}

/// `lop[dtype][op]`: unsigned ops for bool and the uints, signed for the sints, float for the floats.
fn lop(dt: DType, op: Ops) -> &'static str {
    let unsigned = |op| match op {
        Ops::ADD => Some("add"),
        Ops::MUL => Some("mul"),
        Ops::TRUNCDIV => Some("udiv"),
        Ops::TRUNCMOD => Some("urem"),
        Ops::CMPLT => Some("icmp ult"),
        Ops::CMPNE => Some("icmp ne"),
        Ops::CMPEQ => Some("icmp eq"),
        Ops::OR => Some("or"),
        Ops::AND => Some("and"),
        Ops::XOR => Some("xor"),
        Ops::SHL => Some("shl"),
        Ops::SHR => Some("lshr"),
        _ => None,
    };
    let r = if dt == DType::Bool || dtypes::UINTS.contains(&dt) {
        unsigned(op)
    } else if dtypes::SINTS.contains(&dt) {
        match op {
            Ops::ADD => Some("add nsw"),
            Ops::CMPLT => Some("icmp slt"),
            Ops::TRUNCDIV => Some("sdiv"),
            Ops::TRUNCMOD => Some("srem"),
            Ops::SHR => Some("ashr"),
            op => unsigned(op),
        }
    } else if dtypes::FLOATS.contains(&dt) {
        match op {
            Ops::ADD => Some("fadd contract afn"),
            Ops::MUL => Some("fmul contract afn"),
            Ops::CMPLT => Some("fcmp contract afn olt"),
            Ops::CMPNE => Some("fcmp contract afn une"),
            Ops::CMPEQ => Some("fcmp contract afn oeq"),
            Ops::FDIV => Some("fdiv contract afn"),
            _ => None,
        }
    } else {
        panic!("KeyError: {dt} is not in lop")
    };
    r.unwrap_or_else(|| panic!("KeyError: {op} is not in lop[{dt}]"))
}

/// `llvm_intrinsics`
fn llvm_intrinsic(op: Ops) -> &'static str {
    match op {
        Ops::SQRT => "sqrt",
        Ops::LOG2 => "log2",
        Ops::EXP2 => "exp2",
        op => panic!("KeyError: {op} is not an LLVM intrinsic"),
    }
}

/// The renderer while it renders: tinygrad passes the dict of names itself as `ctx`.
pub struct LCtx {
    pub r: HashMap<UOp, String>,
}

impl LCtx {
    /// `ctx[key]`
    pub fn get(&self, u: &UOp) -> &str {
        self.r
            .get(u)
            .map(String::as_str)
            .unwrap_or_else(|| panic!("KeyError: {} is not rendered", u.op()))
    }
    /// `ctx[key][1:]`: the name without its `%`
    fn bare(&self, u: &UOp) -> &str {
        &self.get(u)[1..]
    }
}

#[track_caller]
fn lr(p: UPat, f: impl Fn(&Captures, &LCtx) -> Option<String> + 'static) -> StrRule<LCtx> {
    srule(p, f)
}

/// `base_rewrite`
pub fn base_rewrite() -> StrMatcher<LCtx> {
    use DType::*;
    StrMatcher::new(vec![
        // memory load/store
        lr(
            UPat::ops(&[Ops::INDEX, Ops::SHRINK]).named("x"),
            |m, ctx| {
                let x = &m["x"];
                if matches!(x.src()[0].addrspace(), None | Some(AddrSpace::Alu)) {
                    return None;
                }
                Some(format!(
                    "  {} = getelementptr inbounds {}, {} {}, {} {}",
                    ctx.get(x),
                    ldt(x.dtype(), 1, false),
                    ldt(x.dtype(), 1, true),
                    ctx.get(&x.src()[0]),
                    ldt(x.src()[1].dtype(), 1, false),
                    ctx.get(&x.src()[1])
                ))
            },
        ),
        // register index
        lr(
            UPat::new(Ops::INDEX)
                .src(vec![UPat::var("buf"), UPat::cvar("c").cast_to(None)])
                .named("x"),
            |m, ctx| {
                let (x, buf, c) = (&m["x"], &m["buf"], &m["c"]);
                (buf.addrspace() == Some(AddrSpace::Alu)).then(|| {
                    format!(
                        "  {} = extractelement {} {}, i32 {}",
                        ctx.get(x),
                        ldt(buf.dtype(), buf.max_numel(), false),
                        ctx.get(buf),
                        c.val()
                    )
                })
            },
        ),
        // load/store
        lr(
            UPat::new(Ops::LOAD)
                .src(vec![UPat::var("idx"), UPat::var("alt"), UPat::var("mask")])
                .named("x"),
            |m, ctx| {
                let (x, idx, alt, mask) = (&m["x"], &m["idx"], &m["alt"], &m["mask"]);
                let (n, b) = (ctx.get(x), ctx.bare(x));
                Some(format!(
                    "  br label {n}_entry\n{b}_entry:\n  br i1 {}, label {n}_load, label {n}_exit\n{b}_load:\n  {n}_yes = load {}{}, {} {}, align {}\n  br label {n}_exit\n{b}_exit:\n  {n} = phi {} [{n}_yes, {n}_load], [{}, {n}_entry]",
                    ctx.get(mask),
                    if is_volatile(idx) { "volatile " } else { "" },
                    ldt(idx.dtype(), idx.max_numel(), false),
                    ldt(idx.dtype(), idx.max_numel(), true),
                    ctx.get(idx),
                    idx.dtype().itemsize(),
                    ldt(x.dtype(), x.max_numel(), false),
                    ctx.get(alt)
                ))
            },
        ),
        lr(
            UPat::new(Ops::LOAD).src(vec![UPat::var("idx")]).named("x"),
            |m, ctx| {
                let (x, idx) = (&m["x"], &m["idx"]);
                Some(format!(
                    "  {} = load {}{}, {} {}, align {}",
                    ctx.get(x),
                    if is_volatile(idx) { "volatile " } else { "" },
                    ldt(idx.dtype(), idx.max_numel(), false),
                    ldt(idx.dtype(), idx.max_numel(), true),
                    ctx.get(idx),
                    idx.dtype().itemsize()
                ))
            },
        ),
        lr(
            UPat::new(Ops::STORE).src(vec![UPat::var("idx"), UPat::var("var")]),
            |m, ctx| {
                let (idx, var) = (&m["idx"], &m["var"]);
                Some(format!(
                    "  store {}{} {}, {} {}, align {}",
                    if is_volatile(idx) { "volatile " } else { "" },
                    ldt(var.dtype(), idx.max_numel(), false),
                    ctx.get(var),
                    ldt(idx.dtype(), idx.max_numel(), true),
                    ctx.get(idx),
                    idx.dtype().itemsize()
                ))
            },
        ),
        // GEP/VECTORIZE/CAST for float4 support
        lr(UPat::new(Ops::STACK).named("x"), |m, ctx| {
            let x = &m["x"];
            let n = x.src().len();
            let lines: Vec<String> = x
                .src()
                .iter()
                .enumerate()
                .map(|(i, u)| {
                    let lhs = if i + 1 != n {
                        format!("  {}_{i}", ctx.get(x))
                    } else {
                        format!("  {}", ctx.get(x))
                    };
                    let prev = if i != 0 {
                        format!("{}_{}", ctx.get(x), i - 1)
                    } else {
                        "poison".into()
                    };
                    format!(
                        "{lhs} = insertelement {} {prev}, {} {}, i32 {i}",
                        ldt(x.dtype(), x.max_numel(), false),
                        ldt(u.dtype(), 1, false),
                        ctx.get(u)
                    )
                })
                .collect();
            Some(lines.join("\n"))
        }),
        // unary/binary/ternary ops
        lr(
            UPat::ops(&[Ops::SQRT, Ops::LOG2, Ops::EXP2]).named("x"),
            |m, ctx| {
                let x = &m["x"];
                let t = ldt(x.dtype(), 1, false);
                Some(format!(
                    "  {} = call {t} @llvm.{}.{t}({} {})",
                    ctx.get(x),
                    llvm_intrinsic(x.op()),
                    ldt(x.src()[0].dtype(), 1, false),
                    ctx.get(&x.src()[0])
                ))
            },
        ),
        lr(UPat::new(Ops::BITCAST).named("x"), |m, ctx| {
            let x = &m["x"];
            let s = &x.src()[0];
            Some(format!(
                "  {} = bitcast {} {} to {}",
                ctx.get(x),
                ldt(s.dtype(), s.max_numel(), false),
                ctx.get(s),
                ldt(x.dtype(), x.max_numel(), false)
            ))
        }),
        lr(UPat::new(Ops::REFPARAM).named("x"), |m, ctx| {
            let x = &m["x"];
            Some(format!(
                "  {} = inttoptr i64 {} to {}",
                ctx.get(x),
                ctx.get(&x.src()[1]),
                ldt(x.dtype(), 1, true)
            ))
        }),
        lr(UPat::new(Ops::CAST).named("x"), |m, ctx| {
            let x = &m["x"];
            let s = &x.src()[0];
            Some(format!(
                "  {} = {} {} {} to {}",
                ctx.get(x),
                lcast(s.dtype(), x.dtype()),
                ldt(s.dtype(), 1, false),
                ctx.get(s),
                ldt(x.dtype(), 1, false)
            ))
        }),
        lr(UPat::new(Ops::TRUNC).named("x"), |m, ctx| {
            let x = &m["x"];
            let t = ldt(x.dtype(), 1, false);
            Some(format!(
                "  {} = call {t} @llvm.trunc.{t}({} {})",
                ctx.get(x),
                ldt(x.src()[0].dtype(), 1, false),
                ctx.get(&x.src()[0])
            ))
        }),
        lr(UPat::opset(group::BINARY).named("x"), |m, ctx| {
            let x = &m["x"];
            let a = &x.src()[0];
            Some(format!(
                "  {} = {} {} {}, {}",
                ctx.get(x),
                lop(a.dtype(), x.op()),
                ldt(a.dtype(), 1, false),
                ctx.get(a),
                ctx.get(&x.src()[1])
            ))
        }),
        lr(UPat::new(Ops::WHERE).named("x"), |m, ctx| {
            let x = &m["x"];
            let s = x.src();
            Some(format!(
                "  {} = select {} {}, {} {}, {} {}",
                ctx.get(x),
                ldt(s[0].dtype(), 1, false),
                ctx.get(&s[0]),
                ldt(s[1].dtype(), 1, false),
                ctx.get(&s[1]),
                ldt(s[2].dtype(), 1, false),
                ctx.get(&s[2])
            ))
        }),
        // loop (a void RANGE is an unbounded loop header)
        lr(UPat::new(Ops::RANGE).dtype(Void).named("l"), |m, ctx| {
            let l = ctx.bare(&m["l"]);
            Some(format!("  br label %loop_{l}\nloop_{l}:"))
        }),
        lr(
            UPat::new(Ops::BACKEDGE).src(vec![
                UPat::any_uop(),
                UPat::new(Ops::RANGE).dtype(Void).named("l"),
                UPat::any_uop().named("c"),
            ]),
            |m, ctx| {
                let l = ctx.bare(&m["l"]);
                Some(format!(
                    "  br i1 {}, label %loop_{l}, label %loop_exit_{l}\nloop_exit_{l}:",
                    ctx.get(&m["c"])
                ))
            },
        ),
        // range
        lr(UPat::new(Ops::RANGE).named("r"), |m, ctx| {
            let r = &m["r"];
            let (n, rs, t) = (ctx.get(r), range_str(r), ldt(r.dtype(), 1, false));
            Some(format!(
                "  br label %loop_entry_{rs}\nloop_entry_{rs}:\n  br label %loop_latch_{rs}\nloop_latch_{rs}:\n  {n} = phi {t} [ 0, %loop_entry_{rs} ], [ {n}phi, %loop_footer_{rs} ]\n  {n}phi = add {t} {n}, 1\n  {n}cmp = icmp ult {t} {n}, {}\n  br i1 {n}cmp, label %loop_body_{rs}, label %loop_exit_{rs}\nloop_body_{rs}:",
                ctx.get(&r.src()[0])
            ))
        }),
        lr(
            UPat::new(Ops::END).src(vec![UPat::any_uop(), UPat::new(Ops::RANGE).named("r")]),
            |m, _| {
                let rs = range_str(&m["r"]);
                Some(format!(
                    "  br label %loop_footer_{rs}\nloop_footer_{rs}:\n  br label %loop_latch_{rs}\nloop_exit_{rs}:"
                ))
            },
        ),
        // if
        lr(UPat::new(Ops::IF).named("x"), |m, ctx| {
            let x = &m["x"];
            let b = ctx.bare(x);
            Some(format!(
                "  br i1 {}, label %ifbody_{b}, label %ifskip_{b}\nifbody_{b}:",
                ctx.get(&x.src()[0])
            ))
        }),
        lr(UPat::new(Ops::ENDIF).named("x"), |m, ctx| {
            let b = ctx.bare(&m["x"].src()[0]);
            Some(format!("  br label %ifskip_{b}\nifskip_{b}:"))
        }),
        lr(UPat::new(Ops::BARRIER), |_, _| {
            Some("  fence seq_cst".into())
        }),
        // calls
        lr(
            UPat::new(Ops::CALL)
                .src(vec![UPat::new(Ops::NATIVE).named("f")])
                .allow_any_len()
                .named("x"),
            |m, ctx| {
                let (x, f) = (&m["x"], &m["f"]);
                let lhs = if x.dtype() == Void {
                    String::new()
                } else {
                    format!("{} = ", ctx.get(x))
                };
                let args: Vec<String> = x.src()[1..]
                    .iter()
                    .map(|y| format!("{} {}", lparam(y), ctx.get(y)))
                    .collect();
                Some(format!(
                    "  {lhs}call {} @{}({})",
                    ldt(x.dtype(), 1, false),
                    f.arg().as_native().code.as_str(),
                    args.join(", ")
                ))
            },
        ),
    ])
}

/// `pm_widen_uidx`: GEP sign-extends indices to pointer width, so unsigned indices are widened first.
pub fn pm_widen_uidx() -> PatternMatcher {
    PatternMatcher::new(vec![rule(
        UPat::ops(&[Ops::INDEX, Ops::SHRINK])
            .src(vec![
                UPat::any_uop(),
                UPat::var_dt("i", &[DType::U8, DType::U16, DType::U32]),
            ])
            .allow_any_len()
            .named("x"),
        |m, _| {
            let (x, i) = (&m["x"], &m["i"]);
            let mut s = vec![x.src()[0].clone(), i.cast(DType::I64)];
            s.extend(x.src()[2..].iter().cloned());
            Some(x.with_src(s))
        },
    )])
}

/// Which subclass of `LLVMRenderer` renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flavor {
    /// `CPULLVMRenderer`
    Cpu,
}

/// `LLVMRenderer`'s language: its ABI and string rules.
pub struct LLVMLanguage {
    pub abi: Option<&'static str>,
    pub string_rewrite: StrMatcher<LCtx>,
    pub flavor: Flavor,
}

/// `{x.key.hex()}`
fn key_hex(u: &UOp) -> String {
    u.key().iter().map(|b| format!("{b:02x}")).collect()
}

impl LLVMLanguage {
    /// `_render_fn(name, args, kernel, prefix)`
    fn render_fn(
        &self,
        name: &str,
        args: &[(String, UOp)],
        kernel: &[String],
        prefix: Option<&[String]>,
    ) -> String {
        let sargs: Vec<String> = args
            .iter()
            .map(|(n, u)| {
                let t = ldt(u.dtype(), 1, u.addrspace() != Some(AddrSpace::Alu));
                format!(
                    "{t}{} {n}",
                    if u.addrspace() == Some(AddrSpace::Global) {
                        " noalias"
                    } else {
                        ""
                    }
                )
            })
            .collect();
        let mut lines: Vec<String> = prefix.unwrap_or(&[]).to_vec();
        lines.push(format!(
            "define{} void @{name}({}) #0",
            self.abi.map(|a| format!(" {a}")).unwrap_or_default(),
            sargs.join(", ")
        ));
        lines.push("{".into());
        lines.extend(kernel.iter().cloned());
        lines.push("  ret void\n}".into());
        lines.join("\n")
    }

    /// `_render_kernel(uops, prefix)`: the module-level local buffers, and the function.
    fn render_kernel(
        &self,
        ren: &Renderer,
        uops: &[UOp],
        prefix: Option<&[String]>,
    ) -> (Vec<String>, String) {
        let mut ctx = LCtx { r: HashMap::new() };
        let mut args: Vec<(String, UOp)> = vec![];
        let mut kernel: Vec<String> = vec![];
        let mut vc: i64 = -1;
        let mut name = "test".to_string();
        let local_args: Vec<String> = vec![];
        for u in uops {
            let op = u.op();
            if matches!(op, Ops::NOOP | Ops::CONST) || (op == Ops::STACK && u.src().is_empty()) {
                continue;
            }
            if op == Ops::AFTER {
                if u.dtype() == DType::Void {
                    continue;
                }
                let s = ctx.get(&u.src()[0]).to_string();
                ctx.r.insert(u.clone(), s);
                continue;
            }
            if op == Ops::SINK {
                if !u.arg().is_none() {
                    name = u.arg().as_kernel().function_name();
                }
                continue;
            }
            if op == Ops::PARAM {
                let n = format!("%data{}", u.arg().as_param().slot);
                ctx.r.insert(u.clone(), n.clone());
                args.push((n, u.clone()));
            } else if op == Ops::BUFFER {
                let local = u.addrspace() == Some(AddrSpace::Local);
                let n = format!(
                    "%{}_{}",
                    if local { "local" } else { "reg" },
                    u.arg().as_param().slot
                );
                ctx.r.insert(u.clone(), n.clone());
                let size = u.max_numel();
                if u.addrspace() == Some(AddrSpace::Reg) {
                    kernel.push(format!(
                        "  {n} = alloca [{size} x {}]",
                        ldt(u.dtype(), 1, false)
                    ));
                } else if ren.has_local {
                    panic!("not ported yet: local buffers of AMDLLVMRenderer");
                } else {
                    kernel.push(format!(
                        "  {n} = alloca [{size} x {}], align 16",
                        ldt(u.dtype(), 1, false)
                    ));
                }
            } else if op == Ops::BINARY {
                ctx.r.insert(u.clone(), format!("@bin_{}", key_hex(u)));
            } else if op == Ops::CALL && u.body().op() == Ops::PROGRAM {
                let b = u.body();
                let pi = b
                    .arg()
                    .as_obj::<super::super::uop::ops::ProgramInfo>()
                    .clone();
                let call_args: Vec<String> = pi
                    .params
                    .iter()
                    .map(|p| {
                        format!(
                            "{} {}",
                            lparam(p),
                            ctx.get(&u.src()[p.arg().as_param().slot as usize + 1])
                        )
                    })
                    .collect();
                kernel.push(format!(
                    "  call void @{}({})",
                    b.src()[0].arg().as_kernel().function_name(),
                    call_args.join(", ")
                ));
            } else if op == Ops::CAST && u.src()[0].op() == Ops::CONST {
                ctx.r
                    .insert(u.clone(), lconst(&u.src()[0].val(), u.dtype()));
            } else if (op == Ops::CAST
                && ldt(u.dtype(), 1, false) == ldt(u.src()[0].dtype(), 1, false))
                || (op == Ops::BITCAST && !matches!(u.addrspace(), None | Some(AddrSpace::Alu)))
            {
                // cast from signed to unsigned of the same size is a noop, or pointer cast
                let s = ctx.get(&u.src()[0]).to_string();
                ctx.r.insert(u.clone(), s);
            } else {
                vc += 1;
                ctx.r.insert(u.clone(), format!("%v{vc}"));
                let l = self.string_rewrite.rewrite(u, &ctx).unwrap_or_else(|| {
                    panic!(
                        "RuntimeError: failed to render {} with {} srcs {:?}",
                        op,
                        u.dtype(),
                        u.src().iter().map(|x| x.dtype()).collect::<Vec<_>>()
                    )
                });
                kernel.push(l);
            }
        }
        (local_args, self.render_fn(&name, &args, &kernel, prefix))
    }

    /// `CPULLVMRenderer._render_footer(uops)`: the external declarations, the BINARY blobs and the attributes.
    fn render_footer(&self, uops: &[UOp]) -> String {
        // insertion-ordered dicts
        let mut decls: Vec<(String, String)> = vec![];
        let put = |v: &mut Vec<(String, String)>, k: String, s: String| match v
            .iter_mut()
            .find(|(x, _)| *x == k)
        {
            Some(e) => e.1 = s,
            None => v.push((k, s)),
        };
        for x in uops
            .iter()
            .filter(|x| x.op() == Ops::CALL && x.body().op() == Ops::NATIVE)
        {
            let code = x.body().arg().as_native().code.as_str().to_string();
            let s = format!(
                "declare {} @{code}({})",
                ldt(x.dtype(), 1, false),
                x.src()[1..]
                    .iter()
                    .map(lparam)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            put(&mut decls, code, s);
        }
        for x in uops
            .iter()
            .filter(|x| x.op() == Ops::CALL && x.body().op() == Ops::PROGRAM)
        {
            let b = x.body();
            let fname = b.src()[0].arg().as_kernel().function_name();
            let pi = b
                .arg()
                .as_obj::<super::super::uop::ops::ProgramInfo>()
                .clone();
            let s = format!(
                "declare void @{fname}({})",
                pi.params.iter().map(lparam).collect::<Vec<_>>().join(", ")
            );
            put(&mut decls, fname, s);
        }
        let mut blobs: Vec<(String, String)> = vec![];
        for x in uops.iter().filter(|x| x.op() == Ops::BINARY) {
            let super::super::uop::ops::Arg::Bytes(b) = x.arg() else {
                panic!("a BINARY holds bytes")
            };
            let k = key_hex(x);
            let s = format!(
                "@bin_{k} = private constant [{} x i8] c\"{}\", align 16",
                b.len(),
                b.iter().map(|c| format!("\\{c:02X}")).collect::<String>()
            );
            put(&mut blobs, k, s);
        }
        let mut out: Vec<String> = decls.into_iter().map(|(_, s)| s).collect();
        out.extend(blobs.into_iter().map(|(_, s)| s));
        out.push("attributes #0 = { alwaysinline nounwind \"no-builtins\" \"no-trapping-math\"=\"true\" }".into());
        out.join("\n")
    }

    /// `render(uops)`
    pub fn render(&self, ren: &Renderer, uops: &[UOp]) -> String {
        match self.flavor {
            Flavor::Cpu => {
                let (local_args, f) = self.render_kernel(ren, uops, None);
                let mut parts = local_args;
                parts.push(f);
                parts.push(self.render_footer(uops));
                parts.join("\n")
            }
        }
    }
}

/// `LLVMRenderer.code_for_op`'s keys: every op of `lop`, then the intrinsics.
const LLVM_CODE_FOR_OP: [Ops; 16] = [
    Ops::ADD,
    Ops::MUL,
    Ops::TRUNCDIV,
    Ops::TRUNCMOD,
    Ops::CMPLT,
    Ops::CMPNE,
    Ops::CMPEQ,
    Ops::OR,
    Ops::AND,
    Ops::XOR,
    Ops::SHL,
    Ops::SHR,
    Ops::FDIV,
    Ops::SQRT,
    Ops::LOG2,
    Ops::EXP2,
];

/// `CPULLVMRenderer(target)`
pub fn cpu_llvm_renderer(target: Target) -> Renderer {
    // LLVMRenderer.__init__: bfloat16 is emulated except on gfx950
    let extra = if target.arch != "gfx950" {
        create_non_native_float_pats(&[DType::BF16], true)
            .plus(&pm_manual_bf16_cast())
            .plus(&pm_widen_uidx())
    } else {
        pm_widen_uidx()
    };
    let lang = LLVMLanguage {
        abi: None,
        string_rewrite: base_rewrite(),
        flavor: Flavor::Cpu,
    };
    let compiler = super::compilers::cpu_llvm(&target.arch);
    Renderer {
        target,
        suffix: "",
        inline_prefix: None,
        supports_float4: true,
        has_local: false,
        has_shared: true,
        global_max: Some(vec![1, 0, 0]),
        local_max: Some(vec![0x8FFFFFFF; 3]),
        global_prod_max: None,
        shared_max: 32768,
        extra_matcher: Some(extra),
        packed_args: true,
        code_for_op: LLVM_CODE_FOR_OP.to_vec(),
        compiler,
        tensor_cores: vec![],
        lang: Lang::Llvm(Rc::new(lang)),
    }
}
