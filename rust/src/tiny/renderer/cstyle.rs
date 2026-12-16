//! Port of `tinygrad/renderer/cstyle.py` at `cdabdcba`: `CStyleLanguage` and `HIPRenderer`.
//!
//! The other C dialects (Clang, OpenCL, Metal, CUDA, ...) are not ported yet; the AMD target
//! renders with `HIPRenderer`, the first entry of `AMDDevice.renderers`. Not ported yet: the
//! WMMA, BINARY and CALL renderings, image buffers and the CDNA and fp8 rules.

use std::collections::HashMap;

use super::super::dtype::{AddrSpace, DType, dtypes, truncate};
use super::super::helpers::{Target, dedup, getenv_int, strip_parens};
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::mixin::movement::MovementMixin;
use super::super::uop::ops::{Arg, Sint, UOp, is_image_shape_sint, promo_dtype};
use super::super::uop::pattern::{
    Captures, PatternMatcher, StrMatcher, StrRule, UPat, rule, srule,
};
use super::super::uop::render::{pretty_print, range_str};
use super::super::uop::{Ops, group};
use super::{Lang, Renderer};
use std::rc::Rc;

/// `CStyleLanguage`'s class attributes, as one dialect sets them.
pub struct CStyleLanguage {
    pub abi: &'static str,
    pub kernel_typedef: &'static str,
    pub buffer_prefix: &'static str,
    pub buffer_suffix: &'static str,
    pub smem_align: &'static str,
    pub smem_prefix: &'static str,
    pub smem_prefix_for_cast: bool,
    pub var_prefix: &'static str,
    pub var_suffix: &'static str,
    pub barrier: &'static str,
    pub float4: Option<&'static str>,
    pub float4_style: (&'static str, &'static str),
    pub gep_arr_threshold: i128,
    pub infinity: &'static str,
    pub nan: &'static str,
    pub extra_args: Vec<&'static str>,
    pub dialect: Dialect,
    pub string_rewrite: StrMatcher<CCtx>,
}

/// Which subclass of `CStyleLanguage` renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Hip,
    /// `ClangRenderer`
    Clang,
}

/// The renderer while it renders: the language, the renderer's settings and `self.r`, the name
/// or inline expression of every UOp rendered so far.
pub struct CCtx {
    pub lang: Rc<CStyleLanguage>,
    pub ren: Renderer,
    pub r: HashMap<UOp, String>,
}

/// `_wmma_name(u)`
fn wmma_name(u: &UOp) -> String {
    let a = u.arg().as_tuple();
    let dims: Vec<String> = a[0]
        .as_tuple()
        .iter()
        .map(|d| d.as_int().to_string())
        .collect();
    let Arg::DType(dtype_in) = &a[1] else {
        panic!("a WMMA arg holds dtype_in second")
    };
    format!(
        "WMMA_{}_{}_{}",
        dims.join("_"),
        dtype_in.name(),
        u.dtype().name()
    )
}

/// `wmma_args(uops)`: (name, dims, dtype_in, dtype_out), deduped with the operands' last dims as tinygrad does
fn wmma_args(uops: &[UOp]) -> Vec<(String, Arg, DType, DType)> {
    let mut seen: Vec<(String, Vec<String>)> = vec![];
    let mut out = vec![];
    for u in uops.iter().filter(|u| u.op() == Ops::WMMA) {
        let a = u.arg().as_tuple();
        let Arg::DType(dtype_in) = &a[1] else {
            panic!("a WMMA arg holds dtype_in second")
        };
        let last: Vec<String> = u
            .src()
            .iter()
            .map(|x| x.shape().last().map(|d| d.repr()).unwrap_or_default())
            .collect();
        let key = (wmma_name(u), last);
        if !seen.contains(&key) {
            out.push((key.0.clone(), a[0].clone(), *dtype_in, u.dtype()));
            seen.push(key);
        }
    }
    out
}

fn sint_str(s: &Sint) -> String {
    match s {
        Sint::Int(i) => i.to_string(),
        Sint::UOp(u) => pretty_print(u),
    }
}

/// `_ocml(op)`
fn ocml(op: &str, x: &str, dtype: DType) -> String {
    let bits = match dtype {
        DType::F16 => 16,
        DType::F64 => 64,
        _ => 32,
    };
    format!("__ocml_{op}_f{bits}({x})")
}

/// `fp8_index(dtype)`
pub fn fp8_index(dtype: DType) -> usize {
    dtypes::FP8S
        .iter()
        .position(|&d| d == dtype)
        .expect("an fp8 dtype")
        % 2
}

const NMS: [&str; 32] = [
    "x", "y", "z", "w", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "v16", "v17",
    "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
    "v31",
];

impl CCtx {
    /// `self[key]`
    pub fn get(&self, u: &UOp) -> &str {
        self.r
            .get(u)
            .map(String::as_str)
            .unwrap_or_else(|| panic!("KeyError: {} is not rendered", u.op()))
    }
    pub fn type_map(&self, dt: DType) -> &'static str {
        use DType::*;
        match dt {
            Void => "void",
            Bool if self.lang.dialect == Dialect::Clang => "_Bool",
            Bool => "bool",
            I8 => "signed char",
            U8 => "unsigned char",
            I16 => "short",
            U16 => "unsigned short",
            I32 => "int",
            U32 => "unsigned int",
            I64 => "long",
            U64 => "unsigned long",
            F16 if self.lang.dialect == Dialect::Clang => "__fp16",
            F16 => "half",
            BF16 => "__bf16",
            F32 => "float",
            F64 => "double",
            d if dtypes::FP8S.contains(&d) => match self.lang.dialect {
                Dialect::Hip => ["hip_fp8", "hip_bf8"][fp8_index(d)],
                Dialect::Clang => panic!("KeyError: {d} is not in type_map"),
            },
            d => panic!("KeyError: {d} is not in type_map"),
        }
    }
    /// `code_for_op[op](*args, dtype)`
    pub fn code_for_op(&self, op: Ops, a: &[String], dtype: DType) -> String {
        assert!(
            self.ren.code_for_op.contains(&op),
            "KeyError: {op} is not in code_for_op"
        );
        let hip = self.lang.dialect == Dialect::Hip;
        let clang = self.lang.dialect == Dialect::Clang;
        let f64_ = dtype == DType::F64;
        match op {
            Ops::SQRT if clang => {
                format!("__builtin_sqrt{}({})", if f64_ { "" } else { "f" }, a[0])
            }
            Ops::TRUNC if clang => {
                format!("__builtin_trunc{}({})", if f64_ { "" } else { "f" }, a[0])
            }
            Ops::FDIV => format!("({}/{})", a[0], a[1]),
            Ops::SQRT if hip => ocml("sqrt", &a[0], dtype),
            Ops::SQRT => format!("sqrt({})", a[0]),
            Ops::RECIP => format!("(1/{})", a[0]),
            Ops::NEG => format!("(-{})", a[0]),
            Ops::EXP2 if hip => ocml("exp2", &a[0], dtype),
            Ops::EXP2 => format!("exp2({})", a[0]),
            Ops::LOG2 if hip => ocml("log2", &a[0], dtype),
            Ops::LOG2 => format!("log2({})", a[0]),
            Ops::SIN if hip => ocml("sin", &a[0], dtype),
            Ops::SIN => format!("sin({})", a[0]),
            Ops::TRUNC if hip => ocml("trunc", &a[0], dtype),
            Ops::TRUNC => format!("trunc({})", a[0]),
            Ops::AND => format!("({}&{})", a[0], a[1]),
            Ops::XOR => format!("({}^{})", a[0], a[1]),
            Ops::OR => format!("({}|{})", a[0], a[1]),
            Ops::ADD => format!("({}+{})", a[0], a[1]),
            Ops::SUB => format!("({}-{})", a[0], a[1]),
            Ops::MUL => format!("({}*{})", a[0], a[1]),
            Ops::TRUNCMOD => format!("({}%{})", a[0], a[1]),
            Ops::TRUNCDIV => format!("({}/{})", a[0], a[1]),
            Ops::CMPNE => format!("({}!={})", a[0], a[1]),
            Ops::SHR => format!("({}>>{})", a[0], a[1]),
            Ops::SHL => format!("({}<<{})", a[0], a[1]),
            Ops::CMPLT => format!("({}<{})", a[0], a[1]),
            Ops::WHERE => format!("({}?{}:{})", a[0], a[1], a[2]),
            Ops::CMPEQ => format!("({}=={})", a[0], a[1]),
            op => panic!("KeyError: {op} is not in code_for_op"),
        }
    }
    /// `code_for_workitem[kind](dim)`
    fn code_for_workitem(&self, kind: char, x: char) -> String {
        match (self.lang.dialect, kind) {
            (Dialect::Hip, 'g') => format!("__ockl_get_group_id({x})"),
            (Dialect::Hip, 'l') => format!("__ockl_get_local_id({x})"),
            (_, k) => panic!("KeyError: {k} is not in code_for_workitem"),
        }
    }

    pub fn render_index(&self, buf: &UOp, idx: &UOp) -> String {
        if buf.addrspace() == Some(AddrSpace::Alu) {
            // this is lane access in C
            if !(idx.op() == Ops::CAST && idx.src()[0].op() == Ops::CONST) {
                return format!("({})[{}]", self.get(buf), self.get(idx));
            }
            let v = idx.src()[0].val().as_int();
            return if buf.max_numel() > self.lang.gep_arr_threshold {
                format!("{}[{v}]", self.get(buf))
            } else {
                format!(
                    "{}.{}",
                    self.get(buf),
                    &"xyzwabcd"[v as usize..v as usize + 1]
                )
            };
        }
        let i = if matches!(idx.arg(), Arg::Ops(Ops::ADD)) {
            strip_parens(self.get(idx))
        } else {
            self.get(idx).to_string()
        };
        format!("({}+{i})", self.get(buf))
    }

    pub fn render_buffer(&self, x: &UOp) -> String {
        let prefix = if x.addrspace() == Some(AddrSpace::Local) {
            format!("{}{}", self.lang.smem_align, self.lang.smem_prefix)
        } else {
            String::new()
        };
        format!(
            "{prefix}{} {}[{}];",
            self.render_dtype_full(x.dtype(), 1, Some(AddrSpace::Alu), true, false, None),
            self.get(x),
            x.max_numel()
        )
    }

    /// `_render_dtype(dtype, sz, addrspace, mutable, override_ptr, shape)`
    pub fn render_dtype_full(
        &self,
        dtype: DType,
        sz: i128,
        addrspace: Option<AddrSpace>,
        mutable: bool,
        override_ptr: bool,
        shape: Option<&[Sint]>,
    ) -> String {
        if shape.is_some_and(is_image_shape_sint) {
            return format!(
                "{} image2d_t",
                if mutable { "write_only" } else { "read_only" }
            );
        }
        let (mut prefix, mut suffix) = ("", "");
        let ptr = matches!(addrspace, Some(AddrSpace::Local | AddrSpace::Global));
        if ptr {
            if addrspace == Some(AddrSpace::Local) && self.lang.smem_prefix_for_cast {
                prefix = self.lang.smem_prefix;
            }
            if addrspace == Some(AddrSpace::Global) {
                prefix = self.lang.buffer_prefix;
            }
        }
        if ptr || override_ptr {
            suffix = "*";
        }
        if sz > 1 {
            return format!(
                "{prefix}{}{sz}{suffix}",
                self.type_map(dtype).replace(' ', "_")
            );
        }
        format!("{prefix}{}{suffix}", self.type_map(dtype))
    }

    pub fn render_type(&self, u: &UOp) -> String {
        let sh = u.shape_opt();
        let override_ptr = u.op() == Ops::INDEX && u.addrspace() == Some(AddrSpace::Reg);
        self.render_dtype_full(
            u.dtype(),
            u.max_numel(),
            u.addrspace(),
            true,
            override_ptr,
            sh.as_deref(),
        )
    }
    /// the address of an access, vector-cast if the access reads/writes more lanes than the pointer's scalar type
    pub fn render_ptr(&self, u: &UOp) -> String {
        if u.max_numel() > 1 || u.dtype() != u.src()[0].dtype() {
            let sh = u.shape_opt();
            format!(
                "(({})({}))",
                self.render_dtype_full(
                    u.dtype(),
                    u.max_numel(),
                    u.addrspace(),
                    true,
                    true,
                    sh.as_deref()
                ),
                self.get(u)
            )
        } else {
            self.get(u).to_string()
        }
    }
    pub fn render_access(&self, u: &UOp) -> String {
        format!("*{}", self.render_ptr(u))
    }
    pub fn render_cast(&self, u: &UOp, val: &str) -> String {
        format!("({})({val})", self.render_type(u))
    }
    /// `render_dtype(dt)` (LEGACY)
    pub fn render_dtype(&self, dt: DType) -> String {
        self.render_dtype_full(dt, 1, Some(AddrSpace::Reg), true, false, None)
    }
    pub fn param_type(&self, p: &UOp) -> String {
        let a = p.addrspace();
        let vol = if p.arg().as_param().volatile {
            "volatile "
        } else {
            ""
        };
        format!(
            "{vol}{}",
            self.render_dtype_full(p.dtype(), 1, a, true, a != Some(AddrSpace::Alu), None)
        )
    }
}

/// Python's `str.format(*args)` for positional fields (`{}`, `{0}`) and `{{`, `}}`.
pub fn py_format(fmt: &str, args: &[String]) -> String {
    let mut out = String::new();
    let mut auto = 0;
    let mut it = fmt.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '{' if it.peek() == Some(&'{') => {
                it.next();
                out.push('{');
            }
            '}' if it.peek() == Some(&'}') => {
                it.next();
                out.push('}');
            }
            '{' => {
                let mut field = String::new();
                loop {
                    match it.next() {
                        Some('}') => break,
                        Some(c) => field.push(c),
                        None => panic!("ValueError: expected '}}' before end of string in {fmt:?}"),
                    }
                }
                let i = if field.is_empty() {
                    auto += 1;
                    auto - 1
                } else {
                    field
                        .parse::<usize>()
                        .unwrap_or_else(|_| panic!("not ported yet: format field {{{field}}}"))
                };
                out.push_str(args.get(i).unwrap_or_else(|| {
                    panic!("IndexError: format field {i} of {} args", args.len())
                }));
            }
            '}' => panic!("ValueError: single '}}' encountered in format string {fmt:?}"),
            c => out.push(c),
        }
    }
    out
}

fn floats_nonfinite(c: &UOp) -> Option<f64> {
    match c.val() {
        super::super::dtype::Const::Float(v) if !v.is_finite() => Some(v),
        _ => None,
    }
}

/// A string rule of the C renderers.
#[track_caller]
fn cr(p: UPat, f: impl Fn(&Captures, &CCtx) -> Option<String> + 'static) -> StrRule<CCtx> {
    srule(p, f)
}

/// `base_rewrite`
pub fn base_rewrite() -> StrMatcher<CCtx> {
    use DType::*;
    let alu_ops = group::ALU;
    StrMatcher::new(vec![
        // local/reg buffers
        cr(
            UPat::new(Ops::BUFFER).named("x"),
            |m: &Captures, ctx: &CCtx| Some(ctx.render_buffer(&m["x"])),
        ),
        cr(UPat::new(Ops::BINARY).named("x"), |_, _| {
            panic!("not ported yet: rendering BINARY")
        }),
        // range/loop/if/endif
        cr(UPat::new(Ops::RANGE).dtype(Void), |_, _| {
            Some("for (;;) {".into())
        }),
        cr(UPat::new(Ops::RANGE).named("x"), |m, ctx| {
            let x = &m["x"];
            let n = ctx.get(x);
            Some(format!(
                "for ({} {n} = 0; {n} < {}; {n}++) {{",
                ctx.render_dtype(x.dtype()),
                ctx.get(&x.src()[0])
            ))
        }),
        cr(
            UPat::new(Ops::BACKEDGE).src(vec![
                UPat::any_uop(),
                UPat::new(Ops::RANGE),
                UPat::any_uop().named("c").dtype(Bool),
            ]),
            |m, ctx| Some(format!("  if (!({})) {{ break; }}\n}}", ctx.get(&m["c"]))),
        ),
        cr(UPat::new(Ops::IF).named("x"), |m, ctx| {
            Some(format!("if ({}) {{", ctx.get(&m["x"].src()[0])))
        }),
        cr(UPat::ops(&[Ops::ENDIF, Ops::END]), |_, _| Some("}".into())),
        // const
        cr(
            UPat::cvar("c").cast_to(Some(&dtypes::FLOATS)).named("x"),
            |m, ctx| {
                let v = floats_nonfinite(&m["c"])?;
                let s = if v.is_nan() {
                    ctx.lang.nan.to_string()
                } else if v > 0.0 {
                    ctx.lang.infinity.to_string()
                } else {
                    format!("-{}", ctx.lang.infinity)
                };
                Some(format!("({})", ctx.render_cast(&m["x"], &s)))
            },
        ),
        cr(UPat::cvar("c").cast_to(Some(&[F32])), |m, _| {
            Some(format!("{}f", m["c"].val()))
        }),
        cr(UPat::cvar("c").cast_to(Some(&[I64])), |m, _| {
            Some(format!("{}l", m["c"].val()))
        }),
        cr(UPat::cvar("c").cast_to(Some(&[U64])).named("x"), |m, _| {
            Some(format!("{}ul", truncate(m["x"].dtype(), m["c"].val())))
        }),
        cr(UPat::cvar("c").cast_to(Some(&[U32])).named("x"), |m, _| {
            Some(format!("{}u", truncate(m["x"].dtype(), m["c"].val())))
        }),
        cr(UPat::cvar("c").cast_to(Some(&[Bool])), |m, _| {
            Some(if m["c"].val().truthy() { "1" } else { "0" }.into())
        }),
        // consts are rendered to larger type and casted
        cr(
            UPat::cvar("c")
                .cast_to(Some(&[
                    Fp8E4M3,
                    Fp8E5M2,
                    Fp8E4M3Fnuz,
                    Fp8E5M2Fnuz,
                    BF16,
                    F16,
                ]))
                .named("x"),
            |m, ctx| {
                Some(format!(
                    "({})",
                    ctx.render_cast(&m["x"], &format!("{}f", m["c"].val()))
                ))
            },
        ),
        cr(
            UPat::cvar("c").cast_to(Some(&[U8, U16])).named("x"),
            |m, ctx| {
                Some(format!(
                    "({})",
                    ctx.render_cast(&m["x"], &format!("{}u", m["c"].val()))
                ))
            },
        ),
        cr(
            UPat::cvar("c").cast_to(Some(&[I8, I16])).named("x"),
            |m, ctx| {
                Some(format!(
                    "({})",
                    ctx.render_cast(&m["x"], &m["c"].val().to_string())
                ))
            },
        ),
        // default const render
        cr(UPat::cvar("c").cast_to(None), |m, _| {
            Some(m["c"].val().to_string())
        }),
        // casting
        cr(UPat::new(Ops::CAST).named("x"), |m, ctx| {
            let x = &m["x"];
            Some(format!("({})", ctx.render_cast(x, ctx.get(&x.src()[0]))))
        }),
        cr(UPat::new(Ops::BITCAST).named("x"), |m, ctx| {
            let x = &m["x"];
            let a = x.addrspace();
            matches!(a, Some(AddrSpace::Global | AddrSpace::Local)).then(|| {
                format!(
                    "(({})({}))",
                    ctx.render_dtype_full(x.dtype(), 1, a, true, false, None),
                    ctx.get(&x.src()[0])
                )
            })
        }),
        cr(UPat::new(Ops::BITCAST).named("x"), |m, ctx| {
            let x = &m["x"];
            let s = &x.src()[0];
            Some(format!(
                "__builtin_bit_cast({}, ({})({}))",
                ctx.render_type(x),
                ctx.render_type(s),
                ctx.get(s)
            ))
        }),
        cr(UPat::new(Ops::REFPARAM).named("x"), |m, ctx| {
            let x = &m["x"];
            Some(format!(
                "(({})({}))",
                ctx.param_type(x),
                ctx.get(&x.src()[1])
            ))
        }),
        // GPU stuff
        cr(UPat::new(Ops::BARRIER), |_, ctx| {
            Some(ctx.lang.barrier.to_string())
        }),
        cr(UPat::new(Ops::SPECIAL).named("x"), |m, ctx| {
            let x = &m["x"];
            let a = x.arg().as_str();
            let call = ctx.code_for_workitem(a.chars().next().unwrap(), a.chars().last().unwrap());
            Some(format!("{call}; /* {} */", x.src()[0].render(true)))
        }),
        // SHRINK/INDEX
        cr(
            UPat::new(Ops::INDEX).src(vec![UPat::var("buf"), UPat::var("idx")]),
            |m, ctx| Some(ctx.render_index(&m["buf"], &m["idx"])),
        ),
        cr(
            UPat::new(Ops::SHRINK).src(vec![
                UPat::var("buf"),
                UPat::var("idx"),
                UPat::new(Ops::CONST).cast_to(None),
            ]),
            |m, ctx| Some(ctx.render_index(&m["buf"], &m["idx"])),
        ),
        cr(UPat::new(Ops::STACK).named("x"), |m, ctx| {
            let x = &m["x"];
            let f4 = ctx
                .lang
                .float4
                .expect("AttributeError: float4 is None")
                .replace("float4", &ctx.render_type(x));
            let (l, r) = ctx.lang.float4_style;
            Some(format!(
                "{f4}{l}{}{r}",
                x.src()
                    .iter()
                    .map(|y| ctx.get(y))
                    .collect::<Vec<_>>()
                    .join(",")
            ))
        }),
        // load/store
        cr(
            UPat::new(Ops::LOAD).src(vec![UPat::var("bidx")]),
            |m, ctx| Some(format!("({})", ctx.render_access(&m["bidx"]))),
        ),
        cr(
            UPat::new(Ops::LOAD).src(vec![UPat::var("bidx"), UPat::var("var"), UPat::var("gate")]),
            |m, ctx| {
                Some(format!(
                    "({}?{}:{})",
                    ctx.get(&m["gate"]),
                    ctx.render_access(&m["bidx"]),
                    ctx.get(&m["var"])
                ))
            },
        ),
        cr(
            UPat::new(Ops::STORE).src(vec![UPat::var("bidx"), UPat::var("var")]),
            |m, ctx| {
                Some(format!(
                    "{} = {};",
                    ctx.render_access(&m["bidx"]),
                    ctx.get(&m["var"])
                ))
            },
        ),
        // alu/gep
        cr(
            UPat::new(Ops::WMMA).named("x"),
            |m: &Captures, ctx: &CCtx| {
                let x = &m["x"];
                Some(format!(
                    "__{}({}, {}, {})",
                    wmma_name(x),
                    ctx.get(&x.src()[0]),
                    ctx.get(&x.src()[1]),
                    ctx.get(&x.src()[2])
                ))
            },
        ),
        cr(UPat::opset(alu_ops).named("x"), |m, ctx| {
            let x = &m["x"];
            let strip_op = matches!(x.op(), Ops::ADD | Ops::MUL | Ops::XOR | Ops::OR | Ops::AND);
            let args: Vec<String> = x
                .src()
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if v.op() == x.op()
                        && strip_op
                        && (i == 0 || !dtypes::SINTS.contains(&x.dtype()))
                    {
                        strip_parens(ctx.get(v))
                    } else {
                        ctx.get(v).to_string()
                    }
                })
                .collect();
            Some(ctx.code_for_op(x.op(), &args, x.dtype()))
        }),
        // call native code or an external function by symbol: the NATIVE body names the callee, the srcs are the args and set the types
        cr(
            UPat::new(Ops::CALL)
                .src(vec![UPat::new(Ops::NATIVE).named("f")])
                .allow_any_len()
                .named("x"),
            |m, ctx| {
                let (x, f) = (&m["x"], &m["f"]);
                let native = f.arg().as_native();
                let code = native.code.as_str();
                let args = &x.src()[1..];
                if native.fmt {
                    return Some(py_format(
                        code,
                        &args
                            .iter()
                            .map(|y| ctx.get(y).to_string())
                            .collect::<Vec<_>>(),
                    ));
                }
                Some(format!(
                    "(({}{}(*)({}))({code}))({}){}",
                    ctx.lang.abi,
                    ctx.render_dtype(x.dtype()),
                    args.iter()
                        .map(|y| ctx.render_type(y))
                        .collect::<Vec<_>>()
                        .join(", "),
                    args.iter()
                        .map(|y| format!("({})({})", ctx.render_type(y), ctx.get(y)))
                        .collect::<Vec<_>>()
                        .join(", "),
                    if x.dtype() == Void { ";" } else { "" }
                ))
            },
        ),
        // call to PROGRAM links BINARY at runtime, call to LINEAR renders the call in SOURCE
        cr(UPat::new(Ops::CALL), |_, _| {
            panic!("not ported yet: rendering a CALL to a PROGRAM or LINEAR")
        }),
    ])
}

/// `_render`'s result: the function name, the kernel's lines and its buffers (name, (buffer, mutable)).
type Rendered = (String, Vec<String>, Vec<(String, (UOp, bool))>);

impl CStyleLanguage {
    /// `_render(uops)`: the function name, the kernel's lines and its buffers.
    fn _render(self: &Rc<Self>, ren: &Renderer, uops: &[UOp]) -> Rendered {
        let mut ctx = CCtx {
            lang: self.clone(),
            ren: ren.clone(),
            r: HashMap::new(),
        };
        let mut child_count: HashMap<UOp, usize> = HashMap::new();
        for ru in uops {
            for v in ru.src() {
                *child_count.entry(v.clone()).or_default() += 1;
            }
        }
        // find which PARAMs are stored to with a single toposort
        let stores: Vec<UOp> = uops
            .iter()
            .filter(|u| u.op() == Ops::STORE)
            .map(|u| u.src()[0].clone())
            .collect();
        let gate = |u: &UOp| !matches!(u.op(), Ops::END | Ops::BACKEDGE);
        let writable: std::collections::HashSet<UOp> = UOp::sink(stores, Arg::None)
            .toposort_gated(Some(&gate), false)
            .into_iter()
            .filter(|u| u.op() == Ops::PARAM)
            .collect();
        let mut bufs: Vec<(String, (UOp, bool))> = vec![];
        let mut kernel: Vec<String> = vec![];
        let mut depth: usize = 1;
        let mut c: HashMap<&'static str, usize> = HashMap::new();
        let mut name = "test".to_string();
        let expand_ssa = getenv_int("EXPAND_SSA", 0) != 0;
        for u in uops {
            let op = u.op();
            if matches!(op, Ops::NOOP | Ops::CONST | Ops::NATIVE) {
                continue;
            }
            if op == Ops::STACK && u.src().is_empty() {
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
                let p = u.arg().as_param();
                let base = p
                    .name
                    .as_ref()
                    .map(|n| n.replace(':', "_"))
                    .unwrap_or_else(|| format!("data{}", p.slot));
                let nm = format!(
                    "{base}_{}",
                    u.shape().iter().map(sint_str).collect::<Vec<_>>().join("_")
                );
                ctx.r.insert(u.clone(), nm.clone());
                bufs.push((nm, (u.clone(), writable.contains(u))));
                continue;
            }

            // naming
            let mut prefix: Option<&'static str> = None;
            if op == Ops::SPECIAL {
                ctx.r.insert(u.clone(), u.arg().as_str().to_string());
            } else if op == Ops::RANGE {
                ctx.r.insert(
                    u.clone(),
                    format!("{}idx{}", u.axis_type().letter(), range_str(u)),
                );
            } else {
                let p = match op {
                    Ops::WMMA => "wmma",
                    Ops::BUFFER => "buf",
                    Ops::CAST | Ops::BITCAST | Ops::STACK => "cast",
                    Ops::INDEX => "bidx",
                    Ops::LOAD => "val",
                    _ => "alu",
                };
                prefix = Some(p);
                ctx.r
                    .insert(u.clone(), format!("{p}{}", c.get(p).copied().unwrap_or(0)));
            }

            let l = self.string_rewrite.rewrite(u, &ctx).unwrap_or_else(|| {
                panic!(
                    "failed to render {op} {} {:?} {}",
                    u.dtype(),
                    u.src()
                        .iter()
                        .map(|x| (x.op(), x.dtype()))
                        .collect::<Vec<_>>(),
                    u.arg().repr()
                )
            });

            if matches!(op, Ops::ENDIF | Ops::END | Ops::BACKEDGE) {
                depth -= 1;
            }
            let cc = child_count.get(u).copied().unwrap_or(0);
            let a = u.addrspace();
            let inline = (op != Ops::CAST || u.max_numel() == 1)
                && ((op == Ops::CAST && u.src()[0].op() == Ops::CONST)
                    || matches!(op, Ops::INDEX | Ops::SHRINK | Ops::REFPARAM)
                    || (op == Ops::CALL
                        && u.body().op() == Ops::NATIVE
                        && u.body().arg().as_native().fmt
                        && u.arg().as_call().inline)
                    || (op == Ops::LOAD
                        && u.src()[0].addrspace() == Some(AddrSpace::Reg)
                        && cc == 1)
                    || (matches!(op, Ops::CAST | Ops::BITCAST)
                        && matches!(a, Some(AddrSpace::Global | AddrSpace::Local)))
                    || ((op == Ops::STACK
                        || (group::ALU.contains(op) && op != Ops::WHERE)
                        || matches!(op, Ops::CAST | Ops::BITCAST))
                        && cc == 1
                        && !expand_ssa));
            if inline {
                ctx.r.insert(u.clone(), l);
            } else {
                let mut l = l;
                if !matches!(op, Ops::RANGE | Ops::BUFFER | Ops::BINARY) && u.dtype() != DType::Void
                {
                    l = format!(
                        "{} {} = {l}{}",
                        ctx.render_type(u),
                        ctx.get(u),
                        if op != Ops::SPECIAL { ";" } else { "" }
                    );
                } else if op == Ops::CAST {
                    // a discarded value renders as a bare statement
                    l.push(';');
                }
                let ind = "  ".repeat(depth);
                kernel.push(
                    l.split('\n')
                        .map(|line| format!("{ind}{line}"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                );
                if let Some(p) = prefix {
                    // if it was used, increment
                    *c.entry(p).or_default() += 1;
                }
            }
            if matches!(op, Ops::IF | Ops::RANGE) {
                depth += 1;
            }
        }
        (name, kernel, bufs)
    }

    /// `CStyleLanguage.render_kernel`
    fn render_kernel_base(
        &self,
        ctx: &CCtx,
        function_name: &str,
        kernel: &[String],
        bufs: &[(String, (UOp, bool))],
        uops: &[UOp],
        prefix: Option<&[String]>,
    ) -> String {
        let mut tmp = "";
        if bufs
            .iter()
            .any(|(_, (u, _))| u.shape_opt().is_some_and(|s| is_image_shape_sint(&s)))
        {
            tmp = "const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n";
        }
        let buftypes: Vec<(String, String)> = bufs
            .iter()
            .map(|(name, (u, mutable))| {
                let a = u.addrspace();
                let alu = a == Some(AddrSpace::Alu);
                let sh = u.shape_opt();
                let t = format!(
                    "{}{}{}{}",
                    if u.arg().as_param().volatile {
                        "volatile "
                    } else {
                        ""
                    },
                    if alu { self.var_prefix } else { "" },
                    ctx.render_dtype_full(u.dtype(), 1, a, *mutable, !alu, sh.as_deref()),
                    if alu {
                        self.var_suffix
                    } else {
                        self.buffer_suffix
                    }
                );
                (name.clone(), t)
            })
            .collect();
        let launch_bounds: i128 = uops
            .iter()
            .filter(|u| u.op() == Ops::SPECIAL && u.arg().as_str().starts_with('l'))
            .map(|u| u.src()[0].vmax().as_int())
            .product();
        let mut args: Vec<String> = buftypes.iter().map(|(n, t)| format!("{t} {n}")).collect();
        args.extend(self.extra_args.iter().map(|s| s.to_string()));
        let prg = format!(
            "{} {function_name}({}) {{\n{tmp}{}\n}}",
            self.kernel_typedef
                .replace("{launch_bounds}", &launch_bounds.to_string()),
            args.join(", "),
            kernel.join("\n")
        );
        match prefix {
            None => prg,
            Some(p) => format!("{}\n{prg}", p.join("\n")),
        }
    }

    /// `uops_to_dtypes(uops)`
    fn uops_to_dtypes(uops: &[UOp]) -> Vec<(DType, i128)> {
        dedup(
            uops.iter()
                .filter(|u| {
                    matches!(u.addrspace(), Some(AddrSpace::Alu) | None)
                        && u.dtype() != DType::Void
                        && u.shape_opt().is_some()
                })
                .map(|u| (u.dtype(), u.max_numel())),
        )
    }

    /// `HIPRenderer.render_vector_prefix`
    fn hip_render_vector_prefix(ctx: &CCtx, dtype: DType, count: i128) -> String {
        let vec = ctx.render_dtype_full(dtype, count, Some(AddrSpace::Reg), true, false, None);
        let scal = ctx.render_dtype(dtype);
        let n = &NMS[..count as usize];
        format!(
            "typedef {scal} {vec} __attribute__((ext_vector_type({count})));\nstatic inline __attribute__((device)) {vec} make_{vec}({}) {{ return {{ {} }}; }}",
            n.iter()
                .map(|x| format!("{scal} {x}"))
                .collect::<Vec<_>>()
                .join(", "),
            n.join(", ")
        )
    }

    /// `HIPRenderer.render_kernel`
    fn hip_render_kernel(
        &self,
        ctx: &CCtx,
        function_name: &str,
        kernel: &[String],
        bufs: &[(String, (UOp, bool))],
        uops: &[UOp],
        prefix: Option<&[String]>,
    ) -> String {
        let mut defines: Vec<String> = vec![];
        let used_dtypes = Self::uops_to_dtypes(uops);
        if uops.iter().any(|u| {
            u.op() == Ops::CAST
                && u.src()[0].op() == Ops::CONST
                && !u.src()[0].val().as_float().is_finite()
        }) {
            defines.push("#define INFINITY (__builtin_inff())".into());
            defines.push("#define NAN (__builtin_nanf(\"\"))".into());
        }
        let mut decls: Vec<(String, String, String, &'static str)> = vec![];
        if uops.iter().any(|u| u.op() == Ops::SPECIAL) {
            defines.push("typedef long unsigned int size_t;".into());
            for name in ["local_id", "group_id", "local_size"] {
                decls.push((
                    format!("__ockl_get_{name}"),
                    "unsigned int".into(),
                    "size_t".into(),
                    "const",
                ));
            }
        }
        for (op, dt) in dedup(uops.iter().map(|u| (u.op(), u.dtype()))) {
            let (name, atr) = match op {
                Ops::EXP2 => ("exp2", "pure"),
                Ops::LOG2 => ("log2", "pure"),
                Ops::SQRT => ("sqrt", "const"),
                Ops::SIN => ("sin", ""),
                Ops::TRUNC => ("trunc", ""),
                _ => continue,
            };
            if matches!(dt, DType::F16 | DType::F32 | DType::F64) {
                decls.push((
                    format!("__ocml_{name}_f{}", dt.bitsize()),
                    ctx.render_dtype(dt),
                    ctx.render_dtype(dt),
                    atr,
                ));
            }
        }
        if used_dtypes.iter().any(|(dt, _)| *dt == DType::F16) {
            defines.push("#define half _Float16".into());
        }
        if used_dtypes.iter().any(|(dt, _)| dtypes::FP8S.contains(dt)) {
            defines.push("typedef unsigned char hip_bf8;".into());
            defines.push("typedef unsigned char hip_fp8;".into());
        }
        if uops.iter().any(|u| {
            u.op() == Ops::CAST
                && dtypes::FP8S.contains(&u.dtype())
                && (u.src()[0].dtype() == DType::F32 || u.src()[0].op() == Ops::CONST)
        }) {
            panic!(
                "not ported yet: f32_to_fp8 (no native fp8 on {})",
                ctx.ren.target.arch
            );
        }
        for (meth, dti, dto, atr) in decls {
            let a = if atr.is_empty() {
                String::new()
            } else {
                format!(", {atr}")
            };
            defines.push(format!(
                "extern \"C\" __attribute__((device{a})) {dto} {meth}({dti});"
            ));
        }
        for (dt, count) in &used_dtypes {
            if *count > 1 {
                defines.push(Self::hip_render_vector_prefix(ctx, *dt, *count));
            }
        }
        // TODO (tinygrad's): handle TCs f32_bf16 and bf16_bf16 w/ wrapper
        let is_rdna4 = ctx.ren.tensor_cores == super::tc::amd_rdna4();
        let type_map = |d: DType| match d {
            DType::BF16 => "bf16",
            DType::F32 => "f32",
            DType::F16 => "f16",
            d => panic!("not ported yet: the WMMA type of {}", d.name()),
        };
        for (name, _dims, dtype_in, dtype_out) in wmma_args(uops) {
            if is_cdna(&ctx.ren.target.arch) {
                panic!("not ported yet: the CDNA mfma defines");
            } else if dtype_out == DType::I32 {
                // RDNA4 uses 8 int8 values per lane in 2 VGPRs, RDNA3 uses 16 in 4 VGPRs
                let num_regs = if is_rdna4 { 2 } else { 4 };
                defines.push(format!(
                    "typedef int wmma_int{num_regs} __attribute__((ext_vector_type({num_regs})));\nstatic inline __attribute__((device)) int8 __{name}(signed_char{n} a, signed_char{n} b, int8 c) {{\n  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32{g}(true, __builtin_bit_cast(wmma_int{num_regs}, a),\n    true, __builtin_bit_cast(wmma_int{num_regs}, b), c, false);\n}}",
                    n = num_regs * 4,
                    g = if is_rdna4 { "_gfx12" } else { "" }
                ));
            } else if is_rdna4 {
                defines.push(format!(
                    "#define __{name} __builtin_amdgcn_wmma_{}_16x16x16_{}_w32_gfx12",
                    type_map(dtype_out),
                    type_map(dtype_in)
                ));
            } else if dtype_out == DType::F32 {
                defines.push(format!(
                    "#define __{name} __builtin_amdgcn_wmma_f32_16x16x16_{}_w32",
                    if dtype_in == DType::F16 {
                        "f16"
                    } else {
                        "bf16"
                    }
                ));
            } else {
                defines.push(format!(
                    "static inline __attribute__((device)) half8 __{name}(half16 a, half16 b, half8 c) {{\n  half16 c_frag = {{}}; half8 d; for (int n = 0; n < 8; n++) {{ c_frag[n*2] = c[n]; }}\n  c_frag = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, c_frag, false);\n  for (int n = 0; n < 8; n++) {{ d[n] = c_frag[n*2]; }} return d;\n}}"
                ));
            }
        }
        defines.extend(prefix.unwrap_or(&[]).iter().cloned());
        self.render_kernel_base(ctx, function_name, kernel, bufs, uops, Some(&defines))
    }

    /// `ClangRenderer.render_vector_prefix`: the vector typedef, aligned to the element on the CPU
    /// and otherwise to the vector rounded down to a power of two
    fn clang_render_vector_prefix(ctx: &CCtx, dt: DType, count: i128) -> String {
        let alignment = if ctx.ren.target.device == "CPU" {
            dt.itemsize() as i128
        } else if dt != DType::Bool {
            1i128 << (dt.itemsize() as i128 * count).ilog2()
        } else {
            1
        };
        let vec = ctx.render_dtype_full(dt, count, Some(AddrSpace::Reg), true, false, None);
        format!(
            "typedef {} {vec} __attribute__((aligned({alignment}),ext_vector_type({count})));",
            ctx.render_dtype(dt)
        )
    }

    /// `ClangRenderer.render_kernel`: the vector typedefs, the function and an empty `_render_entry`
    fn clang_render_kernel(
        &self,
        ctx: &CCtx,
        function_name: &str,
        kernel: &[String],
        bufs: &[(String, (UOp, bool))],
        uops: &[UOp],
        prefix: Option<&[String]>,
    ) -> String {
        let defines: Vec<String> = Self::uops_to_dtypes(uops)
            .into_iter()
            .filter(|(_, c)| *c > 1)
            .map(|(dt, c)| Self::clang_render_vector_prefix(ctx, dt, c))
            .collect();
        format!(
            "{}\n{}\n",
            defines.join("\n"),
            self.render_kernel_base(ctx, function_name, kernel, bufs, uops, prefix)
        )
    }

    /// `render(uops)`: the kernel's source.
    pub fn render(self: &Rc<Self>, ren: &Renderer, uops: &[UOp]) -> String {
        let bodies = dedup(
            UOp::sink(uops.to_vec(), Arg::None)
                .toposort_gated(None, ren.inline_prefix.is_some())
                .into_iter()
                .filter(|u| {
                    u.op() == Ops::CALL
                        && !(u.body().op() == Ops::NATIVE && u.body().arg().as_native().fmt)
                })
                .map(|u| u.body()),
        );
        let ctx = CCtx {
            lang: self.clone(),
            ren: ren.clone(),
            r: HashMap::new(),
        };
        let prefix: Vec<String> = bodies
            .iter()
            .map(|b| match b.op() {
                Ops::NATIVE => format!("extern void {}();", b.arg().as_native().code.as_str()),
                op => panic!("not ported yet: rendering the {op} body of a CALL"),
            })
            .collect();
        let (name, kernel, bufs) = self._render(ren, uops);
        let prefix = (!prefix.is_empty()).then_some(prefix.as_slice());
        match self.dialect {
            Dialect::Hip => self.hip_render_kernel(&ctx, &name, &kernel, &bufs, uops, prefix),
            Dialect::Clang => self.clang_render_kernel(&ctx, &name, &kernel, &bufs, uops, prefix),
        }
    }
}

/// `CStyleLanguage.code_for_op`'s keys.
const CSTYLE_CODE_FOR_OP: [Ops; 20] = [
    Ops::SQRT,
    Ops::RECIP,
    Ops::NEG,
    Ops::EXP2,
    Ops::LOG2,
    Ops::SIN,
    Ops::TRUNC,
    Ops::AND,
    Ops::XOR,
    Ops::OR,
    Ops::ADD,
    Ops::SUB,
    Ops::MUL,
    Ops::TRUNCMOD,
    Ops::TRUNCDIV,
    Ops::CMPNE,
    Ops::SHR,
    Ops::SHL,
    Ops::CMPLT,
    Ops::WHERE,
];

/// C promotes uchar and ushort to int, WGSL holds them in u32 and PTX holds uchar in u16, so the
/// ops that wrap compute in uint and narrow after
pub fn pm_narrow_uint() -> PatternMatcher {
    PatternMatcher::new(vec![rule(
        UPat::ops(&[
            Ops::ADD,
            Ops::SUB,
            Ops::MUL,
            Ops::NEG,
            Ops::SHL,
            Ops::MULACC,
        ])
        .dtypes(&[DType::U8, DType::U16])
        .named("x"),
        |m, _| {
            let x = &m["x"];
            x.with_src(x.src().iter().map(|s| s.cast(DType::U32)).collect())
                .cast(x.dtype())
        },
    )])
}

/// `create_non_native_float_pats(dts, casting)`
pub fn create_non_native_float_pats(dts: &[DType], casting: bool) -> PatternMatcher {
    let d1: Rc<[DType]> = dts.into();
    // an emulated op computes in float on its operands at their meet, a weak CONST commits there first
    let mut patterns = PatternMatcher::new(vec![rule(
        UPat::opset(group::ALU.minus(super::super::uop::OpSet::of(&[Ops::WHERE]))).named("x"),
        move |m, _| {
            let x = &m["x"];
            let dt = promo_dtype(x.src());
            if !d1.contains(&dt) {
                return None;
            }
            Some(
                x.with_src(
                    x.src()
                        .iter()
                        .map(|s| s.ccast(dt).cast(DType::F32))
                        .collect(),
                )
                .cast(x.dtype()),
            )
        },
    )]);
    if casting {
        // add float intermediate casting
        patterns = patterns.plus(&PatternMatcher::new(vec![
            rule(
                UPat::new(Ops::CAST)
                    .dtypes(dts)
                    .src(vec![UPat::var("x")])
                    .named("y"),
                |m, _| {
                    let (x, y) = (&m["x"], &m["y"]);
                    (x.dtype() != DType::F32 && x.op() != Ops::CONST)
                        .then(|| x.cast(DType::F32).cast(y.dtype()))
                },
            ),
            rule(
                UPat::new(Ops::CAST)
                    .named("x")
                    .src(vec![UPat::var_dt("y", dts)]),
                |m, _| {
                    let (x, y) = (&m["x"], &m["y"]);
                    (x.dtype() != DType::F32).then(|| y.cast(DType::F32).cast(x.dtype()))
                },
            ),
        ]));
    }
    patterns
}

/// `cast_float_to_bf16(x)`: round to nearest even, keeping NaN quiet
pub fn cast_float_to_bf16(x: &UOp) -> UOp {
    assert!(
        x.dtype() == DType::F32,
        "cast float -> bf16 must start with float"
    );
    let x = x.bitcast(DType::U32);
    let x = x.neg().bitwise_and(0x7f800000).ne_(0).where_(
        x.add(x.rshift(16).bitwise_and(1)).add(0x7fff),
        x.bitwise_and(0xffff)
            .ne_(0)
            .where_(x.bitwise_or(0x10000), &x),
    );
    x.rshift(16).cast(DType::U16).bitcast(DType::BF16)
}

/// `pm_manual_bf16_cast`: bfloat16 casts by bits, shared by the LLVM, Clang and AMD renderers to avoid compiler intrinsics
pub fn pm_manual_bf16_cast() -> PatternMatcher {
    PatternMatcher::new(vec![
        rule(
            UPat::new(Ops::CAST)
                .dtype(DType::F32)
                .src(vec![UPat::var_dt("x", &[DType::BF16])]),
            |m, _| {
                Some(
                    m["x"]
                        .bitcast(DType::U16)
                        .cast(DType::U32)
                        .lshift(16)
                        .bitcast(DType::F32),
                )
            },
        ),
        rule(
            UPat::new(Ops::CAST)
                .dtype(DType::BF16)
                .src(vec![UPat::var_dt("x", &[DType::F32])]),
            |m, _| Some(cast_float_to_bf16(&m["x"])),
        ),
    ])
}

/// `ClangRenderer(target)`
pub fn clang_renderer(target: Target) -> Renderer {
    let lang = CStyleLanguage {
        abi: "",
        kernel_typedef: "void",
        buffer_prefix: "",
        buffer_suffix: " restrict",
        smem_align: "",
        smem_prefix: "",
        smem_prefix_for_cast: true,
        var_prefix: "const ",
        var_suffix: "",
        barrier: "__atomic_thread_fence(__ATOMIC_SEQ_CST);",
        float4: Some("(float4)"),
        float4_style: ("{", "}"),
        gep_arr_threshold: 0,
        infinity: "__builtin_inff()",
        nan: "__builtin_nanf(\"\")",
        extra_args: vec![],
        dialect: Dialect::Clang,
        string_rewrite: base_rewrite(),
    };
    // CStyleLanguage's code_for_op less EXP2, SIN, LOG2 and RECIP, with CMPEQ, then FDIV
    let mut code_for_op: Vec<Ops> = CSTYLE_CODE_FOR_OP
        .iter()
        .copied()
        .filter(|o| !matches!(o, Ops::EXP2 | Ops::SIN | Ops::LOG2 | Ops::RECIP))
        .collect();
    code_for_op.push(Ops::CMPEQ);
    code_for_op.push(Ops::FDIV);
    // LLVM legalizes a double to half cast on CPUs without native fp16 into a compiler-rt libcall
    let f64_to_f16 = PatternMatcher::new(vec![rule(
        UPat::var_dt("x", &[DType::F64]).cast_to(Some(&[DType::F16])),
        |m, _| Some(m["x"].cast(DType::F32).cast(DType::F16)),
    )]);
    let compiler = super::compilers::clang(&target.arch);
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
        extra_matcher: Some(
            f64_to_f16
                .plus(&pm_narrow_uint())
                .plus(&create_non_native_float_pats(&[DType::BF16], true))
                .plus(&pm_manual_bf16_cast()),
        ),
        packed_args: true,
        code_for_op,
        compiler,
        tensor_cores: vec![],
        lang: Lang::CStyle(Rc::new(lang)),
    }
}

/// `HIPRenderer.is_cdna`
pub fn is_cdna(arch: &str) -> bool {
    matches!(arch, "gfx942" | "gfx950")
}

/// `amd_fp8s(arch)`: the fp8 dtypes an arch computes natively.
pub fn amd_fp8s(arch: &str) -> &'static [DType] {
    match arch {
        "gfx942" => &[DType::Fp8E4M3Fnuz, DType::Fp8E5M2Fnuz],
        "gfx950" | "gfx1200" | "gfx1201" => &[DType::Fp8E4M3, DType::Fp8E5M2],
        _ => &[],
    }
}

/// `HIPRenderer(target)`.
pub fn hip_renderer(target: Target) -> Renderer {
    // the CDNA wmma string rules, the fp8 casts and `tc.pm_wmma_fp8` are not ported: gfx1151 has no native fp8
    assert!(
        !is_cdna(&target.arch) && amd_fp8s(&target.arch).is_empty(),
        "not ported yet: HIPRenderer for {}",
        target.arch
    );
    let mut non_native = vec![DType::BF16];
    non_native.extend(dtypes::FP8S);
    let lang = CStyleLanguage {
        abi: "",
        kernel_typedef: "extern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, {launch_bounds})))",
        buffer_prefix: "",
        buffer_suffix: "",
        smem_align: "",
        smem_prefix: "__attribute__((shared, aligned(16)))",
        smem_prefix_for_cast: false,
        var_prefix: "const ",
        var_suffix: "",
        barrier: "__builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");",
        float4: Some("make_float4"),
        float4_style: ("(", ")"),
        gep_arr_threshold: 4,
        infinity: "INFINITY",
        nan: "NAN",
        extra_args: vec![],
        dialect: Dialect::Hip,
        // a LOAD flagged nontemporal renders as the cache-bypassing builtin (only used on global loads)
        string_rewrite: StrMatcher::new(vec![cr(
            UPat::new(Ops::LOAD)
                .arg(Arg::str("nontemporal"))
                .src(vec![UPat::var("bidx")]),
            |m: &Captures, ctx: &CCtx| {
                Some(format!(
                    "__builtin_nontemporal_load({})",
                    ctx.render_ptr(&m["bidx"])
                ))
            },
        )])
        .plus(&base_rewrite()),
    };
    let mut code_for_op = CSTYLE_CODE_FOR_OP.to_vec();
    code_for_op.push(Ops::CMPEQ);
    let tensor_cores = super::tc::get_amd(&target.arch);
    let compiler = super::compilers::hip(&target.arch);
    Renderer {
        target,
        suffix: "",
        inline_prefix: Some("__attribute__((device))"),
        supports_float4: true,
        has_local: true,
        has_shared: true,
        global_max: Some(vec![2147483647, 65535, 65535]),
        local_max: Some(vec![0x8FFFFFFF; 3]),
        global_prod_max: Some(vec![0xFFFFFFFF; 3]),
        shared_max: 65536,
        extra_matcher: Some(
            pm_narrow_uint().plus(&create_non_native_float_pats(&non_native, true)),
        ),
        packed_args: false,
        code_for_op,
        compiler,
        tensor_cores,
        lang: Lang::CStyle(Rc::new(lang)),
    }
}
