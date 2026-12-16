//! Port of `tinygrad/uop/render.py` at `cdabdcba`: `pretty_print` and the debug `renderer` behind
//! `UOp.render`. `renderer_infer` and `_render_with_splits` (the Python code renderer) are not
//! ported yet.

use std::collections::HashMap;

use super::super::dtype::DType;
use super::super::helpers::strip_parens;
use super::ops::{MArg, Sint, UOp};
use super::pattern::{Captures, StrMatcher, StrRule, UPat, srule};
use super::{Ops, group};

/// `pretty_print(x)`: the repr of a UOp, shared nodes named once.
pub fn pretty_print(x: &UOp) -> String {
    // cache: [index, count, printed]
    fn dfs(x: &UOp, cache: &mut HashMap<UOp, (usize, usize, bool)>) {
        for s in x.src() {
            let n = cache.len();
            let e = cache.entry(s.clone()).or_insert((n, 0, false));
            e.1 += 1;
            if e.1 == 1 {
                dfs(s, cache);
            }
        }
    }
    fn pp(x: &UOp, cache: &mut HashMap<UOp, (usize, usize, bool)>, d: usize) -> String {
        let cx = *cache.entry(x.clone()).or_insert((0, 0, false));
        if cx.2 {
            return format!("{}x{}", " ".repeat(d), cx.0);
        }
        cache.get_mut(x).unwrap().2 = true;
        let srcs: String = x
            .src()
            .iter()
            .map(|s| format!("\n{},", pp(s, cache, d + 2)))
            .collect();
        let named = if cx.1 > 1 {
            format!("x{}:=", cx.0)
        } else {
            String::new()
        };
        format!(
            "{}{named}UOp({}, arg={}, src=({srcs}))",
            " ".repeat(d),
            x.op(),
            x.argstr()
        )
    }
    let mut cache = HashMap::new();
    dfs(x, &mut cache);
    pp(x, &mut cache, 0)
}

// for debug
fn sym(op: Ops) -> Option<&'static str> {
    Some(match op {
        Ops::ADD => "+",
        Ops::SUB => "-",
        Ops::DIV => "//",
        Ops::MOD => "%",
        Ops::SHL => "<<",
        Ops::SHR => ">>",
        Ops::MUL => "*",
        Ops::CMPLT => "<",
        Ops::CMPNE => "!=",
        Ops::CMPEQ => "==",
        Ops::AND => "&",
        Ops::OR => "|",
        Ops::XOR => "^",
        _ => return None,
    })
}
// comparison operators are not in here because they are chained in python, not left-associative
fn precedence(op: Ops) -> Option<u8> {
    Some(match op {
        Ops::MUL | Ops::DIV | Ops::MOD => 1,
        Ops::ADD | Ops::SUB => 2,
        Ops::SHL | Ops::SHR => 3,
        Ops::AND => 4,
        Ops::XOR => 5,
        Ops::OR => 6,
        _ => return None,
    })
}

fn strip_binary_parens(x: &UOp, left: &str, right: &str) -> String {
    let s = sym(x.op()).unwrap();
    let Some(p) = precedence(x.op()) else {
        return format!("({left}{s}{right})");
    };
    let l = if precedence(x.src()[0].op()).unwrap_or(99) <= p {
        strip_parens(left)
    } else {
        left.to_string()
    };
    let r = if precedence(x.src()[1].op()).unwrap_or(99) < p {
        strip_parens(right)
    } else {
        right.to_string()
    };
    format!("({l}{s}{r})")
}

type Ctx = HashMap<UOp, String>;

#[track_caller]
fn dr(p: UPat, f: impl Fn(&Captures, &Ctx) -> Option<String> + 'static) -> StrRule<Ctx> {
    srule(p, f)
}

// marg is ssimplify'd, so a bound can be a node this graph never contained
fn marg_str(ctx: &Ctx, a: &Sint) -> String {
    match a {
        Sint::Int(i) => i.to_string(),
        Sint::UOp(u) => ctx.get(u).cloned().unwrap_or_else(|| u.render(true)),
    }
}

fn render_marg(ctx: &Ctx, x: &UOp) -> String {
    let pieces: Vec<String> = match x.marg() {
        MArg::Shape(s) if x.op() == Ops::PERMUTE => {
            let v: Vec<String> = s.iter().map(|a| marg_str(ctx, a)).collect();
            return if v.len() == 1 {
                format!("({},)", v[0])
            } else {
                format!("({})", v.join(", "))
            };
        }
        MArg::Shape(s) => s.iter().map(|a| marg_str(ctx, a)).collect(),
        MArg::Pairs(p) => p
            .iter()
            .map(|(a, b)| format!("({}, {})", marg_str(ctx, a), marg_str(ctx, b)))
            .collect(),
    };
    if pieces.len() != 1 {
        format!("({})", pieces.join(","))
    } else {
        format!("({},)", pieces[0])
    }
}

fn render_index<'a>(srcs: impl Iterator<Item = &'a str>) -> String {
    srcs.map(|s| format!("[{}]", strip_parens(s))).collect()
}

fn c(ctx: &Ctx, u: &UOp) -> String {
    ctx[u].clone()
}

thread_local! {
    static RENDERER: StrMatcher<Ctx> = StrMatcher::new(vec![
        dr(UPat::ops(&[Ops::PARAM, Ops::EXTERN]).named("x"), |m: &Captures, _: &Ctx| Some(m["x"].expr())),
        dr(UPat::ops(&[Ops::BUFFER, Ops::ALLOC]).named("x"), |m, _| {
            let x = &m["x"];
            let p = x.arg().as_param();
            Some(p.name.as_ref().map(|n| n.to_string()).unwrap_or_else(|| format!("{}{}", if x.op() == Ops::ALLOC { "a" } else { "b" }, p.slot)))
        }),
        dr(UPat::new(Ops::AFTER).named("x"), |m, ctx| Some(c(ctx, &m["x"].src()[0]))),
        dr(UPat::new(Ops::SPECIAL).named("x"), |m, _| Some(m["x"].arg().as_str().to_string())),
        dr(UPat::new(Ops::RANGE).dtype(DType::Void).named("x"), |m, _| Some(format!("loop{}", m["x"].axis_id()[0]))),
        dr(UPat::new(Ops::RANGE).named("x"), |m, _| Some(format!("r{}", range_str(&m["x"])))),
        dr(UPat::new(Ops::CONST).named("x"), |m, _| Some(m["x"].val().to_string())),
        // CAST states the width, the weak CONST carries the value
        dr(UPat::cvar("c").cast_to(None), |m, _| Some(m["c"].val().to_string())),
        dr(UPat::new(Ops::CAST).named("x"), |m, ctx| {
            let x = &m["x"];
            Some(format!("({})({})", &x.dtype().to_string()[7..], c(ctx, &x.src()[0])))
        }),
        dr(UPat::new(Ops::NEG).named("x"), |m, ctx| Some(format!("(-{})", c(ctx, &m["x"].src()[0])))),
        dr(UPat::new(Ops::RECIP).named("x"), |m, ctx| Some(format!("(1/{})", c(ctx, &m["x"].src()[0])))),
        dr(UPat::ops(&[Ops::MAX, Ops::TRUNCDIV, Ops::TRUNCMOD]).named("x"), |m, ctx| {
            let x = &m["x"];
            Some(format!("{}({}, {})", x.op().name().to_lowercase(), c(ctx, &x.src()[0]), c(ctx, &x.src()[1])))
        }),
        dr(UPat::new(Ops::MULACC).named("x"), |m, ctx| {
            let x = &m["x"];
            Some(format!("({}*{}+{})", c(ctx, &x.src()[0]), c(ctx, &x.src()[1]), c(ctx, &x.src()[2])))
        }),
        dr(UPat::new(Ops::WHERE).named("x"), |m, ctx| {
            let x = &m["x"];
            Some(format!("({} if {} else {})", c(ctx, &x.src()[1]), c(ctx, &x.src()[0]), c(ctx, &x.src()[2])))
        }),
        dr(UPat::opset(group::MOVEMENT).named("x"), |m, ctx| {
            let x = &m["x"];
            Some(format!("{}.{}({})", c(ctx, &x.src()[0]), x.op().name().to_lowercase(), render_marg(ctx, x)))
        }),
        dr(
            UPat::ops(&[Ops::ADD, Ops::SUB, Ops::DIV, Ops::MOD, Ops::SHL, Ops::SHR, Ops::MUL, Ops::CMPLT, Ops::CMPNE, Ops::CMPEQ, Ops::AND, Ops::OR, Ops::XOR])
                .named("x"),
            |m, ctx| {
                let x = &m["x"];
                Some(strip_binary_parens(x, &ctx[&x.src()[0]], &ctx[&x.src()[1]]))
            },
        ),
        dr(UPat::ops(&[Ops::INDEX, Ops::STAGE]).named("x"), |m, ctx| Some(render_index(m["x"].src()[1..].iter().map(|y| ctx[y].as_str())))),
        dr(UPat::new(Ops::LOAD).src(vec![UPat::new(Ops::INDEX).named("idx")]), |m, ctx| {
            let idx = &m["idx"];
            Some(format!("{}{}", c(ctx, &idx.src()[0]), c(ctx, idx)))
        }),
        dr(
            UPat::new(Ops::LOAD).src(vec![UPat::new(Ops::INDEX).named("idx"), UPat::any_uop().named("alt"), UPat::any_uop().named("gate")]),
            |m, ctx| {
                let (idx, alt, gate) = (&m["idx"], &m["alt"], &m["gate"]);
                Some(format!("({}{} if {} else {})", c(ctx, &idx.src()[0]), c(ctx, idx), c(ctx, gate), c(ctx, alt)))
            },
        ),
        dr(UPat::new(Ops::STACK).named("x"), |m, ctx| {
            Some(format!("{{{}}}", m["x"].src().iter().map(|y| ctx[y].as_str()).collect::<Vec<_>>().join(",")))
        }),
        dr(UPat::opset(group::ALL).named("x"), |m, _| Some(pretty_print(&m["x"]))),
    ]);
}

/// `range_str(u)`: the axis id, negative parts as `m<n>`.
pub fn range_str(u: &UOp) -> String {
    u.axis_id()
        .iter()
        .map(|&x| {
            if x >= 0 {
                x.to_string()
            } else {
                format!("m{}", -x)
            }
        })
        .collect::<Vec<_>>()
        .join("_")
}

impl UOp {
    /// `render(simplify)`: the debug rendering of a UOp
    pub fn render(&self, simplify: bool) -> String {
        let s = if simplify {
            self.simplify()
        } else {
            self.clone()
        };
        let mut ctx: Ctx = HashMap::new();
        RENDERER.with(|pm| {
            for u in s.toposort() {
                let r = pm
                    .rewrite(&u, &ctx)
                    .expect("the last rule renders anything");
                ctx.insert(u, r);
            }
        });
        ctx[&s].clone()
    }
}
