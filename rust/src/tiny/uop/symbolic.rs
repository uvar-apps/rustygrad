//! Port of `tinygrad/uop/symbolic.py` at `cdabdcba`: all of symbolic.
//!
//! Each matcher is built once per thread, in the order tinygrad lists its rules, and a rewrite
//! function computes what the Python lambda computes, operand for operand: `1 - d` is
//! `d.sub_rev(1)`, `x * 2` is `x.mul(2)`, `sum(...)` starts from the int 0.

use std::collections::HashMap;

use super::super::codegen::decomp::transcendental::{xpow, xpow_int};
use super::super::dtype::{Const, DType, bitcast, can_lossless_cast, dtypes, truncate};
use super::super::helpers::{IMAGE, all_same, ceildiv_int, dedup, floordiv};
use super::super::mixin::Operand;
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::mixin::movement::MovementMixin;
use super::divandmod::{div_and_mod_symbolic, py_prod};
use super::movement::mop_cleanup;
use super::ops::{Arg, ConstLike, UOp, exec_alu, exec_alu_v, identity_element, promo_dtype};
use super::pattern::{PatternMatcher, RW, UPat, rule, substitute_pm, substitute_using};
use super::weak::pm_uncast_const;
use super::{OpSet, Ops, group};

fn is_weak(d: DType) -> bool {
    dtypes::WEAKS.contains(&d)
}
fn int(c: Const) -> i128 {
    c.as_int()
}
fn partition<T: Clone>(v: &[T], f: impl Fn(&T) -> bool) -> (Vec<T>, Vec<T>) {
    let (mut a, mut b) = (vec![], vec![]);
    for x in v {
        if f(x) {
            a.push(x.clone())
        } else {
            b.push(x.clone())
        }
    }
    (a, b)
}
fn unwrap_sum(o: Operand<UOp>) -> UOp {
    match o {
        Operand::T(t) => t,
        Operand::C(_) => unreachable!("a sum of at least one UOp"),
    }
}
fn noop() -> UOp {
    UOp::new(Ops::NOOP, vec![], Arg::None)
}

// ******** phase 1 of symbolic used to live in ops, it's the most generic folding rules ********

/// Python `int(x)`: truncation, an error for nan and inf.
fn py_int(c: Const) -> i128 {
    if let Const::Float(f) = c {
        if f.is_nan() {
            panic!("ValueError: cannot convert float NaN to integer");
        }
        if f.is_infinite() {
            panic!("OverflowError: cannot convert float infinity to integer");
        }
        return f.trunc() as i128;
    }
    int(c)
}

pub fn simplify_pow(x: &UOp, c: &UOp) -> Option<UOp> {
    let v = c.val();
    if v.py_lt(Const::Int(0)) && dtypes::is_int(x.dtype()) {
        return None;
    }
    if v.py_lt(Const::Int(0)) {
        return Some(x.reciprocal().pow(v.py_neg()));
    }
    if v.py_eq(Const::Int(0)) {
        return Some(x.const_like(Const::Int(1)));
    }
    let h = v.as_float() - 0.5;
    if Const::Float(h).py_lt(v) && Const::Float(py_int(Const::Float(h)) as f64 + 0.5).py_eq(v) {
        return Some(x.pow(h).mul(x.sqrt()));
    }
    if Const::Int(py_int(v)).py_eq(v) {
        let y = x.pow(v.py_floordiv(Const::Int(2)));
        let tail: Operand<UOp> = if v.py_mod(Const::Int(2)).py_eq(Const::Int(1)) {
            Operand::T(x.clone())
        } else {
            Operand::C(Const::Int(1))
        };
        return Some(y.mul(&y).mul(tail));
    }
    None
}

pub fn fold_bitcast(root: &UOp, c: &UOp) -> UOp {
    // the value is mathematical and may not fit: reading it as bits is the emission that pins it
    // to the stated width
    root.const_like(bitcast(
        truncate(c.dtype(), c.val()),
        c.dtype(),
        root.dtype(),
    ))
}

/// the mint truncates to a strong dtype, ints wrap and floats re-round
pub fn fold_const_alu(a: &UOp) -> UOp {
    let args: Vec<ConstLike> = a.src().iter().map(const_arg).collect();
    a.const_like_v(&exec_alu_v(a.op(), a.dtype(), &args), None)
}
/// a fold mints a signed const only if it fits, the mint would wrap it. unsigned ring ops wrap by
/// definition
pub fn fits(x: &UOp, v: Const) -> bool {
    let dt = x.dtype();
    !dtypes::SINTS.contains(&dt) || (dt.min_value().py_le(v) && v.py_le(dt.max_value()))
}
/// a rewrite that introduces a signed intermediate must keep its range in the dtype, overflow is UB
pub fn no_overflow(u: &UOp) -> bool {
    fits(u, u.vmin()) && fits(u, u.vmax())
}

fn quotient_base(q: &UOp, base: &UOp, div: i128) -> Option<UOp> {
    // the B with q == B//div and B%div == base%div, or None. only such congruence is needed to
    // recombine, and canonicalization moves consts freely: the quotient may be merged
    // ((x//c + a)//div -> (x + a*c)//(c*div) for div>0) and shifted ((y + k*D)//D == y//D + k)
    let ((q, s), (mut num, a)) = (q.pop_const(Ops::ADD), base.pop_const(Ops::ADD));
    let (s, mut a) = (int(s), int(a));
    if q.op() != Ops::DIV || q.src()[1].op() != Ops::CONST {
        return None;
    }
    let qd = int(q.src()[1].val());
    let dd;
    if div > 0
        && num.op() == Ops::DIV
        && num.src()[1].op() == Ops::CONST
        && qd == int(num.src()[1].val()) * div
    {
        let c = int(num.src()[1].val());
        (num, a, dd) = (num.src()[0].clone(), a * c, c * div);
    } else if qd == div {
        dd = div;
    } else {
        return None;
    }
    let ((x, xa), (p, pa)) = (num.pop_const(Ops::ADD), q.src()[0].pop_const(Ops::ADD));
    let t = int(xa) + a - int(pa);
    if p != x || super::super::helpers::floormod(t, dd) != 0 {
        return None;
    }
    let k = floordiv(t, dd) - s;
    Some(if k != 0 {
        base.sub(k * div)
    } else {
        base.clone()
    })
}

pub fn fold_add_divmod_recombine(x: &UOp) -> Option<UOp> {
    // a scaled mod (base%div)*mul recombines with a partner q*(div*mul) carrying the quotient of a
    // b == base (mod div):
    //   q == b//div     -> b*mul              (full recombine)
    //   q == (b//div)%d -> (b%(div*d))*mul    (partial recombine into a wider mod, needs d>0)
    let terms = x.split_uop(Ops::ADD);
    let scaled: Vec<(UOp, Const)> = terms.iter().map(|t| t.pop_const(Ops::MUL)).collect();
    for (i, (md, mul)) in scaled.iter().enumerate() {
        if md.op() != Ops::MOD || md.src()[1].op() != Ops::CONST {
            continue;
        }
        let (base, div) = (&md.src()[0], int(md.src()[1].val()));
        let mul = int(*mul);
        for (j, (q, scale)) in scaled.iter().enumerate() {
            if i == j || int(*scale) != div * mul {
                continue;
            }
            let b = match quotient_base(q, base, div) {
                Some(b) => b,
                None => {
                    if q.op() != Ops::MOD || q.src()[1].op() != Ops::CONST {
                        continue;
                    }
                    let d = int(q.src()[1].val());
                    if d <= 0 {
                        continue;
                    }
                    let Some(b) = quotient_base(&q.src()[0], base, div) else {
                        continue;
                    };
                    b.mod_(div * d)
                }
            };
            let rest: Vec<UOp> = terms
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != i && *k != j)
                .map(|(_, t)| t.clone())
                .collect();
            return Some(b.mul(mul).usum(&rest));
        }
    }
    None
}

// Invalid poisons the value: ops move inside the gate so the Invalid reaches the LOAD/STORE and
// folds there. this needs to be before symbolic so that 0*something_that_might_be_invalid doesnt
// become 0
fn invalid_pat() -> UPat {
    UPat::new(Ops::CONST).arg(Const::Invalid).named("i")
}
pub fn invalid_gate() -> UPat {
    UPat::var("cond").where_(UPat::var("x"), invalid_pat())
}

// the two const spellings: Invalid carries no width, so it rides bare inside either
fn bare_const() -> UPat {
    UPat::any(vec![
        UPat::new(Ops::CONST),
        UPat::new(Ops::STACK).src_repeat(UPat::new(Ops::CONST)),
    ])
}
fn casted_const() -> UPat {
    let p = UPat::new(Ops::CAST).src(vec![UPat::new(Ops::CONST)]);
    UPat::any(vec![
        p.clone(),
        UPat::new(Ops::STACK).src_repeat(UPat::any(vec![
            p,
            UPat::new(Ops::CONST).arg(Const::Invalid),
        ])),
    ])
}
pub fn const_arg(u: &UOp) -> ConstLike {
    if u.op() == Ops::STACK {
        return ConstLike::T(u.src().iter().map(const_arg).collect());
    }
    ConstLike::C(u.val())
}

pub fn lift_reduce_gate(red: &UOp, cond: &UOp, x: &UOp, i: &UOp) -> Option<UOp> {
    // a REDUCE moves inside the gate clauses without its ranges: they invalidate every lane at
    // once, so that gate lifts out. the clauses with its ranges invalidate single lanes, an
    // Invalid lane is the reduce's identity
    let a = red.arg().as_tuple();
    let (op, horizontal) = (a[0].as_ops(), a[1].as_int());
    if horizontal != 0 {
        return None;
    }
    let red_ranges: Vec<UOp> = red.src()[1..].iter().flat_map(|r| r.ranges()).collect();
    let (keep, lift) = partition(&cond.split_uop(Ops::AND), |c| {
        let cr = c.ranges();
        red_ranges.iter().any(|rr| cr.contains(rr))
    });
    let inner = if keep.is_empty() {
        x.clone()
    } else {
        keep[0]
            .uprod(&keep[1..])
            .where_(x, x.const_like(identity_element(op, red.dtype())))
    };
    let mut src = vec![inner];
    src.extend(red.src()[1..].iter().cloned());
    let ret = red.with_src(src);
    Some(if lift.is_empty() {
        ret
    } else {
        lift[0].uprod(&lift[1..]).where_(&ret, i)
    })
}

fn unary_cast_ops() -> OpSet {
    group::UNARY.with(&[Ops::CAST, Ops::BITCAST])
}

fn build_pm_data_invalid() -> PatternMatcher {
    PatternMatcher::new(vec![
        rule(invalid_pat().broadcast().named("s"), |m, _| {
            m["i"].expand(&m["s"].shape())
        }),
        rule(
            UPat::opset(unary_cast_ops()).src(vec![invalid_pat()]),
            |m, _| m["i"].clone(),
        ),
        rule(
            UPat::opset(unary_cast_ops())
                .src(vec![invalid_gate()])
                .named("op"),
            |m, _| m["cond"].where_(m["op"].with_src(vec![m["x"].clone()]), &m["i"]),
        ),
        // binary ops move inside the gate, with Invalid in the false branch
        rule(
            UPat::opset(group::BINARY)
                .src(vec![invalid_gate(), UPat::var("y")])
                .named("alu"),
            |m, _| m["cond"].where_(m["x"].alu(m["alu"].op(), &[m["y"].clone()]), &m["i"]),
        ),
        rule(
            UPat::opset(group::BINARY)
                .src(vec![UPat::var("y"), invalid_gate()])
                .named("alu"),
            |m, _| m["cond"].where_(m["y"].alu(m["alu"].op(), &[m["x"].clone()]), &m["i"]),
        ),
        rule(
            UPat::opset(group::BINARY.minus(group::COMPARISON))
                .src_list(vec![invalid_pat(), UPat::any_uop()]),
            |m, _| m["i"].clone(),
        ),
        rule(
            invalid_gate()
                .reduce(vec![], None)
                .allow_any_len()
                .named("red"),
            |m, _| lift_reduce_gate(&m["red"], &m["cond"], &m["x"], &m["i"]),
        ),
        // an Invalid condition poisons the whole where; a gated Invalid condition lifts the gate out
        rule(
            invalid_pat().where_(UPat::any_uop(), UPat::any_uop()),
            |m, _| m["i"].clone(),
        ),
        rule(
            invalid_gate().where_(UPat::var("a"), UPat::var("b")),
            |m, _| m["cond"].where_(m["x"].where_(&m["a"], &m["b"]), &m["i"]),
        ),
        // normalize where(cond, Invalid, val) -> where(~cond, val, Invalid)
        rule(
            UPat::var("cond").where_(invalid_pat(), UPat::var("val")),
            |m, _| {
                let (cond, i, val) = (&m["cond"], &m["i"], &m["val"]);
                if !val.is_invalid() {
                    cond.logical_not().where_(val, i)
                } else {
                    i.clone()
                }
            },
        ),
        // lift Invalid out: a.where(cond.where(x, Invalid), c) -> (~a|cond).where(a.where(x, c), Invalid)
        rule(
            UPat::var("a").where_(invalid_gate(), UPat::var("c")),
            |m, _| {
                let (cond, i, x, a, c) = (&m["cond"], &m["i"], &m["x"], &m["a"], &m["c"]);
                (!c.is_invalid())
                    .then(|| a.logical_not().bitwise_or(cond).where_(a.where_(x, c), i))
            },
        ),
        rule(
            UPat::var("a").where_(UPat::var("b"), invalid_gate()),
            |m, _| {
                let (cond, i, x, a, b) = (&m["cond"], &m["i"], &m["x"], &m["a"], &m["b"]);
                (!b.is_invalid()).then(|| a.bitwise_or(cond).where_(a.where_(b, x), i))
            },
        ),
        // fold gated LOAD/STORE
        rule(
            UPat::new(Ops::STORE)
                .src(vec![
                    UPat::new(Ops::INDEX)
                        .src(vec![UPat::any_uop(), invalid_pat()])
                        .allow_any_len()
                        .or_casted(None),
                    UPat::any_uop(),
                ])
                .named("x"),
            |m, _| noop().after(m["x"].src()),
        ),
        rule(
            UPat::new(Ops::LOAD)
                .src(vec![
                    UPat::new(Ops::INDEX)
                        .src(vec![UPat::any_uop(), invalid_pat()])
                        .allow_any_len()
                        .or_casted(None),
                ])
                .allow_any_len()
                .named("x"),
            |m, _| {
                let x = &m["x"];
                if x.src().len() > 1 {
                    x.src()[1].clone()
                } else {
                    x.const_like(Const::Int(0))
                }
            },
        ),
    ])
}

fn build_pm_remove_invalid() -> PatternMatcher {
    PatternMatcher::new(vec![
        rule(invalid_gate().named("w"), |m, _| {
            let (cond, x, w) = (&m["cond"], &m["x"], &m["w"]);
            w.with_src(vec![cond.clone(), x.clone(), w.const_like(Const::Int(0))])
        }),
        rule(UPat::new(Ops::STACK).named("s"), |m, _| {
            let s = &m["s"];
            s.with_src(
                s.src()
                    .iter()
                    .map(|x| {
                        if x.is_invalid() {
                            UOp::konst(Const::Int(0), Some(s.dtype()))
                        } else {
                            x.clone()
                        }
                    })
                    .collect(),
            )
        }),
    ])
}

pub fn fold_const_where(gate: &UOp, c0: &UOp, c1: &UOp, w: &UOp) -> UOp {
    // folding a strong dtype WHERE to a weak const branch keeps the strong dtype
    let ret = if gate.val().truthy() { c0 } else { c1 };
    if ret.op() == Ops::CONST && is_weak(ret.dtype()) && !is_weak(w.dtype()) {
        ret.ccast(w.dtype())
    } else {
        ret.clone()
    }
}

/// The ops of `GroupOp.Associative` in the order Python iterates that set.
const ASSOCIATIVE_ORDER: [Ops; 6] = [Ops::ADD, Ops::MUL, Ops::MAX, Ops::XOR, Ops::OR, Ops::AND];

fn build_symbolic_simple() -> PatternMatcher {
    let wints_sints_bool_weak: Vec<DType> = dtypes::INTS
        .iter()
        .copied()
        .chain([DType::Bool, DType::WeakInt])
        .collect();
    let sints_weak: Vec<DType> = dtypes::SINTS
        .iter()
        .copied()
        .chain([DType::WeakInt])
        .collect();
    let mut rules = vec![
        // ** self folding **
        rule(
            UPat::ops(&[Ops::ADD, Ops::XOR, Ops::OR])
                .src_list(vec![UPat::var("x"), UPat::konst(Const::Int(0), None)]),
            |m, _| m["x"].clone(),
        ),
        rule(
            UPat::ops(&[Ops::SHL, Ops::SHR])
                .src(vec![UPat::var("x"), UPat::konst(Const::Int(0), None)]),
            |m, _| m["x"].clone(),
        ),
        rule(UPat::var("x").mul(1), |m, _| m["x"].clone()),
        rule(UPat::var("x").floordiv(UPat::var("x")), |m, _| {
            m["x"].const_like(Const::Int(1))
        }),
        rule(UPat::var("x").floordiv(1), |m, _| m["x"].clone()),
        rule(UPat::var_dt("x", &sints_weak).floordiv(-1), |m, _| {
            m["x"].neg()
        }),
        rule(
            UPat::var("x")
                .bitwise_xor(UPat::var_dt("y", &[DType::WeakInt]))
                .bitwise_xor(UPat::var("y")),
            |m, _| m["x"].clone(),
        ),
        rule(
            UPat::var_anon()
                .mod_(UPat::var("y"))
                .named("base")
                .mod_(UPat::var("y")),
            |m, _| m["base"].clone(),
        ),
        // variations of (x%c)+(x//c)*c = x
        rule(
            UPat::new(Ops::ADD).dtype(DType::WeakInt).named("x"),
            |m, _| fold_add_divmod_recombine(&m["x"]),
        ),
        rule(
            UPat::var_dt("x", &[DType::Bool]).bitwise_and(UPat::cvar("c")),
            |m, _| {
                if m["c"].val().truthy() {
                    m["x"].clone()
                } else {
                    m["c"].clone()
                }
            },
        ),
        rule(
            UPat::var_dt("x", &[DType::Bool]).bitwise_or(UPat::cvar("c")),
            |m, _| {
                if m["c"].val().truthy() {
                    m["c"].clone()
                } else {
                    m["x"].clone()
                }
            },
        ),
        rule(
            UPat::var_dt("x", &[DType::Bool])
                .eq_(UPat::konst(Const::Bool(true), Some(&[DType::Bool]))),
            |m, _| m["x"].clone(),
        ),
        rule(
            UPat::opset(group::IDEMPOTENT).src(vec![UPat::var("x"), UPat::var("x")]),
            |m, _| m["x"].clone(),
        ),
        rule(
            UPat::var_dt("x", &[DType::Bool])
                .logical_not()
                .logical_not(),
            |m, _| m["x"].clone(),
        ),
        rule(
            UPat::var_dt("x", &[DType::Bool]).where_(
                UPat::konst(Const::Bool(true), Some(&[DType::Bool])),
                UPat::konst(Const::Bool(false), Some(&[DType::Bool])),
            ),
            |m, _| m["x"].clone(),
        ),
        rule(
            UPat::var_dt("x", &[DType::Bool]).where_(
                UPat::konst(Const::Bool(false), Some(&[DType::Bool])),
                UPat::konst(Const::Bool(true), Some(&[DType::Bool])),
            ),
            |m, _| m["x"].logical_not(),
        ),
        // CAST(bool -> int) == const — CAST(True)=1, CAST(False)=0, so fold based on const value
        rule(
            UPat::var_dt("x", &[DType::Bool])
                .cast_to(Some(&dtypes::WINTS))
                .eq_(UPat::cvar("c")),
            |m, _| {
                let (x, c) = (&m["x"], &m["c"]);
                if c.val().py_eq(Const::Int(0)) {
                    x.logical_not()
                } else if c.val().py_eq(Const::Int(1)) {
                    x.clone()
                } else {
                    x.const_like(Const::Bool(false))
                }
            },
        ),
        rule(UPat::var_dt("x", &wints_sints_bool_weak).trunc(), |m, _| {
            m["x"].clone()
        }),
        // ** zero folding **
        rule(UPat::var("x").lt(UPat::var("x")), |m, _| {
            m["x"].const_like_dt(Const::Bool(false), DType::Bool)
        }),
        rule(UPat::var("x").mod_(UPat::var("x")), |m, _| {
            m["x"].const_like(Const::Int(0))
        }),
        rule(UPat::var("x").bitwise_xor(UPat::var("x")), |m, _| {
            m["x"].const_like(Const::Int(0))
        }),
        rule(UPat::var("x").bitwise_and(0), |m, _| {
            m["x"].const_like(Const::Int(0))
        }),
        // (x&mask)>>k -> x>>k when mask only clears bits below k
        rule(
            UPat::var("x")
                .bitwise_and(UPat::cvar("mask"))
                .rshift(UPat::cvar("k")),
            |m, _| {
                let (x, mask, k) = (&m["x"], &m["mask"], &m["k"]);
                let kv = int(k.val());
                assert!(kv >= 0, "ValueError: negative shift count");
                let low = if kv >= 127 { -1i128 } else { (1i128 << kv) - 1 };
                let dt = x.dtype();
                (dt.konst(Const::Int(int(mask.val()) | low)) == dt.konst(Const::Int(-1)))
                    .then(|| x.rshift(k.val()))
            },
        ),
        rule(
            UPat::var_dt("x", &wints_sints_bool_weak).eq_(UPat::var("x")),
            |m, _| m["x"].const_like_dt(Const::Bool(true), DType::Bool),
        ),
        // ** constant folding **
        // canonicalize casted CONST
        rule(
            UPat::new(Ops::CAST)
                .dtypes(&dtypes::ALL)
                .named("root")
                .src(vec![UPat::cvar("c")]),
            |m, _| m["root"].const_like(m["c"].val()),
        ),
        // collapse committed const conversions
        rule(
            UPat::new(Ops::CAST)
                .dtypes(&dtypes::ALL)
                .named("root")
                .src(vec![
                    UPat::new(Ops::CAST)
                        .dtypes(&dtypes::ALL)
                        .src(vec![UPat::new(Ops::CONST).named("c")]),
                ]),
            |m, _| m["root"].const_like(m["c"].val()),
        ),
        // one rule per spelling: bare has no width, a pair evaluates at its stated width, mixed
        // commits to the promotion. NOTE: THREEFRY(const,const) folds via its decomposition
        rule(
            UPat::opset(group::ALU.minus(OpSet::of(&[Ops::THREEFRY])))
                .src_repeat(bare_const())
                .named("a"),
            |m, _| fold_const_alu(&m["a"]),
        ),
        rule(
            UPat::opset(group::ALU.minus(OpSet::of(&[Ops::THREEFRY])))
                .src_repeat(casted_const())
                .named("a"),
            |m, _| fold_const_alu(&m["a"]),
        ),
        rule(
            UPat::opset(group::BINARY.minus(OpSet::of(&[Ops::THREEFRY])))
                .src_list(vec![casted_const(), bare_const()])
                .named("a"),
            |m, _| {
                let a = &m["a"];
                let dt = promo_dtype(a.src());
                (!is_weak(dt)).then(|| {
                    a.with_src(
                        a.src()
                            .iter()
                            .map(|s| {
                                if is_weak(s.dtype()) {
                                    s.ccast(dt)
                                } else {
                                    s.clone()
                                }
                            })
                            .collect(),
                    )
                })
            },
        ),
    ];
    // ** two stage ALU folding **
    for op in ASSOCIATIVE_ORDER {
        let x = if op == Ops::ADD {
            UPat::var_dt("x", &dtypes::WINTS)
        } else {
            UPat::var("x")
        };
        rules.push(rule(
            x.alu(op, &[UPat::cvar("c1")])
                .alu(op, &[UPat::cvar("c2")])
                .named("f"),
            |m, _| {
                let (f, x, c1, c2) = (&m["f"], &m["x"], &m["c1"], &m["c2"]);
                fits(x, exec_alu(f.op(), DType::WeakInt, &[c1.vmin(), c2.vmin()]))
                    .then(|| x.alu(f.op(), &[c1.alu(f.op(), std::slice::from_ref(c2))]))
            },
        ));
    }
    rules.extend(vec![
        // bool MUL is AND, ADD/MAX is OR. prevents other rules to rewrite bool ADD/MUL incorrectly
        rule(
            UPat::var_dt("x", &[DType::Bool]).mul(UPat::var_dt("y", &[DType::Bool])),
            |m, _| m["x"].bitwise_and(&m["y"]),
        ),
        rule(
            UPat::var_dt("x", &[DType::Bool]).add(UPat::var_dt("y", &[DType::Bool])),
            |m, _| m["x"].bitwise_or(&m["y"]),
        ),
        rule(
            UPat::var_dt("x", &[DType::Bool]).maximum(UPat::var_dt("y", &[DType::Bool])),
            |m, _| m["x"].bitwise_or(&m["y"]),
        ),
        // *** div rules ***
        rule(UPat::cvar("x").arg(Const::Int(0)).div(0), |m, _| {
            m["x"].const_like(Const::Float(f64::NAN))
        }),
        // can be wrong if x or x2 is 0
        rule(UPat::var("x").div(UPat::var("x")), |m, _| {
            m["x"].const_like(Const::Int(1))
        }),
        // x*0 -> 0 or 0*x -> 0. if x is nan or inf it should render the nan value.
        // NOTE: this can be wrong for loaded NaN
        rule(UPat::var("x").mul(0), |m, _| {
            let x = &m["x"];
            let nan = x.op() == Ops::CONST
                && matches!(x.val(), Const::Float(f) if f.is_nan() || f.is_infinite());
            x.const_like(if nan {
                Const::Float(f64::NAN)
            } else {
                Const::Int(0)
            })
        }),
        // *** cast/bitcast ***
        rule(
            UPat::ops(&[Ops::CAST, Ops::BITCAST]).named("root"),
            |m, _| {
                let root = &m["root"];
                (root.dtype() == root.src()[0].dtype()).then(|| root.src()[0].clone())
            },
        ),
        // a BITCAST reads its operand at the width it states, so a weak const is nonsense here:
        // the bare arm is bool only
        rule(
            UPat::new(Ops::BITCAST)
                .named("root")
                .src(vec![UPat::any(vec![
                    UPat::new(Ops::CONST).dtype(DType::Bool).named("c"),
                    UPat::new(Ops::CAST)
                        .src(vec![UPat::new(Ops::CONST)])
                        .named("c"),
                ])]),
            |m, _| fold_bitcast(&m["root"], &m["c"]),
        ),
        // b.cast(a).cast(b) -> b if a preserves all values in b
        rule(
            UPat::var("x")
                .cast_to(None)
                .named("a")
                .cast_to(None)
                .named("b"),
            |m, _| {
                let (x, a, b) = (&m["x"], &m["a"], &m["b"]);
                (x.dtype() == b.dtype() && can_lossless_cast(b.dtype(), a.dtype()))
                    .then(|| x.clone())
            },
        ),
        // bitcast twice
        rule(
            UPat::new(Ops::BITCAST)
                .named("b")
                .src(vec![UPat::var("x").bitcast_any()]),
            |m, _| m["x"].bitcast(m["b"].dtype()),
        ),
        rule(UPat::var("x").cast(DType::Bool), |m, _| m["x"].ne_(0)),
        // ** pow **
        rule(UPat::var("x").alu(Ops::POW, &[UPat::cvar("c")]), |m, _| {
            simplify_pow(&m["x"], &m["c"])
        }),
        // positive const ** x
        rule(UPat::cvar("c").alu(Ops::POW, &[UPat::var("x")]), |m, _| {
            let (c, x) = (&m["c"], &m["x"]);
            (Const::Int(0).py_lt(c.val()) && dtypes::is_float(x.dtype()))
                .then(|| x.mul(c.val().as_float().log2()).exp2())
        }),
        // unpack a uint64 packed from two uint32 (threefry)
        rule(
            UPat::var_anon_dt(&[DType::U64])
                .lshift(32)
                .bitwise_or(UPat::var_dt("y", &[DType::U32]).cast(DType::U64))
                .cast(DType::U32),
            |m, _| m["y"].clone(),
        ),
        rule(
            UPat::var_dt("x", &[DType::U64])
                .lshift(32)
                .bitwise_or(UPat::var_anon_dt(&[DType::U32]).cast(DType::U64))
                .rshift(32),
            |m, _| m["x"].cast(DType::U32).cast(DType::U64),
        ),
        // ** simple where folding **
        // a conditional with the same results either way is a noop, also fold const conditionals
        rule(
            UPat::var_anon().where_(UPat::var("val"), UPat::var("val")),
            |m, _| m["val"].clone(),
        ),
        rule(
            UPat::cvar("gate")
                .where_(UPat::var("c0"), UPat::var("c1"))
                .named("w"),
            |m, _| fold_const_where(&m["gate"], &m["c0"], &m["c1"], &m["w"]),
        ),
    ]);
    pm_data_invalid()
        .plus(&PatternMatcher::new(rules))
        .plus(&mop_cleanup())
}

// ******** phase 2 builds on phase 1, it includes the old "symbolic", rules that match deeper ********

pub fn lt_folding(x: &UOp, c: i128) -> Option<UOp> {
    let parts: Vec<(UOp, Const)> = x
        .split_uop(Ops::ADD)
        .iter()
        .map(|u| u.pop_const(Ops::MUL))
        .collect();
    let (p, np) = partition(&parts, |uf| uf.1.py_eq(Const::Int(1)));
    if np.is_empty() {
        return None;
    }
    // d*y+p < c <=> y < ceildiv(c-p, d), so it folds when that bound is the same for p.vmin and p.vmax
    let d = np.iter().fold(0i128, |a, (_, f)| num_gcd(a, py_int(*f)));
    if d <= 1 {
        return None;
    }
    let (smin, smax): (i128, i128) = (
        p.iter().map(|(u, _)| int(u.vmin())).sum(),
        p.iter().map(|(u, _)| int(u.vmax())).sum(),
    );
    let t = ceildiv_int(c - smin, d);
    if t != ceildiv_int(c - smax, d) {
        return None;
    }
    let terms: Vec<UOp> = np
        .iter()
        .map(|(u, f)| u.mul(f.py_floordiv(Const::Int(d))))
        .collect();
    Some(terms[0].usum(&terms[1..]).lt(t))
}

fn num_gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub fn canonicalize_simplex(xx: &UOp) -> Option<UOp> {
    // (X := a0*x0 + a1*x1 + ...) > 0 is equivalent to x0 + x1 + ... > 0 if xi >= 0 and ai > 0 for
    // ints. returns x0 + x1 + ... in such case, or None if not
    let (mut changed, mut ret) = (false, vec![]);
    for u in xx.split_uop(Ops::ADD) {
        // assumed the const is the last src of MUL
        let u = if u.op() == Ops::MUL
            && u.src()[1].op() == Ops::CONST
            && Const::Int(0).py_lt(u.src()[1].val())
        {
            changed = true;
            u.src()[0].clone()
        } else {
            u
        };
        if !(group::IRREDUCIBLE.contains(u.op()) && Const::Int(0).py_le(u.vmin())) {
            return None;
        }
        ret.push(u);
    }
    changed.then(|| ret[0].usum(&ret[1..]))
}

fn build_commutative() -> PatternMatcher {
    PatternMatcher::new(vec![
        // ** COMMUTATIVE flipping (only for index) **
        // NOTE: this can break merging vector math by only flipping some of them
        rule(
            UPat::opset(group::COMMUTATIVE)
                .dtype(DType::WeakInt)
                .named("x"),
            |m, _| {
                let x = &m["x"];
                (x.src()[1].tuplize_cmp(&x.src()[0]) == std::cmp::Ordering::Less)
                    .then(|| x.with_src(x.src().iter().rev().cloned().collect()))
            },
        ),
    ])
}

pub fn fold_where_closure(cond: &UOp, t: &UOp, f: &UOp) -> Option<UOp> {
    // in cond.where(t, f), cond is True within t and False within f
    if !t.bool_slice().contains(cond) && !f.bool_slice().contains(cond) {
        return None;
    }
    // INDEX gates are owned by the valid/store-coalescing machinery, leave them alone
    if [cond, t, f]
        .iter()
        .any(|u| u.op_in_backward_slice_with_self(OpSet::of(&[Ops::INDEX])))
    {
        return None;
    }
    let tt = t.substitute(
        &HashMap::from([(cond.clone(), cond.const_like(Const::Bool(true)))]),
        None,
        false,
    );
    let ff = f.substitute(
        &HashMap::from([(cond.clone(), cond.const_like(Const::Bool(false)))]),
        None,
        false,
    );
    Some(cond.where_(&tt, &ff))
}

fn build_symbolic() -> PatternMatcher {
    let sints_weak: Vec<DType> = dtypes::SINTS
        .iter()
        .copied()
        .chain([DType::WeakInt])
        .collect();
    let wints = &dtypes::WINTS;
    let rules = vec![
        // ** boolean algebra **
        // (!x|y)&x -> y&x
        rule(
            UPat::var_dt("x", &[DType::Bool])
                .logical_not()
                .bitwise_or(UPat::var("y"))
                .bitwise_and(UPat::var("x")),
            |m, _| m["y"].bitwise_and(&m["x"]),
        ),
        // TODO: make a more general or folder like simplify_valid
        rule(
            UPat::var_dt("x", &[DType::Bool])
                .bitwise_or(UPat::var_dt("x", &[DType::Bool]).logical_not()),
            |m, _| m["x"].const_like(Const::Bool(true)),
        ),
        // ** combine terms **
        // (x*c0)+(x*c1) -> x*(c0+c1)
        rule(
            UPat::var_dt("x", wints)
                .mul(UPat::cvar("c0"))
                .add(UPat::var("x").mul(UPat::cvar("c1"))),
            |m, _| {
                let (x, c0, c1) = (&m["x"], &m["c0"], &m["c1"]);
                fits(x, c0.vmin().py_add(c1.vmin())).then(|| x.mul(c0.add(c1)))
            },
        ),
        rule(
            UPat::var("y")
                .add(UPat::var_dt("x", wints).mul(UPat::cvar("c0")))
                .add(UPat::var("x").mul(UPat::cvar("c1"))),
            |m, _| {
                let (x, y, c0, c1) = (&m["x"], &m["y"], &m["c0"], &m["c1"]);
                if !fits(x, c0.vmin().py_add(c1.vmin())) {
                    return None;
                }
                let mm = x.mul(c0.add(c1));
                no_overflow(&mm).then(|| y.add(&mm))
            },
        ),
        // (x+x*c)-> x*(c+1)
        rule(
            UPat::var("x").add(UPat::var("x").mul(UPat::cvar("c"))),
            |m, _| {
                let (x, c) = (&m["x"], &m["c"]);
                ((wints.contains(&x.dtype()) || c.val().py_eq(Const::Int(-1)))
                    && fits(x, c.vmin().py_add(Const::Int(1))))
                .then(|| x.mul(c.add(1)))
            },
        ),
        rule(
            UPat::var("y")
                .add(UPat::var_dt("x", wints))
                .add(UPat::var("x").mul(UPat::cvar("c"))),
            |m, _| {
                let (x, y, c) = (&m["x"], &m["y"], &m["c"]);
                if !fits(x, c.vmin().py_add(Const::Int(1))) {
                    return None;
                }
                let mm = x.mul(c.add(1));
                no_overflow(&mm).then(|| y.add(&mm))
            },
        ),
        rule(
            UPat::var("y")
                .add(UPat::var_dt("x", wints).mul(UPat::cvar("c")))
                .add(UPat::var("x")),
            |m, _| {
                let (x, y, c) = (&m["x"], &m["y"], &m["c"]);
                if !fits(x, c.vmin().py_add(Const::Int(1))) {
                    return None;
                }
                let mm = x.mul(c.add(1));
                no_overflow(&mm).then(|| y.add(&mm))
            },
        ),
        // (x+x)-> x*2
        rule(UPat::var("x").add(UPat::var("x")), |m, _| m["x"].mul(2)),
        rule(
            UPat::var("y")
                .add(UPat::var_dt("x", wints))
                .add(UPat::var("x"))
                .named("a"),
            |m, _| {
                let (a, y, x) = (&m["a"], &m["y"], &m["x"]);
                (fits(a, Const::Int(2).py_mul(x.vmin())) && fits(a, Const::Int(2).py_mul(x.vmax())))
                    .then(|| y.add(x.mul(2)))
            },
        ),
        // y*(x+c) -> y*x + y*c
        rule(
            UPat::cvar("y").mul(UPat::var_dt("x", &[DType::WeakInt]).add(UPat::cvar("c"))),
            |m, _| {
                let (x, y, c) = (&m["x"], &m["y"], &m["c"]);
                y.mul(x).add(y.mul(c))
            },
        ),
        // ** where folding **
        rule(
            UPat::var_dt("cond", &[DType::Bool])
                .logical_not()
                .where_(UPat::var("t"), UPat::var("f")),
            |m, _| {
                let (cond, t, f) = (&m["cond"], &m["t"], &m["f"]);
                (!f.is_invalid()).then(|| cond.where_(f, t))
            },
        ),
        // in cond.where(t, f), uses of cond fold to True within t and False within f
        rule(
            UPat::var("cond").where_(UPat::var("t"), UPat::var("f")),
            |m, _| fold_where_closure(&m["cond"], &m["t"], &m["f"]),
        ),
        rule(
            UPat::var("gate").where_(UPat::var("x"), 0).ne_(0),
            |m, _| m["gate"].bitwise_and(m["x"].ne_(0)),
        ),
        // a.where(b.where(c, d), d) -> (a & b).where(c, d)
        rule(
            UPat::var("a").where_(
                UPat::var("b").where_(UPat::var("c"), UPat::var("d")),
                UPat::var("d"),
            ),
            |m, _| m["a"].bitwise_and(&m["b"]).where_(&m["c"], &m["d"]),
        ),
        // a.where(b.where(c, d), c) -> (a & !b).where(d, c)
        rule(
            UPat::var("a").where_(
                UPat::var("b").where_(UPat::var("c"), UPat::var("d")),
                UPat::var("c"),
            ),
            |m, _| {
                m["a"]
                    .bitwise_and(m["b"].logical_not())
                    .where_(&m["d"], &m["c"])
            },
        ),
        // a.where(c, b.where(c, d)) -> (a | b).where(c, d)
        rule(
            UPat::var("a").where_(
                UPat::var("c"),
                UPat::var("b").where_(UPat::var("c"), UPat::var("d")),
            ),
            |m, _| m["a"].bitwise_or(&m["b"]).where_(&m["c"], &m["d"]),
        ),
        // alu of two where with same conds can combine, only do if true branch or false branch is const
        rule(
            UPat::opset(group::BINARY).named("alu").src(vec![
                UPat::var("c").where_(UPat::var("t"), UPat::var("f")),
                UPat::var("c").where_(UPat::var("tt"), UPat::var("ff")),
            ]),
            |m, _| {
                let (alu, c, t, tt, f, ff) =
                    (&m["alu"], &m["c"], &m["t"], &m["tt"], &m["f"], &m["ff"]);
                ((t.op() == tt.op() && tt.op() == Ops::CONST)
                    || (f.op() == ff.op() && ff.op() == Ops::CONST))
                    .then(|| {
                        c.where_(
                            t.alu(alu.op(), std::slice::from_ref(tt)),
                            f.alu(alu.op(), std::slice::from_ref(ff)),
                        )
                    })
            },
        ),
        // if its a plus we add the associative variation too
        rule(
            UPat::var_dt("y", wints)
                .add(UPat::var("c").where_(UPat::var("t"), UPat::var("f")))
                .add(UPat::var("c").where_(UPat::var("tt"), UPat::var("ff"))),
            |m, _| {
                let (y, c, t, tt, f, ff) = (&m["y"], &m["c"], &m["t"], &m["tt"], &m["f"], &m["ff"]);
                if !((t.op() == tt.op() && tt.op() == Ops::CONST)
                    || (f.op() == ff.op() && ff.op() == Ops::CONST))
                {
                    return None;
                }
                let mm = c.where_(t.add(tt), f.add(ff));
                no_overflow(&mm).then(|| y.add(&mm))
            },
        ),
        // complementary zero branches under the same condition select directly
        rule(
            UPat::var("c")
                .where_(UPat::var("t"), 0)
                .add(UPat::var("c").where_(0, UPat::var("f"))),
            |m, _| m["c"].where_(&m["t"], &m["f"]),
        ),
        // ALU/variable min==max -> CONST
        rule(
            UPat::ops(&[
                Ops::CMPLT,
                Ops::CMPEQ,
                Ops::DIV,
                Ops::MOD,
                Ops::PARAM,
                Ops::EXTERN,
                Ops::SPECIAL,
            ])
            .named("x"),
            |m, _| {
                let x = &m["x"];
                (x.dtype() != DType::Void && x.vmin() == x.vmax()).then(|| x.const_like(x.vmin()))
            },
        ),
        rule(
            UPat::new(Ops::RANGE)
                .src(vec![UPat::new(Ops::CONST).or_casted(None)])
                .named("x"),
            |m, _| {
                let x = &m["x"];
                (x.vmin() == x.vmax()).then(|| x.const_like(x.vmin()))
            },
        ),
        // max folding
        rule(
            UPat::cvar("a")
                .lt(UPat::var("b"))
                .where_(UPat::var("b"), UPat::cvar("c")),
            |m, _| {
                let (a, b, c) = (&m["a"], &m["b"], &m["c"]);
                a.val().py_eq(c.val()).then(|| a.maximum(b))
            },
        ),
        // (a<b).where(c, a+(c-b)) -> max(a+(c-b), c), the shift needs a signed int so the
        // unselected arm can't wrap
        rule(
            UPat::var("a")
                .lt(UPat::cvar("b"))
                .where_(UPat::cvar("c"), UPat::var("y")),
            |m, _| {
                let (a, b, c, y) = (&m["a"], &m["b"], &m["c"], &m["y"]);
                let ok = (y == a && b.val().py_eq(c.val()))
                    || (dtypes::is_int(a.dtype())
                        && !dtypes::is_unsigned(a.dtype())
                        && *y == a.add(c.val().py_sub(b.val())));
                ok.then(|| y.maximum(c))
            },
        ),
        rule(UPat::var("x").maximum(UPat::var("y")), |m, _| {
            let (x, y) = (&m["x"], &m["y"]);
            y.vmax().py_le(x.vmin()).then(|| x.clone())
        }),
        // TODO: why does this rule break beautiful_mnist?
        //((UPat.var("x")+UPat.var("z")).maximum(UPat.var("y")+UPat.var("z")), lambda x,y,z: x.maximum(y) + z),
        // (x//c1)//c2 -> x//(c1*c2) for c2>0 when c1*c2 fits
        rule(
            UPat::var("x")
                .floordiv(UPat::cvar("c1"))
                .floordiv(UPat::cvar("c2")),
            |m, _| {
                let (x, c1, c2) = (&m["x"], &m["c1"], &m["c2"]);
                let p = c1.vmin().py_mul(c2.vmin());
                (Const::Int(0).py_lt(c2.vmin())
                    && x.dtype().min_value().py_le(p)
                    && p.py_le(x.dtype().max_value()))
                .then(|| x.floordiv(c1.mul(c2)))
            },
        ),
        // ** lt **
        // c0+x<c1 -> x < c1-c0
        rule(
            UPat::cvar("c0")
                .add(UPat::var_dt("x", &sints_weak))
                .lt(UPat::cvar("c1")),
            |m, _| {
                let (x, c0, c1) = (&m["x"], &m["c0"], &m["c1"]);
                fits(x, c1.vmin().py_sub(c0.vmin())).then(|| x.lt(c1.sub(c0)))
            },
        ),
        // x//d<c -> x<c*d for d>0
        rule(
            UPat::var_dt("x", &[DType::WeakInt])
                .floordiv(UPat::cvar("d"))
                .lt(UPat::cvar("c")),
            |m, _| {
                let (x, d, c) = (&m["x"], &m["d"], &m["c"]);
                Const::Int(0)
                    .py_lt(d.val())
                    .then(|| x.lt(c.val().py_mul(d.val())))
            },
        ),
        // ** move add/mul consts to end (NOTE: this is still happening before constant folding) **
        rule(
            UPat::var_dt("x", wints)
                .add(UPat::cvar("c1"))
                .add(UPat::var("y")),
            |m, _| {
                let (x, c1, y) = (&m["x"], &m["c1"], &m["y"]);
                if y.op() == Ops::CONST {
                    return None;
                }
                let mm = x.add(y);
                no_overflow(&mm).then(|| mm.add(c1))
            },
        ),
        rule(
            UPat::var("x").mul(UPat::cvar("c1")).mul(UPat::var("y")),
            |m, _| {
                let (x, c1, y) = (&m["x"], &m["c1"], &m["y"]);
                if y.op() == Ops::CONST
                    || !(wints.contains(&x.dtype()) || c1.val().py_eq(Const::Int(-1)))
                {
                    return None;
                }
                let mm = x.mul(y);
                no_overflow(&mm).then(|| mm.mul(c1))
            },
        ),
        // *** rules from symbolic ***
        // generic lt folding
        rule(
            UPat::var_dt("x", &[DType::WeakInt]).lt(UPat::cvar("c")),
            |m, _| lt_folding(&m["x"], int(m["c"].val())),
        ),
        rule(
            UPat::var_dt("x", &sints_weak)
                .mul(-1)
                .lt(UPat::var("y").mul(-1)),
            |m, _| m["y"].lt(&m["x"]),
        ),
        rule(
            UPat::var_dt("x", &sints_weak).mul(-1).lt(UPat::cvar("c")),
            |m, _| {
                let (x, c) = (&m["x"], &m["c"]);
                fits(x, c.vmin().py_neg()).then(|| c.neg().lt(x))
            },
        ),
        // canonicalize a simplex with positive coefficients > 0. NOTE: not x < 1 means x > 0
        rule(
            UPat::var_dt("x", &[DType::WeakInt]).lt(1).logical_not(),
            |m, _| canonicalize_simplex(&m["x"]).map(|newx| newx.lt(1).logical_not()),
        ),
        // a range mod its own upper bound is just the range
        rule(
            UPat::new(Ops::RANGE)
                .src_repeat(UPat::var("end"))
                .named("r")
                .mod_(UPat::var("end")),
            |m, _| m["r"].clone(),
        ),
        rule(
            UPat::new(Ops::RANGE)
                .src_repeat(UPat::var("end"))
                .named("r")
                .floordiv(UPat::var("end")),
            |m, _| m["r"].const_like(Const::Int(0)),
        ),
        // cast/long folding
        // if the intermediate cast doesnt narrow we can do it in one cast
        rule(
            UPat::var("x")
                .cast_to(None)
                .named("a")
                .cast_to(None)
                .named("b"),
            |m, _| {
                let (x, a, b) = (&m["x"], &m["a"], &m["b"]);
                can_lossless_cast(x.dtype(), a.dtype()).then(|| x.cast(b.dtype()))
            },
        ),
        rule(
            UPat::var_dt("x", wints)
                .cast_to(Some(wints))
                .named("a")
                .cast_to(None)
                .named("b"),
            |m, _| {
                let (x, a, b) = (&m["x"], &m["a"], &m["b"]);
                (!x.overflows(a.dtype())).then(|| x.ccast(b.dtype()))
            },
        ),
        // try to do math in int instead of long, keep weak const weak=
        rule(
            UPat::opset(group::BINARY)
                .src(vec![
                    UPat::any_uop().dtypes(&[DType::I64, DType::WeakInt]),
                    UPat::any_uop().dtypes(&[DType::I64, DType::WeakInt]),
                ])
                .named("u"),
            |m, _| {
                let u = &m["u"];
                let s = u.src();
                let ok = s.iter().any(|x| x.dtype() == DType::I64)
                    && !std::iter::once(u)
                        .chain(s.iter())
                        .any(|v| v.overflows(DType::I32))
                    && !(u.op() == Ops::SHR && Const::Int(32).py_le(s[1].vmax()))
                    && !(matches!(u.op(), Ops::MOD | Ops::TRUNCMOD)
                        && s[0].vmin().py_le(DType::I32.min_value())
                        && s[1].vmin().py_le(Const::Int(-1))
                        && Const::Int(-1).py_le(s[1].vmax()));
                ok.then(|| {
                    let src: Vec<UOp> = s
                        .iter()
                        .map(|x| {
                            if x.op() == Ops::CONST {
                                UOp::konst(x.val(), None)
                            } else {
                                x.cast(DType::I32)
                            }
                        })
                        .collect();
                    UOp::new(u.op(), src, Arg::None).cast(u.dtype())
                })
            },
        ),
        rule(
            UPat::var_dt("x", &[DType::WeakInt])
                .add(UPat::cvar("c"))
                .cast_to(Some(&dtypes::SINTS))
                .named("cast"),
            |m, _| {
                let (x, c, cast) = (&m["x"], &m["c"], &m["cast"]);
                x.cast(cast.dtype()).add(cast.const_like(c.val()))
            },
        ),
        // an AFTER waits only on effects and the ops listed here, a REDUCE dep keeps its body ended
        // by its ranges, any other dep is replaced by its srcs
        rule(UPat::new(Ops::AFTER).named("x"), |m, _| {
            let x = &m["x"];
            let keep = group::EFFECT.with(&[
                Ops::RANGE,
                Ops::END,
                Ops::BACKEDGE,
                Ops::LINEAR,
                Ops::STAGE,
                Ops::LOAD,
            ]);
            let mut deps: Vec<UOp> = vec![];
            for y in &x.src()[1..] {
                if keep.contains(y.op()) {
                    deps.push(y.clone());
                } else if y.op() == Ops::REDUCE {
                    deps.push(noop().after(&y.src()[..1]).end(&y.src()[1..]));
                } else {
                    deps.extend(y.src().iter().cloned());
                }
            }
            let mut src = vec![x.src()[0].clone()];
            src.extend(dedup(deps));
            x.with_src(src)
        }),
        // after/end with 1 src is just src[0]
        rule(
            UPat::ops(&[Ops::AFTER, Ops::END]).src(vec![UPat::var("s")]),
            |m, _| m["s"].clone(),
        ),
        // the rules above key on bare CONSTs, so a redundantly committed const has to be uncast in
        // the same fixpoint
    ];
    symbolic_simple()
        .plus(&commutative())
        .plus(&PatternMatcher::new(rules))
        .plus(&div_and_mod_symbolic())
        .plus(&pm_uncast_const())
}

// ******** we take a small aside to "simplify_valid" to rewrite valids ********

/// `parse_valid(v)`: `(X, True, c)` for X <= c, `(X, False, c)` for X >= c.
pub fn parse_valid(v: &UOp) -> Option<(UOp, bool, i128)> {
    // a<b gives a<=b.vmax-1 (b>=a+1 for a const a), its negation a>=b.vmin (b<=a for a const a)
    let neg = v.op() == Ops::CMPEQ
        && v.src()[1].op() == Ops::CONST
        && v.src()[1].val().py_eq(Const::Int(0));
    let lt = if neg { v.src()[0].clone() } else { v.clone() };
    if lt.op() != Ops::CMPLT || !dtypes::is_int(lt.src()[0].dtype()) {
        return None;
    }
    let a = &lt.src()[0];
    if a.op() == Ops::CONST {
        return Some((
            lt.src()[1].clone(),
            neg,
            py_int(a.val()) + if neg { 0 } else { 1 },
        ));
    }
    Some((
        a.clone(),
        !neg,
        if neg {
            py_int(lt.src()[1].vmin())
        } else {
            py_int(lt.src()[1].vmax()) - 1
        },
    ))
}

fn build_pm_keep_range() -> PatternMatcher {
    PatternMatcher::new(vec![rule(UPat::new(Ops::RANGE).named("r"), |m, ctx| {
        let dvars = ctx
            .downcast_ref::<HashMap<UOp, UOp>>()
            .expect("pm_keep_range runs with substitute's dict");
        if dvars.contains_key(&m["r"]) {
            RW::No
        } else {
            RW::Gate
        }
    })])
}

/// `uop.substitute(dvars, extra_pm=pm_keep_range)`
fn substitute_keep_range(u: &UOp, dvars: &HashMap<UOp, UOp>) -> UOp {
    KEEP_RANGE_SUBSTITUTE.with(|pm| substitute_using(u, dvars, pm, None, false))
}

pub fn uop_given_valid(valid: &UOp, uop: &UOp, try_simplex: bool) -> UOp {
    let mut uop = uop.clone();
    // first, parse valid into {expr: (lower_bound, upper_bound)}
    let mut bounds: Vec<(UOp, [Option<i128>; 2])> = vec![];
    for stmt in valid.split_uop(Ops::AND) {
        let Some((expr, is_upper, c)) = parse_valid(&stmt) else {
            continue;
        };
        let i = match bounds.iter().position(|(e, _)| *e == expr) {
            Some(i) => i,
            None => {
                bounds.push((expr, [None, None]));
                bounds.len() - 1
            }
        };
        bounds[i].1[is_upper as usize] = Some(c);
    }

    // simplify uop given that valid is True
    let mut all_candidates: Vec<(UOp, UOp)> = vec![];
    for (i, (expr, v)) in bounds.iter().enumerate() {
        let v0 = v[0].map(Const::Int).unwrap_or_else(|| expr.vmin());
        let v1 = v[1].map(Const::Int).unwrap_or_else(|| expr.vmax());
        all_candidates.push((
            expr.clone(),
            UOp::variable(&format!("fake{i}"), v0, v1, expr.dtype()),
        ));

        if try_simplex
            && expr.op() == Ops::ADD
            && v0.py_eq(Const::Int(1))
            && expr
                .split_uop(Ops::ADD)
                .iter()
                .all(|u| group::IRREDUCIBLE.contains(u.op()) && u.op() != Ops::CONST)
        {
            // For X0 + X1 + ... > 0, check whether every Xi > 0 gives the same simplified output.
            let candidate: Vec<(UOp, UOp)> = expr
                .split_uop(Ops::ADD)
                .into_iter()
                .map(|xi| {
                    let nv =
                        UOp::variable(&format!("fake{i}"), Const::Int(1), xi.vmax(), xi.dtype());
                    (xi, nv)
                })
                .collect();
            let slice = uop.backward_slice_with_self();
            if candidate.iter().any(|(x, _)| !slice.contains(x)) {
                continue;
            }
            let newuops: Vec<UOp> = candidate
                .iter()
                .map(|(x, newx)| {
                    let s =
                        substitute_keep_range(&uop, &HashMap::from([(x.clone(), newx.clone())]))
                            .simplify();
                    s.substitute(&HashMap::from([(newx.clone(), x.clone())]), None, false)
                        .simplify()
                })
                .collect();
            if all_same(&newuops) {
                uop = newuops[0].clone();
            } else if uop.op() == Ops::STACK && uop.src().len() == 2 {
                if all_same(
                    &newuops
                        .iter()
                        .map(|u| u.src()[0].clone())
                        .collect::<Vec<_>>(),
                ) {
                    uop = uop.with_src(vec![newuops[0].src()[0].clone(), uop.src()[1].clone()]);
                }
                if all_same(
                    &newuops
                        .iter()
                        .map(|u| u.src()[1].clone())
                        .collect::<Vec<_>>(),
                ) {
                    uop = uop.with_src(vec![uop.src()[0].clone(), newuops[0].src()[1].clone()]);
                }
            }
        }
    }

    // try all the valids together (but only the whole expressions)
    let sub_dict: HashMap<UOp, UOp> = all_candidates.iter().cloned().collect();
    let s_uop = substitute_keep_range(&uop, &sub_dict);
    if s_uop != uop {
        let back: HashMap<UOp, UOp> = all_candidates
            .iter()
            .map(|(x, newx)| (newx.clone(), x.clone()))
            .collect();
        uop = s_uop.simplify().substitute(&back, None, false).simplify();
    }
    uop
}

fn valid_priority(v: &UOp, valids: &[UOp]) -> (i128, i128) {
    // prioritize dependencies, then tighter bounds, so weaker clauses don't hide useful simplifications
    match parse_valid(v) {
        None => (0, 0),
        Some((x, upper, c)) => {
            let deps = valids
                .iter()
                .filter(|other| x == **other || other.backward_slice().contains(&x))
                .count() as i128;
            (-deps, if upper { c } else { -c })
        }
    }
}

pub fn simplify_valid(valid: &UOp) -> Option<UOp> {
    // this should only be for indexing, skip if there's a INDEX
    if valid.op_in_backward_slice_with_self(OpSet::of(&[Ops::INDEX])) {
        return None;
    }
    let mut ret: Vec<UOp> = vec![];
    let valids = valid.split_uop(Ops::AND);
    let keys: Vec<(i128, i128)> = valids.iter().map(|v| valid_priority(v, &valids)).collect();
    let mut order: Vec<usize> = (0..valids.len()).collect();
    order.sort_by_key(|&i| keys[i]);
    let valids: Vec<UOp> = order.into_iter().map(|i| valids[i].clone()).collect();
    for stmt in dedup(valids.iter().cloned()) {
        let stmt = if ret.is_empty() {
            stmt
        } else {
            uop_given_valid(&ret[0].uand(&ret[1..]), &stmt, true)
        };
        ret.push(stmt);
    }
    (ret != valids).then(|| ret[0].uand(&ret[1..]))
}

// ******** phase 3 is the complete symbolic ********

pub fn reduce_mul_chain(r: &UOp) -> Option<UOp> {
    let rop = r.arg().as_tuple()[0].as_ops();
    if !matches!(rop, Ops::ADD | Ops::MAX) {
        return None;
    }
    // max(x*m) = max(x)*m needs x*m monotone in x, and an unsigned multiply wraps
    if rop == Ops::MAX && dtypes::is_unsigned(r.dtype()) {
        return None;
    }
    let (mut inside, mut outside) = (vec![], vec![]);
    for m in r.src()[0].split_uop(Ops::MUL) {
        let m_parents = m.backward_slice();
        if !r.src()[1..].contains(&m)
            && r.src()[1..].iter().all(|rr| !m_parents.contains(rr))
            && (rop != Ops::MAX || Const::Int(0).py_le(m.vmin()))
        {
            outside.push(m);
        } else {
            inside.push(m);
        }
    }
    if outside.is_empty() {
        return None;
    }
    let first = if inside.is_empty() {
        r.src()[0].const_like(Const::Int(1))
    } else {
        unwrap_sum(py_prod(&inside))
    };
    let mut src = vec![first];
    src.extend(r.src()[1..].iter().cloned());
    Some(r.with_src(src).mul(unwrap_sum(py_prod(&outside))))
}

pub fn drop_and_clauses(cond: &UOp, x: &UOp, i: &UOp) -> Option<UOp> {
    let xr = x.ranges();
    let (keep, drop) = partition(&cond.split_uop(Ops::AND), |c| {
        c.ranges().iter().any(|r| xr.contains(r))
    });
    (!drop.is_empty()).then(|| {
        UOp::konst(Const::Bool(true), None)
            .uprod(&keep)
            .where_(x, i)
    })
}

/// move conditions from where to load's valid, drop clauses already in load
pub fn where_on_load(cond: &UOp, buf: &UOp, idx: &UOp, or_cast: &UOp) -> Option<UOp> {
    let (where_clauses, load_valid) = (cond.split_uop(Ops::AND), idx.get_valid());
    let in_load = load_valid.split_uop(Ops::AND);
    let idx_index: Vec<UOp> = idx
        .backward_slice_with_self()
        .into_iter()
        .filter(|u| u.op() == Ops::INDEX)
        .collect();
    let idx_ranges = idx.ranges();
    // can move if: not a const, condition's ranges are subset of idx's ranges, and no data
    // dependent INDEX (only idx's INDEX allowed)
    let can_move = |c: &UOp| {
        c.op() != Ops::CONST
            && c.ranges().iter().all(|r| idx_ranges.contains(r))
            && c.backward_slice_with_self()
                .iter()
                .filter(|u| u.op() == Ops::INDEX)
                .all(|u| idx_index.contains(u))
    };
    let candidates: Vec<UOp> = where_clauses
        .iter()
        .filter(|c| !in_load.contains(c))
        .cloned()
        .collect();
    let (moved, keep) = partition(&candidates, can_move);
    if keep.len() == where_clauses.len() {
        return None;
    }
    let idx = buf.index(std::slice::from_ref(
        &idx.get_idx().valid(&load_valid.uprod(&moved)),
    ));
    let ret_idx = if or_cast.op() == Ops::CAST {
        idx.cast(or_cast.dtype())
    } else {
        idx
    };
    Some(
        UOp::konst(Const::Bool(true), None)
            .uprod(&keep)
            .where_(&ret_idx, ret_idx.const_like(Const::Int(0))),
    )
}

fn build_pm_move_where_on_load() -> PatternMatcher {
    PatternMatcher::new(vec![
        rule(
            UPat::var("cond").where_(
                UPat::var("buf")
                    .index(vec![UPat::var("idx")])
                    .or_casted(Some("or_cast")),
                0,
            ),
            |m, _| where_on_load(&m["cond"], &m["buf"], &m["idx"], &m["or_cast"]),
        ),
        rule(
            UPat::var("cond").where_(
                0,
                UPat::var("buf")
                    .index(vec![UPat::var("idx")])
                    .or_casted(Some("or_cast")),
            ),
            |m, _| {
                where_on_load(
                    &m["cond"].logical_not(),
                    &m["buf"],
                    &m["idx"],
                    &m["or_cast"],
                )
            },
        ),
    ])
}

pub fn gated_given_valid(cond: &UOp, x: &UOp, i: &UOp) -> Option<UOp> {
    // pure index math only: a LOAD in x executes even where cond is false, so its INDEX valid
    // must survive the assumption
    if x.dtype() != DType::WeakInt || x.op_in_backward_slice_with_self(OpSet::of(&[Ops::INDEX])) {
        return None;
    }
    // Skip if x contains DIV/MOD AND IMAGE mode is enabled -> image index e.g. openpilot
    if IMAGE.value() > 0
        && x.op_in_backward_slice_with_self(OpSet::of(&[
            Ops::TRUNCDIV,
            Ops::TRUNCMOD,
            Ops::DIV,
            Ops::MOD,
        ]))
    {
        return None;
    }
    Some(cond.where_(uop_given_valid(cond, x, false), i))
}

fn build_pm_simplify_valid() -> PatternMatcher {
    PatternMatcher::new(vec![
        // simplify valid
        rule(
            UPat::new(Ops::AND).dtype(DType::Bool).named("valid"),
            |m, _| simplify_valid(&m["valid"]),
        ),
        rule(invalid_gate(), |m, _| {
            gated_given_valid(&m["cond"], &m["x"], &m["i"])
        }),
    ])
}

// this is symbolic 2.0
const REMOVE_FROM_SINK_LIKE: OpSet = OpSet::of(&[Ops::NOOP, Ops::STACK, Ops::SINK, Ops::AFTER]);

fn build_pm_clean_up_group_sink() -> PatternMatcher {
    PatternMatcher::new(vec![
        // clean up SINK
        rule(UPat::new(Ops::SINK).named("root"), |m, _| {
            let root = &m["root"];
            root.src()
                .iter()
                .any(|x| REMOVE_FROM_SINK_LIKE.contains(x.op()))
                .then(|| {
                    let src: Vec<UOp> = root
                        .src()
                        .iter()
                        .flat_map(|x| {
                            if REMOVE_FROM_SINK_LIKE.contains(x.op()) {
                                x.src().to_vec()
                            } else {
                                vec![x.clone()]
                            }
                        })
                        .collect();
                    UOp::new(root.op(), src, root.arg().clone())
                })
        }),
    ])
}

fn build_sym() -> PatternMatcher {
    let index = || UPat::new(Ops::INDEX).named("index");
    let rules = vec![
        // ** pow **
        rule(UPat::new(Ops::POW).named("p"), |m, _| {
            let p = &m["p"];
            if dtypes::is_int(p.dtype()) {
                xpow_int(&p.src()[0], &p.src()[1], p.dtype())
            } else {
                Some(xpow(&p.src()[0], &p.src()[1]))
            }
        }),
        // ** load/store folding **
        rule(index().store(vec![index().load(vec![])]), |m, _| {
            noop().after(std::slice::from_ref(&m["index"]))
        }),
        rule(
            index().store(vec![
                UPat::var("gate").where_(UPat::var("alt"), index().load(vec![])),
            ]),
            |m, _| {
                let (index, gate, alt) = (&m["index"], &m["gate"], &m["alt"]);
                index.src()[0]
                    .index(std::slice::from_ref(&index.src()[1].valid(gate)))
                    .store(alt, None)
            },
        ),
        rule(
            index().store(vec![
                UPat::var("gate").where_(index().load(vec![]), UPat::var("alt")),
            ]),
            |m, _| {
                let (index, gate, alt) = (&m["index"], &m["gate"], &m["alt"]);
                index.src()[0]
                    .index(std::slice::from_ref(
                        &index.src()[1].valid(&gate.logical_not()),
                    ))
                    .store(alt, None)
            },
        ),
        // fold gated LOAD/STORE
        rule(
            UPat::new(Ops::STORE)
                .src(vec![UPat::any_uop(), invalid_pat()])
                .named("x"),
            |m, _| noop().after(m["x"].src()),
        ),
        // store of where with invalid -> gated store
        rule(
            UPat::new(Ops::STORE).src(vec![
                index(),
                UPat::var("cond").where_(UPat::var("val"), invalid_pat()),
            ]),
            |m, _| {
                let (index, cond, val) = (&m["index"], &m["cond"], &m["val"]);
                index.src()[0]
                    .index(std::slice::from_ref(&index.src()[1].valid(cond)))
                    .store(val, None)
            },
        ),
        // x*/(1+x) -> 1-1/(1+x)
        rule(
            UPat::var("x").mul(UPat::var("x").add_rev(1).reciprocal().named("d")),
            |m, _| m["d"].sub_rev(1),
        ),
        rule(
            UPat::var("x").mul(
                UPat::var("x")
                    .add_rev(1)
                    .reciprocal()
                    .named("d")
                    .mul(UPat::var("y")),
            ),
            |m, _| m["y"].mul(m["d"].sub_rev(1)),
        ),
        rule(
            UPat::var("x").mul(
                UPat::var("x")
                    .add_rev(1)
                    .reciprocal()
                    .named("d")
                    .add(UPat::var("y")),
            ),
            |m, _| m["d"].sub_rev(1).add(m["x"].mul(&m["y"])),
        ),
        // reduce mul chain, move muls after the reduce
        rule(
            UPat::new(Ops::MUL)
                .reduce(vec![], None)
                .named("r")
                .allow_any_len(),
            |m, _| reduce_mul_chain(&m["r"]),
        ),
        // ** combine terms (opinionated) **
        // (x+y)*c -> x*c+y*c. only for int, float has inf*0=nan issue
        rule(
            UPat::var_dt("x", &[DType::WeakInt])
                .add(UPat::var("y"))
                .named("a")
                .mul(UPat::cvar("c")),
            |m, _| {
                let (a, x, y, c) = (&m["a"], &m["x"], &m["y"], &m["c"]);
                [x.vmin(), x.vmax(), y.vmin(), y.vmax()]
                    .iter()
                    .all(|v| fits(a, v.py_mul(c.vmin())))
                    .then(|| x.mul(c).add(y.mul(c)))
            },
        ),
    ];
    symbolic()
        .plus(&pm_simplify_valid())
        .plus(&PatternMatcher::new(rules))
        .plus(&pm_clean_up_group_sink())
}

thread_local! {
    static PM_DATA_INVALID: PatternMatcher = build_pm_data_invalid();
    static PM_REMOVE_INVALID: PatternMatcher = build_pm_remove_invalid();
    static SYMBOLIC_SIMPLE: PatternMatcher = build_symbolic_simple();
    static COMMUTATIVE: PatternMatcher = build_commutative();
    static SYMBOLIC: PatternMatcher = build_symbolic();
    static PM_KEEP_RANGE: PatternMatcher = build_pm_keep_range();
    static KEEP_RANGE_SUBSTITUTE: PatternMatcher = pm_keep_range().plus(&substitute_pm());
    static PM_DROP_AND_CLAUSES: PatternMatcher =
        PatternMatcher::new(vec![rule(invalid_gate(), |m, _| drop_and_clauses(&m["cond"], &m["x"], &m["i"]))]);
    static PM_MOVE_WHERE_ON_LOAD: PatternMatcher = build_pm_move_where_on_load();
    static PM_SIMPLIFY_VALID: PatternMatcher = build_pm_simplify_valid();
    static PM_CLEAN_UP_GROUP_SINK: PatternMatcher = build_pm_clean_up_group_sink();
    static SYM: PatternMatcher = build_sym();
}

/// `pm_data_invalid`
pub fn pm_data_invalid() -> PatternMatcher {
    PM_DATA_INVALID.with(|p| p.clone())
}
/// `pm_remove_invalid`
pub fn pm_remove_invalid() -> PatternMatcher {
    PM_REMOVE_INVALID.with(|p| p.clone())
}
/// `symbolic_simple`
pub fn symbolic_simple() -> PatternMatcher {
    SYMBOLIC_SIMPLE.with(|p| p.clone())
}
/// `commutative`
pub fn commutative() -> PatternMatcher {
    COMMUTATIVE.with(|p| p.clone())
}
/// `symbolic`
pub fn symbolic() -> PatternMatcher {
    SYMBOLIC.with(|p| p.clone())
}
/// `pm_keep_range`
pub fn pm_keep_range() -> PatternMatcher {
    PM_KEEP_RANGE.with(|p| p.clone())
}
/// `pm_drop_and_clauses`
pub fn pm_drop_and_clauses() -> PatternMatcher {
    PM_DROP_AND_CLAUSES.with(|p| p.clone())
}
/// `pm_move_where_on_load`
pub fn pm_move_where_on_load() -> PatternMatcher {
    PM_MOVE_WHERE_ON_LOAD.with(|p| p.clone())
}
/// `pm_simplify_valid`
pub fn pm_simplify_valid() -> PatternMatcher {
    PM_SIMPLIFY_VALID.with(|p| p.clone())
}
/// `pm_clean_up_group_sink`
pub fn pm_clean_up_group_sink() -> PatternMatcher {
    PM_CLEAN_UP_GROUP_SINK.with(|p| p.clone())
}
/// `sym`
pub fn sym() -> PatternMatcher {
    SYM.with(|p| p.clone())
}
