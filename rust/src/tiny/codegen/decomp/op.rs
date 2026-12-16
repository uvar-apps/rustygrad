//! Port of `tinygrad/codegen/decomp/op.py` at `cdabdcba`: integer division, threefry and the
//! decomposition patterns a renderer's ops call for.

use std::cmp::Ordering;

use super::super::super::dtype::{Const, DType, dtypes};
use super::super::super::mixin::dtype::DTypeMixin;
use super::super::super::mixin::elementwise::ElementwiseMixin;
use super::super::super::renderer::Renderer;
use super::super::super::uop::Ops;
use super::super::super::uop::ops::{Arg, UOp};
use super::super::super::uop::pattern::{PatternMatcher, UPat, rule};

// *** integer division ***

/// `magicgu(vmax, d)`: m, s such that x//d == (x*m) >> s for all 0 <= x <= vmax, d>0; adapted from
/// Hacker's Delight, Chapter 10. Exact in u128, which holds every case up to s = 127.
pub fn magicgu(vmax: i128, d: i128) -> (i128, u32) {
    let (vmax, d) = (vmax as u128, d as u128);
    let nc = (vmax + 1) / d * d - 1;
    let nbits = 128 - vmax.leading_zeros();
    for s in 0..=2 * nbits {
        assert!(s < 128, "not ported yet: magicgu past 2**127");
        let p = 1u128 << s;
        let r = d - 1 - (p - 1) % d;
        if nc.checked_mul(r).is_none_or(|v| p > v) {
            let m = (p + r) / d;
            return (m as i128, s);
        }
    }
    panic!("AssertionError: magicgu")
}

fn ceq(a: Const, b: Const) -> bool {
    a.py_cmp(b) == Some(Ordering::Equal)
}

/// `fast_idiv(ren, x, d, dont_cast)`
pub fn fast_idiv(ren: &Renderer, x: &UOp, d: i128, dont_cast: bool) -> Option<UOp> {
    if d <= 0 || x.vmin().py_lt(Const::Int(0)) {
        return None;
    }
    let dmax = x.dtype().max_value();
    let vmax = if dmax.py_lt(x.vmax()) { dmax } else { x.vmax() };
    if vmax.py_lt(Const::Int(d)) {
        return Some(x.const_like(Const::Int(0)));
    }
    let vmax = vmax.as_int();
    let (m, s) = magicgu(vmax, d);
    let fits = |max: Const| {
        m.checked_mul(vmax)
            .is_some_and(|v| !max.py_lt(Const::Int(v)))
    };
    if fits(dmax) {
        return Some(x.mul(m).rshift(s as i128));
    }
    // before we try casting to a larger dtype (slow), we see if there are powers of two in d we can shift to make x smaller
    let k = d.trailing_zeros() as i128;
    if k > 0
        && let Some(ret) = fast_idiv(ren, &x.rshift(k), d >> k, true)
    {
        return Some(ret);
    }
    if dont_cast {
        return None;
    }
    // the next integer width that holds x*m
    use DType::*;
    let next = match x.dtype() {
        I8 => Some(I16),
        I16 => Some(I32),
        I32 => Some(I64),
        I64 => Some(U64),
        U8 => Some(U16),
        U16 => Some(U32),
        U32 => Some(U64),
        _ => None,
    };
    if let Some(nd) = next
        && ren.supported_dtypes().contains(&nd)
        && fits(nd.max_value())
    {
        return Some(x.cast(nd).mul(m).rshift(s as i128).cast(x.dtype()));
    }
    None
}

// ***** threefry *****

/// `threefry2x32(x, key)`
pub fn threefry2x32(x: &UOp, key: &UOp) -> UOp {
    // split x and key from uint64 to two uint32
    let (x0, x1) = (x.cast(DType::U32), x.rshift(32).cast(DType::U32));
    let (key0, key1) = (key.cast(DType::U32), key.rshift(32).cast(DType::U32));

    let rotations = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let ks = [
        key1.clone(),
        key0.bitwise_xor(&key1).bitwise_xor(0x1BD11BDA),
        key0.clone(),
    ];
    let mut xr = [x0.add(&ks[2]), x1.add(&ks[0])];
    for i in 0..5 {
        for r in rotations[i % 2] {
            let x0 = xr[0].add(&xr[1]);
            xr = [
                x0.clone(),
                x0.bitwise_xor(xr[1].lshift(r).add(xr[1].rshift(32 - r))),
            ];
        }
        xr = [
            xr[0].add(&ks[i % 3]),
            xr[1].add(&ks[(i + 1) % 3]).add(i as i128 + 1),
        ];
    }
    xr[1]
        .cast(DType::U64)
        .lshift(32)
        .bitwise_or(xr[0].cast(DType::U64))
}

// ***** decomposition patterns *****

/// Python `x >= 0` and `x <= 0` of a bound.
fn ge0(x: Const) -> bool {
    matches!(
        x.py_cmp(Const::Int(0)),
        Some(Ordering::Greater | Ordering::Equal)
    )
}
fn le0(x: Const) -> bool {
    matches!(
        x.py_cmp(Const::Int(0)),
        Some(Ordering::Less | Ordering::Equal)
    )
}
fn same_sign(a: &UOp, b: &UOp) -> bool {
    (ge0(a.vmin()) && ge0(b.vmin())) || (le0(a.vmax()) && le0(b.vmax()))
}

fn floordiv_to_idiv(a: &UOp, b: &UOp) -> UOp {
    if same_sign(a, b) {
        return a.alu(Ops::TRUNCDIV, std::slice::from_ref(b));
    }
    a.alu(Ops::TRUNCDIV, std::slice::from_ref(b)).sub(
        a.alu(Ops::TRUNCMOD, std::slice::from_ref(b))
            .ne_(0)
            .bitwise_and(a.lt(0).ne_(b.lt(0))),
    )
}

fn floormod_to_mod(a: &UOp, b: &UOp) -> UOp {
    if same_sign(a, b) {
        return a.alu(Ops::TRUNCMOD, std::slice::from_ref(b));
    }
    let r = a.alu(Ops::TRUNCMOD, std::slice::from_ref(b));
    // use where instead of mul to avoid being fused into MULACC (which int64 long-decomp doesn't handle)
    r.add(
        r.ne_(0)
            .bitwise_and(a.lt(0).ne_(b.lt(0)))
            .where_(b, b.const_like(Const::Int(0))),
    )
}

/// `powers_of_two.get(v, 0)`: log2 of an int power of two below 2**64, else 0.
fn pow2(c: Const) -> i128 {
    match c {
        Const::Int(v) if v > 0 && v < (1i128 << 64) && v & (v - 1) == 0 => {
            v.trailing_zeros() as i128
        }
        Const::Bool(true) => 0,
        Const::Float(f)
            if f > 0.0
                && f.fract() == 0.0
                && f < 18446744073709551616.0
                && (f as u128).is_power_of_two() =>
        {
            (f as u128).trailing_zeros() as i128
        }
        _ => 0,
    }
}
/// `v in powers_of_two`
fn is_pow2(c: Const) -> bool {
    match c {
        Const::Int(v) => v > 0 && v < (1i128 << 64) && v & (v - 1) == 0,
        Const::Bool(b) => b,
        Const::Float(f) => {
            f > 0.0
                && f.fract() == 0.0
                && f < 18446744073709551616.0
                && (f as u128).is_power_of_two()
        }
        _ => false,
    }
}

/// `get_simplifying_rewrite_patterns(ops)`: these are rewrites that make things simpler
pub fn get_simplifying_rewrite_patterns(ops: &[Ops]) -> PatternMatcher {
    let mut pat = vec![];
    // DIV by 2**y -> x >> y (an arithmetic shift is exactly floor division for any sign); fires before floordiv_to_idiv
    if ops.contains(&Ops::SHR) {
        pat.push(rule(
            UPat::var_dt("x", &dtypes::INTS).floordiv(UPat::cvar("c")),
            |m, _| {
                let v = pow2(m["c"].val());
                (v != 0).then(|| m["x"].rshift(v))
            },
        ));
    }
    pat.push(rule(UPat::var("a").floordiv(UPat::var("b")), |m, _| {
        floordiv_to_idiv(&m["a"], &m["b"])
    }));
    // MOD by 2**y -> x & (2**y-1) (correct floor mod for any sign in two's complement); fires before floormod_to_mod
    if ops.contains(&Ops::AND) {
        pat.push(rule(
            UPat::var_dt("x", &dtypes::INTS).mod_(UPat::cvar("c")),
            |m, _| {
                let c = m["c"].val();
                is_pow2(c).then(|| m["x"].bitwise_and(c.as_int() - 1))
            },
        ));
    }
    pat.push(rule(UPat::var("a").mod_(UPat::var("b")), |m, _| {
        floormod_to_mod(&m["a"], &m["b"])
    }));
    // no real hardware supports THREEFRY, but NullRenderer does
    if !ops.contains(&Ops::THREEFRY) {
        pat.push(rule(
            UPat::new(Ops::THREEFRY).src(vec![UPat::var("x"), UPat::var("key")]),
            |m, _| threefry2x32(&m["x"], &m["key"]),
        ));
    }
    PatternMatcher::new(pat)
}

/// `get_late_rewrite_patterns(ops, disable_fast_idiv)` (ctx: the [`Renderer`])
pub fn get_late_rewrite_patterns(ops: &[Ops], disable_fast_idiv: bool) -> PatternMatcher {
    let mut pat = vec![];
    // MAX can be rewritten as CMPLT + WHERE (max function is annoying on many cstyle backends). late: WHERE loses the bound MAX carries
    if !ops.contains(&Ops::MAX) && ops.contains(&Ops::CMPLT) {
        pat.push(rule(UPat::new(Ops::MAX).named("m"), |m, _| {
            let s = m["m"].src();
            s[0].lt(&s[1]).where_(&s[1], &s[0])
        }));
    }
    if ops.contains(&Ops::OR) {
        pat.push(rule(
            UPat::var_dt("x", &[DType::Bool])
                .logical_not()
                .bitwise_and(UPat::var_dt("y", &[DType::Bool]).logical_not()),
            |m, _| m["x"].bitwise_or(&m["y"]).logical_not(),
        ));
    }
    // rewrite MUL/TRUNCDIV to SHL+SHR: x*(2**y) -> shl(x,y) and x//(2**y) -> shr(x,y)
    if ops.contains(&Ops::SHL) {
        pat.push(rule(
            UPat::var_dt("x", &dtypes::INTS).mul(UPat::cvar("c")),
            |m, _| {
                let v = pow2(m["c"].val());
                (v != 0).then(|| m["x"].lshift(v))
            },
        ));
    }
    if ops.contains(&Ops::SHR) {
        // uint TRUNCDIV by 2**v -> x >> v (DIV is lowered to TRUNCDIV by the rule above before reaching here)
        pat.push(rule(
            UPat::new(Ops::TRUNCDIV).src(vec![UPat::var_dt("x", &dtypes::UINTS), UPat::cvar("c")]),
            |m, _| {
                let v = pow2(m["c"].val());
                (v != 0).then(|| m["x"].rshift(v))
            },
        ));
        // signed TRUNCDIV by 2**v -> (x + (x<0 ? c-1 : 0)) >> v
        pat.push(rule(
            UPat::new(Ops::TRUNCDIV).src(vec![UPat::var_dt("x", &dtypes::INTS), UPat::cvar("c")]),
            |m, _| {
                let (x, c) = (&m["x"], &m["c"]);
                let v = pow2(c.val());
                if v == 0 {
                    return None;
                }
                let l = x.lt(0);
                let l = if ceq(l.vmin(), l.vmax()) {
                    l.const_like(l.vmin())
                } else {
                    l
                };
                Some(x.add(l.where_(c.sub(1), 0)).rshift(v))
            },
        ));
        if !disable_fast_idiv {
            // fast_idiv handles non-pow2 divisors on non-negative inputs
            pat.push(rule(
                UPat::new(Ops::TRUNCDIV)
                    .src(vec![UPat::var_dt("x", &dtypes::INTS), UPat::cvar("d")]),
                |m, ctx| {
                    let ren = ctx.downcast_ref::<Renderer>().expect("a Renderer ctx");
                    fast_idiv(ren, &m["x"], m["d"].val().as_int(), false)
                },
            ));
            // rewrite raw TRUNCMOD -> x - d*fast_idiv(x,d), only when fast_idiv can actually divide;
            // avoids disturbing floormod_to_mod's general-path output (which uses Ops.TRUNCMOD as an implementation detail)
            pat.push(rule(
                UPat::new(Ops::TRUNCMOD)
                    .src(vec![UPat::var_dt("x", &dtypes::INTS), UPat::cvar("d")]),
                |m, ctx| {
                    let ren = ctx.downcast_ref::<Renderer>().expect("a Renderer ctx");
                    let (x, d) = (&m["x"], &m["d"]);
                    fast_idiv(ren, x, d.val().as_int(), false).map(|q| x.sub(d.mul(&q)))
                },
            ));
        }
    }
    if ops.contains(&Ops::NEG) {
        pat.push(rule(UPat::var("x").mul(UPat::cvar("c")), |m, _| {
            let (x, c) = (&m["x"], &m["c"]);
            ceq(c.val(), x.dtype().konst(Const::Int(-1))).then(|| x.alu(Ops::NEG, &[]))
        }));
        if ops.contains(&Ops::SUB) {
            pat.push(rule(
                UPat::var("x").add(UPat::var("y").f(Ops::NEG)),
                |m, _| m["x"].alu(Ops::SUB, &[m["y"].clone()]),
            ));
        }
    }
    if ops.contains(&Ops::CMPLT) {
        // These are late rewrites because simplex expects equalities to be a certain format
        pat.push(rule(
            UPat::var_dt("x", &dtypes::INTS)
                .lt(UPat::cvar("c"))
                .logical_not(),
            |m, _| {
                let (x, c) = (&m["x"], &m["c"]);
                (!ceq(c.val(), x.dtype().min_value())).then(|| c.sub(1).lt(x))
            },
        ));
        pat.push(rule(
            UPat::cvar("c")
                .lt(UPat::var_dt("x", &dtypes::INTS))
                .logical_not(),
            |m, _| {
                let (x, c) = (&m["x"], &m["c"]);
                (!ceq(c.val(), x.dtype().max_value())).then(|| x.lt(c.add(1)))
            },
        ));
        // (c-1)<x & x<(c+1) -> x==c
        pat.push(rule(
            UPat::cvar("c1")
                .lt(UPat::var_dt("x", &dtypes::INTS))
                .bitwise_and(UPat::var_dt("x", &dtypes::INTS).lt(UPat::cvar("c2"))),
            |m, _| {
                let (x, c1, c2) = (&m["x"], &m["c1"], &m["c2"]);
                (c1.val().as_int() + 1 == c2.val().as_int() - 1).then(|| x.eq_(c1.add(1)))
            },
        ));
    }
    if ops.contains(&Ops::CMPNE) {
        pat.push(rule(
            UPat::var("x").eq_(UPat::var("y")).logical_not(),
            |m, _| m["x"].alu(Ops::CMPNE, &[m["y"].clone()]),
        ));
    }
    if ops.contains(&Ops::MULACC) {
        pat.push(rule(
            UPat::var("a").mul(UPat::var("b")).add(UPat::var("c")),
            |m, _| m["a"].alu(Ops::MULACC, &[m["b"].clone(), m["c"].clone()]),
        ));
        // also fuse (x << n) + c → MULACC(x, 2^n, c) since MUL→SHL may run first
        if ops.contains(&Ops::SHL) {
            pat.push(rule(
                UPat::var("x").lshift(UPat::cvar("n")).add(UPat::var("c")),
                |m, _| {
                    let (x, n, c) = (&m["x"], &m["n"], &m["c"]);
                    x.alu(
                        Ops::MULACC,
                        &[
                            x.const_like(Const::Int(1i128 << n.val().as_int())),
                            c.clone(),
                        ],
                    )
                },
            ));
        }
    }
    // some backends emit FDIV for RECIP, in that case: a*(1/b) -> a/b
    if ops.contains(&Ops::FDIV) {
        pat.push(rule(UPat::var("x").reciprocal(), |m, _| {
            UOp::konst(Const::Float(1.0), None).alu(Ops::FDIV, &[m["x"].clone()])
        }));
        pat.push(rule(
            UPat::var("a").mul(
                UPat::new(Ops::FDIV)
                    .dtypes(&dtypes::FLOATS)
                    .src(vec![UPat::konst(Arg::int(1), None), UPat::var("b")]),
            ),
            |m, _| m["a"].alu(Ops::FDIV, &[m["b"].clone()]),
        ));
    }
    PatternMatcher::new(pat)
}
