//! Port of `tinygrad/codegen/decomp/transcendental.py` at `cdabdcba`: SLEEF-style polynomial
//! `xexp2`, `xlog2` and `xsin` for renderers without those ops, and `xpow` and `xpow_int`.

// The constants are tinygrad's literals digit for digit, so this file reads against transcendental.py. Each parses to
// the double Python's does, which is the one the shorter literal or the `std::f64::consts` value would give.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

use std::f64::consts::PI;

use super::super::super::dtype::{Const, DType, dtypes};
use super::super::super::mixin::dtype::DTypeMixin;
use super::super::super::mixin::elementwise::ElementwiseMixin;
use super::super::super::mixin::poly_n;
use super::super::super::uop::ops::UOp;

/// `TRANSCENDENTAL_DTYPES`
pub const TRANSCENDENTAL_DTYPES: [DType; 3] = [DType::F16, DType::F32, DType::F64];

/// `_lazy_map_numbers(x, inf, _inf, nan, ratio)`: inf to inf, -inf to _inf, nan to nan, else ratio
fn lazy_map_numbers(x: &UOp, inf: &UOp, ninf: &UOp, nan: &UOp, ratio: &UOp) -> UOp {
    x.ne_(f64::INFINITY).where_(
        x.ne_(x)
            .where_(nan, x.ne_(f64::NEG_INFINITY).where_(ratio, ninf)),
        inf,
    )
}

// *** helper functions for bit manipulation ***
fn mantissa_bits(d: DType) -> u32 {
    dtypes::finfo(d).1
}
fn exponent_bias(d: DType) -> i128 {
    (1i128 << (dtypes::finfo(d).0 - 1)) - if dtypes::FP8_FNUZ.contains(&d) { 0 } else { 1 }
}
fn exponent_mask(d: DType) -> i128 {
    (1i128 << dtypes::finfo(d).0) - 1
}

// **** utils ****
/// `shr(x, y)` for an int `y`: `x // 2**y`
fn shr(x: &UOp, y: u32) -> UOp {
    x.floordiv(1i128 << y)
}
/// `shl(x, y)` for an int `y`: `x * 2**y`
fn shl(x: &UOp, y: u32) -> UOp {
    x.mul(1i128 << y)
}

/// `{float64: int64, float32: int32, float16: int16}[dt]`
fn int_of(dt: DType) -> DType {
    match dt {
        DType::F64 => DType::I64,
        DType::F32 => DType::I32,
        DType::F16 => DType::I16,
        d => panic!("KeyError: {d}"),
    }
}

/// `rintk(d)`: round d:float to int away from 0
fn rintk(d: &UOp) -> UOp {
    d.add(d.lt(0.0).where_(
        d.const_like(Const::Float(-0.5)),
        d.const_like(Const::Float(0.5)),
    ))
    .cast(int_of(d.dtype()))
}

/// `pow2if(q, float_dtype)`: cast(2^q, float_dtype) for an integer q in [-126, 127]
fn pow2if(q: &UOp, float_dtype: DType) -> UOp {
    let out = match q.dtype() {
        DType::I64 => DType::F64,
        DType::I32 => DType::F32,
        DType::I16 => float_dtype,
        d => panic!("KeyError: {d}"),
    };
    shl(&q.add(exponent_bias(out)), mantissa_bits(out)).bitcast(out)
}

/// `ilogb2k(d)`: the integer part of log2(d), for a normalized d in [0, +inf)
fn ilogb2k(d: &UOp) -> UOp {
    assert!(TRANSCENDENTAL_DTYPES.contains(&d.dtype()));
    let dint = d.bitcast(int_of(d.dtype()));
    // -1 <= ilog2bk(d) <= 128
    shr(&dint, mantissa_bits(d.dtype()))
        .bitwise_and(exponent_mask(d.dtype()))
        .sub(exponent_bias(d.dtype()))
}

/// `ldexp3k(d, e)`: d*2^e, for e an integer in [-127, 127] cast to a float
fn ldexp3k(d: &UOp, e: &UOp) -> UOp {
    assert!(
        TRANSCENDENTAL_DTYPES.contains(&d.dtype()) && TRANSCENDENTAL_DTYPES.contains(&e.dtype())
    );
    let dtype = int_of(d.dtype());
    let m1 = d.bitcast(dtype);
    let m2 = shl(&e.cast(dtype), mantissa_bits(d.dtype()));
    m1.add(&m2).bitcast(d.dtype())
}

/// `ldexp2k(d, e)`: d*2^e, faster than ldexp3k for d > 0 and not denormal
fn ldexp2k(d: &UOp, e: &UOp) -> UOp {
    assert!(
        TRANSCENDENTAL_DTYPES.contains(&d.dtype())
            && matches!(e.dtype(), DType::I16 | DType::I32 | DType::I64)
    );
    d.mul(pow2if(&shr(e, 1), d.dtype()))
        .mul(pow2if(&e.sub(shr(e, 1)), d.dtype()))
}

/// `frexp(v)`: (mantissa, exponent), assuming v != 0
fn frexp(v: &UOp) -> (UOp, UOp) {
    assert!(TRANSCENDENTAL_DTYPES.contains(&v.dtype()));
    // m1 = masks for mantissa, m2 = masks to normalize the mantissa
    let (m1, m2, udt): (i128, i128, DType) = match v.dtype() {
        DType::F64 => (0x000FFFFFFFFFFFFF, 0x3FE0000000000000, DType::U64),
        DType::F32 => (0x807FFFFF, 0x3F000000, DType::U32),
        _ => (0x83FF, 0x3800, DType::U16),
    };
    let bits = v.bitcast(udt);
    let exponent = shr(&bits, mantissa_bits(v.dtype())).bitwise_and(exponent_mask(v.dtype()));
    // set the exponent bits to normalize the mantissa into [0.5, 1.0)
    let mantissa = bits.bitwise_and(m1).bitwise_or(m2).bitcast(v.dtype());
    let exp = exponent.sub(exponent_bias(v.dtype())).add(1);
    (mantissa, exp)
}

// *** reduction algorithms for sine ***
/// 190 bits of 2/pi for Payne-Hanek style argument reduction
const TWO_OVER_PI_F: [i128; 7] = [
    0x00000000, 0x28be60db, 0x9391054a, 0x7f09d5f4, 0x7d4d3770, 0x36d8a566, 0x4f10e410,
];

/// `payne_hanek_reduction(d)`: (r, q) with r the remainder of d modulo pi/2 rounded to nearest and q % 4
/// the quadrant, for 39800.0 <= d <= +inf
fn payne_hanek_reduction(d: &UOp) -> (UOp, UOp) {
    assert!(TRANSCENDENTAL_DTYPES.contains(&d.dtype()));
    let intermediate = if d.dtype() == DType::F16 {
        DType::F32
    } else {
        d.dtype()
    };
    let (f, e) = frexp(d);
    let ia = f.cast(intermediate).mul(4.294967296e9).cast(DType::U64);
    // extract 96 relevant bits of 2/pi based on magnitude of argument
    let i = shr(&e.cast(DType::U64), 5);
    let e = e.cast(DType::I32).bitwise_and(31);
    let offset = e.sub_rev(32);
    /// `_take(an, offset, count)`: an = two_over_pi_f[i+offset]
    fn take(i: &UOp, an: &UOp, offset: usize, count: usize) -> UOp {
        if count + offset < TWO_OVER_PI_F.len() - 1 {
            return i.ne_(count as i128).where_(
                take(i, an, offset, count + 1),
                an.const_like(Const::Int(TWO_OVER_PI_F[count + offset])),
            );
        }
        an.clone()
    }
    let shl_lazy = |x: &UOp, y: &UOp| {
        x.cast(DType::U64)
            .lshift(y.cast(DType::U64))
            .cast(DType::U32)
    };
    let shr_lazy = |x: &UOp, y: &UOp| {
        x.cast(DType::U64)
            .rshift(y.cast(DType::U64))
            .cast(DType::U32)
    };
    let zero = UOp::konst(Const::Int(0), Some(DType::U32));
    let a: Vec<UOp> = (0..4).map(|n| take(&i, &zero, n, 0)).collect();
    // (two_over_pi_f[Int(i) + n] << e) | (two_over_pi_f[Int(i) + n+1] >> (nbits - e)), with e >= 1 for d >= 1.0
    let hi = shl_lazy(&a[0], &e).bitwise_or(shr_lazy(&a[1], &offset));
    let mi = shl_lazy(&a[1], &e).bitwise_or(shr_lazy(&a[2], &offset));
    let lo = shl_lazy(&a[2], &e).bitwise_or(shr_lazy(&a[3], &offset));
    let hp_mul = |x: &UOp, y: &UOp| x.cast(DType::U64).mul(y.cast(DType::U64));
    // compute x * 2/pi
    let p = shl(&hp_mul(&ia, &hi), 32)
        .add(hp_mul(&ia, &mi))
        .add(shr(&hp_mul(&ia, &lo), 32));
    // round quotient to nearest
    let q = shr(&p, 62).cast(DType::I32);
    let p = p.bitwise_and(0x3fffffffffffffffi128);
    let r = p
        .cast(intermediate)
        .mul(3.4061215800865545e-19)
        .cast(d.dtype());
    // if fraction >= 0.5, r -= pi/2, q += 1
    (
        f.lt(0.5).where_(&r, r.sub(PI / 2.0)),
        f.lt(0.5).where_(&q, q.add(1)),
    )
}

/// `cody_waite_reduction(d)`: as `payne_hanek_reduction`, for 0 <= abs(d) <= 39800.0
fn cody_waite_reduction(d: &UOp) -> (UOp, UOp) {
    fn reduce_d(x: &UOp, q: &UOp, qdh: &UOp) -> UOp {
        if x.dtype() == DType::F64 {
            // https://github.com/shibatch/sleef/blob/f6d8a841fbfddd26ce712834d4da220cd76048fb/src/common/misc.h#L77
            let (pa, pb, pc, pd) = (
                3.1415926218032836914,
                3.1786509424591713469e-08,
                1.2246467864107188502e-16,
                1.2736634327021899816e-24,
            );
            let d = qdh.mul(-pa).add(x);
            let d = q.mul(-pa).add(&d);
            let d = qdh.mul(-pb).add(&d);
            let d = q.mul(-pb).add(&d);
            let d = qdh.mul(-pc).add(&d);
            let d = q.mul(-pc).add(&d);
            qdh.add(q).mul(-pd).add(&d)
        } else if x.dtype() == DType::F16 {
            // [FIXME] (tinygrad's) when reducing `d`, FP16 needs FP32 precision to achieve 1.0 ULP precision.
            reduce_d(&x.cast(DType::F32), &q.cast(DType::F32), qdh).cast(DType::F16)
        } else {
            let d = q.mul(-3.1414794921875).add(x);
            let d = q.mul(-0.00011315941810607910156).add(&d);
            let d = q.mul(-1.9841872589410058936e-09).add(&d);
            q.mul(-1.2154201256553420762e-10).add(&d)
        }
    }
    let m_1_pi = 0.318309886183790671537767526745028724;
    let qdh = d
        .mul(m_1_pi / 2f64.powi(24))
        .cast(DType::I64)
        .cast(d.dtype())
        .mul(2f64.powi(24));
    let quadrant = if d.dtype() == DType::F64 {
        rintk(&d.mul(m_1_pi).sub(&qdh))
    } else {
        rintk(&d.mul(m_1_pi))
    };
    (
        reduce_d(d, &quadrant.cast(d.dtype()), &qdh),
        quadrant.cast(DType::I32),
    )
}

// *** approximate sine on small angle. ***
fn trig_poly(d: &UOp, coeff32: &[f64], coeff64: &[f64]) -> UOp {
    d.mul(poly_n(
        &d.mul(d),
        if d.dtype() == DType::F64 {
            coeff64
        } else {
            coeff32
        },
    ))
}
/// approximate sine on [-pi/2, pi/2]
fn sin_poly(d: &UOp) -> UOp {
    trig_poly(
        d,
        &[
            2.6083159809786593541503e-06,
            -0.0001981069071916863322258,
            0.00833307858556509017944336,
            -0.166666597127914428710938,
            1.0,
        ],
        &[
            -7.97255955009037868891952e-18,
            2.81009972710863200091251e-15,
            -7.64712219118158833288484e-13,
            1.60590430605664501629054e-10,
            -2.50521083763502045810755e-08,
            2.75573192239198747630416e-06,
            -0.000198412698412696162806809,
            0.00833333333333332974823815,
            -0.166666666666666657414808,
            1.0,
        ],
    )
}

fn ifand(q: &UOp, n: i128) -> UOp {
    q.bitwise_and(n).ne_(0)
}

fn sin_poly_small(d: &UOp, q: &UOp) -> UOp {
    let r = sin_poly(d);
    r.mul(ifand(q, 1).where_(r.const_like(Const::Int(-1)), r.const_like(Const::Int(1))))
}

fn sin_poly_large(d: &UOp, q: &UOp) -> UOp {
    let r = sin_poly(&d.add(ifand(q, 1).where_(
        d.const_like(Const::Float(PI / 2.0)),
        d.const_like(Const::Int(0)),
    )));
    r.mul(ifand(q, 2).where_(r.const_like(Const::Int(-1)), r.const_like(Const::Int(1))))
}

// *** toplevel functions for xsin/xlog2/xexp2 ***

/// `xsin(d, fast=False, switch_over=30.0)`: a 1.0 ULP approximation of SIN
pub fn xsin(d: &UOp) -> UOp {
    let switch_over = 30.0;
    assert!(TRANSCENDENTAL_DTYPES.contains(&d.dtype()));
    // mask +-inf/nan as zero
    let z = d.const_like(Const::Float(0.0));
    let x = lazy_map_numbers(d, &z, &z, &z, d);
    // x_sign = sign(x)
    let x_sign = x.ne_(0).where_(
        x.lt(0)
            .where_(x.const_like(Const::Int(-1)), x.const_like(Const::Int(1))),
        x.const_like(Const::Int(0)),
    );
    let x_abs = x.mul(&x_sign);
    let (r, q) = payne_hanek_reduction(&x_abs);
    // Payne Hanek Reduction assumes abs(x) >= pi/4, so for smaller values, use cody_waite_reduction
    let (r_small, q_small) = cody_waite_reduction(&x_abs);
    let result = x_abs
        .lt(switch_over)
        .where_(sin_poly_small(&r_small, &q_small), sin_poly_large(&r, &q));
    // adjusts the sign for abs(x)
    let result = result.mul(&x_sign);
    // sin(Inf) = NaN, sin(-Inf) = NaN, sin(NaN) = NaN
    let nan = d.const_like(Const::Float(f64::NAN));
    lazy_map_numbers(d, &nan, &nan, &nan, &result)
}

/// `xexp2(d)`: a 1.0 ULP approximation of EXP2 (https://arxiv.org/pdf/2001.09258)
pub fn xexp2(d: &UOp) -> UOp {
    assert!(TRANSCENDENTAL_DTYPES.contains(&d.dtype()));
    // mask +=inf/nan as zero
    let z = d.const_like(Const::Float(0.0));
    let x = lazy_map_numbers(d, &z, &z, &z, d);
    let q = rintk(&x);
    // s = d - round(d)
    let s = x.sub(&q);
    // a polynomial approximation with 13 non-zero terms in the range of [-(log 2)/2,(log 2)/2]
    let u = if d.dtype() == DType::F64 {
        poly_n(
            &s,
            &[
                0.4434359082926529454e-9,
                0.7073164598085707425e-8,
                0.1017819260921760451e-6,
                0.1321543872511327615e-5,
                0.1525273353517584730e-4,
                0.1540353045101147808e-3,
                0.1333355814670499073e-2,
                0.9618129107597600536e-2,
                0.5550410866482046596e-1,
                0.2402265069591012214e+0,
                0.6931471805599452862e+0,
                0.1000000000000000000e+1,
            ],
        )
    } else {
        poly_n(
            &s,
            &[
                0.1535920892e-3,
                0.1339262701e-2,
                0.9618384764e-2,
                0.5550347269e-1,
                0.2402264476e+0,
                0.6931471825e+0,
                1.0,
            ],
        )
    };
    let u = ldexp2k(&u, &q); // u*2^q
    let (upper, lower): (i128, i128) = match d.dtype() {
        DType::F64 => (1024, -2000),
        DType::F32 => (128, -150),
        _ => (23, -22),
    };
    // replace x >= upper with +inf
    let u = d
        .ge(upper)
        .where_(d.const_like(Const::Float(f64::INFINITY)), &u);
    // replace x < lower with zero
    let u = d.lt(lower).where_(d.const_like(Const::Float(0.0)), &u);
    // exp2(NaN) = NaN
    d.ne_(d).where_(d.const_like(Const::Float(f64::NAN)), &u)
}

/// `xlog2(d)`: a 1.0 ULP approximation of LOG2 (https://arxiv.org/pdf/2001.09258 5.5)
pub fn xlog2(d: &UOp) -> UOp {
    assert!(TRANSCENDENTAL_DTYPES.contains(&d.dtype()));
    // float16 uses 2^10 for denormal scaling (2^64 overflows), float32/64 use 2^64
    let denormal_exp: i32 = if d.dtype() == DType::F16 { 10 } else { 64 };
    let flt_min = d.const_like(Const::Float(if d.dtype() == DType::F16 {
        6.1e-5
    } else {
        1e-4
    }));
    let is_denormal = d.lt(&flt_min);
    let a = is_denormal.where_(d.mul(2f64.powi(denormal_exp)), d);

    let e = ilogb2k(&a.mul(1.0 / 0.75)).cast(a.dtype());
    let m = ldexp3k(&a, &e.neg());
    let e = is_denormal.where_(e.sub(denormal_exp as i128), &e);

    let x = m.sub(1.0).div(m.add(1.0));
    let x2 = x.mul(&x);
    let r = if d.dtype() == DType::F64 {
        let t = poly_n(
            &x2,
            &[
                0.2211941750456081490e+0,
                0.2200768693152277689e+0,
                0.2623708057488514656e+0,
                0.3205977477944495502e+0,
                0.4121985945485324709e+0,
                0.5770780162997058982e+0,
                0.96179669392608091449,
            ],
        );
        t.mul(x.mul(&x2)).add(&e).add(x.mul(2.885390081777926774))
    } else {
        let t = poly_n(&x2, &[0.4374550283e+0, 0.5764790177e+0, 0.9618012905120]);
        // s_lo term (x*3.27e-08) only for float32 - underflows in float16
        let r = t.mul(x.mul(&x2)).add(&e).add(x.mul(2.8853900432586669922));
        if d.dtype() == DType::F32 {
            r.add(x.mul(3.2734474483568488616e-08))
        } else {
            r.add(0)
        }
    };
    // log2(Inf) = Inf
    let r = d
        .ne_(f64::INFINITY)
        .where_(&r, r.const_like(Const::Float(f64::INFINITY)));
    // log2(0) = -Inf (handle both +0.0 and -0.0)
    let r = d
        .ne_(0.0)
        .where_(&r, r.const_like(Const::Float(f64::NEG_INFINITY)));
    // log2(x) = NaN for x < 0
    let r = d.lt(-0.0).where_(r.const_like(Const::Float(f64::NAN)), &r);
    // log2(-0.0) = -Inf. In certain devices like PTX, x == -0.0 won't be true. so making reciprocal.
    let r = d
        .reciprocal()
        .ne_(f64::NEG_INFINITY)
        .where_(&r, r.const_like(Const::Float(f64::NEG_INFINITY)));
    // check NaN last: comparisons of its reciprocal are not reliable on every backend
    d.ne_(d).where_(r.const_like(Const::Float(f64::NAN)), &r)
}

/// `xpow(base, exponent)`
pub fn xpow(base: &UOp, exponent: &UOp) -> UOp {
    // start with b ** e = exp2(e * log2(b))
    let ret = base
        .lt(0)
        .where_(base.neg(), base)
        .log2()
        .mul(exponent)
        .exp2();
    // negative base: nan for non-integer exponent, negate for odd integer exponent. -inf is never
    // nan, it stays |base| ** exponent
    let non_int = exponent.ne_(exponent.cast(DType::I32).cast(exponent.dtype()));
    let is_odd = exponent
        .lt(0)
        .where_(exponent.neg(), exponent)
        .cast(DType::I32)
        .mod_(2)
        .cast(DType::Bool);
    let neg_base = non_int.where_(
        base.ne_(f64::NEG_INFINITY)
            .where_(ret.const_like(Const::Float(f64::NAN)), &ret),
        is_odd.where_(ret.neg(), &ret),
    );
    // x ** 0 = 1, including 0 ** 0 and inf ** 0
    exponent.eq_(0).where_(
        ret.const_like(Const::Int(1)),
        base.lt(0).where_(&neg_base, &ret),
    )
}

/// `xpow_int(base, exponent, dt)`
pub fn xpow_int(base: &UOp, exponent: &UOp, dt: DType) -> Option<UOp> {
    if !dtypes::INTS.contains(&dt) {
        return None;
    }
    // square and multiply over the exponent bits in unsigned, masking so products wrap instead of growing
    let udt = if dtypes::is_unsigned(dt) {
        dt
    } else {
        dtypes::UINTS[dtypes::SINTS.iter().position(|&d| d == dt).unwrap()]
    };
    let b = base.cast(dt).bitcast(udt);
    let (mut ret, mut sq) = (b.const_like(Const::Int(1)), b.clone());
    let edt = exponent.dtype();
    let (lo, hi) = if dtypes::INTS.contains(&edt) && exponent.overflows(edt) {
        (edt.min_value(), edt.max_value())
    } else {
        (exponent.vmin(), exponent.vmax())
    };
    // int(max(hi, 0)).bit_length()
    let hi_int = if Const::Int(0).py_lt(hi) {
        hi.as_int()
    } else {
        0
    };
    let nbits = 128 - hi_int.leading_zeros();
    for i in 0..nbits {
        ret = exponent
            .rshift(i as i128)
            .bitwise_and(1)
            .ne_(0)
            .where_(ret.mul(&sq).bitwise_and(udt.max_value()), &ret);
        if i + 1 < nbits {
            sq = sq.mul(&sq).bitwise_and(udt.max_value());
        }
    }
    let ret = ret.bitcast(dt);
    if Const::Int(0).py_le(lo) {
        return Some(ret);
    }
    // negative exponent truncates to 0, except for 1 and -1
    let one = ret.const_like(Const::Int(1));
    let sb = b.bitcast(dt);
    let neg = sb.eq_(-1).where_(
        exponent.bitwise_and(1).ne_(0).where_(one.neg(), &one),
        sb.eq_(1).where_(&one, 0),
    );
    Some(exponent.lt(0).where_(&neg, &ret))
}

/// `get_transcendental_patterns(ops, force_transcendental)`: EXP2, LOG2 and SIN as polynomials, and
/// SQRT as `xpow`, where the renderer lacks them.
pub fn get_transcendental_patterns(
    ops: &[super::super::super::uop::Ops],
    force_transcendental: bool,
) -> super::super::super::uop::pattern::PatternMatcher {
    use super::super::super::uop::Ops;
    use super::super::super::uop::pattern::{PatternMatcher, UPat, rule};
    let mut pat = vec![];
    let others: Vec<DType> = dtypes::FLOATS
        .iter()
        .copied()
        .filter(|d| !TRANSCENDENTAL_DTYPES.contains(d))
        .collect();
    for (op, f) in [
        (Ops::EXP2, xexp2 as fn(&UOp) -> UOp),
        (Ops::LOG2, xlog2),
        (Ops::SIN, xsin),
    ] {
        if !ops.contains(&op) || force_transcendental {
            pat.push(rule(
                UPat::new(op)
                    .dtypes(&TRANSCENDENTAL_DTYPES)
                    .src(vec![UPat::var("d")]),
                move |m, _| Some(f(&m["d"])),
            ));
            pat.push(rule(
                UPat::new(op)
                    .dtypes(&others)
                    .src(vec![UPat::var("d")])
                    .named("x"),
                |m, _| {
                    let (x, d) = (&m["x"], &m["d"]);
                    Some(d.cast(DType::F32).alu(x.op(), &[]).cast(x.dtype()))
                },
            ));
        }
    }
    // rewrite SQRT to xpow 0.5
    if !ops.contains(&Ops::SQRT) || force_transcendental {
        pat.push(rule(
            UPat::new(Ops::SQRT).src_repeat(UPat::var("d")),
            |m, _| {
                let d = &m["d"];
                xpow(d, &d.const_like(Const::Float(0.5)))
            },
        ));
    }
    PatternMatcher::new(pat)
}
