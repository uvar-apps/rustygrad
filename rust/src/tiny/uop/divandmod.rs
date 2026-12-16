//! Port of `tinygrad/uop/divandmod.py` at `cdabdcba`: folding DIV and MOD of index expressions.

use super::super::dtype::{Const, DType};
use super::super::helpers::{floordiv, floormod, py_int_set_order};
use super::super::mixin::Operand;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::Ops;
use super::ops::UOp;
use super::pattern::{PatternMatcher, UPat, rule};

/// Python's `sum(items)`: `0 + items[0] + items[1] ...`, the int 0 when there are none.
pub fn py_sum(items: &[UOp]) -> Operand<UOp> {
    match items.split_first() {
        None => Operand::C(Const::Int(0)),
        Some((first, rest)) => Operand::T(rest.iter().fold(first.add_rev(0), |acc, u| acc.add(u))),
    }
}

/// `a + b` where `a` is a Python sum (an int or a UOp) and `b` is a UOp.
pub fn py_add_uop(a: Operand<UOp>, b: &UOp) -> UOp {
    match a {
        Operand::C(c) => b.add_rev(c),
        Operand::T(t) => t.add(b),
    }
}

/// Python's `prod(items)`: `1 * items[0] * items[1] ...`.
pub fn py_prod(items: &[UOp]) -> Operand<UOp> {
    match items.split_first() {
        None => Operand::C(Const::Int(1)),
        Some((first, rest)) => Operand::T(rest.iter().fold(first.mul_rev(1), |acc, u| acc.mul(u))),
    }
}

fn int(c: Const) -> i128 {
    c.as_int()
}

/// `math.gcd(*xs)`
fn math_gcd(xs: &[i128]) -> i128 {
    xs.iter().fold(0i128, |a, &b| {
        let (mut a, mut b) = (a.abs(), b.abs());
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    })
}

/// `fold_divmod_general(d)`, cached on the node (`functools.cache` in tinygrad).
pub fn fold_divmod_general(d: &UOp) -> Option<UOp> {
    (*d.cached("fold_divmod_general", fold_divmod_general_uncached)).clone()
}

fn fold_divmod_general_uncached(d: &UOp) -> Option<UOp> {
    let (x, y) = (&d.src()[0], &d.src()[1]);
    let is_div = d.op() == Ops::DIV;

    if y.vmin() == Const::Int(0) && y.vmax() == Const::Int(0) {
        panic!(
            "ZeroDivisionError: {} by zero trying to rewrite {:?}",
            if is_div { "Division" } else { "Mod" },
            x.alu(d.op(), std::slice::from_ref(y))
        );
    }
    // x//y is constant
    if d.op() == Ops::MOD {
        let xdiv = x.floordiv(y);
        if xdiv.vmin() == xdiv.vmax() {
            return Some(x.sub(y.mul_rev(xdiv.vmin())));
        }
    }

    // split uops for the rest of the processing
    let (x_peeled, konst) = x.pop_const(Ops::ADD);
    let konst = int(konst);
    let uops_no_const = x_peeled.split_uop(Ops::ADD);

    // ** Constant Denominator Rules **
    // these rules strictly require y to be a scalar constant > 0
    if y.op() == Ops::CONST && Const::Int(0).py_lt(y.val()) {
        let c = int(y.val());
        // nested_div: (x%(k*c))//c -> (x//c)%k (requires k>0); the mod case is handled by remove_nested_mod below
        if is_div
            && x.op() == Ops::MOD
            && let Some(k) = x.src()[1].divides(c)
            && Const::Int(0).py_lt(k.vmin())
        {
            return Some(x.src()[0].floordiv(y).mod_(&k));
        }

        // remove_nested_mod in sum: (a%4 + b)%2 -> (a+b)%2
        if d.op() == Ops::MOD {
            let mut changed = false;
            let new_xs: Vec<UOp> = uops_no_const
                .iter()
                .map(|u| {
                    if u.op() == Ops::MOD && u.src()[1].divides(c).is_some() {
                        changed = true;
                        u.src()[0].clone()
                    } else {
                        u.clone()
                    }
                })
                .collect();
            if changed {
                return Some(new_xs[0].usum(&new_xs[1..]).add(konst).mod_(y));
            }
        }

        // exact division keeps the structure of x: (q*c+k)//c -> q+k//c
        if is_div && let Some(q) = x_peeled.divides(c) {
            return Some(q.add(floordiv(konst, c)));
        }

        // Shared decomposition for folding rules
        let factors: Vec<i128> = uops_no_const.iter().map(UOp::const_factor).collect();
        let terms: Vec<UOp> = uops_no_const
            .iter()
            .zip(&factors)
            .map(|(u, &f)| u.divides(f).expect("a term divides by its const factor"))
            .collect();

        // fold_divmod_congruence: fold if a is congruent to an expression whose range is between 0 and c
        // each term takes the remainder r or r-c with the smaller abs, keeping the range narrow
        // both are tried for a lone term, and for the only varying term with r == c/2 (two such terms span c and never fold)
        let ties: Vec<usize> = factors
            .iter()
            .zip(&terms)
            .enumerate()
            .filter(|(_, (f, v))| floormod(**f, c) * 2 == c && v.vmin() != v.vmax())
            .map(|(i, _)| i)
            .collect();
        let rem_choices: Vec<Vec<i128>> = factors
            .iter()
            .enumerate()
            .map(|(i, &f)| {
                let r = floormod(f, c);
                if terms.len() == 1 || ties == [i] {
                    vec![r, r - c]
                } else if r.abs() <= (r - c).abs() {
                    vec![r]
                } else {
                    vec![r - c]
                }
            })
            .collect();
        for rems in product(&rem_choices) {
            // the range of rem = sum(r*v)+const%c, computed before building it
            let (mut lo, mut hi) = (floormod(konst, c), floormod(konst, c));
            for (r, v) in rems.iter().zip(&terms) {
                let (a, b) = (r * int(v.vmin()), r * int(v.vmax()));
                lo += a.min(b);
                hi += a.max(b);
            }
            if floordiv(lo, c) == floordiv(hi, c) {
                if d.op() == Ops::MOD {
                    let s: Vec<UOp> = rems
                        .iter()
                        .zip(&terms)
                        .map(|(&r, v)| v.mul_rev(r))
                        .collect();
                    let Operand::T(sum) = py_sum(&s) else {
                        unreachable!("terms is never empty")
                    };
                    return Some(sum.add(floormod(konst, c)).sub(floordiv(lo, c) * c));
                }
                let s: Vec<UOp> = factors
                    .iter()
                    .zip(&rems)
                    .zip(&terms)
                    .map(|((&f, &r), v)| v.mul_rev(floordiv(f - r, c)))
                    .collect();
                let sum = match py_sum(&s) {
                    Operand::T(t) => t,
                    Operand::C(_) => unreachable!("terms is never empty"),
                };
                return Some(sum.add(floordiv(konst, c)).add(floordiv(lo, c)));
            }
        }

        // nest_by_factor: x//c -> (x//f)//(c//f), x%c -> (x//f%(c//f))*f + b where b=x%f
        // f is a term factor dividing c or the gcd of all factors and c
        // DIV identity holds for any sign of x; MOD reconstruction needs x.vmin>=0
        let mut all_f = factors.clone();
        all_f.push(math_gcd(
            &factors.iter().copied().chain([c]).collect::<Vec<_>>(),
        ));
        let divs: Vec<i128> = all_f
            .iter()
            .filter(|&&f| 1 < f.abs() && f.abs() < c && floormod(c, f) == 0)
            .map(|f| f.abs())
            .collect();
        let mut results: Vec<(usize, UOp)> = vec![];
        for div in py_int_set_order(&divs) {
            let Some(newxs) = fold_divmod_general(&x.floordiv(div)) else {
                continue;
            };
            if is_div {
                let r = newxs.floordiv(floordiv(c, div));
                results.push((newxs.backward_slice().len(), r));
            } else if Const::Int(0).py_le(x.vmin()) && Const::Int(0).py_le(newxs.vmin()) {
                let mut b_parts: Vec<UOp> = factors
                    .iter()
                    .zip(&terms)
                    .filter(|(f, _)| floormod(**f, div) != 0)
                    .map(|(&f, t)| t.mul_rev(floormod(f, div)))
                    .collect();
                if floormod(konst, div) != 0 {
                    b_parts.push(x.const_like(Const::Int(floormod(konst, div))));
                }
                let b = if b_parts.is_empty() {
                    x.const_like(Const::Int(0))
                } else {
                    b_parts[0].usum(&b_parts[1..])
                };
                if Const::Int(0).py_le(b.vmin()) && b.vmax().py_lt(Const::Int(div)) {
                    let r = newxs
                        .mod_(x.ufix(Operand::C(Const::Int(floordiv(c, div)))))
                        .mul(div)
                        .add(&b);
                    results.push((r.backward_slice().len(), r));
                }
            }
        }
        if !results.is_empty() {
            // min keeps the first of the smallest
            let best = results.iter().map(|r| r.0).min().unwrap();
            return results.into_iter().find(|r| r.0 == best).map(|r| r.1);
        }
    }

    // ** Variable Denominator / Fallback Rules **
    // These rules apply to variables OR constants that failed the checks above.
    // Reconstruct all uops including const for these checks.
    let all_uops = x.split_uop(Ops::ADD);

    // divide_by_gcd: x//y -> (x//gcd)//(y//gcd)
    let mut gsrc = all_uops.clone();
    gsrc.push(y.clone());
    let gcd = UOp::gcd(&gsrc).simplify();
    if !(gcd.op() == Ops::CONST && gcd.val() == Const::Int(1)) {
        let ret = x
            .divide_exact(&gcd)
            .expect("unwrap")
            .alu(d.op(), &[y.divide_exact(&gcd).expect("unwrap")]);
        return Some(if d.op() == Ops::MOD {
            ret.mul(&gcd)
        } else {
            ret
        });
    }

    // factor_remainder: (d*x+y)//d -> x+y//d
    if y.vmin().py_lt(Const::Int(0)) || x.vmin().py_lt(Const::Int(0)) {
        return None;
    }
    let (mut quo, mut rem) = (vec![], vec![]);
    for u in &all_uops {
        if let Some(q) = u.divide_exact(y) {
            quo.push(q);
            continue;
        }
        if y.op() == Ops::CONST {
            let (c, yv) = (u.const_factor(), int(y.val()));
            if floormod(c, yv) != c {
                let base = u.divides(c).expect("a term divides by its const factor");
                rem.push(base.mul(floormod(c, yv)));
                quo.push(if is_div {
                    base.mul(floordiv(c, yv))
                } else {
                    u.const_like(Const::Int(0))
                });
                continue;
            }
        }
        rem.push(u.clone());
    }
    if quo.is_empty() {
        return None;
    }
    let new_x = py_add_uop(py_sum(&rem), &x.const_like(Const::Int(0)));
    if new_x.vmin().py_lt(Const::Int(0)) {
        return None;
    }
    if d.op() == Ops::MOD {
        return Some(new_x.mod_(y));
    }
    let q = match py_sum(&quo) {
        Operand::T(t) => t,
        Operand::C(_) => unreachable!("quo is not empty"),
    };
    Some(new_x.floordiv(y).add(&q))
}

/// `itertools.product(*choices)`: the last position varies fastest.
fn product(choices: &[Vec<i128>]) -> Vec<Vec<i128>> {
    let mut out: Vec<Vec<i128>> = vec![vec![]];
    for c in choices {
        out = out
            .into_iter()
            .flat_map(|p| c.iter().map(move |&x| [p.clone(), vec![x]].concat()))
            .collect();
    }
    out
}

thread_local! {
    static DIV_AND_MOD_SYMBOLIC: PatternMatcher = build_div_and_mod_symbolic();
}

/// `div_and_mod_symbolic`
pub fn div_and_mod_symbolic() -> PatternMatcher {
    DIV_AND_MOD_SYMBOLIC.with(|p| p.clone())
}

fn build_div_and_mod_symbolic() -> PatternMatcher {
    PatternMatcher::new(vec![
        // ** 1. Fast Inline Rules **
        // (x//c+a)//d -> (x+a*c)//(c*d) for c>0, d>0
        rule(
            UPat::var_dt("x", &[DType::WeakInt])
                .floordiv(UPat::cvar("c"))
                .add(UPat::cvar("a"))
                .floordiv(UPat::cvar("d")),
            |m, _| {
                let (x, c, a, d) = (&m["x"], &m["c"], &m["a"], &m["d"]);
                Const::Int(0)
                    .py_lt(d.vmin())
                    .then(|| x.add(a.mul(c)).floordiv(c.mul(d)))
            },
        ),
        // (x+c)//d -> (x+c%d)//d + c//d ; (x+c)%d -> (x+c%d)%d  (split the multiple of d out of the const, holds for any d!=0)
        rule(
            UPat::ops(&[Ops::DIV, Ops::MOD])
                .src(vec![
                    UPat::var_dt("x", &[DType::WeakInt]).add(UPat::cvar("c")),
                    UPat::cvar("d"),
                ])
                .named("n"),
            |m, _| {
                let (n, x, c, d) = (&m["n"], &m["x"], &m["c"], &m["d"]);
                let (cv, dv) = (int(c.val()), int(d.val()));
                if dv == 0 || floormod(cv, dv) == cv {
                    return None;
                }
                let inner = x.add(floormod(cv, dv));
                Some(if n.op() == Ops::DIV {
                    inner.floordiv(d).add(floordiv(cv, dv))
                } else {
                    inner.mod_(d)
                })
            },
        ),
        // ** 2. Slow Rules **
        rule(
            UPat::ops(&[Ops::DIV, Ops::MOD])
                .dtype(DType::WeakInt)
                .named("d"),
            |m, _| fold_divmod_general(&m["d"]),
        ),
    ])
}
