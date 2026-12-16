//! Port of `tinygrad/uop/weak.py` at `cdabdcba`: committing weak (Python literal) dtypes to
//! concrete ones.

use super::super::dtype::{
    AddrSpace, Const, DType, dtypes, least_upper_dtype, strong_dtype, weak_dtype,
};
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::mixin::movement::MovementMixin;
use super::ops::{Arg, UOp, dtype_from_uop, is_image_shape_sint, promo_dtype};
use super::pattern::{PatternMatcher, UPat, rule};
use super::{OpSet, Ops, group};

fn is_weak(d: DType) -> bool {
    dtypes::WEAKS.contains(&d)
}

/// the decomps and float emulation commit bare consts at a dtype another src already states
pub fn commit_weak_consts(u: &UOp, dt: Option<DType>) -> UOp {
    match dt {
        None => u.clone(),
        Some(dt) => u.with_src(
            u.src()
                .iter()
                .map(|s| {
                    if s.op() == Ops::CONST && is_weak(s.dtype()) {
                        s.ccast(dt)
                    } else {
                        s.clone()
                    }
                })
                .collect(),
        ),
    }
}

/// the concrete dtypes u commits its srcs at: the operands' meet and u's own derived dtype, None
/// if either is weak
pub fn derived_dtypes(u: &UOp, src: &[UOp]) -> Option<(DType, DType)> {
    if !group::BROADCASTABLE.contains(u.op()) {
        return None;
    }
    let meet = promo_dtype(src);
    if is_weak(meet) {
        return None;
    }
    let result = dtype_from_uop(u.op(), src, u.arg());
    if is_weak(result) {
        return None;
    }
    Some((meet, result))
}

pub fn commit_srcs_at(u: &UOp, dt: DType) -> Option<UOp> {
    // the root re-derives: a shift's dtype is its lhs's, so committing the lhs commits the node too
    let bare = derived_dtypes(u, u.src()).is_some();
    let src: Vec<UOp> = u
        .src()
        .iter()
        .map(|s| {
            if !is_weak(s.dtype()) {
                s.clone()
            } else if bare && s.op() == Ops::CONST {
                UOp::konst(dt.konst(s.val()), None)
            } else {
                s.ccast(dt)
            }
        })
        .collect();
    let ret = u.with_src(src);
    (ret != *u).then_some(ret)
}

pub fn commit_weak_srcs(u: &UOp) -> Option<UOp> {
    if !u.src().iter().any(|s| is_weak(s.dtype())) {
        return None;
    }
    let dt = least_upper_dtype(&u.src().iter().map(UOp::dtype).collect::<Vec<_>>());
    if is_weak(dt) {
        return None;
    }
    commit_srcs_at(u, dt)
}

/// a concrete CAST over a weak node states the width the value will live at. that width is a
/// floor, never a narrowing
pub fn cast_weak_srcs(c: &UOp, u: &UOp) -> Option<UOp> {
    // only within the kind: an int cast of a weakfloat node is a value conversion, not a
    // statement about the node's width
    if is_weak(c.dtype()) || weak_dtype(c.dtype()) != u.dtype() {
        return None;
    }
    // every weak src commits at the one width: the node's own bounds and each src's, none narrowed
    let mut dts = vec![c.dtype(), u.commit_dtype(Some(DType::I32))];
    dts.extend(
        u.src()
            .iter()
            .filter(|s| is_weak(s.dtype()))
            .map(|s| s.commit_dtype(Some(DType::I32))),
    );
    let dt = least_upper_dtype(&dts);
    commit_srcs_at(u, dt).map(|ret| ret.cast(c.dtype()))
}

thread_local! {
    static PM_COMMIT_WEAK: PatternMatcher = PatternMatcher::new(vec![
        rule(UPat::opset(group::BROADCASTABLE).named("u"), |m, _| commit_weak_srcs(&m["u"])),
        rule(UPat::new(Ops::STORE).src(vec![UPat::any_uop(), UPat::any_uop().dtypes(&dtypes::WEAKS)]).allow_any_len().named("u"), |m, _| {
            let u = &m["u"];
            let mut src = vec![u.src()[0].clone(), u.src()[1].ccast(u.src()[0].dtype())];
            src.extend(u.src()[2..].iter().cloned());
            u.with_src(src)
        }),
        // no CONST arm: a concrete CAST over a weak CONST is already committed, minted that way by UOp.const
        rule(
            UPat::new(Ops::CAST).named("c").src(vec![UPat::opset(group::ALU).dtypes(&dtypes::WEAKS).named("u")]),
            |m, _| cast_weak_srcs(&m["c"], &m["u"]),
        ),
    ]);

    static PM_LOWER_WEAK: PatternMatcher = build_pm_lower_weak();

    static PM_UNCAST_CONST: PatternMatcher =
        PatternMatcher::new(vec![rule(UPat::opset(group::BROADCASTABLE).named("u"), |m, _| uncast_const(&m["u"]))]);

    static PM_CAST_CONST: PatternMatcher = PatternMatcher::new(vec![rule(
        UPat::opset(group::ALL.minus(group::DEFINES)).named("u").early_reject(OpSet::of(&[Ops::CONST])),
        |m, _| cast_consts(&m["u"]),
    )]);
}

/// `pm_commit_weak`: rides every round that can mint a weak const, and must reach fixpoint before
/// `pm_lower_weak` defaults one
pub fn pm_commit_weak() -> PatternMatcher {
    PM_COMMIT_WEAK.with(|p| p.clone())
}
/// `pm_lower_weak`
pub fn pm_lower_weak() -> PatternMatcher {
    PM_LOWER_WEAK.with(|p| p.clone())
}
/// `pm_uncast_const`
pub fn pm_uncast_const() -> PatternMatcher {
    PM_UNCAST_CONST.with(|p| p.clone())
}
/// `pm_cast_const`
pub fn pm_cast_const() -> PatternMatcher {
    PM_CAST_CONST.with(|p| p.clone())
}

/// consumers absorb the weak CAST off their srcs and default underivable consts; dtype-producing
/// ops settle here. a weakfloat Unary (sin/exp2/...) must resolve before the transcendental
/// decomposition.
const LOWER_WEAK_OPS: OpSet =
    group::BINARY
        .union(group::UNARY)
        .with(&[Ops::WHERE, Ops::RANGE, Ops::STACK, Ops::SPECIAL]);

/// a weak CAST states a width, which the consumer restates. a weakint over a bool or float is a
/// conversion, it commits here
pub fn absorb_weak_src(s: &UOp) -> UOp {
    if s.op() != Ops::CAST || !is_weak(s.dtype()) {
        return s.clone();
    }
    if s.dtype() == DType::WeakInt && !dtypes::is_int(s.src()[0].dtype()) {
        return s.src()[0].cast(s.commit_dtype(Some(DType::I32)));
    }
    s.src()[0].clone()
}

pub fn lower_weak_node(u: &UOp) -> Option<UOp> {
    if u.op() == Ops::CAST && u.src()[0].op() == Ops::CONST {
        // a committed const, not a consumer
        return None;
    }
    let mut src: Vec<UOp> = u.src().iter().map(absorb_weak_src).collect();
    if derived_dtypes(u, &src).is_none() {
        src = src
            .iter()
            .map(|s| {
                if s.op() == Ops::CONST && is_weak(s.dtype()) {
                    s.ccast(s.commit_dtype(Some(DType::I32)))
                } else {
                    s.clone()
                }
            })
            .collect();
    }
    if src.as_slice() == u.src() {
        return None;
    }
    // WHERE's cond is bool, never part of the width unification
    let start = if u.op() == Ops::WHERE { 1 } else { 0 };
    if !LOWER_WEAK_OPS.contains(u.op())
        || src[start..]
            .iter()
            .any(|s| is_weak(s.dtype()) && s.op() != Ops::CONST)
    {
        return Some(u.with_src(src));
    }
    // resolve whole once every weak expression lowered: a Binary widens from its own bounds too,
    // derivable consts wait
    let dt = strong_dtype(if group::BINARY.contains(u.op()) {
        let mut dts = vec![u.commit_dtype(Some(DType::I32))];
        dts.extend(src.iter().map(UOp::dtype));
        least_upper_dtype(&dts)
    } else {
        dtype_from_uop(u.op(), &src, u.arg())
    });
    let src: Vec<UOp> = src[..start]
        .iter()
        .cloned()
        .chain(src[start..].iter().map(|s| {
            if s.base().is_invalid() || is_weak(s.dtype()) {
                s.clone()
            } else {
                s.ccast(dt)
            }
        }))
        .collect();
    Some(u.with_src(src).cast(u.dtype()))
}

pub fn narrow_image_coord(c: &UOp) -> UOp {
    let idx = c.get_idx();
    if idx.dtype() != DType::I64 {
        return c.clone();
    }
    if idx == *c {
        idx.cast(DType::I32)
    } else {
        idx.cast(DType::I32).valid(&c.get_valid())
    }
}

fn build_pm_lower_weak() -> PatternMatcher {
    PatternMatcher::new(vec![
        // a long image coordinate narrows, image reads and writes take int coordinates
        rule(
            UPat::new(Ops::INDEX)
                .src(vec![UPat::var("buf"), UPat::var("y"), UPat::var("x")])
                .named("u"),
            |m, _| {
                let (u, buf, y, x) = (&m["u"], &m["buf"], &m["y"], &m["x"]);
                buf.shape_opt()
                    .is_some_and(|s| is_image_shape_sint(&s))
                    .then(|| {
                        u.with_src(vec![
                            buf.clone(),
                            narrow_image_coord(y),
                            narrow_image_coord(x),
                        ])
                    })
            },
        ),
        // a gated long index into a small buffer narrows; its out-of-gate value is discarded
        rule(
            UPat::ops(&[Ops::INDEX, Ops::SHRINK])
                .src(vec![
                    UPat::var("buf"),
                    UPat::var("gate").where_(
                        UPat::var_dt("idx", &[DType::I64]),
                        UPat::new(Ops::CONST).arg(Const::Invalid),
                    ),
                ])
                .allow_any_len()
                .named("u"),
            |m, _| {
                let (u, buf, gate, idx) = (&m["u"], &m["buf"], &m["gate"], &m["idx"]);
                if buf.max_numel() - 1 > DType::I32.max_value().as_int() {
                    return None;
                }
                let mut src = vec![buf.clone(), idx.cast(DType::I32).valid(gate)];
                src.extend(u.src()[2..].iter().cloned());
                Some(u.with_src(src))
            },
        ),
        // two stacked weak casts are two kind conversions: each resolves at its own kind's default
        rule(
            UPat::new(Ops::CAST)
                .dtypes(&dtypes::WEAKS)
                .src(vec![
                    UPat::new(Ops::CAST)
                        .dtypes(&dtypes::WEAKS)
                        .src(vec![UPat::var("x")]),
                ])
                .named("u"),
            |m, _| {
                let (u, x) = (&m["u"], &m["x"]);
                (!is_weak(x.dtype())).then(|| {
                    x.cast(u.src()[0].commit_dtype(Some(DType::I32)))
                        .cast(u.commit_dtype(Some(DType::I32)))
                        .cast(u.dtype())
                })
            },
        ),
        rule(
            UPat::new(Ops::PARAM).dtype(DType::WeakInt).named("u"),
            |m, _| {
                let u = &m["u"];
                (u.addrspace() == Some(AddrSpace::Alu)).then(|| {
                    let mut p = u.arg().as_param().clone();
                    p.dtype = u.commit_dtype(Some(DType::I32));
                    u.with_arg(Arg::from(p)).cast(DType::WeakInt)
                })
            },
        ),
        rule(
            UPat::opset(group::ALL.minus(group::DEFINES)).named("u"),
            |m, _| lower_weak_node(&m["u"]),
        ),
    ])
}

/// drop the CAST off a committed const where the consumer re-derives it anyway, so bare-CONST
/// rules keep matching. the drop must change nothing the consumer derives: neither the operands'
/// meet nor the node's own dtype
pub fn uncast_const(u: &UOp) -> Option<UOp> {
    // a weak CAST over a const is not a commit, it is still resolving
    let src: Vec<UOp> = u
        .src()
        .iter()
        .map(|s| {
            if s.op() == Ops::CAST
                && !is_weak(s.dtype())
                && s.src()[0].op() == Ops::CONST
                && is_weak(s.src()[0].dtype())
            {
                s.src()[0].clone()
            } else {
                s.clone()
            }
        })
        .collect();
    if src.as_slice() == u.src() {
        return None;
    }
    let dts = derived_dtypes(u, &src)?;
    if dts.0 != promo_dtype(u.src()) || dts.1 != u.dtype() {
        return None;
    }
    Some(u.with_src(src))
}

/// commit every remaining bare const, keyed on the consumer: "bare" is a property of the edge
pub fn cast_consts(u: &UOp) -> Option<UOp> {
    if u.op() == Ops::CAST && u.src()[0].op() == Ops::CONST {
        // a committed const's CONST is its value, not an edge
        return None;
    }
    let u = match derived_dtypes(u, u.src()) {
        Some(dts) => commit_weak_consts(u, Some(dts.0)),
        None => u.clone(),
    };
    // .cast folds at the dtypes a bare CONST derives, so the width is forced. Invalid never commits.
    Some(
        u.with_src(
            u.src()
                .iter()
                .map(|s| {
                    if s.op() == Ops::CONST && !s.is_invalid() {
                        UOp::cconst(s.val(), s.commit_dtype(Some(DType::I32)))
                    } else {
                        s.clone()
                    }
                })
                .collect(),
        ),
    )
}
