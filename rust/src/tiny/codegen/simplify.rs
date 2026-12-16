//! Port of `tinygrad/codegen/simplify.py` at `cdabdcba`: range flattening, merging, splitting and
//! shrinking, and the reduce collapses.

use std::collections::HashMap;

use super::super::dtype::{Const, DType, dtypes};
use super::super::helpers::dedup;
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::uop::ops::{Arg, AxisType, UOp, identity_element};
use super::super::uop::pattern::{PatternMatcher, UPat, graph_rewrite, rule, substitute_pm};
use super::super::uop::symbolic::symbolic;
use super::super::uop::{OpSet, Ops, group};

/// `range_start`: where the ranges begin in the srcs of the ops that end them.
pub fn range_start(op: Ops) -> Option<usize> {
    match op {
        Ops::STAGE | Ops::REDUCE | Ops::END => Some(1),
        Ops::LINEAR => Some(0),
        _ => None,
    }
}

/// The ctx of the range rewrites (`MapCtx`).
pub type MapCtx = HashMap<UOp, UOp>;

fn flatten_range(r: &UOp) -> Option<UOp> {
    let off = range_start(r.op()).unwrap();
    let mut src = r.src()[..off].to_vec();
    let rngs: Vec<UOp> = r.src()[off..]
        .iter()
        .flat_map(|s| {
            if s.op() == Ops::RANGE {
                vec![s.clone()]
            } else {
                s.ranges()
            }
        })
        .collect();
    src.extend(dedup(rngs));
    Some(r.with_src(src))
}

thread_local! {
    static PM_FLATTEN_RANGE: PatternMatcher =
        PatternMatcher::new(vec![rule(UPat::ops(&[Ops::REDUCE, Ops::END]).named("r"), |m, _| flatten_range(&m["r"]))]);
}

/// `pm_flatten_range`: real ranges only
pub fn pm_flatten_range() -> PatternMatcher {
    PM_FLATTEN_RANGE.with(|p| p.clone())
}

// TODO: something in GroupOp
const PURE_OPS: OpSet =
    group::ELEMENTWISE
        .union(group::IRREDUCIBLE)
        .with(&[Ops::INDEX, Ops::LOAD, Ops::STACK]);

/// A RANGE's arg as Python orders it: the axis type, then the axis id.
fn range_key(r: &UOp) -> (AxisType, Vec<i128>) {
    (r.axis_type(), r.axis_id())
}

fn mergeable_pairs(x: &UOp) -> Vec<(UOp, UOp)> {
    // an END or a REDUCE with effects runs its ranges as loops nested by axis id, so only neighbors merge
    let ended = x.ended_ranges();
    if x.op() == Ops::REDUCE
        && x.backward_slice()
            .iter()
            .all(|y| PURE_OPS.with(&[Ops::REDUCE]).contains(y.op()))
    {
        // itertools.permutations(ended, 2)
        let mut out = vec![];
        for (i, a) in ended.iter().enumerate() {
            for (j, b) in ended.iter().enumerate() {
                if i != j {
                    out.push((a.clone(), b.clone()));
                }
            }
        }
        return out;
    }
    if matches!(x.op(), Ops::END | Ops::REDUCE) {
        let mut sorted = ended;
        sorted.sort_by_key(range_key);
        return sorted
            .windows(2)
            .map(|w| (w[0].clone(), w[1].clone()))
            .collect();
    }
    vec![]
}

fn merge_ranges(u: &UOp) -> Option<UOp> {
    let bs = u.backward_slice();
    let enders: Vec<(UOp, Vec<(UOp, UOp)>)> = bs
        .iter()
        .filter(|x| range_start(x.op()).is_some())
        .map(|x| (x.clone(), mergeable_pairs(x)))
        .collect();
    let impure: Vec<&UOp> = bs.iter().filter(|x| !PURE_OPS.contains(x.op())).collect();
    let pm = substitute_pm().plus(&symbolic()).plus(&pm_flatten_range());
    for (r0, r1) in dedup(
        enders
            .iter()
            .flat_map(|(_, p)| p.iter().cloned())
            .collect::<Vec<_>>(),
    ) {
        if r0.axis_type() != r1.axis_type()
            || r1.ranges().contains(&r0)
            || r0.ranges().contains(&r1)
        {
            continue;
        }
        // every op that ends r0 or r1 must merge them, and an op that isn't pure must run as often as before
        if enders.iter().any(|(x, pairs)| {
            let ended = x.ended_ranges();
            (ended.contains(&r0) || ended.contains(&r1))
                && !pairs.contains(&(r0.clone(), r1.clone()))
        }) {
            continue;
        }
        if impure.iter().any(|x| {
            let rs = x.ranges();
            rs.contains(&r0) != rs.contains(&r1)
        }) {
            continue;
        }
        let s1 = r1.src()[0].clone();
        let n = r0.with_src(vec![r0.src()[0].mul(&s1).simplify()]);
        let mut sub: MapCtx = HashMap::new();
        sub.insert(r0.clone(), n.floordiv(&s1));
        sub.insert(r1.clone(), n.mod_(&s1));
        let name = format!("check_merge_{:?}_{:?}", r0.axis_id(), r1.axis_id());
        let ret = graph_rewrite(u, &pm, Some(&mut sub), false, Some(&name));
        let rbs = ret.backward_slice();
        if !sub.values().any(|v| rbs.contains(v)) {
            return Some(ret);
        }
    }
    None
}

fn mark_gated(ctx: &mut MapCtx, u: &UOp) {
    // a STORE is the only effect with an index of its own
    let mut guards: Vec<(UOp, UOp)> = vec![];
    if u.op() == Ops::STORE {
        let idx = &u.src()[0];
        if idx.op() == Ops::INDEX && idx.src().len() > 1 && idx.src()[1].op() == Ops::WHERE {
            let cond = idx.src()[1].get_valid();
            // get all ranges r with guards "r < c" for some const c
            for v in cond.split_uop(Ops::AND) {
                if v.op() == Ops::CMPLT
                    && v.src()[0].op() == Ops::RANGE
                    && v.src()[1].op() == Ops::CONST
                {
                    let (r, c) = (v.src()[0].clone(), v.src()[1].clone());
                    match guards.iter_mut().find(|(k, _)| *k == r) {
                        Some(e) => e.1 = c,
                        None => guards.push((r, c)),
                    }
                }
            }
        }
    }
    // ensure that we choose max(c_i) for all i where r < c_i
    let upd: Vec<(UOp, UOp)> = guards
        .iter()
        .filter(|(r, c)| ctx.get(r).is_none_or(|prev| prev.vmax().py_lt(c.val())))
        .map(|(r, c)| (r.clone(), c.minimum(&r.src()[0])))
        .collect();
    ctx.extend(upd);
    // but an effect runs every iteration of a range its index doesn't gate
    for r in u.ranges() {
        if !guards.iter().any(|(k, _)| *k == r) {
            ctx.insert(r.clone(), r.src()[0].clone());
        }
    }
}

fn do_substitute(ctx: &MapCtx, x: &UOp, sub_fxn: impl Fn(&UOp, &UOp) -> UOp) -> Option<UOp> {
    // Only the kernel root: rewriting a nested SINK would leave its enclosing END's binders unchanged.
    if x.arg().is_none() {
        return None;
    }
    let bs = x.backward_slice();
    let sub: HashMap<UOp, UOp> = ctx
        .iter()
        .filter(|(k, _)| bs.contains(k))
        .map(|(k, v)| (k.clone(), sub_fxn(k, v)))
        .collect();
    let ret = x.substitute(&sub, None, false);
    if ret == *x {
        None
    } else {
        Some(ret.simplify())
    }
}

fn map_ctx(ctx: &mut dyn std::any::Any) -> &mut MapCtx {
    ctx.downcast_mut::<MapCtx>().expect("a MapCtx")
}

fn with_arg_suffix(k: &UOp, src: UOp, i: i128) -> UOp {
    let mut a: Vec<Arg> = k.arg().as_tuple().to_vec();
    a.push(Arg::int(i));
    k.replace(None, Some(vec![src]), Some(Arg::tuple(a)))
}

thread_local! {
    static PM_SIMPLIFY_RANGES: PatternMatcher = PatternMatcher::new(vec![
        rule(UPat::new(Ops::SINK).named("u"), |m, _| merge_ranges(&m["u"])),
        // only an effect makes an iteration observable, a read is gated by what consumes it
        rule(UPat::opset(group::EFFECT).named("u"), |m, ctx| {
            mark_gated(map_ctx(ctx), &m["u"]);
            None::<UOp>
        }),
        // reduce and stage ranges can't be shrunk
        rule(UPat::ops(&[Ops::REDUCE, Ops::STAGE]).named("x"), |m, ctx| {
            let ctx = map_ctx(ctx);
            for e in m["x"].ended_ranges() {
                for r in e.ranges() {
                    ctx.insert(r.clone(), r.src()[0].clone());
                }
            }
            None::<UOp>
        }),
        rule(UPat::new(Ops::SINK).named("x"), |m, ctx| {
            do_substitute(map_ctx(ctx), &m["x"], |r, c| r.with_src(vec![c.clone()]))
        }),
    ]);

    static PM_SPLIT_RANGES: PatternMatcher = PatternMatcher::new(vec![
        rule(UPat::new(Ops::RANGE).named("r").mod_(UPat::cvar("c")), |m, ctx| {
            mark_range_mod(map_ctx(ctx), &m["r"], &m["c"]);
            None::<UOp>
        }),
        rule(UPat::new(Ops::SINK).named("x"), |m, ctx| {
            do_substitute(map_ctx(ctx), &m["x"], |k, v| {
                with_arg_suffix(k, k.src()[0].floordiv(v), 0).mul(v).add(with_arg_suffix(k, v.clone(), 1))
            })
        }),
    ]);
}

/// `pm_simplify_ranges` (ctx: a [`MapCtx`])
pub fn pm_simplify_ranges() -> PatternMatcher {
    PM_SIMPLIFY_RANGES.with(|p| p.clone())
}

fn mark_range_mod(ctx: &mut MapCtx, r: &UOp, c: &UOp) {
    // ranges that aren't looped over can't be split
    if !ctx.contains_key(r)
        && !matches!(r.axis_type(), AxisType::WARP | AxisType::DEVICE)
        && r.src()[0].op() == Ops::CONST
        && r.src()[0].divides(c.val().as_int()).is_some()
    {
        ctx.insert(r.clone(), c.clone());
    }
}

/// `pm_split_ranges` (ctx: a [`MapCtx`])
pub fn pm_split_ranges() -> PatternMatcher {
    PM_SPLIT_RANGES.with(|p| p.clone())
}

// **** reduce simplification ****

fn no_range(u: &UOp) -> bool {
    !u.op_in_backward_slice_with_self(OpSet::of(&[Ops::RANGE]))
}

fn no_load(u: &UOp) -> bool {
    !u.op_in_backward_slice_with_self(OpSet::of(&[Ops::INDEX]))
}

fn reduce_unparented(red: &UOp) -> Option<UOp> {
    assert!(
        red.src()[1..].iter().all(|x| x.op() == Ops::RANGE),
        "some reduce srcs aren't ranges"
    );
    let parent_ranges = red.src()[0].ranges();
    let (parented, unparented): (Vec<UOp>, Vec<UOp>) = red.src()[1..]
        .iter()
        .cloned()
        .partition(|x| parent_ranges.contains(x));
    if unparented.is_empty() {
        return None;
    }
    let mut ret = if parented.is_empty() {
        red.src()[0].clone()
    } else {
        let mut src = vec![red.src()[0].clone()];
        src.extend(parented);
        red.with_src(src)
    };
    // the op applied n times, MAX and bool ADD/MUL (OR/AND) are idempotent. an empty range is the identity
    let ends: Vec<UOp> = unparented.iter().map(|r| r.src()[0].clone()).collect();
    let n = ends[0].uprod(&ends[1..]);
    let op = red.arg().as_tuple()[0].as_ops();
    if op != Ops::MAX && red.dtype() != DType::Bool {
        ret = if op == Ops::ADD {
            ret.mul(&n)
        } else {
            ret.pow(&n)
        };
    }
    Some(
        n.gt(0)
            .where_(&ret, ret.const_like(identity_element(op, red.dtype()))),
    )
}

const SINTS_W: [DType; 5] = [
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::WeakInt,
];

thread_local! {
    static PM_REDUCE_UNPARENTED: PatternMatcher =
        PatternMatcher::new(vec![rule(UPat::new(Ops::REDUCE).named("red"), |m, _| reduce_unparented(&m["red"]))]);

    static PM_REDUCE_COLLAPSE: PatternMatcher = pm_reduce_unparented().plus(&PatternMatcher::new(vec![
        // lift x+y out of reduce on lt
        rule(UPat::new(Ops::ADD).dtypes(&SINTS_W).src_list(vec![UPat::var("x"), UPat::var("y")]).lt(UPat::var("c")), |m, _| {
            let (x, y, c) = (&m["x"], &m["y"], &m["c"]);
            (no_range(y) && no_range(c)).then(|| x.lt(c.sub(y)))
        }),
        // lift x*y out of reduce
        rule(UPat::new(Ops::MUL).dtypes(&SINTS_W).src_list(vec![UPat::var("x"), UPat::var("y")]).lt(UPat::var("c")), |m, _| {
            let (x, y, c) = (&m["x"], &m["y"], &m["c"]);
            (no_range(y) && no_range(c) && Const::Int(0).py_lt(y.vmin()))
                .then(|| x.lt(c.add(y).sub(1).floordiv(y)))
        }),
        // sum over r in [0,N) of [lower<=r<upper]*val -> max(min(upper,N) - max(lower,0), 0) * val
        rule(
            UPat::any(vec![
                UPat::new(Ops::RANGE).named("r").lt(UPat::var("upper")).where_(UPat::var("val"), 0),
                UPat::new(Ops::RANGE).named("r").lt(UPat::var("lower")).where_(0, UPat::var("val")),
                UPat::var("r")
                    .lt(UPat::var("lower"))
                    .logical_not()
                    .bitwise_and(UPat::new(Ops::RANGE).named("r").lt(UPat::var("upper")))
                    .where_(UPat::var("val"), 0),
            ])
            .reduce(vec![UPat::var("r")], Some(Arg::Ops(Ops::ADD))),
            |m, _| {
                let (r, val) = (&m["r"], &m["val"]);
                if !no_range(val) {
                    return None;
                }
                let hi = match m.get("upper") {
                    Some(u) => u.minimum(&r.src()[0]),
                    None => r.src()[0].clone(),
                };
                let lo = match m.get("lower") {
                    Some(l) => l.maximum(0),
                    None => r.const_like(Const::Int(0)),
                };
                Some(hi.sub(&lo).maximum(0).mul(val))
            },
        ),
        rule(
            UPat::var("x").add(UPat::var("y")).reduce(vec![], Some(Arg::Ops(Ops::ADD))).allow_any_len().named("r"),
            |m, _| {
                let (x, y, r) = (&m["x"], &m["y"], &m["r"]);
                x.reduce(&r.src()[1..], Ops::ADD).add(y.reduce(&r.src()[1..], Ops::ADD))
            },
        ),
        // AND on WHERE
        rule(
            UPat::new(Ops::PARAM)
                .named("x")
                .bitwise_and(UPat::var("y"))
                .where_(UPat::var("c"), 0)
                .reduce(vec![], Some(Arg::Ops(Ops::ADD)))
                .allow_any_len()
                .named("r"),
            |m, _| {
                let (x, y, c, r) = (&m["x"], &m["y"], &m["c"], &m["r"]);
                y.where_(c, 0).reduce(&r.src()[1..], Ops::ADD).mul(x)
            },
        ),
        // MUL casted bool
        rule(UPat::var("x").mul(UPat::var_dt("gate", &[DType::Bool]).cast_to(None)), |m, _| m["gate"].where_(&m["x"], 0)),
    ])).plus(&symbolic());

    static PM_REDUCE_LOAD_COLLAPSE: PatternMatcher = pm_reduce_collapse().plus(&PatternMatcher::new(vec![
        // lift x+y out of reduce on eq
        rule(
            UPat::var_dt("x", &dtypes::WINTS).add(UPat::var("y")).or_casted(Some("a")).eq_(UPat::var_dt("c", &dtypes::WINTS)),
            |m, _| {
                let (x, y, a, c) = (&m["x"], &m["y"], &m["a"], &m["c"]);
                (no_range(y)
                    && no_range(c)
                    && !no_range(x)
                    && (a.op() != Ops::CAST || !a.src()[0].overflows(a.dtype()))
                    && !c.overflows(y.dtype()))
                .then(|| x.eq_(c.cast(y.dtype()).sub(y)))
            },
        ),
        // reduce on gated load becomes can substitute the range and remove the reduce
        rule(
            UPat::var_dt("idx", &dtypes::WINTS)
                .eq_(UPat::new(Ops::RANGE).named("r").or_casted(Some("rc")))
                .where_(UPat::var("expr"), 0)
                .reduce(vec![UPat::var("r")], Some(Arg::Ops(Ops::ADD))),
            |m, _| {
                let (r, rc, idx, expr) = (&m["r"], &m["rc"], &m["idx"], &m["expr"]);
                if r.overflows(rc.dtype()) {
                    return None;
                }
                let ic = idx.cast(r.dtype());
                let v = ic.ge(0).bitwise_and(ic.lt(&r.src()[0]));
                let sub: HashMap<UOp, UOp> = [(r.clone(), ic.valid(&v))].into_iter().collect();
                Some(v.where_(expr.substitute(&sub, None, false), 0))
            },
        ),
    ]));

    static PM_LOAD_COLLAPSE: PatternMatcher = PatternMatcher::new(vec![
        rule(
            UPat::new(Ops::REDUCE)
                .arg(Arg::tuple([Arg::Ops(Ops::ADD), Arg::int(0)]))
                .src(vec![UPat::var("u"), UPat::any_uop()])
                .named("red"),
            |m, _| reduce_collapse(&m["red"], &m["u"], &pm_reduce_load_collapse()),
        ),
        // we want to make sure we dont do math on a loaded index since that can cause overflow, this undoes the rule in pm_reduce_load_collapse
        rule(UPat::var_dt("x", &[DType::WeakInt]).add(UPat::var("y")).lt(UPat::var("c")), |m, _| {
            let (x, y, c) = (&m["x"], &m["y"], &m["c"]);
            (no_load(y) && no_load(c) && !no_load(x)).then(|| x.lt(c.sub(y)))
        }),
    ]);
}

/// `pm_reduce_unparented`: remove any ranges from a REDUCE that aren't referenced in the reduce source
pub fn pm_reduce_unparented() -> PatternMatcher {
    PM_REDUCE_UNPARENTED.with(|p| p.clone())
}
/// `pm_reduce_collapse`
pub fn pm_reduce_collapse() -> PatternMatcher {
    PM_REDUCE_COLLAPSE.with(|p| p.clone())
}
/// `pm_reduce_load_collapse`
pub fn pm_reduce_load_collapse() -> PatternMatcher {
    PM_REDUCE_LOAD_COLLAPSE.with(|p| p.clone())
}
/// `pm_load_collapse`: remove REDUCE on load, comes from indexing a tensor with another tensor
pub fn pm_load_collapse() -> PatternMatcher {
    PM_LOAD_COLLAPSE.with(|p| p.clone())
}

/// `reduce_collapse(red, u, pm)`
pub fn reduce_collapse(red: &UOp, u: &UOp, pm: &PatternMatcher) -> Option<UOp> {
    let mut u = u.clone();
    let pm = pm_flatten_range().plus(pm);
    for r in &red.src()[1..] {
        let gate = |x: &UOp| x.ranges().contains(r);
        let included = u.toposort_gated(Some(&gate), false);
        if included
            .iter()
            .any(|x| group::EFFECT.with(&[Ops::REDUCE]).contains(x.op()))
        {
            return None;
        }
        let mut replaces: Vec<(UOp, UOp)> = vec![];
        for x in &included {
            for s in x.src() {
                if included.contains(s)
                    || replaces.iter().any(|(k, _)| k == s)
                    || group::DEFINES.with(&[Ops::CONST]).contains(s.op())
                {
                    continue;
                }
                let v = UOp::variable(
                    &format!("in{}", replaces.len()),
                    s.vmin(),
                    s.vmax(),
                    s.dtype(),
                );
                replaces.push((s.clone(), v));
            }
        }
        // NOTE: tinygrad's loop variable shadows `u`: the collapse starts from the last node included
        if let Some(last) = included.last() {
            u = last.clone();
        }
        let fwd: HashMap<UOp, UOp> = replaces.iter().cloned().collect();
        let collapse_fxn = u
            .substitute(&fwd, None, false)
            .reduce(std::slice::from_ref(r), Ops::ADD);
        let sink = graph_rewrite(&collapse_fxn, &pm, None, false, Some("reduce_collapse"));
        if !no_range(&sink) {
            return None;
        }
        let back: HashMap<UOp, UOp> = replaces.into_iter().map(|(k, v)| (v, k)).collect();
        u = sink.substitute(&back, None, false);
    }
    Some(u)
}
