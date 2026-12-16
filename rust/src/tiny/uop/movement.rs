//! Port of `tinygrad/uop/movement.py` at `cdabdcba`: the pattern matchers that strictly clean up
//! movement ops.

use super::super::mixin::movement::MovementMixin;
use super::Ops;
use super::ops::{MArg, Sint, UOp, sint_add};
use super::pattern::{PatternMatcher, UPat, rule};

/// Python list indexing: a negative index counts from the end.
pub(crate) fn py_index<T: Clone>(v: &[T], i: i128) -> T {
    let n = v.len() as i128;
    let j = if i < 0 { i + n } else { i };
    assert!((0..n).contains(&j), "IndexError: tuple index out of range");
    v[j as usize].clone()
}

thread_local! {
    static MOP_CLEANUP: PatternMatcher = build_mop_cleanup();
}

/// `mop_cleanup`
pub fn mop_cleanup() -> PatternMatcher {
    MOP_CLEANUP.with(|p| p.clone())
}

fn build_mop_cleanup() -> PatternMatcher {
    PatternMatcher::new(vec![
        // merge adjacent SHRINKs
        rule(
            UPat::new(Ops::SHRINK)
                .named("x")
                .f(Ops::SHRINK)
                .allow_any_len()
                .named("s"),
            |m, _| {
                let (x, s) = (&m["x"], &m["s"]);
                let arg: Vec<(Sint, Sint)> = x
                    .marg()
                    .as_pairs()
                    .into_iter()
                    .zip(s.marg().as_pairs())
                    .map(|((o, _), (p, n))| (sint_add(&o, &p), n))
                    .collect();
                x.src()[0].mop_(Ops::SHRINK, MArg::Pairs(arg))
            },
        ),
        // merge adjacent RESHAPES
        rule(
            UPat::new(Ops::RESHAPE)
                .src(vec![UPat::new(Ops::RESHAPE).named("x2"), UPat::any_uop()])
                .named("x"),
            |m, _| {
                let (x, x2) = (&m["x"], &m["x2"]);
                x.with_src(vec![x2.src()[0].clone(), x.src()[1].clone()])
            },
        ),
        // remove noop RESHAPEs
        rule(
            UPat::new(Ops::RESHAPE)
                .src(vec![UPat::var("x2"), UPat::any_uop()])
                .named("x"),
            |m, _| {
                let (x, x2) = (&m["x"], &m["x2"]);
                (x2.shape_opt().is_some() && x2.shape() == x.shape()).then(|| x2.clone())
            },
        ),
        // merge PERMUTEs
        rule(
            UPat::new(Ops::PERMUTE)
                .src(vec![UPat::new(Ops::PERMUTE).named("x2"), UPat::any_uop()])
                .named("x"),
            |m, _| {
                let (x, x2) = (&m["x"], &m["x2"]);
                let inner = x2.marg().as_ints();
                let order: Vec<isize> = x
                    .marg()
                    .as_ints()
                    .into_iter()
                    .map(|i| py_index(&inner, i) as isize)
                    .collect();
                x2.src()[0].permute(&order)
            },
        ),
        // STACK on INDEX CONST
        rule(
            UPat::new(Ops::STACK)
                .src_repeat(
                    UPat::new(Ops::INDEX).src(vec![UPat::var("src"), UPat::new(Ops::CONST)]),
                )
                .named("stk"),
            |m, _| {
                let (src, stk) = (&m["src"], &m["stk"]);
                let ok = stk.shape() == src.shape()
                    && stk.src().iter().enumerate().all(|(i, x)| {
                        x.src()[1]
                            .val()
                            .py_eq(super::super::dtype::Const::Int(i as i128))
                    });
                ok.then(|| src.clone())
            },
        ),
        // const INDEX into STACK is src
        rule(
            UPat::new(Ops::INDEX)
                .src(vec![UPat::new(Ops::STACK).named("a"), UPat::cvar("i")])
                .named("idx")
                .allow_any_len(),
            |m, _| {
                let (a, i, idx) = (&m["a"], &m["i"], &m["idx"]);
                let lane = py_index(a.src(), i.val().as_int());
                if idx.src().len() <= 2 {
                    lane
                } else {
                    lane.index(&idx.src()[2..])
                }
            },
        ),
        // INDEX into STACK past the first axis indexes each lane, then selects
        rule(
            UPat::new(Ops::INDEX)
                .src(vec![UPat::new(Ops::STACK).named("a"), UPat::var("i")])
                .named("idx")
                .allow_any_len(),
            |m, _| {
                let (a, i, idx) = (&m["a"], &m["i"], &m["idx"]);
                if idx.src().len() <= 2 {
                    return None;
                }
                let lanes: Vec<UOp> = a.src().iter().map(|x| x.index(&idx.src()[2..])).collect();
                Some(a.with_src(lanes).index(std::slice::from_ref(i)))
            },
        ),
        // INDEX on INDEX is INDEX
        rule(
            UPat::new(Ops::INDEX)
                .src(vec![UPat::new(Ops::INDEX).named("idx1")])
                .allow_any_len()
                .named("idx2"),
            |m, _| {
                let (idx1, idx2) = (&m["idx1"], &m["idx2"]);
                let rest: Vec<UOp> = idx1.src()[1..]
                    .iter()
                    .chain(&idx2.src()[1..])
                    .cloned()
                    .collect();
                rest.iter()
                    .all(|x| x.shape().is_empty())
                    .then(|| idx1.src()[0].index(&rest))
            },
        ),
        // INDEX on shaped INDEX (TODO: this can be more generic)
        rule(
            UPat::new(Ops::INDEX)
                .src(vec![
                    UPat::new(Ops::INDEX).src(vec![UPat::var("buf"), UPat::var("idx1_arg")]),
                ])
                .allow_any_len()
                .named("idx2"),
            |m, _| {
                let (buf, idx1_arg, idx2) = (&m["buf"], &m["idx1_arg"], &m["idx2"]);
                (idx1_arg.shape().len() == idx2.src().len() - 1)
                    .then(|| buf.index(std::slice::from_ref(&idx1_arg.index(&idx2.src()[1..]))))
            },
        ),
    ])
}
