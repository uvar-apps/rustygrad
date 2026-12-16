//! Port of `tinygrad/codegen/late/gater.py` at `cdabdcba`.
// this is a temporary intermediate step while we remove this index style

use super::super::super::dtype::{Const, DType};
use super::super::super::mixin::dtype::DTypeMixin;
use super::super::super::mixin::elementwise::ElementwiseMixin;
use super::super::super::uop::Ops;
use super::super::super::uop::ops::{Arg, UOp};
use super::super::super::uop::pattern::{PatternMatcher, UPat, rule};

fn move_where_load(l: &UOp, a: &UOp) -> UOp {
    l.with_src(vec![
        l.src()[0].clone(),
        a.cast(l.dtype()),
        l.src()[2].clone(),
    ])
}
fn ungate(x: &UOp, gate: &UOp) -> UOp {
    x.with_src(
        x.src()
            .iter()
            .map(|s| {
                if s.op() == Ops::WHERE && s.src()[0] == *gate && s.src()[2].is_invalid() {
                    s.src()[1].clone()
                } else {
                    s.clone()
                }
            })
            .collect(),
    )
}
fn gated_mop() -> UPat {
    UPat::ops(&[Ops::INDEX, Ops::SHRINK])
        .src(vec![
            UPat::any_uop(),
            UPat::var("gate").where_(
                UPat::any_uop(),
                UPat::any_uop().arg(Arg::Const(Const::Invalid)),
            ),
        ])
        .named("mop")
        .allow_any_len()
}

thread_local! {
    static PM_MOVE_GATES_FROM_INDEX: PatternMatcher = PatternMatcher::new(vec![
        // here we create the alt value for load to be 0s and remove the where Invalid
        rule(gated_mop().load(vec![]).named("l"), |m, _| {
            let (mop, gate, l) = (&m["mop"], &m["gate"], &m["l"]);
            ungate(mop, gate).load(&[l.vconst_like(Const::Int(0)), gate.clone()])
        }),
        rule(gated_mop().store(vec![UPat::var("data")]), |m, _| {
            let (mop, gate, data) = (&m["mop"], &m["gate"], &m["data"]);
            ungate(mop, gate).store(data, Some(gate))
        }),
        // Where after gated load becomes alt value
        rule(
            UPat::var("gate").where_(
                UPat::any_uop().load(vec![UPat::any_uop(), UPat::var_dt("gate", &[DType::Bool])]).named("l"),
                UPat::var("a"),
            ),
            |m, _| move_where_load(&m["l"], &m["a"]),
        ),
        rule(
            UPat::var("gate").where_(
                UPat::var("a"),
                UPat::any_uop().load(vec![UPat::any_uop(), UPat::var_dt("gate", &[DType::Bool]).bitwise_not()]).named("l"),
            ),
            |m, _| move_where_load(&m["l"], &m["a"]),
        ),
    ]);
}

/// `pm_move_gates_from_index`
pub fn pm_move_gates_from_index() -> PatternMatcher {
    PM_MOVE_GATES_FROM_INDEX.with(|p| p.clone())
}
