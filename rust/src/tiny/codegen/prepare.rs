//! Port of `tinygrad/codegen/prepare.py` at `cdabdcba`: movement ops on INDEX and the value bitcast.
//!
//! Not yet ported: the scheduler's preparation (`prepare_rangeify`, `forward_call_outputs`,
//! `pm_fold_moved_after`, `split_reduceop`, `resolve_function` and the anonymous stores), which
//! the custom-kernel path does not use.

use super::super::dtype::{AddrSpace, Const, to_dtype};
use super::super::helpers::{dedup, is_disk_device};
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::mixin::movement::MovementMixin;
use super::super::uop::ops::{Device, MArg, Sint, UOp, sint_floordiv};
use super::super::uop::pattern::{PatternMatcher, UPat, graph_rewrite, rule};
use super::super::uop::symbolic::symbolic;
use super::super::uop::{Ops, group};
use super::indexing::apply_movement_op;

/// `_valid(i)`: an index is invalid where its valid is false, the gates inside the index math are lifted out first
pub fn valid_of(i: &UOp) -> UOp {
    let i = if i.get_idx().backward_slice().iter().any(|x| x.is_invalid()) {
        graph_rewrite(i, &symbolic(), None, false, Some("lift gates"))
    } else {
        i.clone()
    };
    i.get_valid()
}

fn sint_eq(a: &Sint, b: &Sint) -> bool {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => x == y,
        (Sint::UOp(u), Sint::UOp(v)) => u == v,
        _ => false,
    }
}

/// `_mop_index(r, idx)`: a movement op on INDEX, as the index math it stands for.
pub fn mop_index(r: &UOp, idx: &UOp) -> Option<UOp> {
    let idxs = &idx.src()[1..];
    let r_shape = r.shape();
    let mut in_shape: Vec<Sint> = r.src()[0].shape().to_vec();
    let mut arg = r.marg();
    let partial = idxs.len() != r_shape.len();
    if partial {
        let tail = &r_shape[idxs.len()..];
        let src_prefix = in_shape.len() as isize - tail.len() as isize;
        if r.op() != Ops::RESHAPE
            || src_prefix < 0
            || in_shape[src_prefix as usize..].len() != tail.len()
            || !in_shape[src_prefix as usize..]
                .iter()
                .zip(tail)
                .all(|(a, b)| sint_eq(a, b))
        {
            return None;
        }
        in_shape.truncate(src_prefix as usize);
        arg = MArg::Shape(r_shape[..idxs.len()].to_vec());
    }
    let new_idxs = apply_movement_op(r.op(), &in_shape, &arg, idxs);
    let mut kept = vec![UOp::konst(Const::Bool(true), None)];
    for i in &new_idxs {
        kept.extend(valid_of(i).split_uop(Ops::AND));
    }
    let dropped = dedup(
        idxs.iter()
            .flat_map(|i| valid_of(i).split_uop(Ops::AND))
            .filter(|c| !kept.contains(c))
            .collect::<Vec<_>>(),
    );
    let ret = r.src()[0].index_with(&new_idxs, idx.arg().clone());
    if partial && ret.shape() != idx.shape() {
        return None;
    }
    // the gates the movement op dropped from the indexes still gate the value
    Some(if dropped.is_empty() {
        ret
    } else {
        dropped[0]
            .uprod(&dropped[1..])
            .where_(&ret, ret.dtype().konst(Const::Int(0)))
    })
}

/// `expand_bitcast(bc)`: a shape-changing bitcast of a value, as shifts and ors of the narrower words.
pub fn expand_bitcast(bc: &UOp) -> Option<UOp> {
    let x = &bc.src()[0];
    let (ns, os) = (bc.dtype().itemsize(), x.dtype().itemsize());
    let on_disk = matches!(x.device(), Some(Device::One(d)) if is_disk_device(&[d.to_string()]));
    if ns == os || on_disk {
        return None;
    }
    let uint = |bytes: usize| to_dtype(&format!("uint{}", 8 * bytes));
    let (new_uint, tmp) = (uint(ns), x.bitcast(uint(os)));
    if ns > os {
        let rate = ns / os;
        let shape = x.shape();
        let mut s: Vec<Sint> = shape[..shape.len() - 1].to_vec();
        s.push(sint_floordiv(
            &shape[shape.len() - 1],
            &Sint::Int(rate as i128),
        ));
        s.push(Sint::Int(rate as i128));
        let tmp = tmp.reshape(&s);
        let parts: Vec<UOp> = (0..rate)
            .map(|i| {
                let mut arg = vec![None; tmp.ndim() - 1];
                arg.push(Some((Sint::Int(i as i128), Sint::Int(i as i128 + 1))));
                tmp.shrink(&arg).cast(new_uint).lshift((8 * i * os) as i128)
            })
            .collect();
        return Some(
            parts[0]
                .usum(&parts[1..])
                .squeeze(Some(&[-1]))
                .bitcast(bc.dtype()),
        );
    }
    let parts: Vec<UOp> = (0..os / ns)
        .map(|i| tmp.rshift((8 * i * ns) as i128))
        .collect();
    Some(
        UOp::stack_dim(parts, -1)
            .flatten(-2, -1)
            .cast(new_uint)
            .bitcast(bc.dtype()),
    )
}

/// `in_memory(u)`
pub fn in_memory(u: &UOp) -> bool {
    matches!(
        u.addrspace(),
        Some(AddrSpace::Global | AddrSpace::Local | AddrSpace::Reg)
    )
}

thread_local! {
    static PM_MOPS: PatternMatcher = PatternMatcher::new(vec![
        // handle movement ops on INDEX
        rule(UPat::opset(group::MOVEMENT).named("r").f_named(Ops::INDEX, "idx").allow_any_len(), |m, _| mop_index(&m["r"], &m["idx"])),
        // A store through a padded view gates the destination index, not its loaded value.
        rule(
            UPat::var("a").where_(UPat::var("b").where_(UPat::var("dst"), 0), UPat::var("pad")).store(vec![UPat::var("val")]),
            |m, _| {
                m["pad"].is_invalid().then(|| m["a"].bitwise_and(&m["b"]).where_(&m["dst"], 0).store(&m["val"], None))
            },
        ),
        rule(
            UPat::var("cond").where_(UPat::var("buf").index(vec![UPat::var("idx")]), 0).store(vec![UPat::var("val")]),
            |m, _| m["buf"].index(&[m["idx"].valid(&m["cond"])]).store(&m["val"], None),
        ),
        // storage moves movement ops and INDEX after AFTER
        rule(UPat::opset(group::MOVEMENT.with(&[Ops::INDEX])).named("r").after(vec![]).named("a").allow_any_len(), |m, _| {
            let (r, a) = (&m["r"], &m["a"]);
            if r.addrspace() == Some(AddrSpace::Alu) {
                return None;
            }
            let mut asrc = vec![r.src()[0].clone()];
            asrc.extend(a.src()[1..].iter().cloned());
            let mut src = vec![a.with_src(asrc)];
            src.extend(r.src()[1..].iter().cloned());
            Some(UOp::new(r.op(), src, r.arg().clone()))
        }),
        // a value keeps AFTER outside INDEX
        rule(UPat::new(Ops::INDEX).src(vec![UPat::new(Ops::AFTER).named("a")]).allow_any_len().named("x"), |m, _| {
            let (a, x) = (&m["a"], &m["x"]);
            (a.addrspace() == Some(AddrSpace::Alu)).then(|| a.src()[0].index(&x.src()[1..]).after(&a.src()[1..]))
        }),
        rule(UPat::opset(group::MOVEMENT).named("r").end(vec![]).named("a").allow_any_len(), |m, _| {
            let (r, a) = (&m["r"], &m["a"]);
            let mut src = vec![r.src()[0].clone()];
            src.extend(a.src()[1..].iter().cloned());
            a.with_src(src)
        }),
    ]);

    // a shape-changing bitcast of memory reinterprets the pointer, of a value it is expanded here (custom kernels bypass the scheduler)
    static PM_EXPAND_VALUE_BITCAST: PatternMatcher = PatternMatcher::new(vec![rule(UPat::new(Ops::BITCAST).named("bc"), |m, _| {
        if in_memory(&m["bc"]) { None } else { expand_bitcast(&m["bc"]) }
    })]);
}

/// `pm_mops`
pub fn pm_mops() -> PatternMatcher {
    PM_MOPS.with(|p| p.clone())
}
/// `pm_expand_value_bitcast` (from `codegen/__init__.py`)
pub fn pm_expand_value_bitcast() -> PatternMatcher {
    PM_EXPAND_VALUE_BITCAST.with(|p| p.clone())
}
