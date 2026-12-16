//! Port of `tinygrad/codegen/opt/heuristic.py` at `cdabdcba`: `hand_coded_optimizations`.
//!
//! Not ported yet (each fails loudly): the IMAGE upcasts and the QCOM workgroups.

use std::cmp::Reverse;
use std::collections::HashSet;

use super::super::super::dtype::Const;
use super::super::super::helpers::{
    IMAGE, TC_MIN_GLOBALS, TC_OPT, TC_SELECT, USE_TC, cov, getenv_int,
};
use super::super::super::uop::Ops;
use super::super::super::uop::ops::{Arg, AxisType, Sint, UOp, sint_prod};
use super::postrange::{KernelOptError, Scheduler, reduceop_op};
use super::{Opt, OptOps};

fn split(axis: usize, amt: i128, t: AxisType) -> Opt {
    Opt {
        op: OptOps::SPLIT,
        axis: Some(axis as i128),
        arg: Arg::tuple([Arg::int(amt), Arg::Axis(t)]),
    }
}

/// An opt tinygrad applies outside a `try`: its `KernelOptError` propagates.
fn must(r: Result<Vec<UOp>, KernelOptError>) -> Vec<UOp> {
    r.unwrap_or_else(|e| panic!("KernelOptError: {}", e.0))
}

fn int(s: &Sint) -> i128 {
    s.as_int()
        .unwrap_or_else(|| panic!("not ported yet: a symbolic dim in hand_coded_optimizations"))
}

/// `x % m == 0` for a dim: a symbolic dim's `%` is a UOp, never equal to 0.
fn divisible(s: &Sint, m: i128) -> bool {
    s.as_int().is_some_and(|i| i.rem_euclid(m) == 0)
}

fn prod_int(k: &Scheduler, axes: &[usize]) -> i128 {
    let fs = k.full_shape();
    int(&sint_prod(
        &axes.iter().map(|&a| fs[a].clone()).collect::<Vec<_>>(),
    ))
}

/// `hand_coded_optimizations(k)`
pub fn hand_coded_optimizations<'r>(k: &Scheduler<'r>) -> Scheduler<'r> {
    // first try the tensor cores
    // NOTE: unless TC_OPT is > 0, we only trigger tensor cores if there's only one reduce axis
    if USE_TC.value() > 0 && (k.axes_of(&[], Some(true)).len() == 1 || TC_OPT.value() >= 1) {
        for axis in 0..3 {
            let mut tk = k.copy();
            // check TC first and apply hand-coded opts if successful
            let tc = Opt {
                op: OptOps::TC,
                axis: Some(axis),
                arg: Arg::tuple([
                    Arg::int(TC_SELECT.value() as i128),
                    Arg::int(TC_OPT.value() as i128),
                    Arg::int(USE_TC.value() as i128),
                ]),
            };
            let mut rngs = match tk.apply_opt(&tc, true) {
                Ok(r) => {
                    cov!();
                    r
                }
                Err(_) => {
                    cov!();
                    continue;
                }
            };
            let split_tc = |tk: &mut Scheduler<'r>,
                            rngs: &mut Vec<UOp>,
                            idx: usize,
                            size: i128,
                            atype: AxisType| {
                let pos = tk
                    .rngs()
                    .iter()
                    .position(|x| *x == rngs[idx])
                    .expect("ValueError: not in list");
                rngs[idx] = must(tk.apply_opt(&split(pos, size, atype), true)).remove(0);
            };
            let first_divisor = |r: &UOp, sizes: &[i128]| {
                sizes
                    .iter()
                    .copied()
                    .find(|&sz| r.src()[0].divides(sz).is_some())
            };
            if TC_MIN_GLOBALS.on() {
                // attempt to upcast M, local N, upcast N, skipping upcast N if we'd end up with too few globals
                cov!();
                if let Some(size) = first_divisor(&rngs[1], &[5, 4, 3, 2]) {
                    split_tc(&mut tk, &mut rngs, 1, size, AxisType::UPCAST);
                }
                if let Some(size) = first_divisor(&rngs[0], &[4, 2]) {
                    split_tc(&mut tk, &mut rngs, 0, size, AxisType::LOCAL);
                }
                if let Some(size) = first_divisor(&rngs[0], &[5, 4, 3, 2])
                    && prod_int(&tk, &tk.axes_of(&[AxisType::GLOBAL], None))
                        >= size * TC_MIN_GLOBALS.value() as i128
                {
                    cov!();
                    split_tc(&mut tk, &mut rngs, 0, size, AxisType::UPCAST);
                }
            } else {
                // attempt to upcast M, N, local N
                for i in [1, 0] {
                    if let Some(size) = first_divisor(&rngs[i], &[5, 4, 3, 2]) {
                        cov!();
                        split_tc(&mut tk, &mut rngs, i, size, AxisType::UPCAST);
                    }
                }
                if let Some(size) = first_divisor(&rngs[0], &[4, 2]) {
                    cov!();
                    split_tc(&mut tk, &mut rngs, 0, size, AxisType::LOCAL);
                }
            }
            return tk;
        }
    }

    // make a copy so it does not mutate the input
    let mut k = k.copy();

    // upcast float4 images, this must be early so we don't accidentally add locals before the upcast
    if IMAGE.on() {
        panic!("not ported yet: the IMAGE upcasts of hand_coded_optimizations");
    }

    // should use matvec - TODO: adjust/tune based on the wide vs tall/large vs small mat
    let (mv_blocksize, mv_threads_per_row, mv_rows_per_thread) = (
        getenv_int("MV_BLOCKSIZE", 4) as i128,
        getenv_int("MV_THREADS_PER_ROW", 8) as i128,
        getenv_int("MV_ROWS_PER_THREAD", 4) as i128,
    );
    if k.ren.has_local
        && getenv_int("MV", 1) != 0
        && (mv_blocksize > 1 || mv_threads_per_row > 1 || mv_rows_per_thread > 1)
        && let Some(reduceop) = k.reduceop()
        && reduceop_op(&reduceop) == Ops::ADD
        && k.full_shape().len() >= 2
        && k.ren.has_shared
        && reduceop.src()[0].op() == Ops::MUL
        && reduceop.src()[0].src()[0].op() == Ops::INDEX
        && reduceop.src()[0].src()[1].op() == Ops::INDEX
    {
        cov!();
        let mulop = &reduceop.src()[0];
        let (idx0, idx1) = (
            mulop.src()[0].src()[1].get_idx(),
            mulop.src()[1].src()[1].get_idx(),
        );
        let reduce_axes = k.axes_of(&[AxisType::WEAK], Some(true));
        if !reduce_axes.is_empty() {
            let first_reduce_rng = k.rngs()[reduce_axes[0]].clone();
            let r1 = idx1.ranges();
            if idx0.split_uop(Ops::ADD).contains(&first_reduce_rng)
                && idx0.ranges().iter().all(|r| r1.contains(r))
            {
                for global_idx in k.axes_of(&[AxisType::GLOBAL], None) {
                    if first_reduce_rng.src()[0]
                        .divides(mv_threads_per_row)
                        .is_some()
                        && divisible(
                            &k.full_shape()[global_idx],
                            mv_blocksize * mv_rows_per_thread,
                        )
                    {
                        cov!();
                        if mv_threads_per_row > 1
                            && k.apply_opt(
                                &split(reduce_axes[0], mv_threads_per_row, AxisType::LOCAL),
                                true,
                            )
                            .is_err()
                        {
                            cov!();
                        }
                        if mv_blocksize > 1 {
                            must(k.apply_opt(
                                &split(global_idx, mv_blocksize, AxisType::LOCAL),
                                true,
                            ));
                        }
                        if mv_rows_per_thread > 1 {
                            must(k.apply_opt(
                                &split(global_idx, mv_rows_per_thread, AxisType::UPCAST),
                                true,
                            ));
                        }
                        return k;
                    }
                }
            }
        }
    }

    // are we grouping? (requires local shape support)
    let limit = if k.ren.target.device == "QCOM" {
        240
    } else {
        2048
    };
    if prod_int(&k, &k.upcastable_dims(Some(false))) <= limit {
        cov!();
        for axis in k.axes_of(&[AxisType::WEAK], Some(true)).into_iter().take(3) {
            let top = Opt {
                op: OptOps::SPLIT,
                axis: Some(axis as i128),
                arg: Arg::tuple([
                    Arg::int(16),
                    Arg::Axis(AxisType::LOCAL),
                    Arg::Const(Const::Bool(true)),
                ]),
            };
            if k.apply_opt(&top, true).is_ok() {
                cov!();
                break;
            }
            cov!();
        }
    }

    // no more opt if we are grouping
    if k.group_for_reduces() > 0 {
        cov!();
        return k;
    }

    // **** below this line need to be optional and benchmarked ****

    // if there are small dims with lots of valid masks, upcast them (they might be from Tensor.stack)
    let mut to_upcast: Vec<usize> = vec![];
    let where_gate_rngs: HashSet<UOp> = k
        .ast
        .backward_slice()
        .iter()
        .filter(|u| u.op() == Ops::WHERE)
        .flat_map(|u| u.src()[0].ranges())
        .collect();
    // upcast leading axes first (hack-ish for winograd; we actually want to upcast masked axes with low stride first)
    let (fs, rngs) = (k.full_shape(), k.rngs());
    for axis in k.upcastable_dims(Some(false)) {
        // for Schedule, we check if the range is used in INDEX gates or WHERE gates
        let is_masked = where_gate_rngs.contains(&rngs[axis]);
        let sz = int(&fs[axis]);
        let prev: i128 = to_upcast.iter().map(|&j| int(&fs[j])).product();
        if sz <= 7 && is_masked && prev * sz <= 7 * 7 {
            cov!();
            to_upcast.push(axis);
        }
    }
    for &axis in to_upcast.iter().rev() {
        must(k.apply_opt(&split(axis, 0, AxisType::UPCAST), true));
    }

    // potentially do more upcasts of non reduce axes based on a heuristic
    let is_dsp = k.ren.target.device == "DSP";
    let mut upcasted_axis: HashSet<usize> = HashSet::new();
    while prod_int(&k, &k.upcastable_dims(Some(false))) >= 1024 && int(&k.upcast_size()) < 32 {
        let mut xb_choices: Vec<(i128, i128, usize, i128)> = vec![];
        let amounts: Vec<i128> = if is_dsp {
            if upcasted_axis.is_empty() {
                vec![128]
            } else {
                vec![]
            }
        } else {
            vec![3, 4]
        };
        let (fs, rngs, bufs) = (k.full_shape(), k.rngs(), k.bufs());
        let upcast_rngs: Vec<UOp> = k
            .axes_of(&[AxisType::UPCAST], None)
            .iter()
            .map(|&a| rngs[a].clone())
            .collect();
        // consider all upcastable axes with 3 or 4 upcast (128 on the DSP)
        for axis in k.upcastable_dims(Some(false)) {
            for &upcast_amount in &amounts {
                // if we haven't upcasted it, it mods, and buffer has stride 0 on axis while having no stride 0 in the upcasted axis already
                if upcasted_axis.contains(&axis) || int(&fs[axis]).rem_euclid(upcast_amount) != 0 {
                    continue;
                }
                let rng = &rngs[axis];
                let idxs: Vec<(UOp, Vec<UOp>)> = bufs
                    .iter()
                    .map(|b| {
                        let idx = b.src()[1].get_idx();
                        let bs = idx.backward_slice();
                        (idx, bs)
                    })
                    .collect();
                if idxs
                    .iter()
                    .any(|(_, bs)| !bs.contains(rng) && upcast_rngs.iter().all(|r| bs.contains(r)))
                {
                    let (mut num_strides, mut sum_strides) = (0i128, 0i128);
                    for (idx, bs) in &idxs {
                        if bs.contains(rng) {
                            num_strides += 1;
                        }
                        for c in idx.split_uop(Ops::ADD) {
                            if c == *rng {
                                sum_strides += 1;
                            }
                            if c.op() == Ops::MUL
                                && c.src()[0] == *rng
                                && c.src()[1].op() == Ops::CONST
                            {
                                sum_strides += c.src()[1].val().as_int();
                            }
                            if c.op() == Ops::MUL
                                && c.src()[1] == *rng
                                && c.src()[0].op() == Ops::CONST
                            {
                                sum_strides += c.src()[0].val().as_int();
                            }
                        }
                    }
                    cov!();
                    xb_choices.push((num_strides, sum_strides, axis, upcast_amount));
                }
            }
        }
        if xb_choices.is_empty() {
            cov!();
            break;
        }
        xb_choices.sort();
        must(k.apply_opt(
            &split(xb_choices[0].2, xb_choices[0].3, AxisType::UPCAST),
            true,
        ));
        upcasted_axis.insert(xb_choices[0].2);
    }

    // if last reduce dim is small(ish), loop unroll the reduce
    // NOTE: this can fail on multireduce with mismatching dimensions, this is okay
    let unrolled = (|| -> Result<(), KernelOptError> {
        let axes = k.upcastable_dims(Some(true));
        let us = int(&k.upcast_size());
        if !axes.is_empty()
            && (us <= 4 || k.axes_of(&[AxisType::UPCAST], Some(true)).is_empty())
            && us < 64
        {
            let s = int(&k.full_shape()[*axes.last().unwrap()]);
            if s <= 32 {
                cov!();
                k.apply_opt(&split(*axes.last().unwrap(), 0, AxisType::UPCAST), true)?;
                // if it's small, upcast a second reduce dimension too
                let axes = k.upcastable_dims(Some(true));
                if !axes.is_empty() && s <= 3 && int(&k.full_shape()[*axes.last().unwrap()]) <= 3 {
                    cov!();
                    k.apply_opt(&split(*axes.last().unwrap(), 0, AxisType::UPCAST), true)?;
                }
            } else if int(&k.full_shape()[*axes.last().unwrap()]) % 4 == 0 {
                cov!();
                k.apply_opt(&split(*axes.last().unwrap(), 4, AxisType::UPCAST), true)?;
            }
        }
        Ok(())
    })();
    if unrolled.is_err() {
        cov!();
    }

    // if nothing at all is upcasted and it's easy to, do an upcast
    let axes = k.upcastable_dims(Some(false));
    if k.axes_of(&[AxisType::UPCAST], None).is_empty()
        && !axes.is_empty()
        && int(&k.full_shape()[*axes.last().unwrap()]) % 4 == 0
    {
        cov!();
        must(k.apply_opt(&split(*axes.last().unwrap(), 4, AxisType::UPCAST), true));
    }

    // **** local groups ****

    if k.ren.has_local {
        if k.ren.target.device == "QCOM" {
            panic!("not ported yet: the QCOM workgroups of hand_coded_optimizations");
        }
        // prioritize making expand axes local
        let (rngs, bufs) = (k.rngs(), k.bufs());
        let mut local_axis_ranking: Vec<(bool, usize)> = k
            .axes_of(&[AxisType::GLOBAL, AxisType::WEAK], Some(false))
            .into_iter()
            .filter(|&axis| rngs[axis].src()[0].op() == Ops::CONST)
            .map(|axis| {
                (
                    bufs.iter()
                        .any(|b| !b.src()[1].get_idx().backward_slice().contains(&rngs[axis])),
                    axis,
                )
            })
            .collect();
        local_axis_ranking.sort_by_key(|&(b, a)| (Reverse(b), Reverse(a)));
        let fs = k.full_shape();
        let mut to_local: Vec<(UOp, i128)> = vec![];
        for (_, axis) in local_axis_ranking {
            let local_size: i128 = to_local.iter().map(|(_, sz)| *sz).product();
            let mut cands: Vec<i128> = if axis == 0 { vec![32] } else { vec![] };
            cands.extend([16, 8, 4, 3, 2]);
            if let Some(local_sz) = cands
                .into_iter()
                .find(|&x| divisible(&fs[axis], x) && local_size * x <= 128)
            {
                cov!();
                to_local.push((rngs[axis].clone(), local_sz));
            }
        }
        to_local.truncate(3);
        let pos = |r: &UOp, rngs: &[UOp]| {
            rngs.iter()
                .position(|x| x == r)
                .expect("ValueError: not in list")
        };
        to_local.sort_by_key(|(r, _)| pos(r, &rngs));
        for (rng, local_sz) in to_local {
            let i = pos(&rng, &k.rngs());
            must(k.apply_opt(&split(i, local_sz, AxisType::LOCAL), true));
        }
    }

    k
}
