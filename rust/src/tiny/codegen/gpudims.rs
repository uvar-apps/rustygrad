//! Port of `tinygrad/codegen/gpudims.py` at `cdabdcba`.

use std::collections::HashMap;

use super::super::dtype::AddrSpace;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::renderer::Renderer;
use super::super::uop::Ops;
use super::super::uop::ops::{Arg, AxisType, Sint, UOp, ssimplify};
use super::super::uop::pattern::{PatternMatcher, UPat, rule};
use super::indexing::{py_sadd, py_smul};
use super::late::linearizer::pm_split_ends;

fn dim_max(d: &Sint) -> i128 {
    match d {
        Sint::Int(i) => *i,
        Sint::UOp(u) => u.vmax().as_int(),
    }
}

/// `math.prod` over sints: `1 * a * b ...` in Python operand order.
fn sprod(x: &[Sint]) -> Sint {
    x.iter().fold(Sint::Int(1), |acc, s| py_smul(&acc, s))
}

fn group_dims(dims: &[Sint], max_sizes: &[i128]) -> Option<Vec<Sint>> {
    let mut dims = dims.to_vec();
    while dims.len() > max_sizes.len() || dims.iter().zip(max_sizes).any(|(d, m)| dim_max(d) > *m) {
        let mut merged = false;
        for (i, m) in max_sizes.iter().enumerate() {
            if i + 1 < dims.len() && dim_max(&dims[i]) * dim_max(&dims[i + 1]) <= *m {
                let mut nd = dims[..i].to_vec();
                nd.push(py_smul(&dims[i], &dims[i + 1]));
                nd.extend_from_slice(&dims[i + 2..]);
                dims = nd;
                merged = true;
                break;
            }
        }
        if !merged {
            return None;
        }
    }
    Some(dims)
}

/// `d <= m` as Python's `bool` takes it: a symbolic dim folds through its bounds or raises.
fn dim_le(d: &Sint, m: i128) -> bool {
    match d {
        Sint::Int(i) => *i <= m,
        Sint::UOp(u) => u.le(m).eval_bool(),
    }
}

fn split_dims(dims: &[Sint], max_sizes: &[i128]) -> Vec<Sint> {
    if dims.iter().zip(max_sizes).all(|(d, &m)| dim_le(d, m)) {
        return dims.to_vec();
    }
    let ints: Vec<i128> = dims
        .iter()
        .map(|d| {
            d.as_int()
                .expect("not ported yet: splitting a symbolic dim")
        })
        .collect();
    let mut d = ints.clone();
    d.resize(3.max(d.len()), 1);
    let n = d.len();
    for i in 0..n {
        while d[i] > max_sizes[i] {
            let lim = (d[i] as f64).sqrt().ceil() as i128;
            let div = (2..=lim).find(|x| d[i] % x == 0).unwrap_or(1);
            if div == 1 {
                panic!("RuntimeError: cannot limit dim dims={ints:?}, max_sizes={max_sizes:?}");
            }
            d[i] /= div;
            d[(i + 1) % n] *= div;
        }
    }
    let keep = if d[2] == 1 { 2 } else { d.len() };
    d[..keep].iter().map(|&x| Sint::Int(x)).collect()
}

/// `get_grouped_dims(prefix, dims, max_sizes, reverse)`
pub fn get_grouped_dims(
    prefix: &str,
    dims: &[Sint],
    max_sizes: Option<&[i128]>,
    reverse: bool,
) -> Vec<Sint> {
    if reverse {
        let rev: Vec<Sint> = dims.iter().rev().cloned().collect();
        let mut out = get_grouped_dims(prefix, &rev, max_sizes, false);
        out.reverse();
        return out;
    }
    let limited = match max_sizes {
        None => dims.to_vec(),
        Some(ms) => {
            // try to group first: (a, b, c, d) -> (ab, c, d)
            let limited = match group_dims(dims, ms) {
                Some(g) if !g.is_empty() => g,
                _ => dims.to_vec(),
            };
            // check if grouping failed
            if limited.len() > ms.len() {
                panic!("RuntimeError: cannot limit dim dims={dims:?}, max_sizes={ms:?}");
            }
            // try to split up dims: (a,) -> (b, c)
            if limited == dims {
                split_dims(dims, ms)
            } else {
                limited
            }
        }
    };
    // Keep hardware axes as ranges through index lowering. The axis id is the hardware dimension.
    let axis_type = if prefix == "gidx" {
        AxisType::GLOBAL
    } else {
        AxisType::LOCAL
    };
    let raw_idxs: Vec<UOp> = limited
        .iter()
        .enumerate()
        .map(|(i, s)| {
            UOp::range(
                s.clone(),
                Arg::int(i as i128),
                axis_type,
                super::super::dtype::DType::WeakInt,
            )
        })
        .collect();
    // sum(idx * math.prod(limited[i+1:]) for i,idx in enumerate(raw_idxs)), starting from 0
    let flat = raw_idxs
        .iter()
        .enumerate()
        .fold(Sint::Int(0), |acc, (i, idx)| {
            py_sadd(
                &acc,
                &py_smul(&Sint::UOp(idx.clone()), &sprod(&limited[i + 1..])),
            )
        });
    let flat = match flat {
        Sint::UOp(u) => u,
        // sum([]) is 0, and there is nothing to index
        Sint::Int(_) => return vec![],
    };
    (0..dims.len())
        .map(|i| {
            let q = uop_floordiv(&flat, &sprod(&dims[i + 1..]));
            if i == 0 {
                ssimplify(&Sint::UOp(q))
            } else {
                ssimplify(&Sint::UOp(uop_mod(&q, &dims[i])))
            }
        })
        .collect()
}

fn uop_floordiv(u: &UOp, s: &Sint) -> UOp {
    match s {
        Sint::Int(i) => u.floordiv(*i),
        Sint::UOp(v) => u.floordiv(v),
    }
}
fn uop_mod(u: &UOp, s: &Sint) -> UOp {
    match s {
        Sint::Int(i) => u.mod_(*i),
        Sint::UOp(v) => u.mod_(v),
    }
}

type RangeKey = (AxisType, Vec<i128>);
fn rkey(x: &UOp) -> RangeKey {
    (x.axis_type(), x.axis_id())
}

fn group_gpudims(ctx: &Renderer, s: &UOp) -> Option<UOp> {
    if s.arg().is_none() {
        return None;
    }
    let s_topo = s.toposort();
    if s_topo.iter().any(|x| x.op() == Ops::SPECIAL) {
        return None;
    }

    // get ranges: {x.arg: x}, the last one wins
    let mut all_ranges: Vec<(Arg, UOp)> = vec![];
    for x in s_topo.iter().filter(|x| x.op() == Ops::RANGE) {
        match all_ranges.iter_mut().find(|(k, _)| k == x.arg()) {
            Some(e) => e.1 = x.clone(),
            None => all_ranges.push((x.arg().clone(), x.clone())),
        }
    }
    let get = |a: &Arg| {
        all_ranges
            .iter()
            .find(|(k, _)| k == a)
            .map(|(_, v)| v.clone())
            .unwrap()
    };

    // extract global/local dims
    let mut global: Vec<&UOp> = all_ranges
        .iter()
        .map(|(_, x)| x)
        .filter(|x| x.axis_type() == AxisType::GLOBAL)
        .collect();
    global.sort_by_key(|x| rkey(x));
    let global_dims: Vec<Arg> = global.iter().map(|x| x.arg().clone()).collect();
    // WARP maps to hardware dimension zero, independently of nesting order.
    let mut local: Vec<&UOp> = all_ranges
        .iter()
        .map(|(_, x)| x)
        .filter(|x| matches!(x.axis_type(), AxisType::WARP | AxisType::LOCAL))
        .collect();
    local.sort_by_key(|x| (x.axis_type() != AxisType::WARP, x.axis_id()));
    let local_dims: Vec<Arg> = local.iter().map(|x| x.arg().clone()).collect();
    if global_dims.is_empty() && local_dims.is_empty() {
        return None;
    }

    // get global and local shape
    let global_shape: Vec<Sint> = global_dims
        .iter()
        .map(|r| ssimplify(&Sint::UOp(get(r).src()[0].clone())))
        .collect();
    let local_shape: Vec<Sint> = local_dims
        .iter()
        .map(|r| ssimplify(&Sint::UOp(get(r).src()[0].clone())))
        .collect();

    // define indexes for GPU-like execution
    // if we got a WARP, set the local_max to it so it does not fold with other dims
    let local_max: Option<Vec<i128>> = match &ctx.local_max {
        Some(lm) if !local_dims.is_empty() && get(&local_dims[0]).axis_type() == AxisType::WARP => {
            let mut v = vec![
                local_shape[0]
                    .as_int()
                    .expect("not ported yet: a symbolic WARP dim"),
            ];
            v.extend_from_slice(&lm[1..]);
            Some(v)
        }
        lm => lm.clone(),
    };
    let local_idxs = get_grouped_dims("lidx", &local_shape, local_max.as_deref(), false);
    let hw_local: Vec<i128> = local_idxs
        .iter()
        .filter_map(|u| match u {
            Sint::UOp(u) if u.op() == Ops::RANGE => Some(dim_max(&Sint::UOp(u.src()[0].clone()))),
            _ => None,
        })
        .collect();
    let global_max: Option<Vec<i128>> = match &ctx.global_prod_max {
        None => ctx.global_max.clone(),
        Some(pm) => {
            let gm = ctx.global_max.as_ref().unwrap_or(pm);
            let mut l = hw_local.clone();
            l.extend([1, 1, 1]);
            Some(
                gm.iter()
                    .zip(pm)
                    .zip(l)
                    .map(|((g, p), l)| (*g).min(p.div_euclid(l)))
                    .collect(),
            )
        }
    };
    let mut idxs = get_grouped_dims("gidx", &global_shape, global_max.as_deref(), true);
    idxs.extend(local_idxs);

    // apply to multiple ranges
    let all_dims: Vec<Arg> = global_dims
        .iter()
        .chain(local_dims.iter())
        .cloned()
        .collect();
    let mut subs: HashMap<UOp, UOp> = HashMap::new();
    let mut masks: HashMap<UOp, UOp> = HashMap::new();
    for r in &s_topo {
        // look for local INDEXes that are not used in the GLOBAL store, then add them as an INVALID
        if r.op() == Ops::STORE {
            let idx = &r.src()[0];
            if !idx.src().is_empty() && idx.src()[0].addrspace() == Some(AddrSpace::Global) {
                let iranges = idx.ranges();
                let missing_locals: Vec<UOp> = local_dims
                    .iter()
                    .map(&get)
                    .filter(|x| !iranges.contains(x))
                    .collect();
                if !missing_locals.is_empty() {
                    assert!(idx.src().len() == 2, "index has 2 sources");
                    let eqs: Vec<UOp> = missing_locals.iter().map(|x| x.eq_(0)).collect();
                    let mask = eqs[0].uprod(&eqs[1..]);
                    masks.insert(
                        idx.clone(),
                        idx.with_src(vec![idx.src()[0].clone(), idx.src()[1].valid(&mask)]),
                    );
                }
            }
        }
        if r.op() != Ops::RANGE {
            continue;
        }
        if let Some(ii) = all_dims.iter().position(|a| a == r.arg()) {
            match &idxs[ii] {
                Sint::UOp(u) => subs.insert(r.clone(), u.clone()),
                Sint::Int(i) => {
                    panic!("not ported yet: a hardware index that simplified to the int {i}")
                }
            };
        }
    }
    // Hardware ids may coincide with logical ids: replace ranges simultaneously, including those in the new masks.
    Some(
        s.substitute(&masks, None, false)
            .substitute(&subs, None, true),
    )
}

thread_local! {
    // Run once: grouping creates new GLOBAL/LOCAL ranges, which must not be grouped again.
    static PM_GROUP_GPUDIMS: PatternMatcher = PatternMatcher::new(vec![rule(UPat::new(Ops::SINK).named("s"), |m, ctx| {
        group_gpudims(ctx.downcast_ref::<Renderer>().expect("a Renderer ctx"), &m["s"])
    })]);

    static PM_RANGE_TO_SPECIAL: PatternMatcher = PatternMatcher::new(vec![rule(UPat::new(Ops::RANGE).named("r"), |m, _| {
        let r = &m["r"];
        matches!(r.axis_type(), AxisType::GLOBAL | AxisType::LOCAL).then(|| {
            let p = if r.axis_type() == AxisType::GLOBAL { "g" } else { "l" };
            r.replace(Some(Ops::SPECIAL), None, Some(Arg::str(&format!("{p}idx{}", r.axis_id().last().unwrap()))))
        })
    })]).plus(&pm_split_ends());
}

/// `pm_group_gpudims` (ctx: the [`Renderer`])
pub fn pm_group_gpudims() -> PatternMatcher {
    PM_GROUP_GPUDIMS.with(|p| p.clone())
}
/// `pm_range_to_special`
pub fn pm_range_to_special() -> PatternMatcher {
    PM_RANGE_TO_SPECIAL.with(|p| p.clone())
}
