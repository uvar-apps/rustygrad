//! The matchers of `tinygrad/codegen/__init__.py` at `cdabdcba` that `full_rewrite_to_sink` runs:
//! the expander, reduce lowering, local buffers, broadcast/load expansion, devectorizing, float
//! ALU casts, implicit barriers and param numbering.

use std::any::Any;
use std::collections::HashMap;

use super::super::dtype::{AddrSpace, Const};
use super::super::helpers::all_same;
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::mixin::movement::MovementMixin;
use super::super::uop::movement::mop_cleanup;
use super::super::uop::ops::{Arg, AxisType, Sint, UOp, broadcast_shape, identity_element};
use super::super::uop::pattern::{PatternMatcher, UPat, rule};
use super::super::uop::symbolic::pm_clean_up_group_sink;
use super::super::uop::{Ops, group};
use super::indexing::{BufferizeOpts, argsort, stack_select};
use super::prepare::{in_memory, mop_index, pm_mops};
use super::simplify::pm_flatten_range;

/// `itertools.count`: the slot counter "remove reduces" and "add local buffers" share.
pub struct Slots(pub i128);

impl Slots {
    /// `next(counter)`. A never-ending `Iterator` would only add an `unwrap` at each call.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> i128 {
        let v = self.0;
        self.0 += 1;
        v
    }
}

fn slots(ctx: &mut dyn Any) -> &mut Slots {
    ctx.downcast_mut::<Slots>().expect("a Slots ctx")
}

fn ints(s: &[Sint]) -> Vec<i128> {
    s.iter()
        .map(|x| {
            x.as_int()
                .unwrap_or_else(|| panic!("not ported yet: a symbolic dim in {s:?}"))
        })
        .collect()
}

/// `itertools.product(*[range(n) for n in dims])`
fn product(dims: &[i128]) -> Vec<Vec<i128>> {
    let mut out: Vec<Vec<i128>> = vec![vec![]];
    for &n in dims {
        out = out
            .into_iter()
            .flat_map(|p| (0..n).map(move |i| [p.clone(), vec![i]].concat()))
            .collect();
    }
    out
}

// ***** expander *****

/// `build_range_map`: the UPCAST range args, numbered in toposort order (a `dict[tuple, int]`).
pub type RangeMap = Vec<(Arg, usize)>;

pub fn build_range_map(sink: &UOp) -> RangeMap {
    let mut ctx: RangeMap = vec![];
    for x in sink.toposort() {
        if x.op() == Ops::RANGE && x.axis_type() == AxisType::UPCAST {
            let n = ctx.len();
            match ctx.iter_mut().find(|(k, _)| k == x.arg()) {
                Some(e) => e.1 = n,
                None => ctx.push((x.arg().clone(), n)),
            }
        }
    }
    ctx
}

fn range_map_get(ctx: &RangeMap, a: &Arg) -> Option<usize> {
    ctx.iter().find(|(k, _)| k == a).map(|(_, v)| *v)
}

fn expand_reduce(r: &UOp) -> Option<UOp> {
    let mut range_srcs = vec![];
    let mut new_axes: Vec<usize> = vec![];
    for u in &r.src()[1..] {
        if u.op() == Ops::RANGE {
            range_srcs.push(u.clone());
        } else {
            for (i, s) in u.shape().iter().enumerate() {
                let gt1 = match s {
                    Sint::Int(n) => *n > 1,
                    Sint::UOp(_) => panic!("not ported yet: a symbolic shape in expand_reduce"),
                };
                if gt1 {
                    new_axes.push(i);
                }
            }
        }
    }
    if new_axes.is_empty() {
        return None;
    }
    let arg = r.arg().as_tuple().to_vec();
    assert!(arg[1].as_int() == 0);
    // permute so new_axes come to front, then reduce
    let src0 = &r.src()[0];
    let shape = src0.shape();
    let mut perm: Vec<isize> = new_axes.iter().map(|&i| i as isize).collect();
    perm.extend(
        (0..shape.len())
            .filter(|i| !new_axes.contains(i))
            .map(|i| i as isize),
    );
    let out_shape: Vec<Sint> = shape
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if new_axes.contains(&i) {
                Sint::Int(1)
            } else {
                s.clone()
            }
        })
        .collect();
    let red = src0.permute(&perm).reduce_arg(
        &range_srcs,
        Arg::tuple([arg[0].clone(), Arg::int(new_axes.len() as i128)]),
    );
    Some(red.reshape(&out_shape))
}

fn contract_axis(u: &UOp, dims: &[usize]) -> UOp {
    let mut perm: Vec<isize> = (0..u.ndim())
        .filter(|i| !dims.contains(i))
        .map(|i| i as isize)
        .collect();
    perm.extend(dims.iter().map(|&d| d as isize));
    u.permute(&perm).flatten(-(dims.len() as isize), -1)
}

fn unroll_axis(u: &UOp, dims: &[usize], sizes: &[Sint]) -> UOp {
    let out = u.unflatten(-1, sizes);
    let mut order: Vec<i128> = (0..out.ndim())
        .filter(|i| !dims.contains(i))
        .map(|i| i as i128)
        .collect();
    order.extend(dims.iter().map(|&d| d as i128));
    out.permute(
        &argsort(&order)
            .into_iter()
            .map(|i| i as isize)
            .collect::<Vec<_>>(),
    )
}

fn expand_wmma(ctx: &RangeMap, u: &UOp) -> Option<UOp> {
    let arg = u.arg().as_tuple().to_vec();
    if arg[3].is_none() {
        return None;
    }
    let axes = arg[3].as_tuple().to_vec();
    let dims: Vec<Vec<usize>> = axes
        .iter()
        .map(|upcast_axes| {
            upcast_axes
                .as_tuple()
                .iter()
                .map(|p| range_map_get(ctx, &p.as_tuple()[0]).expect("KeyError"))
                .collect()
        })
        .collect();
    let wmma = u.replace(
        None,
        Some(vec![
            contract_axis(&u.src()[0], &dims[0]),
            contract_axis(&u.src()[1], &dims[1]),
            u.src()[2].clone(),
        ]),
        Some(Arg::tuple([
            arg[0].clone(),
            arg[1].clone(),
            arg[2].clone(),
            Arg::None,
        ])),
    );
    let sizes: Vec<Sint> = axes[2]
        .as_tuple()
        .iter()
        .map(|p| Sint::Int(p.as_tuple()[1].as_int()))
        .collect();
    Some(unroll_axis(&wmma, &dims[2], &sizes))
}

thread_local! {
    static EXPANDER: PatternMatcher = PatternMatcher::new(vec![
        rule(UPat::new(Ops::REDUCE).named("r"), |m, _| expand_reduce(&m["r"])),
        rule(UPat::new(Ops::RANGE).named("r"), |m, ctx| {
            let ctx = ctx.downcast_ref::<RangeMap>().expect("a RangeMap ctx");
            let r = &m["r"];
            let axis = range_map_get(ctx, r.arg())?;
            let n = r.vmax().as_int() + 1;
            let c = UOp::stack((0..n).map(|c| UOp::konst(Const::Int(c), Some(r.dtype()))).collect());
            let shape: Vec<Sint> = (0..ctx.len()).map(|i| Sint::Int(if i == axis { n } else { 1 })).collect();
            Some(c.reshape(&shape))
        }),
        rule(UPat::new(Ops::WMMA).named("u"), |m, ctx| expand_wmma(ctx.downcast_ref::<RangeMap>().expect("a RangeMap ctx"), &m["u"])),
    ]).plus(&pm_flatten_range()).plus(&mop_cleanup());
}

/// `expander` (ctx: a [`RangeMap`])
pub fn expander() -> PatternMatcher {
    EXPANDER.with(|p| p.clone())
}

// ***** broadcast *****

fn expand_broadcast(x: &UOp) -> Option<UOp> {
    let shapes: Vec<Option<_>> = x.src().iter().map(UOp::shape_opt).collect();
    if shapes.iter().any(Option::is_none) || all_same(&shapes) {
        return None;
    }
    let shapes: Vec<_> = shapes.into_iter().map(Option::unwrap).collect();
    let shape = broadcast_shape(&shapes);
    Some(x.with_src(x.src().iter().map(|u| u.expand(&shape)).collect()))
}

fn broadcast_and_devec_wmma(b: &UOp) -> Option<UOp> {
    let shapes: Vec<_> = b
        .src()
        .iter()
        .map(|u| u.shape()[..u.ndim() - 1].to_vec().into())
        .collect::<Vec<_>>();
    if shapes
        .iter()
        .all(|s: &super::super::uop::ops::Shape| s.is_empty())
    {
        return None;
    }
    let shape = broadcast_shape(&shapes);
    let src_expanded: Vec<UOp> = b
        .src()
        .iter()
        .map(|u| {
            let mut s = shape.to_vec();
            s.push(u.shape()[u.ndim() - 1].clone());
            u.expand(&s)
        })
        .collect();
    let bshape = b.shape();
    let src: Vec<UOp> = product(&ints(&bshape[..bshape.len() - 1]))
        .into_iter()
        .map(|idx| b.with_src(src_expanded.iter().map(|x| x.index_ints(&idx)).collect()))
        .collect();
    Some(UOp::stack(src).reshape(&bshape))
}

fn wmma_add_permute(permute: &UOp) -> (Vec<isize>, Vec<isize>) {
    let marg: Vec<i128> = ints(&permute.marg().as_shape());
    let inv: Vec<isize> = argsort(&marg).into_iter().map(|i| i as isize).collect();
    (marg.into_iter().map(|i| i as isize).collect(), inv)
}

thread_local! {
    static PM_WMMA_ADD: PatternMatcher = PatternMatcher::new(vec![
        rule(UPat::new(Ops::WMMA).named("wmma").add(UPat::var("add")), |m, _| {
            let (wmma, add) = (&m["wmma"], &m["add"]);
            UOp::new(Ops::WMMA, vec![wmma.src()[0].clone(), wmma.src()[1].clone(), wmma.src()[2].add(add)], wmma.arg().clone())
        }),
        // push permute/reshape to the other side of the add
        rule(
            UPat::new(Ops::PERMUTE).src(vec![UPat::new(Ops::WMMA).named("wmma"), UPat::any_uop()]).named("permute").add(UPat::var("add")),
            |m, _| {
                let (wmma, permute, add) = (&m["wmma"], &m["permute"], &m["add"]);
                let (p, inv) = wmma_add_permute(permute);
                wmma.add(add.permute(&inv)).permute(&p)
            },
        ),
        rule(
            UPat::new(Ops::PERMUTE)
                .src(vec![UPat::new(Ops::RESHAPE).src(vec![UPat::new(Ops::WMMA).named("wmma"), UPat::any_uop()]).named("reshape"), UPat::any_uop()])
                .named("permute")
                .add(UPat::var("add")),
            |m, _| {
                let (wmma, reshape, permute, add) = (&m["wmma"], &m["reshape"], &m["permute"], &m["add"]);
                let (p, inv) = wmma_add_permute(permute);
                wmma.add(add.permute(&inv).reshape(&wmma.shape())).reshape(&reshape.shape()).permute(&p)
            },
        ),
    ]);

    static PM_EXPAND_BROADCAST: PatternMatcher = pm_wmma_add().plus(&PatternMatcher::new(vec![
        rule(UPat::opset(group::BINARY.union(group::TERNARY).with(&[Ops::STORE])).named("x"), |m, _| expand_broadcast(&m["x"])),
        rule(UPat::new(Ops::WMMA).named("b"), |m, _| broadcast_and_devec_wmma(&m["b"])),
    ]));
}

/// `pm_wmma_add`
pub fn pm_wmma_add() -> PatternMatcher {
    PM_WMMA_ADD.with(|p| p.clone())
}
/// `pm_expand_broadcast`
pub fn pm_expand_broadcast() -> PatternMatcher {
    PM_EXPAND_BROADCAST.with(|p| p.clone())
}

// ***** devectorize *****

/// `index_lane`: `x.index(*idx)` with the index pushed through the movement ops
fn index_lane(x: &UOp, idx: &[UOp]) -> UOp {
    let mut ret = x.index(idx);
    while ret.op() == Ops::INDEX && group::MOVEMENT.contains(ret.src()[0].op()) {
        match mop_index(&ret.src()[0], &ret) {
            Some(nxt) => ret = nxt,
            None => break,
        }
    }
    ret
}

fn do_devectorize(b: &UOp) -> Option<UOp> {
    let bshape = b.shape();
    if bshape.is_empty() {
        return None;
    }
    // broadcasting needs to be already unpacked, Invalid matches any dtype and shape
    if !b
        .src()
        .iter()
        .all(|x| x.shape() == bshape || x.base().is_invalid())
    {
        return None;
    }
    let dims: Vec<Vec<UOp>> = ints(&bshape)
        .into_iter()
        .map(|n| (0..n).map(UOp::konst_int).collect())
        .collect();
    let mut idxs: Vec<Vec<UOp>> = vec![vec![]];
    for d in &dims {
        idxs = idxs
            .into_iter()
            .flat_map(|p| d.iter().map(move |c| [p.clone(), vec![c.clone()]].concat()))
            .collect();
    }
    let src: Vec<UOp> = idxs
        .iter()
        .map(|idx_c| {
            b.with_src(
                b.src()
                    .iter()
                    .map(|x| {
                        if x.base().is_invalid() {
                            x.base()
                        } else {
                            index_lane(x, idx_c)
                        }
                    })
                    .collect(),
            )
        })
        .collect();
    Some(if b.op() != Ops::STORE {
        UOp::stack(src).reshape(&bshape)
    } else {
        UOp::group(src)
    })
}

fn do_stack_wmma(u: &UOp) -> Option<UOp> {
    if u.src()
        .iter()
        .all(|x| matches!(x.op(), Ops::STACK | Ops::WMMA))
    {
        return None;
    }
    assert!(u.shape().len() == 1);
    let src: Vec<UOp> = u
        .src()
        .iter()
        .map(|b| {
            if b.op() != Ops::STACK {
                UOp::stack((0..b.max_numel()).map(|i| b.index_ints(&[i])).collect())
            } else {
                b.clone()
            }
        })
        .collect();
    Some(u.with_src(src))
}

thread_local! {
    static DEVECTORIZER2: PatternMatcher = pm_mops().plus(&PatternMatcher::new(vec![
        // unpack broadcasting
        rule(UPat::opset(group::ELEMENTWISE.with(&[Ops::LOAD, Ops::STORE])).named("b"), |m, _| do_devectorize(&m["b"])),
        // INDEX without src is nothing (TODO: this should be in mop_cleanup)
        rule(UPat::new(Ops::INDEX).src(vec![UPat::var("x")]), |m, _| m["x"].clone()),
        // unpack WMMA
        rule(UPat::new(Ops::WMMA).named("u"), |m, _| do_stack_wmma(&m["u"])),
        // reshape of a single element shaped value to scalar is an index
        rule(UPat::new(Ops::RESHAPE).named("x"), |m, _| {
            let x = &m["x"];
            (x.marg().as_shape().is_empty() && *x.src()[0].shape() == [Sint::Int(1)]).then(|| x.src()[0].index_ints(&[0]))
        }),
        // a scalar index into a STACK is a read of the selected lane, a masked index reads 0. renderers only extract lanes at const indices
        rule(UPat::new(Ops::INDEX).src(vec![UPat::new(Ops::STACK).named("a"), UPat::var("i")]), |m, _| {
            let (a, i) = (&m["a"], &m["i"]);
            (i.shape().is_empty() && a.ndim() == 1)
                .then(|| i.get_valid().where_(stack_select(&i.get_idx(), a.src()), a.dtype().konst(Const::Int(0))))
        }),
    ]));
}

/// `devectorizer2`
pub fn devectorizer2() -> PatternMatcher {
    DEVECTORIZER2.with(|p| p.clone())
}

// ***** reduce lowering *****

fn fix_group_for_reduce(x: &UOp) -> Option<UOp> {
    let threads = [AxisType::WARP, AxisType::LOCAL];
    let (reduce_gfr, reduce_r): (Vec<UOp>, Vec<UOp>) = x.src()[1..]
        .iter()
        .cloned()
        .partition(|u| u.op() == Ops::RANGE && threads.contains(&u.axis_type()));
    if reduce_gfr.is_empty() {
        return None;
    }
    // do only the non grouped reduces early
    let mut src = vec![x.src()[0].clone()];
    src.extend(reduce_r);
    let ret = x.with_src(src);
    let reduce_weak: Vec<UOp> = reduce_gfr
        .iter()
        .map(|r| {
            let id = r.axis_id();
            let mut a = vec![Arg::Axis(AxisType::WEAK), Arg::int(id[0] + 100)];
            a.extend(id[1..].iter().map(|&i| Arg::int(i)));
            r.with_arg(Arg::tuple(a))
        })
        .collect();
    let buf = ret
        .bufferize(
            &reduce_gfr,
            BufferizeOpts::new(None, AddrSpace::Local).arg(),
        )
        .index(&reduce_weak);
    // do the final reduce (if/barrier are added in gpudims step)
    // NOTE: we remove all horizontal reduces here, they remain in the first reduce
    Some(buf.reduce_arg(
        &reduce_weak,
        Arg::tuple([x.arg().as_tuple()[0].clone(), Arg::int(0)]),
    ))
}

fn merge_reduce_ends(sink: &UOp) -> Option<UOp> {
    // merge ENDs that share the same range and nesting context
    // ENDs at different nesting depths get cloned RANGEs so each RANGE maps to one END
    // dependent ENDs are sequential, not merged
    let bs = sink.backward_slice();
    let mut range_to_ends: Vec<(Vec<UOp>, Vec<UOp>)> = vec![];
    for u in &bs {
        if u.op() == Ops::END {
            let key = u.src()[1..].to_vec();
            match range_to_ends.iter_mut().find(|(k, _)| *k == key) {
                Some(e) => e.1.push(u.clone()),
                None => range_to_ends.push((key, vec![u.clone()])),
            }
        }
    }
    let mut subs: HashMap<UOp, UOp> = HashMap::new();
    let mut next_axis = bs
        .iter()
        .filter(|u| u.op() == Ops::RANGE)
        .map(|u| u.axis_id()[0])
        .max()
        .unwrap_or(-1)
        + 1;
    for (r, ends) in &range_to_ends {
        if ends.len() <= 1
            || ends
                .iter()
                .any(|a| ends.iter().any(|b| b.backward_slice().contains(a)))
        {
            continue;
        }
        // by_ctx: dict[frozenset[UOp], list[UOp]]
        let mut by_ctx: Vec<(Vec<UOp>, Vec<UOp>)> = vec![];
        for e in ends {
            let key = e.ranges();
            match by_ctx
                .iter_mut()
                .find(|(k, _)| k.len() == key.len() && k.iter().all(|x| key.contains(x)))
            {
                Some(g) => g.1.push(e.clone()),
                None => by_ctx.push((key, vec![e.clone()])),
            }
        }
        for (i, (_, group)) in by_ctx.iter().enumerate() {
            let tr: Vec<UOp> = if i == 0 {
                r.clone()
            } else {
                r.iter()
                    .enumerate()
                    .map(|(j, rr)| {
                        let id = rr.axis_id();
                        let mut a =
                            vec![Arg::Axis(rr.axis_type()), Arg::int(next_axis + j as i128)];
                        a.extend(id[1..].iter().map(|&k| Arg::int(k)));
                        rr.with_arg(Arg::tuple(a))
                    })
                    .collect()
            };
            if i > 0 {
                next_axis += r.len() as i128;
            }
            let zip: HashMap<UOp, UOp> = r.iter().cloned().zip(tr.iter().cloned()).collect();
            let mapped: Vec<UOp> = group
                .iter()
                .map(|e| {
                    if i > 0 {
                        e.substitute(&zip, None, false)
                    } else {
                        e.clone()
                    }
                })
                .collect();
            let merged = if mapped.len() == 1 {
                mapped[0].clone()
            } else {
                UOp::group(mapped.iter().map(|e| e.src()[0].clone()).collect()).end(&tr)
            };
            for e in group {
                subs.insert(e.clone(), merged.clone());
            }
        }
    }
    if subs.is_empty() {
        None
    } else {
        Some(sink.substitute(&subs, None, false))
    }
}

fn lower_reduce(ctx: &mut Slots, r: &UOp) -> UOp {
    // horizontal: int, how many leading axes of inp are reduced in place, the rest of the reduce is over the ranges in src[1:]
    let inp = &r.src()[0];
    let arg = r.arg().as_tuple().to_vec();
    let (op, horizontal) = (arg[0].as_ops(), arg[1].as_int() as usize);
    let vals: Vec<UOp> = if horizontal > 0 {
        let ms = inp.max_shape();
        product(&ms[..horizontal])
            .into_iter()
            .map(|idx| inp.index_ints(&idx))
            .collect()
    } else {
        vec![inp.clone()]
    };
    let ret = vals[1..]
        .iter()
        .fold(vals[0].clone(), |x, y| x.alu(op, std::slice::from_ref(y)));
    if r.src().len() == 1 {
        return ret;
    }
    let acc = r.alloc_like(ctx.next(), AddrSpace::Reg);
    let input_ranges: Vec<UOp> = inp
        .ranges()
        .into_iter()
        .filter(|x| !r.src()[1..].contains(x))
        .collect();
    let acc_init = acc
        .after(&input_ranges)
        .store(&UOp::konst(identity_element(op, r.dtype()), None), None);
    let mut deps = vec![acc_init];
    deps.extend_from_slice(&r.src()[1..]);
    let acc_initted = acc.after(&deps);
    let acc_out = acc_initted
        .store(&acc_initted.alu(op, &[ret]), None)
        .end(&r.src()[1..]);
    acc.after(&[acc_out]).load(&[])
}

thread_local! {
    static PM_REDUCE_LOCAL: PatternMatcher = pm_wmma_add().plus(&PatternMatcher::new(vec![
        // fix group for reduce
        rule(UPat::new(Ops::REDUCE).named("x"), |m, _| fix_group_for_reduce(&m["x"])),
        // remove reduces
        rule(UPat::new(Ops::REDUCE).named("r"), |m, ctx| lower_reduce(slots(ctx), &m["r"])),
        rule(UPat::new(Ops::SINK).named("sink"), |m, _| merge_reduce_ends(&m["sink"])),
    ])).plus(&pm_clean_up_group_sink());
}

/// `pm_reduce_local` (ctx: [`Slots`])
pub fn pm_reduce_local() -> PatternMatcher {
    PM_REDUCE_LOCAL.with(|p| p.clone())
}

// ***** loads and local buffers *****

fn is_shape_changing_bitcast(u: &UOp) -> bool {
    u.op() == Ops::BITCAST && u.shape() != u.src()[0].shape()
}
fn maybe_load(u: &UOp) -> UOp {
    if in_memory(u) { u.load(&[]) } else { u.clone() }
}

fn add_local_buffer(ctx: &mut Slots, x: &UOp) -> UOp {
    let addrspace = x.arg().as_bufferize().addrspace;
    let upstream_locals: Vec<UOp> = if addrspace == AddrSpace::Local {
        x.ranges()
            .into_iter()
            .filter(|u| matches!(u.axis_type(), AxisType::WARP | AxisType::LOCAL))
            .collect()
    } else {
        vec![]
    };
    let mut shape: Vec<Sint> = upstream_locals
        .iter()
        .map(|u| Sint::Int(u.vmax().as_int() + 1))
        .collect();
    shape.extend(x.max_shape().into_iter().map(Sint::Int));
    let buf = UOp::alloc(&shape, x.dtype(), ctx.next(), addrspace);
    let mut idx = upstream_locals.clone();
    idx.extend_from_slice(&x.src()[1..]);
    let st = buf.index(&idx).store(&x.src()[0], None).end(&x.src()[1..]);
    buf.after(&[st]).index(&upstream_locals)
}

thread_local! {
    static PM_ADD_LOADS: PatternMatcher = PatternMatcher::new(vec![
        rule(UPat::opset(group::ELEMENTWISE.with(&[Ops::WMMA, Ops::STACK])).named("x"), |m, _| {
            let x = &m["x"];
            (!is_shape_changing_bitcast(x)).then(|| x.with_src(x.src().iter().map(maybe_load).collect()))
        }),
        rule(UPat::new(Ops::STORE).named("x"), |m, _| {
            let x = &m["x"];
            let mut src = vec![x.src()[0].clone(), maybe_load(&x.src()[1])];
            src.extend_from_slice(&x.src()[2..]);
            x.with_src(src)
        }),
        rule(UPat::new(Ops::INDEX).named("x"), |m, _| {
            let x = &m["x"];
            let mut src = vec![x.src()[0].clone()];
            src.extend(x.src()[1..].iter().map(maybe_load));
            x.with_src(src)
        }),
    ]);

    static PM_ADD_LOCAL_BUFFERS: PatternMatcher = PatternMatcher::new(vec![
        rule(UPat::new(Ops::STAGE).named("x"), |m, ctx| add_local_buffer(slots(ctx), &m["x"])),
        // buffer and alloc are treated the same way, cannocalize to one op
        rule(UPat::new(Ops::ALLOC).named("x"), |m, ctx| {
            let x = &m["x"];
            let mut p = x.arg().as_param().clone();
            p.slot = slots(ctx).next();
            x.replace(Some(Ops::BUFFER), None, Some(p.into()))
        }),
    ]).plus(&pm_mops());

    // float ALUs need a float operand
    // make that cast explicit before the decomps, which expand SIN/LOG2/EXP2 into float polynomials and assert a float operand
    static PM_CAST_FLOAT_ALU: PatternMatcher = PatternMatcher::new(vec![rule(
        UPat::ops(&[Ops::SIN, Ops::LOG2, Ops::EXP2, Ops::SQRT, Ops::RECIP]).src(vec![UPat::any_uop().named("x")]).named("u"),
        |m, _| {
            let (u, x) = (&m["u"], &m["x"]);
            (x.dtype() != u.dtype()).then(|| u.with_src(vec![x.cast(u.dtype())]))
        },
    )]);
}

/// `pm_add_loads`
pub fn pm_add_loads() -> PatternMatcher {
    PM_ADD_LOADS.with(|p| p.clone())
}
/// `pm_add_local_buffers` (ctx: [`Slots`])
pub fn pm_add_local_buffers() -> PatternMatcher {
    PM_ADD_LOCAL_BUFFERS.with(|p| p.clone())
}
/// `pm_cast_float_alu`
pub fn pm_cast_float_alu() -> PatternMatcher {
    PM_CAST_FLOAT_ALU.with(|p| p.clone())
}

// ***** barriers *****

fn is_local_store(x: &UOp) -> bool {
    x.op() == Ops::STORE && x.src()[0].addrspace() == Some(AddrSpace::Local)
}

fn add_raw_barrier(after: &UOp) -> Option<UOp> {
    // loads from a LOCAL buffer that depend (via AFTER) on stores to LOCAL memory need a workgroup barrier
    if after.addrspace() != Some(AddrSpace::Local) {
        return None;
    }
    // one toposort over all the deps
    let gate = |x: &UOp| x.op() != Ops::BARRIER;
    let deps = UOp::sink(after.src()[1..].to_vec(), Arg::None).toposort_gated(Some(&gate), false);
    if !deps.iter().any(is_local_store) {
        return None;
    }
    Some(after.src()[0].after(&[UOp::new(Ops::BARRIER, after.src()[1..].to_vec(), Arg::None)]))
}

fn add_war_barrier(end: &UOp) -> Option<UOp> {
    // a LOCAL buffer stored and loaded in the same loop needs a barrier at the end of the loop body
    let rngs: Vec<UOp> = end
        .ended_ranges()
        .into_iter()
        .filter(|r| {
            matches!(r.axis_type(), AxisType::WEAK | AxisType::LOOP)
                && Const::Int(0).py_lt(r.vmax())
        })
        .collect();
    if rngs.is_empty() || end.src()[0].op() == Ops::BARRIER {
        return None;
    }
    let sl = end.src()[0].backward_slice_with_self();
    // only stores that are inside this loop body (not in the backward slice through AFTER chains from other loops)
    let store_bufs: Vec<UOp> = sl
        .iter()
        .filter(|x| is_local_store(x) && rngs.iter().any(|r| x.ranges().contains(r)))
        .map(UOp::buf_uop)
        .collect();
    // a load whose buffer matches a local store's buffer is necessarily a local load
    if !sl
        .iter()
        .any(|x| x.op() == Ops::LOAD && store_bufs.contains(&x.src()[0].buf_uop()))
    {
        return None;
    }
    let mut src = vec![UOp::new(
        Ops::BARRIER,
        vec![end.src()[0].clone()],
        Arg::None,
    )];
    src.extend_from_slice(&end.src()[1..]);
    Some(end.with_src(src))
}

/// `pm_number_params`'s ctx: `(num_params, {name: n})`
pub struct NumberParams {
    pub num_params: i128,
    pub names: Vec<String>,
}

thread_local! {
    static PM_IMPLICIT_BARRIERS: PatternMatcher = PatternMatcher::new(vec![
        rule(UPat::new(Ops::AFTER).named("after"), |m, _| add_raw_barrier(&m["after"])),
        rule(UPat::ops(&[Ops::END, Ops::BACKEDGE]).named("end"), |m, _| add_war_barrier(&m["end"])),
    ]);

    static PM_NUMBER_PARAMS: PatternMatcher = PatternMatcher::new(vec![rule(UPat::new(Ops::PARAM).named("x"), |m, ctx| {
        // after the params, one slot per name
        let ctx = ctx.downcast_mut::<NumberParams>().expect("a NumberParams ctx");
        let x = &m["x"];
        if !(x.is_variable() && x.arg().as_param().slot == -1) {
            return None;
        }
        let mut p = x.arg().as_param().clone();
        let name = p.name.as_deref().expect("a variable has a name").to_string();
        let n = match ctx.names.iter().position(|k| *k == name) {
            Some(n) => n,
            None => {
                ctx.names.push(name);
                ctx.names.len() - 1
            }
        };
        p.slot = ctx.num_params + n as i128;
        Some(x.with_arg(p.into()))
    })]);
}

/// `pm_implicit_barriers`
pub fn pm_implicit_barriers() -> PatternMatcher {
    PM_IMPLICIT_BARRIERS.with(|p| p.clone())
}
/// `pm_number_params` (ctx: [`NumberParams`])
pub fn pm_number_params() -> PatternMatcher {
    PM_NUMBER_PARAMS.with(|p| p.clone())
}
