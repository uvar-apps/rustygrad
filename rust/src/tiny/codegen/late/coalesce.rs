//! Port of `tinygrad/codegen/late/coalesce.py` at `cdabdcba`: index valid simplification, images
//! and memory coalescing.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use super::super::super::dtype::{AddrSpace, Const, DType, dtypes};
use super::super::super::helpers::getenv_int;
use super::super::super::mixin::dtype::DTypeMixin;
use super::super::super::mixin::elementwise::ElementwiseMixin;
use super::super::super::renderer::Renderer;
use super::super::super::uop::ops::{Arg, Sint, UOp, is_image_shape_sint};
use super::super::super::uop::pattern::{PatternMatcher, UPat, graph_rewrite, rule};
use super::super::super::uop::symbolic::{invalid_gate, parse_valid, sym, uop_given_valid};
use super::super::super::uop::{Ops, group};

fn ceq(a: Const, b: Const) -> bool {
    a.py_cmp(b) == Some(Ordering::Equal)
}

// ***** image load valid simplification *****

fn drop_valid_stmts(valid: &UOp, idx: &UOp, height: i128, width: i128) -> Vec<UOp> {
    // can drop valid if idx is out of bound when valid is False
    let mut drop_stmt = vec![];
    for (i, stmt) in valid.split_uop(Ops::AND).into_iter().enumerate() {
        let Some((x, is_upper_bound, c)) = parse_valid(&stmt) else {
            continue;
        };

        // for X0 + X1 + ... >= 1, check if it's out of bound when Xi = 0 for all i
        let terms = x.split_uop(Ops::ADD);
        if !is_upper_bound
            && c == 1
            && terms
                .iter()
                .all(|u| group::IRREDUCIBLE.contains(u.op()) && ceq(u.vmin(), Const::Int(0)))
        {
            let testidx = terms.iter().fold(idx.clone(), |nowidx, u| {
                let sub: HashMap<UOp, UOp> = [(u.clone(), u.const_like(Const::Int(0)))]
                    .into_iter()
                    .collect();
                nowidx.substitute(&sub, None, false)
            });
            if testidx.index_ints(&[0]).vmax().py_lt(Const::Int(0))
                || testidx.index_ints(&[1]).vmax().py_lt(Const::Int(0))
            {
                drop_stmt.push(stmt);
                continue;
            }
        }

        // check if idx is out of bound when X is on the wrong side of the bound: X in [c+1, vmax] or [vmin, c-1]
        let (lo, hi) = if is_upper_bound {
            (Const::Int(c + 1), x.vmax())
        } else {
            (x.vmin(), Const::Int(c - 1))
        };
        if lo.py_le(hi) {
            let fake = UOp::variable(&format!("fake{i}"), lo, hi, x.dtype());
            let mut subs: Vec<HashMap<UOp, UOp>> =
                vec![[(x.clone(), fake.clone())].into_iter().collect()];
            // idx may not have X itself, so also substitute a term of X: v -> fake - (X - v)
            if let Some(v) = terms
                .iter()
                .find(|u| group::IRREDUCIBLE.contains(u.op()) && u.op() != Ops::CONST)
            {
                let rest: Vec<UOp> = terms.iter().filter(|u| *u != v).cloned().collect();
                if !rest.is_empty() {
                    subs.push(
                        [(v.clone(), fake.sub(rest[0].usum(&rest[1..])))]
                            .into_iter()
                            .collect(),
                    );
                }
            }
            let bounds = [width, height];
            let out = subs.iter().any(|sub| {
                idx.src().iter().zip(bounds).any(|(coord, b)| {
                    let testidx = graph_rewrite(
                        &coord.substitute(sub, None, false),
                        &sym(),
                        None,
                        false,
                        None,
                    );
                    !testidx.vmin().py_lt(Const::Int(b)) || testidx.vmax().py_lt(Const::Int(0))
                })
            });
            if out {
                drop_stmt.push(stmt);
            }
        }
    }
    drop_stmt
}

fn simplify_valid_load(buf: &UOp, start_idx: &UOp, valid: &UOp) -> Option<UOp> {
    let idx = uop_given_valid(valid, start_idx, true);
    if idx == *start_idx || idx == start_idx.simplify() {
        None
    } else {
        Some(buf.index(&[idx.valid(valid)]))
    }
}

fn simplify_valid_image_load(buf: &UOp, idx_y: &UOp, idx_x: &UOp, valid: &UOp) -> Option<UOp> {
    let shape = buf.shape_opt()?;
    if !is_image_shape_sint(&shape) {
        return None;
    }
    let (mut idx_x, mut idx_y) = (idx_x.clone(), idx_y.clone());
    if idx_x.dtype() != idx_y.dtype() {
        (idx_x, idx_y) = (idx_x.cast(DType::I32), idx_y.cast(DType::I32));
    }
    let start_idx = UOp::stack(vec![idx_x, idx_y]);
    let idx = uop_given_valid(valid, &start_idx, true);
    let dim = |s: &Sint| s.as_int().expect("an image has an int shape");
    let drop_stmt = drop_valid_stmts(valid, &idx, dim(&shape[0]), dim(&shape[1]));

    if drop_stmt.is_empty() && idx == start_idx {
        return None;
    }
    let ss: Vec<UOp> = valid
        .split_uop(Ops::AND)
        .into_iter()
        .filter(|s| !drop_stmt.contains(s))
        .collect();
    let new_valid = (!ss.is_empty()).then(|| ss[0].uprod(&ss[1..]));
    let (idx_y, idx_x) = (idx.index_ints(&[1]), idx.index_ints(&[0]));
    Some(match new_valid {
        Some(nv) => buf.index(&[idx_y.valid(&nv), idx_x.valid(&nv)]),
        None => buf.index(&[idx_y, idx_x]),
    })
}

fn invalid_arg() -> UPat {
    UPat::any_uop().arg(Arg::Const(Const::Invalid))
}

thread_local! {
    static INDEXING_SIMPLIFY: PatternMatcher = PatternMatcher::new(vec![
        // image load valid idx simplification
        rule(UPat::new(Ops::INDEX).src(vec![UPat::var("buf"), invalid_gate()]), |m, _| simplify_valid_load(&m["buf"], &m["x"], &m["cond"])),
        rule(
            UPat::new(Ops::INDEX).src(vec![
                UPat::var("buf"),
                UPat::var("valid").where_(UPat::var("idx_y"), invalid_arg()),
                UPat::var("valid").where_(UPat::var("idx_x"), invalid_arg()),
            ]),
            |m, _| simplify_valid_image_load(&m["buf"], &m["idx_y"], &m["idx_x"], &m["valid"]),
        ),
    ]);
}

/// `indexing_simplify`
pub fn indexing_simplify() -> PatternMatcher {
    INDEXING_SIMPLIFY.with(|p| p.clone())
}

// ***** images *****

/// The ctx of `pm_simplify_add_image`: `(shapes, ren, read_write)`.
pub struct AddImageCtx {
    pub shapes: HashMap<i128, (i128, i128)>,
    pub ren: Renderer,
    pub read_write: HashSet<UOp>,
}

fn transform_to_image(ctx: &mut AddImageCtx, buf: &UOp, _x: &UOp) -> Option<UOp> {
    let image = getenv_int("IMAGE", 0);
    if image == 0
        || !["QCOM", "CL", "PYTHON", "NULL"].contains(&ctx.ren.target.device.as_str())
        || ctx.read_write.contains(buf)
    {
        return None;
    }
    panic!(
        "not ported yet: transform_to_image (IMAGE on {})",
        ctx.ren.target.device
    )
}

fn store_image(x: &UOp, d: &UOp) -> UOp {
    // image load/store is always float, a half image converts on store
    let as_float = |s: &UOp| {
        if x.src()[0].dtype() == DType::F16
            && s.op() == Ops::CAST
            && s.src()[0].dtype() == DType::F32
        {
            s.src()[0].clone()
        } else {
            s.cast(DType::F32)
        }
    };
    let lanes: Vec<UOp> = if d.op() == Ops::STACK {
        d.src().to_vec()
    } else {
        let n = d.shape()[0]
            .as_int()
            .expect("not ported yet: a symbolic lane count");
        (0..n).map(|i| d.index_ints(&[i])).collect()
    };
    x.store(&UOp::stack(lanes.iter().map(as_float).collect()), None)
}

thread_local! {
    static PM_SIMPLIFY_ADD_IMAGE: PatternMatcher = PatternMatcher::new(vec![
        rule(
            UPat::new(Ops::SHRINK).src(vec![UPat::new(Ops::PARAM).named("buf"), UPat::any_uop().named("x"), UPat::any_uop().arg(Arg::int(4))]),
            |m, ctx| transform_to_image(ctx.downcast_mut::<AddImageCtx>().expect("an AddImageCtx"), &m["buf"], &m["x"]),
        ),
        rule(
            UPat::new(Ops::INDEX).dtype(DType::F32).named("x").store(vec![UPat::any_uop().named("d").dtype(DType::F16)]),
            |m, _| store_image(&m["x"], &m["d"]),
        ),
    ]);
}

/// `pm_simplify_add_image` (ctx: an [`AddImageCtx`])
pub fn pm_simplify_add_image() -> PatternMatcher {
    PM_SIMPLIFY_ADD_IMAGE.with(|p| p.clone())
}

// ***** memory coalescing *****

/// The depth part of a coalescing key: the GLOBAL count for a GLOBAL access, both counts otherwise.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Depth {
    Global(i64),
    Both(i64, i64),
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct MemKey {
    op: Ops,
    buf: UOp,
    root_src: Option<UOp>,
    valid: UOp,
    arg: Arg,
    depth: Depth,
}

/// `memory_coalescing(sink, ren)`
pub fn memory_coalescing(sink: &UOp, ren: &Renderer) -> UOp {
    if getenv_int("DMC", 0) != 0 {
        return sink.clone();
    }

    // collect
    let mut keys: Vec<MemKey> = vec![];
    let mut memory: HashMap<MemKey, HashMap<i128, Vec<UOp>>> = HashMap::new();
    // depth[u] is the lexicographically largest (GLOBAL stores, LOCAL stores) count on any chain u waits on, u included
    let mut depth: HashMap<UOp, (i64, i64)> = HashMap::new();
    for u in sink.toposort() {
        let waits = u
            .src_without_body()
            .iter()
            .map(|s| depth[s])
            .max()
            .unwrap_or((0, 0));
        depth.insert(u.clone(), waits);
        if u.op() == Ops::STORE {
            let a = u.src()[0].addrspace();
            depth.insert(
                u.clone(),
                (
                    waits.0 + (a == Some(AddrSpace::Global)) as i64,
                    waits.1 + (a == Some(AddrSpace::Local)) as i64,
                ),
            );
        }
        if matches!(u.op(), Ops::LOAD | Ops::STORE) {
            assert!(
                u.src().len() == if u.op() == Ops::STORE { 2 } else { 1 },
                "memory coalescing does not support gated loads/stores"
            );
            assert!(
                u.src()[0].op() == Ops::INDEX,
                "memory coalescing should be on INDEX, not {}",
                u.src()[0].op()
            );
            let isrc = u.src()[0].src();
            assert!(
                isrc.len() == 2,
                "ValueError: too many values to unpack (expected 2)"
            );
            let (buf, idx_u) = (&isrc[0], &isrc[1]);
            if buf.addrspace() == Some(AddrSpace::Reg) {
                continue;
            }
            let bu = buf.buf_uop();
            if bu.op() == Ops::PARAM && bu.arg().as_param().volatile {
                continue; // volatile accesses never merge
            }
            let (idx, valid) = (idx_u.get_idx(), idx_u.get_valid());
            if idx.is_invalid() {
                continue;
            }
            let (root_src, arg) = if idx.op() == Ops::ADD && idx.src()[1].op() == Ops::CONST {
                (Some(idx.src()[0].clone()), idx.src()[1].val())
            } else if idx.op() == Ops::ADD && idx.src()[0].op() == Ops::CONST {
                (Some(idx.src()[1].clone()), idx.src()[0].val())
            } else if idx.op() == Ops::CONST {
                (None, idx.val())
            } else {
                (Some(idx.clone()), Const::Int(0))
            };
            // loads/stores only coalesce with others carrying the same arg (e.g. the nontemporal flag)
            // and the same depth (GLOBAL count only for GLOBAL accesses), so no merge closes a dependency cycle
            let d = if buf.addrspace() == Some(AddrSpace::Global) {
                Depth::Global(waits.0)
            } else {
                Depth::Both(waits.0, waits.1)
            };
            let key = MemKey {
                op: u.op(),
                buf: buf.clone(),
                root_src,
                valid,
                arg: u.arg().clone(),
                depth: d,
            };
            if !memory.contains_key(&key) {
                keys.push(key.clone());
            }
            memory
                .entry(key)
                .or_default()
                .entry(arg.as_int())
                .or_default()
                .push(u.clone());
        }
    }

    // build replacements
    let mut replacements: HashMap<UOp, UOp> = HashMap::new();
    for key in &keys {
        let offsets = &memory[key];
        let (op, buf, ld_arg) = (key.op, &key.buf, &key.arg);
        // allowed lengths (copied in)
        let mut lengths: Vec<i128> = vec![];
        let mut must_divide = true;
        let bdt = buf.dtype();
        if ren.target.device == "DSP" {
            lengths = vec![128, 64, 32, 16, 8, 4];
            must_divide = false;
        } else if ([DType::F32, DType::F16, DType::I32, DType::U32].contains(&bdt)
            || dtypes::FP8S.contains(&bdt))
            && ren.supports_float4
        {
            // TODO: a better way to get this than ctx
            lengths = if bdt == DType::F16 && getenv_int("ALLOW_HALF8", 0) != 0 {
                vec![8, 4, 2]
            } else {
                vec![4, 2]
            };
        }
        lengths.push(1); // worst case, it's not folded
        // do the grouping: runs of consecutive offsets
        let mut sorted: Vec<i128> = offsets.keys().copied().collect();
        sorted.sort();
        let mut runs: Vec<Vec<i128>> = vec![];
        for (i, x) in sorted.iter().enumerate() {
            match runs.last_mut() {
                Some(r) if r.last().unwrap() - (i as i128 - 1) == x - i as i128 => r.push(*x),
                _ => runs.push(vec![*x]),
            }
        }
        for run in runs {
            let mut full_grp: Vec<&Vec<UOp>> = run.iter().map(|x| &offsets[x]).collect();
            while !full_grp.is_empty() {
                // the group starts at its first access's index, valid included
                let offset = full_grp[0][0].src()[0].src()[1].clone();
                let oidx = offset.get_idx();
                let length = *lengths
                    .iter()
                    .find(|&&l| {
                        l as usize <= full_grp.len() && (!must_divide || oidx.divides(l).is_some())
                    })
                    .expect("IndexError: list index out of range");
                let rest = full_grp.split_off(length as usize);
                let grp = std::mem::replace(&mut full_grp, rest);
                assert!(
                    op != Ops::STORE || grp.iter().all(|g| g.len() == 1),
                    "attempting multiple stores"
                );
                if length == 1 {
                    continue;
                }
                let idx = UOp::new(
                    Ops::SHRINK,
                    vec![buf.clone(), offset, UOp::konst_int(length)],
                    Arg::None,
                );
                if op == Ops::STORE {
                    let datas: Vec<UOp> = grp.iter().map(|g| g[0].src()[1].clone()).collect();
                    let store = idx.store(&UOp::stack(datas), None);
                    for g in &grp {
                        replacements.insert(g[0].clone(), store.clone());
                    }
                } else {
                    let ld = idx.alu_arg(Ops::LOAD, &[], ld_arg.clone());
                    for (i, g) in grp.iter().enumerate() {
                        for oo in g.iter() {
                            replacements.insert(oo.clone(), ld.index_ints(&[i as i128]));
                        }
                    }
                }
            }
        }
    }

    // apply
    sink.substitute(&replacements, Some("memory coalescing"), false)
}
