//! Port of `tinygrad/codegen/indexing.py` at `cdabdcba`: the movement ops on ranges.
//!
//! Not yet ported: the rangeify scheduler (`run_rangeify`, `IndexingContext`,
//! `pm_apply_rangeify` and the realize map), which the custom-kernel path does not use.

use std::any::Any;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use super::super::dtype::{AddrSpace, Const};
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::uop::Ops;
use super::super::uop::ops::{Arg, ArgObj, AxisType, Device, MArg, Sint, UOp, addrspace_repr};
use super::super::uop::pattern::graph_rewrite;
use super::super::uop::symbolic::{pm_drop_and_clauses, pm_simplify_valid, symbolic};

/// `BufferizeOpts`: the arg of a STAGE.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct BufferizeOpts {
    pub device: Option<Device>,
    pub addrspace: AddrSpace,
    pub removable: bool,
}

impl BufferizeOpts {
    pub fn new(device: Option<Device>, addrspace: AddrSpace) -> Self {
        BufferizeOpts {
            device,
            addrspace,
            removable: true,
        }
    }
    pub fn arg(self) -> Arg {
        Arg::Obj(Rc::new(self))
    }
}

impl ArgObj for BufferizeOpts {
    fn repr(&self) -> String {
        let dev = self
            .device
            .as_ref()
            .map_or("None".to_string(), Device::repr);
        let rm = if self.removable { "True" } else { "False" };
        format!(
            "BufferizeOpts(device={dev}, addrspace={}, removable={rm})",
            addrspace_repr(self.addrspace)
        )
    }
    fn eq_obj(&self, o: &dyn ArgObj) -> bool {
        o.as_any().downcast_ref::<BufferizeOpts>() == Some(self)
    }
    fn hash_obj(&self, h: &mut dyn Hasher) {
        let mut h = h;
        self.hash(&mut h);
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn type_name(&self) -> &'static str {
        "BufferizeOpts"
    }
}

/// `a * b` on Python sints: `int * UOp` is the reflected multiply.
pub fn py_smul(a: &Sint, b: &Sint) -> Sint {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => Sint::Int(x * y),
        (Sint::Int(x), Sint::UOp(u)) => Sint::UOp(u.mul_rev(*x)),
        (Sint::UOp(u), Sint::Int(y)) => Sint::UOp(u.mul(*y)),
        (Sint::UOp(u), Sint::UOp(v)) => Sint::UOp(u.mul(v)),
    }
}

/// `a + b` on Python sints: `int + UOp` is the reflected add.
pub fn py_sadd(a: &Sint, b: &Sint) -> Sint {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => Sint::Int(x + y),
        (Sint::Int(x), Sint::UOp(u)) => Sint::UOp(u.add_rev(*x)),
        (Sint::UOp(u), Sint::Int(y)) => Sint::UOp(u.add(*y)),
        (Sint::UOp(u), Sint::UOp(v)) => Sint::UOp(u.add(v)),
    }
}

/// `u + s` for a UOp `u` and a sint `s`.
fn uadd(u: &UOp, s: &Sint) -> UOp {
    match s {
        Sint::Int(i) => u.add(*i),
        Sint::UOp(v) => u.add(v),
    }
}

/// `u - s`
fn usub(u: &UOp, s: &Sint) -> UOp {
    match s {
        Sint::Int(i) => u.sub(*i),
        Sint::UOp(v) => u.sub(v),
    }
}

/// `sint == sint` as Python compares them: ints by value, UOps by identity.
fn seq(a: &Sint, b: &Sint) -> bool {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => x == y,
        (Sint::UOp(u), Sint::UOp(v)) => u == v,
        _ => false,
    }
}

/// `argsort(x)`
pub fn argsort(x: &[i128]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by_key(|&i| x[i]);
    idx
}

/// `_stack_select(r0, srcs)`: an MSB-first bit tree of WHEREs choosing `srcs[r0]`.
pub fn stack_select(r0: &UOp, srcs: &[UOp]) -> UOp {
    if srcs.len() == 1 {
        return srcs[0].clone();
    }
    let half = 1usize << (usize::BITS - (srcs.len() - 1).leading_zeros() - 1);
    r0.mod_(2 * half as i128).lt(half as i128).where_(
        stack_select(r0, &srcs[..half]),
        stack_select(r0, &srcs[half..]),
    )
}

/// `_apply_reshape(in_shape, out_shape, urngs)`
fn apply_reshape(in_shape: &[Sint], out_shape: &[Sint], urngs: &UOp) -> UOp {
    let mut acc = Sint::Int(1);
    let mut axes_in: Vec<UOp> = vec![];
    for (s, src) in out_shape.iter().zip(urngs.src().iter()).rev() {
        axes_in.push(match &acc {
            Sint::Int(i) => src.mul_rev(*i),
            Sint::UOp(a) => a.mul(src),
        });
        acc = py_smul(&acc, s);
    }
    let mut combined_axes = UOp::konst(Const::Int(0), None).usum(&axes_in);
    let mut axes_out: Vec<UOp> = vec![];
    for s in in_shape.iter().rev() {
        let (m, d) = match s {
            Sint::Int(i) => (combined_axes.mod_(*i), combined_axes.floordiv(*i)),
            Sint::UOp(u) => (combined_axes.mod_(u), combined_axes.floordiv(u)),
        };
        axes_out.push(m);
        combined_axes = d;
    }
    axes_out.reverse();
    // this simplify is doing a lot of heavy lifting. this is the replacement for the reshape view merging code
    let pm = symbolic()
        .plus(&pm_simplify_valid())
        .plus(&pm_drop_and_clauses());
    graph_rewrite(
        &UOp::sink(axes_out, Arg::None),
        &pm,
        None,
        false,
        Some("reshape"),
    )
}

/// `apply_movement_op(op, in_shape, arg, rngs)`: the definition of the movement ops.
pub fn apply_movement_op(op: Ops, in_shape: &[Sint], arg: &MArg, rngs: &[UOp]) -> Vec<UOp> {
    match op {
        Ops::SHRINK => {
            let MArg::Pairs(p) = arg else {
                panic!("SHRINK takes pairs")
            };
            rngs.iter()
                .zip(p)
                .map(|(a, (off, _))| {
                    if matches!(off, Sint::Int(0)) {
                        a.clone()
                    } else {
                        uadd(a, off)
                    }
                })
                .collect()
        }
        Ops::PERMUTE => {
            let order: Vec<i128> = arg.as_shape().iter().map(|s| s.as_int().unwrap()).collect();
            argsort(&order)
                .into_iter()
                .map(|p| rngs[p].clone())
                .collect()
        }
        Ops::EXPAND => rngs[arg.as_shape().len()..].to_vec(),
        Ops::PAD => {
            let MArg::Pairs(p) = arg else {
                panic!("PAD takes pairs")
            };
            let pm = symbolic().plus(&pm_simplify_valid());
            // NOTE: the .where(r-s, i) is not inside the graph_rewrite so that `convert_pad_to_where_to_keep_behavior_local`
            //       wraps the pad with only the newly added valid
            rngs.iter()
                .zip(in_shape)
                .zip(p)
                .map(|((r, sh), (off, sz))| {
                    if seq(sz, sh) && matches!(off, Sint::Int(0)) {
                        return r.clone();
                    }
                    let lo = match off {
                        Sint::Int(i) => r.ge(*i),
                        Sint::UOp(u) => r.ge(u),
                    };
                    let hi = match py_sadd(sh, off) {
                        Sint::Int(i) => r.lt(i),
                        Sint::UOp(u) => r.lt(&u),
                    };
                    usub(r, off).valid(&graph_rewrite(
                        &lo.bitwise_and(&hi),
                        &pm,
                        None,
                        false,
                        Some("pad"),
                    ))
                })
                .collect()
        }
        Ops::RESHAPE => {
            // NOTE: this applies any commutative flips to the rngs early
            let sink = UOp::sink(rngs.to_vec(), Arg::None).simplify();
            let sub_array: Vec<(UOp, UOp)> = sink
                .ranges()
                .into_iter()
                .enumerate()
                .map(|(i, r)| {
                    let a = Arg::tuple([Arg::Axis(AxisType::PLACEHOLDER), Arg::int(i as i128)]);
                    (r.clone(), r.with_arg(a))
                })
                .collect();
            let fwd: HashMap<UOp, UOp> = sub_array.iter().cloned().collect();
            let back: HashMap<UOp, UOp> = sub_array.into_iter().map(|(k, v)| (v, k)).collect();
            let out = apply_reshape(
                in_shape,
                &arg.as_shape(),
                &sink.substitute(&fwd, None, false),
            );
            out.substitute(&back, None, false).src().to_vec()
        }
        op => panic!("RuntimeError: {op} is not a MovementOp"),
    }
}
