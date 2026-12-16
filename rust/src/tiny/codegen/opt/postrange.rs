//! Port of `tinygrad/codegen/opt/postrange.py` at `cdabdcba`: the `Scheduler` and `apply_opts`.
//!
//! BEAM is `search.rs`.

use std::collections::HashMap;
use std::rc::Rc;

use super::super::super::dtype::{Const, DType};
use super::super::super::helpers::{ALLOW_TF32, NOOPT, colored, cov, getenv_int};
use super::super::super::mixin::elementwise::ElementwiseMixin;
use super::super::super::renderer::Renderer;
use super::super::super::renderer::tc::TensorCore;
use super::super::super::uop::ops::{
    Arg, AxisType, KernelInfo, Sint, UOp, identity_element, sint_prod,
};
use super::super::super::uop::pattern::{
    PatternMatcher, graph_rewrite, substitute_pm, substitute_using,
};
use super::super::super::uop::{Ops, group};
use super::super::simplify::pm_flatten_range;
use super::{Opt, OptOps};

/// `KernelOptError`: an opt that does not apply to this kernel.
#[derive(Clone, Debug)]
pub struct KernelOptError(pub String);

/// `check(cond, msg)`
pub fn check(cond: bool, msg: impl FnOnce() -> String) -> Result<(), KernelOptError> {
    if cond {
        Ok(())
    } else {
        Err(KernelOptError(msg()))
    }
}

/// `split_targets[new_type]`: the axis types a SPLIT to `new_type` takes from.
pub fn split_targets(new_type: AxisType) -> Option<&'static [AxisType]> {
    match new_type {
        AxisType::UPCAST => Some(&[AxisType::GLOBAL, AxisType::LOCAL, AxisType::WEAK]),
        AxisType::LOCAL => Some(&[AxisType::GLOBAL, AxisType::WEAK]),
        _ => None,
    }
}

thread_local! {
    /// `pm_flatten_range + _substitute`, built once like tinygrad's cached `PatternMatcher.__add__`
    static FLATTEN_SUBSTITUTE: PatternMatcher = pm_flatten_range().plus(&substitute_pm());
}

/// An int dim, or a loud failure where tinygrad would compare a symbolic one.
fn int_dim(s: &Sint, what: &str) -> i128 {
    s.as_int()
        .unwrap_or_else(|| panic!("not ported yet: a symbolic {what}"))
}

/// `Scheduler`
pub struct Scheduler<'r> {
    pub ast: UOp,
    pub ren: &'r Renderer,
    /// `opt_range`: the next axis id a split creates
    opt_range: i128,
}

impl<'r> Scheduler<'r> {
    pub fn new(ast: &UOp, ren: &'r Renderer) -> Self {
        let mut ast = graph_rewrite(ast, &pm_flatten_range(), None, false, None);
        if ast.arg().is_none() {
            ast = ast.with_arg(Arg::from(KernelInfo::default()));
        }
        let opt_range = ast
            .backward_slice()
            .iter()
            .filter(|x| x.op() == Ops::RANGE)
            .map(|x| x.axis_id()[0])
            .max()
            .unwrap_or(0)
            + 1;
        Scheduler {
            ast,
            ren,
            opt_range,
        }
    }
    fn next_range(&mut self) -> i128 {
        self.opt_range += 1;
        self.opt_range - 1
    }
    pub fn applied_opts(&self) -> Rc<[Arg]> {
        self.ast.arg().as_kernel().applied_opts.clone()
    }
    /// Keep WEAK/UPCAST reduction axes last, deriving their role from REDUCE rather than the axis type.
    /// void RANGEs are loops, not opt axes. the DEVICE axis is launched, not an opt axis
    pub fn rngs(&self) -> Vec<UOp> {
        let red = self.reduce_ranges();
        let mut v: Vec<UOp> = self
            .ast
            .backward_slice()
            .into_iter()
            .filter(|u| {
                u.op() == Ops::RANGE
                    && u.dtype() != DType::Void
                    && Const::Int(0).py_lt(u.vmax())
                    && u.axis_type() != AxisType::DEVICE
            })
            .collect();
        v.sort_by_key(|x| {
            (
                red.contains(x) && matches!(x.axis_type(), AxisType::WEAK | AxisType::UPCAST),
                x.axis_type(),
                x.axis_id(),
            )
        });
        v
    }
    pub fn shape_len(&self) -> usize {
        self.rngs().len()
    }
    pub fn full_shape(&self) -> Vec<Sint> {
        self.rngs().iter().map(|x| x.src()[0].ssimplify()).collect()
    }
    pub fn axis_types(&self) -> Vec<AxisType> {
        self.rngs().iter().map(UOp::axis_type).collect()
    }
    pub fn copy(&self) -> Scheduler<'r> {
        Scheduler::new(&self.ast, self.ren)
    }

    pub fn get_optimized_ast(&self, name_override: Option<&str>) -> UOp {
        let name = match name_override {
            Some(n) => n.to_string(),
            None => {
                let k_type = if self.reduceop().is_some() { "r" } else { "E" };
                let mut special_uops: Vec<UOp> = self
                    .ast
                    .backward_slice()
                    .into_iter()
                    .filter(|x| x.op() == Ops::SPECIAL)
                    .collect();
                special_uops.sort_by(|a, b| a.arg().as_str().cmp(b.arg().as_str()));
                let mut parts = vec![String::new()];
                for x in &special_uops {
                    let color = if x.arg().as_str().starts_with('g') {
                        "blue"
                    } else {
                        "cyan"
                    };
                    parts.push(colored(
                        &(x.vmax().as_int() + 1).to_string(),
                        Some(color),
                        false,
                    ));
                }
                for (x, color) in self.rngs().iter().zip(self.colors()) {
                    parts.push(colored(&x.src()[0].render(true), Some(color), false));
                }
                format!(
                    "{k_type}{}",
                    parts.join(&colored("_", Some("BLACK"), false))
                )
            }
        };
        let ki = KernelInfo {
            name: name.into(),
            applied_opts: self.applied_opts(),
            optimized: true,
            ..KernelInfo::default()
        };
        self.ast.with_arg(Arg::from(ki))
    }

    pub fn convert_weak_to_global(&mut self) {
        if !self.ren.has_local {
            return;
        }
        let red = self.reduce_ranges();
        let mut rngs: Vec<UOp> = vec![];
        for s in self.ast.src() {
            if s.op() == Ops::END {
                rngs.extend(
                    s.src()[1..]
                        .iter()
                        .filter(|r| r.axis_type() == AxisType::WEAK && !red.contains(r))
                        .cloned(),
                );
            }
        }
        // exclude any output ranges from global that don't appear in all BUFFERIZE
        for x in self.ast.backward_slice() {
            if x.op() == Ops::STAGE {
                let xr = x.ranges();
                rngs.retain(|r| xr.contains(r));
            }
        }
        let sub: HashMap<UOp, UOp> = self
            .rngs()
            .into_iter()
            .filter(|r| rngs.contains(r))
            .map(|r| (r.clone(), with_axis(&r, AxisType::GLOBAL, &r.axis_id())))
            .collect();
        self.ast = self.ast.substitute(&sub, None, false);
    }

    pub fn colors(&self) -> Vec<&'static str> {
        self.axis_types().into_iter().map(AxisType::color).collect()
    }
    pub fn colored_shape(&self) -> String {
        self.rngs()
            .iter()
            .zip(self.colors())
            .map(|(x, c)| colored(&format!("{:>4}", x.src()[0].render(true)), Some(c), false))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// `shift_to(rng, amount, new_type, top, input_new_rng)`: split `rng` into an outer and a new inner range.
    pub fn shift_to(
        &mut self,
        rng: &UOp,
        amount: i128,
        new_type: AxisType,
        top: bool,
        input_new_rng: Option<UOp>,
    ) -> Result<(UOp, UOp), KernelOptError> {
        let targets = split_targets(new_type).unwrap_or_else(|| panic!("KeyError: {new_type:?}"));
        check(targets.contains(&rng.axis_type()), || {
            format!(
                "{new_type:?} is from {targets:?}, not {:?}",
                rng.axis_type()
            )
        })?;
        let Some(old_sz) = rng.src()[0].divides(amount) else {
            return Err(KernelOptError(format!(
                "{amount} can't divide {} in {}",
                rng.src()[0].render(false),
                self.colored_shape()
            )));
        };
        let new_rng = match input_new_rng {
            Some(r) => r,
            None => UOp::range(
                Sint::Int(amount),
                Arg::int(self.next_range()),
                new_type,
                rng.dtype(),
            ),
        };
        let replaced_rng = rng.with_src(vec![old_sz.clone()]);
        let sub_axis = if top {
            new_rng.mul(&old_sz).add(&replaced_rng)
        } else {
            replaced_rng.mul(Const::Int(amount)).add(&new_rng)
        };
        let name = format!(
            "shift {} {amount} {}",
            py_tuple(&rng.axis_id()),
            format!("{new_type:?}").to_lowercase()
        );
        let sub = HashMap::from([(rng.clone(), sub_axis)]);
        self.ast =
            FLATTEN_SUBSTITUTE.with(|pm| substitute_using(&self.ast, &sub, pm, Some(&name), false));
        Ok((replaced_rng, new_rng))
    }

    /// `axes_of(*axis_type, reduce)`
    pub fn axes_of(&self, axis_type: &[AxisType], reduce: Option<bool>) -> Vec<usize> {
        let red = self.reduce_ranges();
        self.rngs()
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                (axis_type.is_empty() || axis_type.contains(&r.axis_type()))
                    && reduce.is_none_or(|re| red.contains(r) == re)
            })
            .map(|(i, _)| i)
            .collect()
    }
    /// `reduce_ranges`: a set in tinygrad, only ever tested for membership
    pub fn reduce_ranges(&self) -> Vec<UOp> {
        let mut out: Vec<UOp> = vec![];
        for u in self.reduceops() {
            for r in &u.src()[1..] {
                if !out.contains(r) {
                    out.push(r.clone());
                }
            }
        }
        out
    }
    pub fn upcast_size(&self) -> Sint {
        let fs = self.full_shape();
        sint_prod(
            &self
                .axes_of(&[AxisType::UPCAST], None)
                .iter()
                .map(|&a| fs[a].clone())
                .collect::<Vec<_>>(),
        )
    }
    pub fn upcastable_dims(&self, reduce: Option<bool>) -> Vec<usize> {
        let fs = self.full_shape();
        self.axes_of(split_targets(AxisType::UPCAST).unwrap(), reduce)
            .into_iter()
            .filter(|&i| fs[i].as_int().is_some())
            .collect()
    }

    /// `apply_opt(opt, append_opt)`: the ranges it made (SPLIT: the outer and the new one; PADTO: the
    /// padded one; TC: its three axes; SWAP: none).
    pub fn apply_opt(&mut self, opt: &Opt, append_opt: bool) -> Result<Vec<UOp>, KernelOptError> {
        let rng = if opt.op == OptOps::TC {
            UOp::new(Ops::NOOP, vec![], Arg::None)
        } else {
            let n = self.shape_len();
            check(opt.axis.is_some_and(|a| 0 <= a && (a as usize) < n), || {
                format!(
                    "invalid axis on opt.axis={:?} opt.op={:?} self.shape_len={n}",
                    opt.axis, opt.op
                )
            })?;
            self.rngs()[opt.axis.unwrap() as usize].clone()
        };

        let ret: Vec<UOp> = match opt.op {
            OptOps::SPLIT => {
                let parts: Vec<Arg> = match &opt.arg {
                    Arg::Tuple(t) if matches!(t.len(), 2 | 3) => t.to_vec(),
                    a => {
                        return Err(KernelOptError(format!(
                            "split arg is (amt, target) or (amt, target, top), not {}",
                            a.repr()
                        )));
                    }
                };
                let amt = match &parts[0] {
                    Arg::Const(Const::Int(i)) => Some(*i),
                    _ => None,
                };
                let new_type = match &parts[1] {
                    Arg::Axis(t) => Some(*t),
                    _ => None,
                };
                let top = match parts.get(2) {
                    None => Some(false),
                    Some(Arg::Const(Const::Bool(b))) => Some(*b),
                    _ => None,
                };
                check(
                    amt.is_some_and(|a| a == 0 || a > 1)
                        && new_type.is_some_and(|t| split_targets(t).is_some())
                        && top.is_some(),
                    || format!("invalid split arg {}", opt.arg.repr()),
                )?;
                let (mut amt, new_type, top) = (amt.unwrap(), new_type.unwrap(), top.unwrap());
                if new_type == AxisType::LOCAL {
                    check(self.ren.has_local, || "locals needed for opt".into())?;
                }
                if amt == 0 {
                    amt = rng.vmax().as_int() + 1;
                }
                let is_reduce = self.reduce_ranges().contains(&rng);
                // which kind of split this is
                match (new_type, is_reduce, top) {
                    (AxisType::UPCAST, false, _) => {
                        cov!();
                    }
                    (AxisType::UPCAST, true, _) => {
                        cov!();
                    }
                    (AxisType::LOCAL, false, _) => {
                        cov!();
                    }
                    (AxisType::LOCAL, true, false) => {
                        cov!();
                    }
                    (AxisType::LOCAL, true, true) => {
                        cov!();
                    }
                    _ => {
                        cov!();
                    }
                }
                if new_type == AxisType::UPCAST {
                    if is_reduce {
                        check(amt <= 32, || "don't unroll more than 32".into())?;
                    } else {
                        check(self.ren.target.device == "DSP" || amt <= 16, || {
                            "don't upcast more than 16".into()
                        })?;
                    }
                }
                // prevents METAL compiler hangs
                if let Some(reduceop) = self.reduceop()
                    && ((new_type == AxisType::LOCAL && is_reduce) || self.group_for_reduces() > 0)
                {
                    let fs = self.full_shape();
                    let mut axes = self.axes_of(&[AxisType::UPCAST], Some(false));
                    axes.extend(self.axes_of(&[AxisType::WARP, AxisType::LOCAL], None));
                    let upcast_local_sz = int_dim(
                        &sint_prod(&axes.iter().map(|&a| fs[a].clone()).collect::<Vec<_>>()),
                        "upcast and local size",
                    );
                    cov!();
                    let smem_sz = amt * upcast_local_sz * reduceop.dtype().itemsize() as i128;
                    check(smem_sz <= self.ren.shared_max, || {
                        format!(
                            "exceeds maximum shared memory size: needs {smem_sz}, max {}",
                            self.ren.shared_max
                        )
                    })?;
                }
                if is_reduce && new_type == AxisType::LOCAL {
                    let reduces: Vec<UOp> = self
                        .reduceops()
                        .into_iter()
                        .filter(|u| u.src()[1..].contains(&rng))
                        .collect();
                    let red = self.reduce_ranges();
                    // We currently don't support a group within another reduce, TODO: fix if-contexts
                    check(
                        !reduces[0]
                            .ranges()
                            .iter()
                            .any(|u| red.contains(u) && u.axis_type() == AxisType::WEAK),
                        || "cannot have a group inside another reduce".into(),
                    )?;
                }
                let (a, b) = self.shift_to(&rng, amt, new_type, top, None)?;
                vec![a, b]
            }
            OptOps::TC => {
                check(self.applied_opts().is_empty(), || {
                    "tensor core opts must be first".into()
                })?;
                check(opt.axis.is_some_and(|a| a >= 0), || {
                    "tensor core opts must have an axis".into()
                })?;
                let t: Vec<i128> = match &opt.arg {
                    Arg::Tuple(t) if t.len() == 3 => t.iter().map(Arg::as_int).collect(),
                    _ => {
                        return Err(KernelOptError(
                            "tensor core opts must have valid arg".into(),
                        ));
                    }
                };
                let ntc = self.ren.tensor_cores.len() as i128;
                check(-1 <= t[0] && t[0] < ntc, || {
                    "tensor core opts must have valid tc_select".into()
                })?;
                check((0..=2).contains(&t[1]), || {
                    "tensor core opts must have valid tc_opt".into()
                })?;
                check(0 < t[2] && t[2] <= 2, || {
                    "use_tensor_cores value is not valid".into()
                })?;
                let r = self.apply_tc_opt(t[2], opt.axis.unwrap() as usize, t[0], t[1])?;
                check(r.is_some(), || "no tensor core available".into())?;
                r.unwrap()
            }
            OptOps::PADTO => {
                let arg = match &opt.arg {
                    Arg::Const(Const::Int(i)) => Some(*i),
                    _ => None,
                };
                check(arg.is_some_and(|a| a > 1), || {
                    format!("padto arg is a multiple > 1, not {}", opt.arg.repr())
                })?;
                let arg = arg.unwrap();
                check(rng.src()[0].op() == Ops::CONST, || {
                    "only pad const axes".into()
                })?;
                // TODO: upcasted is only wrong for a range pinned in WMMA tc_upcast_axes
                check(
                    !matches!(rng.axis_type(), AxisType::UPCAST | AxisType::WARP),
                    || "cannot pad upcasted or warp".into(),
                )?;
                let size = rng.vmax().as_int() + 1;
                let new_sz = (size + arg - 1) / arg * arg;
                check(size > new_sz / 4, || {
                    "pad adds more than quadruple the work".into()
                })?;
                let replaced_rng = rng.with_src(vec![rng.src()[0].const_like(Const::Int(new_sz))]);
                let mut replaces: HashMap<UOp, UOp> =
                    HashMap::from([(rng.clone(), replaced_rng.clone())]);
                let valid = replaced_rng.lt(Const::Int(size));
                let gate = |b: &UOp| {
                    b.with_src(vec![
                        b.src()[0].clone(),
                        b.src()[1]
                            .get_idx()
                            .valid(&valid.bitwise_and(b.src()[1].get_valid())),
                    ])
                };
                for b in self.bufs() {
                    if b.src()[1].ranges().contains(&rng) {
                        replaces.insert(b.clone(), gate(&b));
                    }
                }
                // the padded iterations are no-ops: their INDEXes, indexed STOREs and BACKEDGEs are gated and their REDUCEs add the identity
                for u in self.ast.backward_slice() {
                    if (group::EFFECT.contains(u.op()) || u.op() == Ops::BACKEDGE)
                        && u.ranges().contains(&rng)
                    {
                        if u.op() == Ops::STORE && u.src()[0].op() == Ops::INDEX {
                            cov!();
                            let mut s = vec![gate(&u.src()[0])];
                            s.extend(u.src()[1..].iter().cloned());
                            replaces.insert(u.clone(), u.with_src(s));
                        } else if u.op() == Ops::BACKEDGE {
                            cov!();
                            let mut s = u.src()[..2].to_vec();
                            s.push(valid.bitwise_and(&u.src()[2]));
                            replaces.insert(u.clone(), u.with_src(s));
                        } else {
                            check(u.op() == Ops::BARRIER, || {
                                format!("cannot gate {} in a padded range", u.op())
                            })?;
                        }
                    }
                }
                for r in self.reduceops() {
                    if r.src()[1..].contains(&rng) {
                        let op = match r.arg() {
                            Arg::Tuple(t) => match t[0] {
                                Arg::Ops(o) => o,
                                _ => panic!("a REDUCE arg starts with its op"),
                            },
                            a => panic!("a REDUCE arg is a tuple, not {}", a.repr()),
                        };
                        cov!();
                        let ident = UOp::konst(identity_element(op, r.dtype()), Some(r.dtype()));
                        let mut s = vec![valid.where_(&r.src()[0], &ident)];
                        s.extend(r.src()[1..].iter().cloned());
                        replaces.insert(r.clone(), r.with_src(s));
                    }
                }
                cov!();
                self.ast = self.ast.substitute(
                    &replaces,
                    Some(&format!("padto {} {arg}", py_tuple(&rng.axis_id()))),
                    false,
                );
                vec![replaced_rng]
            }
            OptOps::SWAP => {
                let n = self.shape_len() as i128;
                let arg = match &opt.arg {
                    Arg::Const(Const::Int(i)) => Some(*i),
                    _ => None,
                };
                check(arg.is_some_and(|a| 0 <= a && a < n), || {
                    format!(
                        "invalid swap axis on opt.arg={} self.shape_len={n}",
                        opt.arg.repr()
                    )
                })?;
                let altrng = self.rngs()[arg.unwrap() as usize].clone();
                check(
                    rng.axis_type() == AxisType::GLOBAL && altrng.axis_type() == AxisType::GLOBAL,
                    || "swap only for globals".into(),
                )?;
                let sub = HashMap::from([
                    (
                        rng.clone(),
                        with_axis(&rng, rng.axis_type(), &altrng.axis_id()),
                    ),
                    (
                        altrng.clone(),
                        with_axis(&altrng, altrng.axis_type(), &rng.axis_id()),
                    ),
                ]);
                cov!();
                self.ast = self.ast.substitute(
                    &sub,
                    Some(&format!(
                        "swap {} {}",
                        py_tuple(&rng.axis_id()),
                        py_tuple(&altrng.axis_id())
                    )),
                    true,
                );
                vec![]
            }
        };

        if append_opt {
            let mut ki = self.ast.arg().as_kernel().clone();
            let mut opts = ki.applied_opts.to_vec();
            opts.push(Arg::Obj(Rc::new(opt.clone())));
            ki.applied_opts = opts.into();
            self.ast = self.ast.with_arg(Arg::from(ki));
        }
        Ok(ret)
    }

    /// `_apply_tc_opt(use_tensor_cores, axis, tc_select, opt_level)`
    fn apply_tc_opt(
        &mut self,
        use_tensor_cores: i128,
        axis: usize,
        tc_select: i128,
        opt_level: i128,
    ) -> Result<Option<Vec<UOp>>, KernelOptError> {
        let reduceops = self.reduceops();
        let Some(reduceop) = reduceops.first().cloned() else {
            return Err(KernelOptError("no reduce ops for TensorCore".into()));
        };
        if reduceop_op(&reduceop) != Ops::ADD {
            cov!();
            return Ok(None);
        }
        let mul = if reduceop.src()[0].op() != Ops::CAST {
            reduceop.src()[0].clone()
        } else {
            reduceop.src()[0].src()[0].clone()
        };
        if mul.op() != Ops::MUL {
            cov!();
            return Ok(None);
        }
        let (in0, in1) = (mul.src()[0].clone(), mul.src()[1].clone());
        let chosen: Vec<TensorCore> = if tc_select == -1 {
            self.ren.tensor_cores.clone()
        } else {
            vec![self.ren.tensor_cores[tc_select as usize].clone()]
        };
        for tc in chosen {
            if matches!(self.ren.target.device.as_str(), "CUDA" | "NV")
                && tc.dtype_in == DType::F32
                && !ALLOW_TF32.on()
            {
                continue;
            }
            if !(tc.dtype_in == in0.dtype()
                && tc.dtype_in == in1.dtype()
                && tc.dtype_out == reduceop.dtype())
            {
                continue;
            }
            cov!();
            // tensor cores have three ranges. X, Y, and REDUCE
            let (r0, r1) = (in0.ranges(), in1.ranges());
            let by_arg_desc = |mut v: Vec<UOp>| {
                v.sort_by_key(|x| std::cmp::Reverse((x.axis_type(), x.axis_id())));
                v
            };
            let in0_ranges = by_arg_desc(r0.iter().filter(|u| !r1.contains(u)).cloned().collect());
            let in1_ranges = by_arg_desc(r1.iter().filter(|u| !r0.contains(u)).cloned().collect());
            let red_ranges = by_arg_desc(reduceop.src()[1..].to_vec());
            let (n0, n1, nr) = (in0_ranges.len(), in1_ranges.len(), red_ranges.len());
            if n0 == 0 || n1 == 0 || nr == 0 {
                cov!();
                continue;
            }
            // pick ranges: itertools.product(in1_ranges, in0_ranges, red_ranges)[axis]
            // NOTE: in1 and in0 are switched because tc.dims is (N, M, K)
            if axis >= n1 * n0 * nr {
                cov!();
                continue;
            }
            let mut axes = vec![
                in1_ranges[axis / (n0 * nr)].clone(),
                in0_ranges[(axis / nr) % n0].clone(),
                red_ranges[axis % nr].clone(),
            ];
            let red = self.reduce_ranges();
            check(!axes[..2].iter().any(|r| red.contains(r)), || {
                "tensor core N and M can't be contracted".into()
            })?;

            // do optimizations and save the ranges
            let ast = self.ast.clone();
            let warp = UOp::range(
                Sint::Int(tc.threads()),
                Arg::int(-1),
                AxisType::WARP,
                DType::WeakInt,
            );
            let mut ne: Vec<(String, UOp)> = vec![];
            let dims = tc.dims();
            // Err((escapes, e)): a ValueError escapes the try and the search as a KernelOptError
            let attempt = (|| -> Result<(), (bool, KernelOptError)> {
                for (i, d) in [dims.0, dims.1, dims.2].into_iter().enumerate() {
                    if (axes[i].vmax().as_int() + 1).rem_euclid(d) != 0 {
                        cov!();
                        if opt_level < 2 {
                            return Err((
                                false,
                                KernelOptError("tc padding requires opt_level >= 2".into()),
                            ));
                        }
                        let rngs = self.rngs();
                        let Some(idx) = rngs.iter().position(|x| *x == axes[i]) else {
                            return Err((
                                true,
                                KernelOptError(format!("{} is not in list", axes[i].render(true))),
                            ));
                        };
                        // PADTO might fail
                        cov!();
                        let padto = Opt {
                            op: OptOps::PADTO,
                            axis: Some(idx as i128),
                            arg: Arg::int(d),
                        };
                        axes[i] = self
                            .apply_opt(&padto, false)
                            .map_err(|e| (false, e))?
                            .remove(0);
                    }
                }
                // we create the warp as a whole thing, in case some of these ranges are moved/removed later
                for c in tc.axis_coords() {
                    let d = "nmk".find(c.chars().next().unwrap()).unwrap();
                    let (a, n) = if let Some(j) = tc.frag_c.0.iter().position(|x| *x == c) {
                        let w = warp.floordiv(Const::Int(1 << j)).mod_(Const::Int(2));
                        self.shift_to(&axes[d].clone(), 2, AxisType::LOCAL, false, Some(w))
                            .map_err(|e| (false, e))?
                    } else {
                        self.shift_to(&axes[d].clone(), 2, AxisType::UPCAST, false, None)
                            .map_err(|e| (false, e))?
                    };
                    axes[d] = a;
                    ne.push((c, n));
                }
                Ok(())
            })();
            match attempt {
                Err((true, e)) => {
                    cov!();
                    return Err(e);
                }
                Err((false, _)) => {
                    cov!();
                    self.ast = ast;
                    continue;
                }
                Ok(()) => {}
            }
            let ne_of = |c: &str| {
                ne.iter()
                    .find(|(k, _)| k == c)
                    .map(|(_, v)| v.clone())
                    .expect("KeyError: a tensor core axis")
            };

            if use_tensor_cores != 2 {
                cov!();
                let mut matching: Vec<UOp> = self
                    .reduceops()
                    .into_iter()
                    .filter(|x| x.src()[1..].contains(&axes[2]))
                    .collect();
                assert!(
                    matching.len() == 1,
                    "the reduces of a tensor core axis must only have 1 element"
                );
                let reduceop = matching.remove(0);
                let r0 = reduceop.src()[0].clone();
                let (gate, mut mul) = if r0.op() == Ops::WHERE {
                    cov!();
                    (Some(r0.src()[0].clone()), r0.src()[1].clone())
                } else {
                    (None, r0)
                };
                if mul.op() == Ops::CAST {
                    mul = mul.src()[0].clone();
                }
                let ins: Vec<UOp> = match &gate {
                    None => mul.src().to_vec(),
                    Some(g) => mul
                        .src()
                        .iter()
                        .map(|x| g.where_(x, UOp::konst(Const::Int(0), Some(x.dtype()))))
                        .collect(),
                };
                let srcs: Vec<UOp> = ins
                    .iter()
                    .zip(tc.relabel())
                    .map(|(x, rl)| {
                        let sub: HashMap<UOp, UOp> =
                            rl.iter().map(|(a, b)| (ne_of(a), ne_of(b))).collect();
                        x.substitute(&sub, None, true)
                    })
                    .collect();

                // get upcast axes for the tensor cores
                let base_upcast_axes: Vec<Arg> = tc
                    .base_upcast_axes()
                    .iter()
                    .map(|c| ne_of(c).arg().clone())
                    .collect();
                let upcast_cnt = [tc.frag_a.1.len(), tc.frag_b.1.len(), tc.frag_c.1.len()];
                // each operand upcasts its first upcast_cnt axes, the axes only A or B upcast are size 1 so the operands broadcast
                let width = |cnt: usize| cnt.max(upcast_cnt[0]).max(upcast_cnt[1]);
                let tc_upcast_axes = Arg::tuple(
                    upcast_cnt
                        .iter()
                        .map(|&cnt| {
                            Arg::tuple(
                                base_upcast_axes
                                    .iter()
                                    .take(width(cnt))
                                    .enumerate()
                                    .map(|(j, a)| {
                                        Arg::tuple([
                                            a.clone(),
                                            Arg::int(if j < cnt { 2 } else { 1 }),
                                        ])
                                    })
                                    .collect::<Vec<_>>(),
                            )
                        })
                        .collect::<Vec<_>>(),
                );

                // construct the op
                // TODO: remove tc_upcast_axes from the arg
                let acc =
                    UOp::konst_tuple(&vec![Const::Float(0.0); 1 << upcast_cnt[2]], tc.dtype_out);
                let mut tc_uop =
                    UOp::wmma(&srcs[0], &srcs[1], &acc, dims, tc.threads(), tc_upcast_axes);

                // preserve extra reduces
                let k_rngs: Vec<UOp> = ne
                    .iter()
                    .filter(|(c, _)| c.starts_with('k'))
                    .map(|(_, v)| v.clone())
                    .collect();
                let reduce_ranges: Vec<UOp> = reduceop.src()[1..]
                    .iter()
                    .filter(|x| !k_rngs.contains(x))
                    .cloned()
                    .collect();
                if !reduce_ranges.is_empty() {
                    cov!();
                    let mut s = vec![tc_uop];
                    s.extend(reduce_ranges);
                    tc_uop = UOp::new(
                        Ops::REDUCE,
                        s,
                        Arg::tuple([Arg::Ops(Ops::ADD), Arg::int(0)]),
                    );
                }
                self.ast = self
                    .ast
                    .substitute(&HashMap::from([(reduceop, tc_uop)]), None, false);
            }
            return Ok(Some(axes));
        }
        Ok(None)
    }

    // helpers for hand_coded_optimizations
    pub fn reduceops(&self) -> Vec<UOp> {
        self.ast
            .backward_slice()
            .into_iter()
            .filter(|x| x.op() == Ops::REDUCE)
            .collect()
    }
    pub fn reduceop(&self) -> Option<UOp> {
        self.reduceops().into_iter().next()
    }
    pub fn bufs(&self) -> Vec<UOp> {
        let mut v: Vec<UOp> = self
            .ast
            .backward_slice()
            .into_iter()
            .filter(|x| x.op() == Ops::INDEX)
            .collect();
        v.reverse();
        v
    }
    pub fn group_for_reduces(&self) -> usize {
        self.axes_of(&[AxisType::WARP, AxisType::LOCAL], Some(true))
            .len()
    }
}

/// The op of a REDUCE's `(op, ...)` arg.
pub fn reduceop_op(r: &UOp) -> Ops {
    match r.arg() {
        Arg::Tuple(t) => match t[0] {
            Arg::Ops(o) => o,
            _ => panic!("a REDUCE arg starts with its op"),
        },
        a => panic!("a REDUCE arg is a tuple, not {}", a.repr()),
    }
}

/// A tuple of ints as Python prints it.
fn py_tuple(v: &[i128]) -> String {
    match v {
        [x] => format!("({x},)"),
        _ => format!(
            "({})",
            v.iter().map(i128::to_string).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// `rng.replace(arg=(axis_type, *axis_id))`
fn with_axis(rng: &UOp, axis_type: AxisType, axis_id: &[i128]) -> UOp {
    let mut a = vec![Arg::Axis(axis_type)];
    a.extend(axis_id.iter().map(|&i| Arg::int(i)));
    rng.with_arg(Arg::tuple(a))
}

/// `apply_opts(ast, ren, beam)`
pub fn apply_opts(ast: &UOp, ren: &Renderer, beam: i64) -> UOp {
    if !ast.arg().is_none() && ast.arg().as_kernel().optimized {
        return ast.clone();
    }
    let mut k = Scheduler::new(ast, ren);
    k.convert_weak_to_global();
    let ki = k.ast.arg().as_kernel().clone();
    if let Some(opts) = &ki.opts_to_apply {
        for opt in opts.iter() {
            let o = opt.as_obj::<Opt>().clone();
            if let Err(e) = k.apply_opt(&o, true) {
                panic!("KernelOptError: {}", e.0);
            }
        }
    } else if beam >= 1 {
        // beam search may open devices
        k = super::search::beam_search(&k, beam, getenv_int("BEAM_ESTIMATE", 1) != 0);
    } else if !NOOPT.on() && ki.applied_opts.is_empty() {
        // NOTE: hand_coded_optimizations doesn't support multiblock opts yet
        if !ast.backward_slice().iter().any(|u| u.op() == Ops::STAGE) {
            k = super::heuristic::hand_coded_optimizations(&k);
        }
    }
    k.get_optimized_ast(if &*ki.name != "test" {
        Some(&ki.name)
    } else {
        None
    })
}
