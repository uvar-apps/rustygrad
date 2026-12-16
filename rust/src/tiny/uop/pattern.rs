//! Port of the second half of `tinygrad/uop/ops.py` at `cdabdcba`: `UPat`, `PatternMatcher`,
//! `RewriteContext` and `graph_rewrite`, with the small matchers defined next to them.
//!
//! Patterns match the way `UPat.match` interprets them (tinygrad's `upat_compile` produces the
//! same matches in the same order). A rewrite function gets the named captures and the rewrite
//! context, and returns [`RW`]: no match, a replacement, or `BottomUpGate`.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::super::dtype::{Const, DType};
use super::super::helpers::REWRITE_STACK_LIMIT;
use super::super::mixin::Operand;
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::ops::{Arg, UOp};
use super::{OpSet, Ops, group};

/// The result of a rewrite function.
pub enum RW {
    /// `None`: no rewrite
    No,
    Yes(UOp),
    /// `raise BottomUpGate`: in a bottom up rewrite, stop here and don't visit the srcs
    Gate,
}

impl From<Option<UOp>> for RW {
    fn from(o: Option<UOp>) -> RW {
        match o {
            Some(u) => RW::Yes(u),
            None => RW::No,
        }
    }
}
impl From<UOp> for RW {
    fn from(u: UOp) -> RW {
        RW::Yes(u)
    }
}

/// The named captures of one match, the keyword arguments of a rewrite function.
#[derive(Clone, Default)]
pub struct Captures(Vec<(&'static str, UOp)>);

impl Captures {
    /// `store.setdefault(name, uop) is uop`
    fn bind(&mut self, name: &'static str, u: &UOp) -> bool {
        match self.0.iter().find(|(n, _)| *n == name) {
            Some((_, v)) => v == u,
            None => {
                self.0.push((name, u.clone()));
                true
            }
        }
    }
    pub fn get(&self, name: &str) -> Option<&UOp> {
        self.0.iter().find(|(n, _)| *n == name).map(|(_, u)| u)
    }
}

impl std::ops::Index<&str> for Captures {
    type Output = UOp;
    fn index(&self, name: &str) -> &UOp {
        self.get(name)
            .unwrap_or_else(|| panic!("missing capture {name}"))
    }
}

/// The ctx of a rewrite: whatever the caller passed, `()` for None.
pub type Ctx<'a> = &'a mut dyn Any;

pub type RewriteFn = Rc<dyn Fn(&Captures, &mut dyn Any) -> RW>;

#[derive(Clone)]
enum USrc {
    None,
    /// tuple: match in order
    Tuple(Vec<UPat>),
    /// list: try all permutations (just one if they are all the same pattern)
    Perms(Vec<UPat>, Vec<Vec<UPat>>),
    /// a single UPat: every src matches it
    Repeat(UPat),
}

/// `UPat`.
#[derive(Clone)]
pub struct UPat(Rc<UPatNode>);

pub struct UPatNode {
    pub op: Option<Vec<Ops>>,
    pub match_dtype: Option<Vec<DType>>,
    pub arg: Option<Arg>,
    pub name: Option<&'static str>,
    src: USrc,
    pub is_any: bool,
    allow_any_len: bool,
    strict_length: bool,
    required_len: usize,
    custom_early_reject: Option<OpSet>,
    pub early_reject: OpSet,
}

/// How a UPat's srcs are given, as in Python: `(a, b)`, `[a, b]` or `a`.
pub enum PSrc {
    None,
    Tuple(Vec<UPat>),
    List(Vec<UPat>),
    Repeat(UPat),
}

impl UPat {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        op: Option<Vec<Ops>>,
        dtype: Option<Vec<DType>>,
        src: PSrc,
        arg: Option<Arg>,
        name: Option<&'static str>,
        allow_any_len: bool,
        custom_early_reject: Option<OpSet>,
        is_any: bool,
    ) -> UPat {
        assert_ne!(name, Some("ctx"), "UPat can't be named ctx");
        // a float arg is stored like a CONST's arg, so nan matches nan
        let (src, required_len, strict_length) = match src {
            PSrc::None => (USrc::None, 0, false),
            PSrc::Tuple(v) => {
                let n = v.len();
                (
                    USrc::Tuple(v),
                    if is_any { 0 } else { n },
                    !(is_any || allow_any_len),
                )
            }
            PSrc::List(v) => {
                let perms = if v.iter().all(|x| Rc::ptr_eq(&x.0, &v[0].0)) {
                    vec![v.clone()]
                } else {
                    permutations(&v)
                };
                let n = v.len();
                (
                    USrc::Perms(v, perms),
                    if is_any { 0 } else { n },
                    !(is_any || allow_any_len),
                )
            }
            PSrc::Repeat(p) => (USrc::Repeat(p), 0, false),
        };
        let early_reject = match custom_early_reject {
            Some(e) => e,
            None => {
                let upat_match: Vec<&UPat> = match &src {
                    USrc::None => vec![],
                    USrc::Tuple(v) => v.iter().collect(),
                    USrc::Perms(_, perms) => perms[0].iter().collect(),
                    USrc::Repeat(p) => vec![p],
                };
                let mut s = OpSet::of(&[]);
                for pp in upat_match {
                    if let Some(ops) = &pp.0.op
                        && ops.len() == 1
                    {
                        s = s.with(&[ops[0]]);
                    }
                }
                s
            }
        };
        UPat(Rc::new(UPatNode {
            op,
            match_dtype: dtype,
            arg,
            name,
            src,
            is_any,
            allow_any_len,
            strict_length,
            required_len,
            custom_early_reject,
            early_reject,
        }))
    }

    /// `UPat(op, src=..., name=...)` with the common arguments.
    pub fn new(op: Ops) -> UPat {
        UPat::build(
            Some(vec![op]),
            None,
            PSrc::None,
            None,
            None,
            false,
            None,
            false,
        )
    }
    pub fn ops(ops: &[Ops]) -> UPat {
        UPat::build(
            Some(ops.to_vec()),
            None,
            PSrc::None,
            None,
            None,
            false,
            None,
            false,
        )
    }
    pub fn opset(ops: OpSet) -> UPat {
        UPat::ops(&ops.iter().collect::<Vec<_>>())
    }
    /// `UPat()`: matches anything.
    pub fn any_uop() -> UPat {
        UPat::build(None, None, PSrc::None, None, None, false, None, false)
    }
    pub fn node(&self) -> &UPatNode {
        &self.0
    }

    // builder-style setters: each returns a new UPat, as Python would construct it with that kwarg
    fn rebuild(&self, f: impl FnOnce(&mut Parts)) -> UPat {
        let mut p = Parts::of(self);
        f(&mut p);
        UPat::build(
            p.op,
            p.dtype,
            p.src,
            p.arg,
            p.name,
            p.allow_any_len,
            p.custom_early_reject,
            p.is_any,
        )
    }
    pub fn src(&self, src: Vec<UPat>) -> UPat {
        self.rebuild(|p| p.src = PSrc::Tuple(src))
    }
    pub fn src_list(&self, src: Vec<UPat>) -> UPat {
        self.rebuild(|p| p.src = PSrc::List(src))
    }
    pub fn src_repeat(&self, src: UPat) -> UPat {
        self.rebuild(|p| p.src = PSrc::Repeat(src))
    }
    pub fn dtype(&self, dt: DType) -> UPat {
        self.rebuild(|p| p.dtype = Some(vec![dt]))
    }
    pub fn dtypes(&self, dts: &[DType]) -> UPat {
        self.rebuild(|p| p.dtype = Some(dts.to_vec()))
    }
    pub fn arg(&self, arg: impl Into<Arg>) -> UPat {
        let arg = arg.into();
        self.rebuild(|p| p.arg = Some(arg))
    }
    pub fn allow_any_len(&self) -> UPat {
        self.rebuild(|p| p.allow_any_len = true)
    }
    pub fn early_reject(&self, ops: OpSet) -> UPat {
        self.rebuild(|p| p.custom_early_reject = Some(ops))
    }
    /// `named(name)`
    pub fn named(&self, name: &'static str) -> UPat {
        self.rebuild(|p| p.name = Some(name))
    }

    /// `UPat.any(*src)`
    pub fn any(src: Vec<UPat>) -> UPat {
        UPat::build(None, None, PSrc::Tuple(src), None, None, false, None, true)
    }
    pub fn or_casted(&self, name: Option<&'static str>) -> UPat {
        let me = match name {
            Some(n) => self.named(n),
            None => self.clone(),
        };
        UPat::any(vec![
            me,
            UPat::build(
                Some(vec![Ops::CAST]),
                None,
                PSrc::Tuple(vec![self.clone()]),
                None,
                name,
                false,
                None,
                false,
            ),
        ])
    }
    pub fn or_bitcasted(&self, name: Option<&'static str>) -> UPat {
        let me = match name {
            Some(n) => self.named(n),
            None => self.clone(),
        };
        UPat::any(vec![
            me,
            UPat::build(
                Some(vec![Ops::BITCAST]),
                None,
                PSrc::Tuple(vec![self.clone()]),
                None,
                name,
                false,
                None,
                false,
            ),
        ])
    }
    pub fn or_after(&self, name: Option<&'static str>) -> UPat {
        let me = match name {
            Some(n) => self.named(n),
            None => self.clone(),
        };
        UPat::any(vec![
            me,
            UPat::build(
                Some(vec![Ops::AFTER]),
                None,
                PSrc::Tuple(vec![self.clone()]),
                None,
                name,
                true,
                None,
                false,
            ),
        ])
    }
    /// `cast(dtype)` with no dtype or a tuple of them: a CAST over this pattern. (A tuple never
    /// equals `(dtype,)`, so unlike [`DTypeMixin::cast`] this always wraps.)
    pub fn cast_to(&self, dts: Option<&[DType]>) -> UPat {
        UPat::build(
            Some(vec![Ops::CAST]),
            dts.map(|d| d.to_vec()),
            PSrc::Tuple(vec![self.clone()]),
            None,
            None,
            false,
            None,
            false,
        )
    }
    /// `bitcast()`: a BITCAST to any dtype.
    pub fn bitcast_any(&self) -> UPat {
        UPat::build(
            Some(vec![Ops::BITCAST]),
            None,
            PSrc::Tuple(vec![self.clone()]),
            None,
            None,
            false,
            None,
            false,
        )
    }
    /// `UPat.var(None, dtype)`: an unnamed pattern matching these dtypes.
    pub fn var_anon_dt(dtypes: &[DType]) -> UPat {
        UPat::build(
            None,
            Some(dtypes.to_vec()),
            PSrc::None,
            None,
            None,
            false,
            None,
            false,
        )
    }
    /// `UPat.var(name, dtype)`
    pub fn var(name: &'static str) -> UPat {
        UPat::build(None, None, PSrc::None, None, Some(name), false, None, false)
    }
    pub fn var_dt(name: &'static str, dtypes: &[DType]) -> UPat {
        UPat::build(
            None,
            Some(dtypes.to_vec()),
            PSrc::None,
            None,
            Some(name),
            false,
            None,
            false,
        )
    }
    /// `UPat.var()` without a name.
    pub fn var_anon() -> UPat {
        UPat::any_uop()
    }
    /// `UPat.cvar(name, dtype)`
    pub fn cvar(name: &'static str) -> UPat {
        UPat::build(
            Some(vec![Ops::CONST]),
            None,
            PSrc::None,
            None,
            Some(name),
            false,
            None,
            false,
        )
    }
    pub fn cvar_dt(name: &'static str, dtypes: &[DType]) -> UPat {
        UPat::build(
            Some(vec![Ops::CONST]),
            Some(dtypes.to_vec()),
            PSrc::None,
            None,
            Some(name),
            false,
            None,
            false,
        )
    }
    /// `UPat.cvar(arg=x)`: an unnamed CONST with this value.
    pub fn cvar_arg(arg: impl Into<Arg>) -> UPat {
        let arg = norm_arg(arg.into());
        UPat::build(
            Some(vec![Ops::CONST]),
            None,
            PSrc::None,
            Some(arg),
            None,
            false,
            None,
            false,
        )
    }
    /// `UPat.const(b, dtype)`
    pub fn konst(b: impl Into<Arg>, dtype: Option<&[DType]>) -> UPat {
        let arg = norm_arg(b.into());
        UPat::build(
            Some(vec![Ops::CONST]),
            dtype.map(|d| d.to_vec()),
            PSrc::None,
            Some(arg),
            None,
            false,
            None,
            false,
        )
    }

    /// `f(op, **kwargs)`: a UPat with this one as its only src.
    pub fn f(&self, op: Ops) -> UPat {
        UPat::new(op).src(vec![self.clone()])
    }
    pub fn f_named(&self, op: Ops, name: &'static str) -> UPat {
        UPat::new(op).src(vec![self.clone()]).named(name)
    }
    /// `UPat.sink(*srcs)`
    pub fn sink(srcs: Vec<UPat>) -> UPat {
        let src = if srcs.is_empty() {
            PSrc::None
        } else {
            PSrc::Tuple(srcs)
        };
        UPat::build(
            Some(vec![Ops::SINK]),
            None,
            src,
            None,
            None,
            false,
            None,
            false,
        )
    }
    pub fn index(&self, srcs: Vec<UPat>) -> UPat {
        let mut v = vec![self.clone()];
        v.extend(srcs);
        UPat::new(Ops::INDEX).src(v)
    }
    pub fn load(&self, srcs: Vec<UPat>) -> UPat {
        let mut v = vec![self.clone()];
        v.extend(srcs);
        UPat::new(Ops::LOAD).src(v)
    }
    pub fn store(&self, srcs: Vec<UPat>) -> UPat {
        let mut v = vec![self.clone()];
        v.extend(srcs);
        UPat::new(Ops::STORE).src(v)
    }
    pub fn end(&self, srcs: Vec<UPat>) -> UPat {
        let mut v = vec![self.clone()];
        v.extend(srcs);
        UPat::new(Ops::END).src(v)
    }
    pub fn call(&self, srcs: Vec<UPat>) -> UPat {
        let mut v = vec![self.clone()];
        v.extend(srcs);
        UPat::new(Ops::CALL).src(v)
    }
    pub fn after(&self, srcs: Vec<UPat>) -> UPat {
        let mut v = vec![self.clone()];
        v.extend(srcs);
        UPat::build(
            Some(vec![Ops::AFTER]),
            self.0.match_dtype.clone(),
            PSrc::Tuple(v),
            None,
            None,
            false,
            None,
            false,
        )
    }
    pub fn backedge(&self, l: &UPat, cond: &UPat) -> UPat {
        UPat::new(Ops::BACKEDGE).src(vec![self.clone(), l.clone(), cond.clone()])
    }
    /// `reduce(*src, arg=...)`: an Ops arg becomes `(op, 0)`.
    pub fn reduce(&self, srcs: Vec<UPat>, arg: Option<Arg>) -> UPat {
        let arg = arg.map(|a| match a {
            Arg::Ops(o) => Arg::tuple([Arg::Ops(o), Arg::int(0)]),
            a => a,
        });
        let mut v = vec![self.clone()];
        v.extend(srcs);
        UPat::build(
            Some(vec![Ops::REDUCE]),
            self.0.match_dtype.clone(),
            PSrc::Tuple(v),
            arg,
            None,
            false,
            None,
            false,
        )
    }
    /// `broadcast()`: a STACK whose srcs are all this pattern.
    pub fn broadcast(&self) -> UPat {
        UPat::build(
            Some(vec![Ops::STACK]),
            self.0.match_dtype.clone(),
            PSrc::Repeat(self.clone()),
            None,
            None,
            false,
            None,
            false,
        )
    }
    /// The `dtype` property: the first match dtype, or void.
    pub fn dtype_prop(&self) -> DType {
        self.0
            .match_dtype
            .as_ref()
            .map(|d| d[0])
            .unwrap_or(DType::Void)
    }

    /// `UPat.match`: every set of captures under which `uop` matches.
    pub fn match_(&self, uop: &UOp, store: Captures) -> Vec<Captures> {
        let p = &*self.0;
        let mut store = store;
        if p.op.as_ref().is_some_and(|ops| !ops.contains(&uop.op()))
            || p.name.is_some_and(|n| !store.bind(n, uop))
            || p.match_dtype
                .as_ref()
                .is_some_and(|d| !d.contains(&uop.dtype()))
            || p.arg.as_ref().is_some_and(|a| !a.py_eq(uop.arg()))
            || uop.src().len() < p.required_len
            || (p.strict_length && uop.src().len() != p.required_len)
        {
            return vec![];
        }
        if p.is_any {
            let USrc::Tuple(alts) = &p.src else {
                unreachable!()
            };
            return alts
                .iter()
                .flat_map(|x| x.match_(uop, store.clone()))
                .collect();
        }
        let run = |vp: &mut dyn Iterator<Item = &UPat>, res: &mut Vec<Captures>| {
            let mut stores = vec![store.clone()];
            for (uu, vv) in uop.src().iter().zip(vp) {
                let mut new_stores = vec![];
                for s in stores {
                    new_stores.extend(vv.match_(uu, s));
                }
                stores = new_stores;
            }
            res.extend(stores);
        };
        let mut res = vec![];
        match &p.src {
            USrc::None => return vec![store],
            USrc::Tuple(v) => run(&mut v.iter(), &mut res),
            USrc::Perms(_, perms) => {
                for vp in perms {
                    run(&mut vp.iter(), &mut res);
                }
            }
            USrc::Repeat(r) => run(&mut std::iter::repeat(r), &mut res),
        }
        res
    }

    /// The pattern's structure as text, to compare against tinygrad's patterns.
    pub fn describe(&self) -> String {
        let p = &*self.0;
        let mut parts = vec![];
        if p.is_any {
            parts.push("any".to_string());
        }
        if let Some(ops) = &p.op {
            let mut v: Vec<String> = ops.iter().map(|o| o.name()).collect();
            v.sort();
            parts.push(format!("op={}", v.join("|")));
        }
        if let Some(d) = &p.match_dtype {
            let mut v: Vec<String> = d.iter().map(|x| x.name().to_string()).collect();
            v.sort();
            parts.push(format!("dtype={}", v.join("|")));
        }
        if let Some(a) = &p.arg {
            parts.push(format!("arg={}", a.repr()));
        }
        if let Some(n) = p.name {
            parts.push(format!("name={n}"));
        }
        if !p.strict_length && p.required_len > 0 {
            parts.push("any_len".into());
        }
        match &p.src {
            USrc::None => {}
            USrc::Tuple(v) => parts.push(format!(
                "src=({})",
                v.iter().map(UPat::describe).collect::<Vec<_>>().join(", ")
            )),
            USrc::Perms(v, _) => parts.push(format!(
                "src=[{}]",
                v.iter().map(UPat::describe).collect::<Vec<_>>().join(", ")
            )),
            USrc::Repeat(r) => parts.push(format!("src=*{}", r.describe())),
        }
        format!("UPat({})", parts.join(" "))
    }
}

impl DTypeMixin for UPat {
    fn dtype(&self) -> DType {
        self.dtype_prop()
    }
    /// `UPat.cast`: no CAST if this pattern already matches only that dtype.
    fn cast(&self, dtype: DType) -> UPat {
        if self.0.match_dtype.as_deref() == Some(&[dtype][..]) {
            return self.clone();
        }
        UPat::build(
            Some(vec![Ops::CAST]),
            Some(vec![dtype]),
            PSrc::Tuple(vec![self.clone()]),
            None,
            None,
            false,
            None,
            false,
        )
    }
    fn bitcast(&self, dtype: DType) -> UPat {
        UPat::build(
            Some(vec![Ops::BITCAST]),
            Some(vec![dtype]),
            PSrc::Tuple(vec![self.clone()]),
            None,
            None,
            false,
            None,
            false,
        )
    }
}

impl ElementwiseMixin for UPat {
    /// `UPat.alu`: a comparison matches bool, anything else the last src's dtypes; commutative
    /// ops try both orders.
    fn alu(&self, op: Ops, src: &[UPat]) -> UPat {
        let mut asrc = vec![self.clone()];
        asrc.extend_from_slice(src);
        let dtype = if group::COMPARISON.contains(op) {
            Some(vec![DType::Bool])
        } else {
            asrc.last().unwrap().0.match_dtype.clone()
        };
        let src = if group::COMMUTATIVE.contains(op) {
            PSrc::List(asrc)
        } else {
            PSrc::Tuple(asrc)
        };
        UPat::build(Some(vec![op]), dtype, src, None, None, false, None, false)
    }
    fn ufix(&self, x: Operand<UPat>) -> UPat {
        match x {
            Operand::T(p) => p,
            Operand::C(c) => UPat::cvar_arg(c),
        }
    }
    /// `UPat._broadcasted`: no dtype promotion.
    fn broadcasted(&self, y: Operand<UPat>, reverse: bool) -> (UPat, UPat) {
        let y = self.ufix(y);
        if reverse {
            (y, self.clone())
        } else {
            (self.clone(), y)
        }
    }
    fn const_like(&self, _b: Const) -> UPat {
        panic!("NotImplementedError: UPat has no const_like")
    }
    /// `UPat.__floordiv__`: a DIV pattern.
    fn floordiv(&self, x: impl Into<Operand<UPat>>) -> UPat {
        self.binop(Ops::DIV, x.into(), false)
    }
    fn floordiv_rev(&self, x: impl Into<Operand<UPat>>) -> UPat {
        self.binop(Ops::DIV, x.into(), true)
    }
    /// `UPat.mod`: a MOD pattern.
    fn mod_r(&self, x: Operand<UPat>, reverse: bool) -> UPat {
        self.binop(Ops::MOD, x, reverse)
    }
}

impl From<UPat> for Operand<UPat> {
    fn from(p: UPat) -> Self {
        Operand::T(p)
    }
}

/// A float arg is stored as a `ConstFloat`; other args as given.
fn norm_arg(a: Arg) -> Arg {
    a
}

struct Parts {
    op: Option<Vec<Ops>>,
    dtype: Option<Vec<DType>>,
    src: PSrc,
    arg: Option<Arg>,
    name: Option<&'static str>,
    allow_any_len: bool,
    custom_early_reject: Option<OpSet>,
    is_any: bool,
}

impl Parts {
    fn of(u: &UPat) -> Parts {
        let p = &*u.0;
        Parts {
            op: p.op.clone(),
            dtype: p.match_dtype.clone(),
            src: match &p.src {
                USrc::None => PSrc::None,
                USrc::Tuple(v) => PSrc::Tuple(v.clone()),
                USrc::Perms(v, _) => PSrc::List(v.clone()),
                USrc::Repeat(r) => PSrc::Repeat(r.clone()),
            },
            arg: p.arg.clone(),
            name: p.name,
            allow_any_len: p.allow_any_len,
            custom_early_reject: p.custom_early_reject,
            is_any: p.is_any,
        }
    }
}

/// `itertools.permutations` order.
fn permutations<T: Clone>(v: &[T]) -> Vec<Vec<T>> {
    let n = v.len();
    let mut out = vec![];
    let mut idx: Vec<usize> = (0..n).collect();
    let mut cycles: Vec<usize> = (1..=n).rev().collect();
    out.push(idx.iter().map(|&i| v[i].clone()).collect());
    if n == 0 {
        return out;
    }
    'outer: loop {
        for i in (0..n).rev() {
            cycles[i] -= 1;
            if cycles[i] == 0 {
                let x = idx.remove(i);
                idx.push(x);
                cycles[i] = n - i;
            } else {
                let j = cycles[i];
                idx.swap(i, n - j);
                out.push(idx.iter().map(|&i| v[i].clone()).collect());
                continue 'outer;
            }
        }
        return out;
    }
}

// ---------------------------------------------------------------------------------------------
// PatternMatcher

struct Entry {
    pat: UPat,
    fxn: RewriteFn,
    early_reject: OpSet,
}

/// `PatternMatcher`.
#[derive(Clone)]
pub struct PatternMatcher {
    patterns: Rc<Vec<(UPat, RewriteFn)>>,
    pdict: Rc<Vec<Vec<Rc<Entry>>>>,
}

/// One rule: a pattern and its rewrite.
#[track_caller]
pub fn rule<R: Into<RW>>(
    pat: UPat,
    f: impl Fn(&Captures, &mut dyn Any) -> R + 'static,
) -> (UPat, RewriteFn) {
    #[cfg(test)]
    register_rule(&pat, std::panic::Location::caller());
    (
        pat,
        Rc::new(move |c: &Captures, ctx: &mut dyn Any| f(c, ctx).into()),
    )
}

impl PatternMatcher {
    pub fn new(patterns: Vec<(UPat, RewriteFn)>) -> PatternMatcher {
        let mut pdict: Vec<Vec<Rc<Entry>>> = (0..=Ops::ALL.len()).map(|_| vec![]).collect();
        for (p, fxn) in &patterns {
            let ops = p.0.op.as_ref().expect("PatternMatcher patterns need an op");
            let e = Rc::new(Entry {
                pat: p.clone(),
                fxn: fxn.clone(),
                early_reject: p.0.early_reject,
            });
            for o in ops {
                pdict[o.value() as usize].push(e.clone());
            }
        }
        PatternMatcher {
            patterns: Rc::new(patterns),
            pdict: Rc::new(pdict),
        }
    }
    pub fn patterns(&self) -> &[(UPat, RewriteFn)] {
        &self.patterns
    }
    /// `pm + more`
    pub fn plus(&self, more: &PatternMatcher) -> PatternMatcher {
        let mut v = self.patterns.to_vec();
        v.extend(more.patterns.iter().cloned());
        PatternMatcher::new(v)
    }
    /// `rewrite(uop, ctx)`: the first pattern whose function returns something other than
    /// `uop` itself wins.
    pub fn rewrite(&self, uop: &UOp, ctx: &mut dyn Any) -> RW {
        let pats = &self.pdict[uop.op().value() as usize];
        if pats.is_empty() {
            return RW::No;
        }
        let ler = uop.src_ops();
        for e in pats {
            if e.early_reject.minus(ler) != OpSet::of(&[]) {
                continue;
            }
            for m in e.pat.match_(uop, Captures::default()) {
                match (e.fxn)(&m, ctx) {
                    RW::No => continue,
                    RW::Yes(r) => {
                        if r != *uop {
                            #[cfg(test)]
                            record_hit(&e.pat);
                            return RW::Yes(r);
                        }
                        break;
                    }
                    RW::Gate => {
                        #[cfg(test)]
                        record_hit(&e.pat);
                        return RW::Gate;
                    }
                }
            }
        }
        RW::No
    }
    pub fn rewrite_opt(&self, uop: &UOp, ctx: &mut dyn Any) -> Option<UOp> {
        match self.rewrite(uop, ctx) {
            RW::Yes(u) => Some(u),
            RW::No => None,
            RW::Gate => panic!("BottomUpGate raised outside a bottom up rewrite"),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only: how often each pattern rewrote, keyed on the pattern's node (which `plus` keeps).
    static HITS: std::cell::RefCell<HashMap<usize, usize>> = std::cell::RefCell::new(HashMap::new());
}
#[cfg(test)]
fn record_hit(p: &UPat) {
    let ptr = Rc::as_ptr(&p.0) as usize;
    HITS.with(|h| *h.borrow_mut().entry(ptr).or_default() += 1);
    RULE_LOCS.with(|l| {
        if let Some(loc) = l.borrow().get(&ptr) {
            LOC_HITS.with(|h| *h.borrow_mut().entry(*loc).or_default() += 1);
        }
    });
}
#[cfg(test)]
thread_local! {
    /// Test-only: where each rule was written (`rule`, `srule`), keyed on its pattern's node.
    static RULE_LOCS: std::cell::RefCell<HashMap<usize, (&'static str, u32)>> = std::cell::RefCell::new(HashMap::new());
    /// Test-only: how often the rules written at each place rewrote. Every registered place is a key.
    static LOC_HITS: std::cell::RefCell<HashMap<(&'static str, u32), usize>> = std::cell::RefCell::new(HashMap::new());
}
#[cfg(test)]
fn register_rule(p: &UPat, loc: &'static std::panic::Location<'static>) {
    let key = (loc.file(), loc.line());
    RULE_LOCS.with(|l| l.borrow_mut().insert(Rc::as_ptr(&p.0) as usize, key));
    LOC_HITS.with(|h| {
        h.borrow_mut().entry(key).or_default();
    });
}
/// Test-only: every place a rule was written in a matcher built so far, with how often its rules rewrote.
#[cfg(test)]
pub(crate) fn rule_coverage() -> HashMap<(&'static str, u32), usize> {
    LOC_HITS.with(|h| h.borrow().clone())
}
/// Test-only: forget the hit counts.
#[cfg(test)]
pub(crate) fn reset_hits() {
    HITS.with(|h| h.borrow_mut().clear());
}
/// Test-only: how often this pattern rewrote since the last reset.
#[cfg(test)]
pub(crate) fn hits(p: &UPat) -> usize {
    HITS.with(|h| {
        h.borrow()
            .get(&(Rc::as_ptr(&p.0) as usize))
            .copied()
            .unwrap_or(0)
    })
}

/// A `PatternMatcher` whose rules return strings (the renderers' `string_rewrite`, `uop/render.py`).
/// `rewrite` tries the rules in order and returns the first string a match gives.
pub struct StrMatcher<C> {
    pats: Vec<StrRule<C>>,
}

/// A string rule: `(UPat, fxn)`.
pub type StrRule<C> = (UPat, Rc<dyn Fn(&Captures, &C) -> Option<String>>);

impl<C> Clone for StrMatcher<C> {
    fn clone(&self) -> Self {
        StrMatcher {
            pats: self.pats.clone(),
        }
    }
}

impl<C> StrMatcher<C> {
    pub fn new(pats: Vec<StrRule<C>>) -> Self {
        StrMatcher { pats }
    }
    /// `self + other`
    pub fn plus(&self, o: &StrMatcher<C>) -> StrMatcher<C> {
        StrMatcher {
            pats: self.pats.iter().chain(o.pats.iter()).cloned().collect(),
        }
    }
    pub fn rewrite(&self, uop: &UOp, ctx: &C) -> Option<String> {
        for (p, f) in &self.pats {
            for m in p.match_(uop, Captures::default()) {
                if let Some(s) = f(&m, ctx) {
                    #[cfg(test)]
                    record_hit(p);
                    return Some(s);
                }
            }
        }
        None
    }
}

/// A string rule: `(UPat, fxn)`.
#[track_caller]
pub fn srule<C, F: Fn(&Captures, &C) -> Option<String> + 'static>(p: UPat, f: F) -> StrRule<C> {
    #[cfg(test)]
    register_rule(&p, std::panic::Location::caller());
    (p, Rc::new(f))
}

impl std::ops::Add for &PatternMatcher {
    type Output = PatternMatcher;
    fn add(self, o: &PatternMatcher) -> PatternMatcher {
        self.plus(o)
    }
}

// ---------------------------------------------------------------------------------------------
// graph_rewrite

struct RewriteContext<'a> {
    pm: Option<&'a PatternMatcher>,
    bpm: Option<&'a PatternMatcher>,
    bpm_cache: HashMap<UOp, Result<Option<UOp>, ()>>,
    ctx: &'a mut dyn Any,
    replace: HashMap<UOp, UOp>,
    enter_calls: bool,
}

impl RewriteContext<'_> {
    fn pm_rewrite(&mut self, x: &UOp) -> Option<UOp> {
        self.pm.unwrap().rewrite_opt(x, self.ctx)
    }
    /// `Err(())` is a raised BottomUpGate, which is not cached.
    fn cached_bpm_rewrite(&mut self, x: &UOp) -> Result<Option<UOp>, ()> {
        if let Some(r) = self.bpm_cache.get(x) {
            return r.clone();
        }
        let ret = match self.bpm.unwrap().rewrite(x, self.ctx) {
            RW::No => Ok(None),
            RW::Yes(u) => Ok(Some(u)),
            RW::Gate => return Err(()),
        };
        self.bpm_cache.insert(x.clone(), ret.clone());
        ret
    }

    fn body_skip(&self, n: &UOp) -> usize {
        usize::from(n.op() == Ops::CALL && !self.enter_calls)
    }

    /// MLIR-style walk: one pass, no re-traversal into rewritten subtrees.
    fn walk_rewrite(&mut self, root: &UOp) -> UOp {
        let mut stack: Vec<(UOp, bool)> = vec![(root.clone(), false)];
        while let Some((n, processed)) = stack.pop() {
            if self.replace.contains_key(&n) {
                continue;
            }
            if !processed {
                if self.bpm.is_some() {
                    match self.cached_bpm_rewrite(&n) {
                        Ok(Some(r)) => {
                            self.replace.insert(n, r);
                            continue;
                        }
                        Ok(None) => {}
                        Err(()) => panic!("BottomUpGate in walk_rewrite"),
                    }
                }
                stack.push((n.clone(), true));
                let skip = self.body_skip(&n);
                for x in n.src()[skip..].iter().rev() {
                    if !self.replace.contains_key(x) {
                        stack.push((x.clone(), false));
                    }
                }
            } else {
                let skip = self.body_skip(&n);
                let mut new_src: Vec<UOp> = n.src()[..skip].to_vec();
                new_src.extend(
                    n.src()[skip..]
                        .iter()
                        .map(|x| self.replace.get(x).unwrap_or(x).clone()),
                );
                let mut new_n = if new_src.as_slice() != n.src() {
                    UOp::new(n.op(), new_src, n.arg().clone())
                } else {
                    n.clone()
                };
                if self.pm.is_some()
                    && let Some(r) = self.pm_rewrite(&new_n)
                {
                    new_n = r;
                }
                self.replace.insert(n, new_n);
            }
        }
        self.replace.get(root).unwrap_or(root).clone()
    }

    fn unified_rewrite(&mut self, root: &UOp) -> UOp {
        let mut stack: Vec<(UOp, u8, UOp)> = vec![(root.clone(), 0, root.clone())];
        let mut on_stack: HashSet<UOp> = HashSet::from([root.clone()]);
        let mut waitlist: HashMap<UOp, Vec<(UOp, u8, UOp)>> = HashMap::new();
        let limit = REWRITE_STACK_LIMIT.value() as usize;
        while let Some((n, stage, new_n)) = stack.pop() {
            if stack.len() + 1 > limit {
                panic!("RuntimeError: infinite loop in graph_rewrite (stack too big)");
            }
            if self.replace.contains_key(&n) {
                continue;
            }
            match stage {
                0 => {
                    let mut new_n = new_n;
                    if self.bpm.is_some() {
                        // apply the bottom up rules to a fixed point
                        let mut test_n = Some(n.clone());
                        let mut seen: HashSet<UOp> = HashSet::new();
                        let mut gated = false;
                        while let Some(t) = test_n {
                            if !seen.insert(t.clone()) {
                                panic!("RuntimeError: infinite loop in fixed_point_rewrite");
                            }
                            match self.cached_bpm_rewrite(&t) {
                                Ok(next) => {
                                    new_n = t;
                                    test_n = next;
                                }
                                Err(()) => {
                                    // a gate: this node is done and its srcs are not visited
                                    self.replace.insert(n.clone(), t);
                                    gated = true;
                                    break;
                                }
                            }
                        }
                        if gated {
                            if let Some(w) = waitlist.remove(&n) {
                                stack.extend(w);
                            }
                            continue;
                        }
                    }
                    stack.push((n.clone(), 1, new_n.clone()));
                    // CALL bodies are not part of the rewrite unless enter_calls
                    let skip = self.body_skip(&new_n);
                    for x in new_n.src()[skip..].iter().rev() {
                        if on_stack.contains(x) {
                            continue;
                        }
                        stack.push((x.clone(), 0, x.clone()));
                        on_stack.insert(x.clone());
                    }
                }
                1 => {
                    let skip = self.body_skip(&new_n);
                    let mut tmp: Vec<UOp> = new_n.src()[..skip].to_vec();
                    let mut waiting = false;
                    for x in &new_n.src()[skip..] {
                        match self.replace.get(x) {
                            Some(rx) => tmp.push(rx.clone()),
                            None => {
                                waitlist.entry(x.clone()).or_default().push((
                                    n.clone(),
                                    1,
                                    new_n.clone(),
                                ));
                                waiting = true;
                                break;
                            }
                        }
                    }
                    if waiting {
                        continue;
                    }
                    let new_src_n = if tmp.as_slice() == new_n.src() {
                        match if self.pm.is_none() {
                            None
                        } else {
                            self.pm_rewrite(&new_n)
                        } {
                            None => {
                                self.replace.insert(n.clone(), new_n);
                                if let Some(w) = waitlist.remove(&n) {
                                    stack.extend(w);
                                }
                                continue;
                            }
                            Some(r) => r,
                        }
                    } else {
                        UOp::new(new_n.op(), tmp, new_n.arg().clone())
                    };
                    stack.push((n, 2, new_src_n.clone()));
                    stack.push((new_src_n.clone(), 0, new_src_n));
                }
                _ => match self.replace.get(&new_n).cloned() {
                    None => waitlist
                        .entry(new_n.clone())
                        .or_default()
                        .push((n, 2, new_n)),
                    Some(r) => {
                        self.replace.insert(n.clone(), r);
                        if let Some(w) = waitlist.remove(&n) {
                            stack.extend(w);
                        }
                    }
                },
            }
        }
        match self.replace.get(root) {
            Some(r) => r.clone(),
            None => panic!(
                "RuntimeError: graph_rewrite stalled: unresolved rewrite dependencies (possible cycle). \
                 A replacement may depend on the node being rewritten."
            ),
        }
    }
}

/// `graph_rewrite(sink, pm, ctx, bottom_up, name, bpm, walk, enter_calls)`.
pub struct Rewrite<'a> {
    pub pm: &'a PatternMatcher,
    pub bottom_up: bool,
    pub bpm: Option<&'a PatternMatcher>,
    pub walk: bool,
    pub enter_calls: bool,
    pub name: Option<&'a str>,
}

impl<'a> Rewrite<'a> {
    pub fn new(pm: &'a PatternMatcher) -> Self {
        Rewrite {
            pm,
            bottom_up: false,
            bpm: None,
            walk: false,
            enter_calls: false,
            name: None,
        }
    }
    pub fn bottom_up(mut self) -> Self {
        self.bottom_up = true;
        self
    }
    pub fn bpm(mut self, bpm: &'a PatternMatcher) -> Self {
        self.bpm = Some(bpm);
        self
    }
    pub fn walk(mut self) -> Self {
        self.walk = true;
        self
    }
    pub fn enter_calls(mut self) -> Self {
        self.enter_calls = true;
        self
    }
    pub fn name(mut self, name: &'a str) -> Self {
        self.name = Some(name);
        self
    }
    pub fn run(&self, sink: &UOp, ctx: &mut dyn Any) -> UOp {
        let mut rc = RewriteContext {
            pm: if self.bottom_up { None } else { Some(self.pm) },
            bpm: if self.bottom_up {
                Some(self.pm)
            } else {
                self.bpm
            },
            bpm_cache: HashMap::new(),
            ctx,
            replace: HashMap::new(),
            enter_calls: self.enter_calls,
        };
        if self.walk {
            rc.walk_rewrite(sink)
        } else {
            rc.unified_rewrite(sink)
        }
    }
}

/// `graph_rewrite(sink, pm, ctx, bottom_up, name)` for the common cases.
pub fn graph_rewrite(
    sink: &UOp,
    pm: &PatternMatcher,
    ctx: Option<&mut dyn Any>,
    bottom_up: bool,
    name: Option<&str>,
) -> UOp {
    let mut unit = ();
    let ctx: &mut dyn Any = match ctx {
        Some(c) => c,
        None => &mut unit,
    };
    let mut r = Rewrite::new(pm);
    r.bottom_up = bottom_up;
    r.name = name;
    r.run(sink, ctx)
}

thread_local! {
    static SUBSTITUTE: PatternMatcher = PatternMatcher::new(vec![rule(UPat::ops(&Ops::ALL).named("x"), |m, ctx| {
        ctx.downcast_ref::<HashMap<UOp, UOp>>().unwrap().get(&m["x"]).cloned()
    })]);
}

/// `_substitute`: replace the keys of `dvars` with their values, bottom up.
pub fn substitute(u: &UOp, mut dvars: HashMap<UOp, UOp>, name: Option<&str>, walk: bool) -> UOp {
    SUBSTITUTE.with(|pm| {
        let mut r = Rewrite::new(pm).bottom_up();
        r.walk = walk;
        r.name = name;
        r.run(u, &mut dvars)
    })
}

/// The `_substitute` matcher.
pub fn substitute_pm() -> PatternMatcher {
    SUBSTITUTE.with(|pm| pm.clone())
}

/// `substitute(dvars, extra_pm=...)`: the rewrite with `pm`, which the caller built once as
/// `extra_pm + _substitute` (tinygrad caches `PatternMatcher.__add__`).
pub fn substitute_using(
    u: &UOp,
    dvars: &HashMap<UOp, UOp>,
    pm: &PatternMatcher,
    name: Option<&str>,
    walk: bool,
) -> UOp {
    let mut dvars: HashMap<UOp, UOp> = dvars
        .iter()
        .filter(|(k, v)| k != v)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    if dvars.is_empty() {
        return u.clone();
    }
    let mut r = Rewrite::new(pm).bottom_up();
    r.walk = walk;
    r.name = name;
    r.run(u, &mut dvars)
}

/// `pm_flatten_linear`: inline a LINEAR nested in a LINEAR.
pub fn pm_flatten_linear() -> PatternMatcher {
    PatternMatcher::new(vec![rule(
        UPat::new(Ops::LINEAR)
            .early_reject(OpSet::of(&[Ops::LINEAR]))
            .named("lin"),
        |m, _| {
            let lin = &m["lin"];
            let src: Vec<UOp> = lin
                .src()
                .iter()
                .flat_map(|c| {
                    if c.op() == Ops::LINEAR {
                        c.src().to_vec()
                    } else {
                        vec![c.clone()]
                    }
                })
                .collect();
            lin.with_src(src)
        },
    )])
}

/// `pm_drop_after`
pub fn pm_drop_after() -> PatternMatcher {
    PatternMatcher::new(vec![rule(UPat::new(Ops::AFTER).named("a"), |m, _| {
        m["a"].src()[0].clone()
    })])
}

/// `resolve_returned_after`
pub fn resolve_returned_after(r: &UOp, t: &UOp) -> Option<UOp> {
    let stores: Vec<&UOp> = t
        .src()
        .iter()
        .filter(|st| st.op() == Ops::STORE && st.src()[0].unsharded_base() == r.unsharded_base())
        .collect();
    if stores.len() != 1 {
        return None;
    }
    if matches!(r.unsharded_base().op(), Ops::PARAM | Ops::EXTERN) {
        Some(r.after(&[stores[0].clone()]))
    } else {
        Some(stores[0].src()[1].clone())
    }
}

/// `gate_kernel_sink`
pub fn gate_kernel_sink(x: &UOp) -> bool {
    if x.op() == Ops::LINEAR {
        return false;
    }
    !(x.op() == Ops::SINK && matches!(x.arg(), Arg::Kernel(_)))
}

crate::tiny_math_ops!(UPat);

/// `GroupOp` sets as op lists, for building UPats.
pub fn ops_of(s: OpSet) -> Vec<Ops> {
    s.iter().collect()
}

#[allow(dead_code)]
fn _uses(_: &dyn Fn() -> OpSet) -> OpSet {
    group::ALU
}

#[cfg(test)]
mod tests {
    use super::super::super::dtype::Const;
    use super::*;

    #[test]
    fn permutations_follow_itertools() {
        let p = permutations(&[1, 2, 3]);
        assert_eq!(
            p,
            vec![
                vec![1, 2, 3],
                vec![1, 3, 2],
                vec![2, 1, 3],
                vec![2, 3, 1],
                vec![3, 1, 2],
                vec![3, 2, 1]
            ]
        );
    }

    #[test]
    fn match_and_rewrite() {
        let x = UOp::variable("x", Const::Int(0), Const::Int(10), DType::WeakInt);
        let zero = UOp::konst_int(0);
        let sum = UOp::new(Ops::ADD, vec![zero.clone(), x.clone()], Arg::None);
        // x+0 -> x, either order
        let pm = PatternMatcher::new(vec![rule(
            UPat::new(Ops::ADD).src_list(vec![UPat::var("x"), UPat::konst(Const::Int(0), None)]),
            |m, _| m["x"].clone(),
        )]);
        assert_eq!(graph_rewrite(&sum, &pm, None, false, None), x);
        let nested = UOp::new(Ops::MUL, vec![sum.clone(), sum.clone()], Arg::None);
        let out = graph_rewrite(&nested, &pm, None, false, None);
        assert_eq!(
            out,
            UOp::new(Ops::MUL, vec![x.clone(), x.clone()], Arg::None)
        );
        // a named capture must bind the same node everywhere
        // a tuple src is strict about the number of srcs unless allow_any_len
        let two = UPat::new(Ops::STACK).src(vec![UPat::var("a"), UPat::var("b")]);
        let s3 = UOp::stack(vec![x.clone(), x.clone(), x.clone()]);
        let s2 = UOp::stack(vec![x.clone(), x.clone()]);
        assert!(two.match_(&s3, Captures::default()).is_empty());
        assert_eq!(two.match_(&s2, Captures::default()).len(), 1);
        assert_eq!(
            two.allow_any_len().match_(&s3, Captures::default()).len(),
            1
        );
        let same = UPat::new(Ops::MUL).src(vec![UPat::var("a"), UPat::var("a")]);
        assert_eq!(same.match_(&out, Captures::default()).len(), 1);
        let diff = UOp::new(Ops::MUL, vec![x.clone(), zero.clone()], Arg::None);
        assert!(same.match_(&diff, Captures::default()).is_empty());
        // substitute
        let y = UOp::variable("y", Const::Int(0), Const::Int(10), DType::WeakInt);
        let sub = out.substitute(&HashMap::from([(x.clone(), y.clone())]), None, false);
        assert_eq!(
            sub,
            UOp::new(Ops::MUL, vec![y.clone(), y.clone()], Arg::None)
        );
    }
}
