//! Port of `tinygrad/uop/ops.py` at tinygrad `cdabdcba`: `UOp`, its args and properties.
//!
//! The pattern matcher and graph rewrite engine from the second half of `ops.py` are in
//! [`super::pattern`].
//!
//! Python's dynamic `arg` becomes [`Arg`]; a `sint` (`int|UOp`) becomes [`Sint`]. UOps are
//! hash-consed exactly as `UOpMetaClass` does: `(op, src, arg)` maps to one live node, and
//! equality and hashing are by identity. Python exceptions become panics, except where
//! tinygrad catches them (those call sites use `Result`).
//!
//! Not yet ported from this file: the multi-device helpers (`unshard`, `shard`, `axis`,
//! `copy_to_device`, ...), buffer views (`contiguous_view`, `buffer`, `realized`), `_frompy`,
//! `clone`, `call_with_outputs`, `custom_kernel`, `uopfunc`, `ProgramInfo::from_sink`,
//! `_sym_fxn`/`sym_infer`, `render` and the tracing hooks.

use std::any::Any;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::rc::{Rc, Weak};

use super::super::dtype::{
    AddrSpace, Const, DType, dtypes, least_upper_dtype, least_upper_float, py_float_repr,
    strong_dtype, truncate,
};
use super::super::helpers::{self, cdiv, cmod, floordiv, floormod};
use super::super::mixin::Operand;
use super::super::mixin::dtype::DTypeMixin;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::super::mixin::movement::MovementMixin;
use super::{OpSet, Ops, group};

// ---------------------------------------------------------------------------------------------
// args

/// `AxisType`: range nesting order sorts by axis type, then axis id.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[allow(non_camel_case_types)]
pub enum AxisType {
    DEVICE = 1,
    GLOBAL,
    LOCAL,
    WARP,
    WEAK,
    LOOP,
    UPCAST,
    PLACEHOLDER,
}

impl AxisType {
    pub fn letter(self) -> &'static str {
        match self {
            AxisType::DEVICE => "d",
            AxisType::GLOBAL => "g",
            AxisType::LOCAL => "l",
            AxisType::WARP => "w",
            AxisType::WEAK | AxisType::LOOP => "L",
            AxisType::UPCAST => "u",
            AxisType::PLACEHOLDER => "p",
        }
    }
    pub fn color(self) -> &'static str {
        match self {
            AxisType::DEVICE => "green",
            AxisType::GLOBAL => "blue",
            AxisType::LOCAL => "cyan",
            AxisType::WARP => "CYAN",
            AxisType::WEAK | AxisType::LOOP => "red",
            AxisType::UPCAST => "yellow",
            AxisType::PLACEHOLDER => "white",
        }
    }
}

/// A device name or a tuple of them (multi-device).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Device {
    One(Rc<str>),
    Multi(Rc<[Rc<str>]>),
}

impl Device {
    pub fn one(s: &str) -> Device {
        Device::One(s.into())
    }
    pub fn as_tuple(&self) -> Vec<Rc<str>> {
        match self {
            Device::One(s) => vec![s.clone()],
            Device::Multi(v) => v.to_vec(),
        }
    }
    pub fn repr(&self) -> String {
        match self {
            Device::One(s) => py_str_repr(s),
            Device::Multi(v) => py_tuple_repr(v.iter().map(|s| py_str_repr(s))),
        }
    }
}

/// Storage handed to a realized `BUFFER`. `tinygrad.device.Buffer` implements it once ported;
/// identity is its equality, as for the Python object.
pub trait BufferRef: Any + fmt::Debug {
    fn nbytes(&self) -> usize;
    fn as_any(&self) -> &dyn Any;
}

#[derive(Clone, Debug)]
pub struct BufferHandle(pub Rc<dyn BufferRef>);
impl PartialEq for BufferHandle {
    fn eq(&self, o: &Self) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
}
impl Eq for BufferHandle {}
impl Hash for BufferHandle {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (Rc::as_ptr(&self.0) as *const () as usize).hash(h)
    }
}

/// `ParamArg`: the arg of PARAM, REFPARAM, BUFFER, ALLOC and EXTERN.
#[derive(Clone, Debug)]
pub struct ParamArg {
    pub slot: i128,
    pub dtype: DType,
    pub vmin_vmax: Option<(Const, Const)>,
    pub name: Option<Rc<str>>,
    pub addrspace: AddrSpace,
    pub device: Option<Device>,
    pub volatile: bool,
    /// (h, w) if this is an image2d buffer
    pub image: Option<(i128, i128)>,
    pub buffer: Option<BufferHandle>,
    pub bind_on_realize: bool,
    /// the bound value of a Variable; None means unbound
    pub val: Option<Const>,
    /// the memory the linker gives an ALLOC (`BufferSpec`, an opaque arg until device.py is ported)
    pub spec: Option<Arg>,
}

fn opt_const_eq(a: Option<Const>, b: Option<Const>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.strict_eq(y),
        (None, None) => true,
        _ => false,
    }
}

impl PartialEq for ParamArg {
    /// Field equality with the bounds and value compared by Python type and value, as hashed.
    fn eq(&self, o: &Self) -> bool {
        self.slot == o.slot
            && self.dtype == o.dtype
            && match (self.vmin_vmax, o.vmin_vmax) {
                (Some((a, b)), Some((c, d))) => a.strict_eq(c) && b.strict_eq(d),
                (None, None) => true,
                _ => false,
            }
            && self.name == o.name
            && self.addrspace == o.addrspace
            && self.device == o.device
            && self.volatile == o.volatile
            && self.image == o.image
            && self.buffer == o.buffer
            && self.bind_on_realize == o.bind_on_realize
            && opt_const_eq(self.val, o.val)
            && self.spec == o.spec
    }
}
impl Eq for ParamArg {}
impl Hash for ParamArg {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (
            self.slot,
            self.dtype,
            self.vmin_vmax,
            &self.name,
            self.addrspace,
            &self.device,
        )
            .hash(h);
        (
            self.volatile,
            self.image,
            &self.buffer,
            self.bind_on_realize,
            self.val,
            &self.spec,
        )
            .hash(h);
    }
}

impl ParamArg {
    pub fn new(slot: i128, dtype: DType) -> ParamArg {
        ParamArg {
            slot,
            dtype,
            vmin_vmax: None,
            name: None,
            addrspace: AddrSpace::Global,
            device: None,
            volatile: false,
            image: None,
            buffer: None,
            bind_on_realize: false,
            val: None,
            spec: None,
        }
    }
    pub fn repr(&self) -> String {
        let mut args = vec![self.slot.to_string(), self.dtype.to_string()];
        if let Some((a, b)) = self.vmin_vmax {
            // the bounds are the Python values as given: a float is a plain float here
            args.push(format!("vmin_vmax=({a}, {b})"));
        }
        if let Some(n) = &self.name {
            args.push(format!("name={}", py_str_repr(n)));
        }
        if self.addrspace != AddrSpace::Global {
            args.push(format!("addrspace={}", addrspace_repr(self.addrspace)));
        }
        if let Some(d) = &self.device {
            args.push(format!("device={}", d.repr()));
        }
        if self.volatile {
            args.push("volatile=True".into());
        }
        if let Some((h, w)) = self.image {
            args.push(format!("image=({h}, {w})"));
        }
        if self.bind_on_realize {
            args.push("bind_on_realize=True".into());
        }
        if let Some(v) = self.val {
            args.push(format!("val={}", const_repr(v)));
        }
        if let Some(s) = &self.spec {
            args.push(format!("spec={}", s.repr()));
        }
        if let Some(b) = &self.buffer {
            let dev = self
                .device
                .as_ref()
                .map(|d| d.repr())
                .unwrap_or_else(|| "None".into());
            args.push(format!(
                "buffer=UOp.new_buffer({dev}, {}, {}, {}).buffer",
                b.0.nbytes() / self.dtype.itemsize().max(1),
                self.dtype,
                self.slot
            ));
        }
        format!("ParamArg({})", args.join(", "))
    }
}

/// `KernelInfo`: the arg of a kernel's SINK.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct KernelInfo {
    pub name: Rc<str>,
    pub applied_opts: Rc<[Arg]>,
    pub opts_to_apply: Option<Rc<[Arg]>>,
    pub estimates: Option<Arg>,
    pub beam: i64,
    pub optimized: bool,
    pub kernel: bool,
}

impl Default for KernelInfo {
    fn default() -> Self {
        KernelInfo {
            name: "test".into(),
            applied_opts: Rc::new([]),
            opts_to_apply: None,
            estimates: None,
            beam: 0,
            optimized: false,
            kernel: true,
        }
    }
}

impl KernelInfo {
    pub fn function_name(&self) -> String {
        helpers::to_function_name(&self.name)
    }
    pub fn repr(&self) -> String {
        format!(
            "KernelInfo(name={}, applied_opts={}, opts_to_apply={}, estimates={}, beam={}, optimized={}, kernel={})",
            py_str_repr(&self.name),
            py_tuple_repr(self.applied_opts.iter().map(Arg::repr)),
            self.opts_to_apply
                .as_ref()
                .map(|o| py_tuple_repr(o.iter().map(Arg::repr)))
                .unwrap_or_else(|| "None".into()),
            self.estimates
                .as_ref()
                .map(Arg::repr)
                .unwrap_or_else(|| "None".into()),
            self.beam,
            py_bool(self.optimized),
            py_bool(self.kernel)
        )
    }
}

/// `ProgramInfo`: the launch dims, params and buffer slots of a PROGRAM.
#[derive(Clone)]
pub struct ProgramInfo {
    pub global_size: Vec<Sint>,
    pub local_size: Vec<Sint>,
    pub params: Vec<UOp>,
    pub globals: Vec<i128>,
    pub outs: Vec<i128>,
    pub ins: Vec<i128>,
    pub target: helpers::Target,
}

impl ProgramInfo {
    /// `ProgramInfo.from_sink(sink, target)`
    pub fn from_sink(sink: &UOp, target: &helpers::Target) -> ProgramInfo {
        let mut params: Vec<UOp> = vec![];
        let mut globals: Vec<i128> = vec![];
        let mut outs: Vec<i128> = vec![];
        let mut ins: Vec<i128> = vec![];
        let mut global_size = vec![Sint::Int(1); 3];
        let mut local_size = vec![Sint::Int(1); 3];
        for u in sink.toposort() {
            if u.op() == Ops::PARAM {
                params.push(u.clone());
                if u.addrspace() != Some(AddrSpace::Alu) {
                    globals.push(u.arg().as_param().slot);
                }
            }
            if matches!(u.op(), Ops::STORE | Ops::LOAD) {
                let s0 = &u.src()[0];
                let idx = if matches!(s0.op(), Ops::INDEX | Ops::SHRINK) {
                    Some(s0.clone())
                } else if s0.op() == Ops::CAST && s0.src()[0].op() == Ops::INDEX {
                    Some(s0.src()[0].clone())
                } else {
                    None
                };
                if let Some(idx) = idx {
                    let buf = idx.src()[0].buf_uop();
                    if buf.op() == Ops::PARAM {
                        (if u.op() == Ops::STORE {
                            &mut outs
                        } else {
                            &mut ins
                        })
                        .push(buf.arg().as_param().slot);
                    }
                }
            }
            if u.op() == Ops::SPECIAL {
                let a = u.arg().as_str();
                let d: usize = a[a.len() - 1..].parse().expect("a SPECIAL dim");
                (if a.starts_with('l') {
                    &mut local_size
                } else {
                    &mut global_size
                })[d] = u.src()[0].ssimplify();
            }
        }
        // if neither is inferred, default to all buffers
        if outs.is_empty() && ins.is_empty() {
            outs = globals.clone();
            ins = globals.clone();
        }
        let sorted = |v: Vec<i128>| {
            let mut v = helpers::dedup(v);
            v.sort();
            v
        };
        params.sort_by_key(|p| p.arg().as_param().slot);
        ProgramInfo {
            global_size,
            local_size,
            params,
            globals: sorted(globals),
            outs: sorted(outs),
            ins: sorted(ins),
            target: target.clone(),
        }
    }
}

impl ArgObj for ProgramInfo {
    fn repr(&self) -> String {
        let sints = |v: &[Sint]| py_tuple_repr(v.iter().map(Sint::repr));
        let ints = |v: &[i128]| py_tuple_repr(v.iter().map(|i| i.to_string()));
        format!(
            "ProgramInfo(global_size={}, local_size={}, params={}, globals={}, outs={}, ins={}, target={})",
            sints(&self.global_size),
            sints(&self.local_size),
            py_tuple_repr(self.params.iter().map(super::render::pretty_print)),
            ints(&self.globals),
            ints(&self.outs),
            ints(&self.ins),
            self.target.repr()
        )
    }
    fn eq_obj(&self, o: &dyn ArgObj) -> bool {
        o.as_any().downcast_ref::<ProgramInfo>().is_some_and(|o| {
            o.global_size == self.global_size
                && o.local_size == self.local_size
                && o.params == self.params
                && o.globals == self.globals
                && o.outs == self.outs
                && o.ins == self.ins
                && o.target == self.target
        })
    }
    fn hash_obj(&self, h: &mut dyn Hasher) {
        let mut h = h;
        (&self.globals, &self.outs, &self.ins, self.params.len()).hash(&mut h);
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn type_name(&self) -> &'static str {
        "ProgramInfo"
    }
}

/// `NativeInfo`: native code or a function symbol.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct NativeInfo {
    pub code: Arg,
    pub fmt: bool,
}

/// `CallInfo.grad_fxn`: the gradients of a call's sources from (the gradient of its output, the call).
pub type GradFxn = Rc<dyn Fn(&UOp, &UOp) -> Vec<Option<UOp>>>;

/// `CallInfo`. `grad_fxn` is a Rust closure; it takes part in equality by identity like the
/// Python function object.
#[derive(Clone, Default)]
pub struct CallInfo {
    pub grad_fxn: Option<GradFxn>,
    pub name: Option<Rc<str>>,
    pub precompile: bool,
    pub precompile_backward: bool,
    pub inline: bool,
    pub hcq: Option<Arg>,
}

impl CallInfo {
    fn grad_id(&self) -> Option<usize> {
        self.grad_fxn
            .as_ref()
            .map(|f| Rc::as_ptr(f) as *const () as usize)
    }
    pub fn repr(&self) -> String {
        format!(
            "CallInfo({}, {}, {}, {}, {}, {})",
            self.grad_id()
                .map(|x| x.to_string())
                .unwrap_or_else(|| "None".into()),
            self.name
                .as_ref()
                .map(|n| py_str_repr(n))
                .unwrap_or_else(|| "None".into()),
            py_bool(self.precompile),
            py_bool(self.precompile_backward),
            py_bool(self.inline),
            self.hcq
                .as_ref()
                .map(Arg::repr)
                .unwrap_or_else(|| "None".into())
        )
    }
}
impl PartialEq for CallInfo {
    fn eq(&self, o: &Self) -> bool {
        self.grad_id() == o.grad_id()
            && self.name == o.name
            && self.precompile == o.precompile
            && self.precompile_backward == o.precompile_backward
            && self.inline == o.inline
            && self.hcq == o.hcq
    }
}
impl Eq for CallInfo {}
impl Hash for CallInfo {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (
            self.grad_id(),
            &self.name,
            self.precompile,
            self.precompile_backward,
            self.inline,
            &self.hcq,
        )
            .hash(h)
    }
}
impl fmt::Debug for CallInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

/// An arg type defined by a module not in this file (an `Opt`, `Estimates`, `BufferSpec`, ...).
pub trait ArgObj: Any {
    fn repr(&self) -> String;
    fn eq_obj(&self, o: &dyn ArgObj) -> bool;
    fn hash_obj(&self, h: &mut dyn Hasher);
    fn as_any(&self) -> &dyn Any;
    /// The Python type name, part of the UOp cache key.
    fn type_name(&self) -> &'static str;
}

/// The `arg` of a UOp.
#[derive(Clone)]
pub enum Arg {
    None,
    Const(Const),
    Str(Rc<str>),
    Bytes(Rc<[u8]>),
    DType(DType),
    Ops(Ops),
    Axis(AxisType),
    AddrSpace(AddrSpace),
    Device(Device),
    Tuple(Rc<[Arg]>),
    Param(Rc<ParamArg>),
    Kernel(Rc<KernelInfo>),
    Native(Rc<NativeInfo>),
    Call(Rc<CallInfo>),
    Obj(Rc<dyn ArgObj>),
}

impl Arg {
    pub fn int(i: i128) -> Arg {
        Arg::Const(Const::Int(i))
    }
    pub fn str(s: &str) -> Arg {
        Arg::Str(s.into())
    }
    pub fn tuple(v: impl IntoIterator<Item = Arg>) -> Arg {
        Arg::Tuple(v.into_iter().collect())
    }
    pub fn is_none(&self) -> bool {
        matches!(self, Arg::None)
    }
    /// Python `repr(arg)`.
    pub fn repr(&self) -> String {
        match self {
            Arg::None => "None".into(),
            Arg::Const(c) => const_repr(*c),
            Arg::Str(s) => py_str_repr(s),
            Arg::Bytes(b) => py_bytes_repr(b),
            Arg::DType(d) => d.to_string(),
            Arg::Ops(o) => o.to_string(),
            Arg::Axis(a) => format!("AxisType.{a:?}"),
            Arg::AddrSpace(a) => addrspace_repr(*a),
            Arg::Device(d) => d.repr(),
            Arg::Tuple(t) => py_tuple_repr(t.iter().map(Arg::repr)),
            Arg::Param(p) => p.repr(),
            Arg::Kernel(k) => k.repr(),
            Arg::Native(n) => format!("NativeInfo(code={}, fmt={})", n.code.repr(), py_bool(n.fmt)),
            Arg::Call(c) => c.repr(),
            Arg::Obj(o) => o.repr(),
        }
    }
    /// Python `type(arg).__name__`, for the UOp cache key.
    pub fn py_type(&self) -> &'static str {
        match self {
            Arg::None => "NoneType",
            Arg::Const(c) => c.py_type(),
            Arg::Str(_) => "str",
            Arg::Bytes(_) => "bytes",
            Arg::DType(_) => "DType",
            Arg::Ops(_) => "Ops",
            Arg::Axis(_) => "AxisType",
            Arg::AddrSpace(_) => "AddrSpace",
            Arg::Device(Device::One(_)) => "str",
            Arg::Device(Device::Multi(_)) | Arg::Tuple(_) => "tuple",
            Arg::Param(_) => "ParamArg",
            Arg::Kernel(_) => "KernelInfo",
            Arg::Native(_) => "NativeInfo",
            Arg::Call(_) => "CallInfo",
            Arg::Obj(o) => o.type_name(),
        }
    }
    pub fn as_const(&self) -> Option<Const> {
        if let Arg::Const(c) = self {
            Some(*c)
        } else {
            None
        }
    }
    pub fn as_ops(&self) -> Ops {
        match self {
            Arg::Ops(o) => *o,
            _ => panic!("arg {} is not an Ops", self.repr()),
        }
    }
    /// The object arg of type `T`.
    pub fn as_obj<T: 'static>(&self) -> &T {
        match self {
            Arg::Obj(o) => o.as_any().downcast_ref::<T>().unwrap_or_else(|| {
                panic!(
                    "arg {} is not a {}",
                    self.repr(),
                    std::any::type_name::<T>()
                )
            }),
            _ => panic!("arg {} is not an object", self.repr()),
        }
    }
    pub fn as_call(&self) -> &CallInfo {
        match self {
            Arg::Call(c) => c,
            a => panic!("not a CallInfo: {}", a.repr()),
        }
    }
    pub fn as_kernel(&self) -> &KernelInfo {
        match self {
            Arg::Kernel(k) => k,
            a => panic!("not a KernelInfo: {}", a.repr()),
        }
    }
    pub fn as_native(&self) -> &NativeInfo {
        match self {
            Arg::Native(n) => n,
            a => panic!("not a NativeInfo: {}", a.repr()),
        }
    }
    /// The `BufferizeOpts` of a STAGE.
    pub fn as_bufferize(&self) -> &crate::tiny::codegen::indexing::BufferizeOpts {
        match self {
            Arg::Obj(o) => o
                .as_any()
                .downcast_ref()
                .unwrap_or_else(|| panic!("not a BufferizeOpts: {}", self.repr())),
            _ => panic!("not a BufferizeOpts: {}", self.repr()),
        }
    }
    pub fn as_param(&self) -> &ParamArg {
        match self {
            Arg::Param(p) => p,
            _ => panic!("arg {} is not a ParamArg", self.repr()),
        }
    }
    pub fn as_tuple(&self) -> &[Arg] {
        match self {
            Arg::Tuple(t) => t,
            _ => panic!("arg {} is not a tuple", self.repr()),
        }
    }
    pub fn as_dtype(&self) -> DType {
        match self {
            Arg::DType(d) => *d,
            _ => panic!("arg {} is not a DType", self.repr()),
        }
    }
    pub fn as_int(&self) -> i128 {
        match self {
            Arg::Const(c) => c.as_int(),
            _ => panic!("arg {} is not an int", self.repr()),
        }
    }
    pub fn as_str(&self) -> &str {
        match self {
            Arg::Str(s) => s,
            _ => panic!("arg {} is not a str", self.repr()),
        }
    }
    /// Python `==` between args (`True == 1`, `0.0 == -0.0`), as `UPat.match` compares them.
    pub fn py_eq(&self, o: &Arg) -> bool {
        match (self, o) {
            (Arg::Const(a), Arg::Const(b)) => a.py_eq(*b),
            (Arg::Tuple(a), Arg::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.py_eq(y))
            }
            _ => self == o,
        }
    }
}

impl PartialEq for Arg {
    /// Structural equality: the UOp cache key.
    fn eq(&self, o: &Arg) -> bool {
        match (self, o) {
            (Arg::None, Arg::None) => true,
            (Arg::Const(a), Arg::Const(b)) => a.strict_eq(*b),
            (Arg::Str(a), Arg::Str(b)) => a == b,
            (Arg::Bytes(a), Arg::Bytes(b)) => a == b,
            (Arg::DType(a), Arg::DType(b)) => a == b,
            (Arg::Ops(a), Arg::Ops(b)) => a == b,
            (Arg::Axis(a), Arg::Axis(b)) => a == b,
            (Arg::AddrSpace(a), Arg::AddrSpace(b)) => a == b,
            (Arg::Device(a), Arg::Device(b)) => a == b,
            (Arg::Tuple(a), Arg::Tuple(b)) => a == b,
            (Arg::Param(a), Arg::Param(b)) => a == b,
            (Arg::Kernel(a), Arg::Kernel(b)) => a == b,
            (Arg::Native(a), Arg::Native(b)) => a == b,
            (Arg::Call(a), Arg::Call(b)) => a == b,
            (Arg::Obj(a), Arg::Obj(b)) => a.type_name() == b.type_name() && a.eq_obj(b.as_ref()),
            _ => false,
        }
    }
}
impl Eq for Arg {}
impl Hash for Arg {
    fn hash<H: Hasher>(&self, h: &mut H) {
        std::mem::discriminant(self).hash(h);
        match self {
            Arg::None => {}
            Arg::Const(c) => c.hash(h),
            Arg::Str(s) => s.hash(h),
            Arg::Bytes(b) => b.hash(h),
            Arg::DType(d) => d.hash(h),
            Arg::Ops(o) => o.hash(h),
            Arg::Axis(a) => a.hash(h),
            Arg::AddrSpace(a) => a.hash(h),
            Arg::Device(d) => d.hash(h),
            Arg::Tuple(t) => t.hash(h),
            Arg::Param(p) => p.hash(h),
            Arg::Kernel(k) => k.hash(h),
            Arg::Native(n) => n.hash(h),
            Arg::Call(c) => c.hash(h),
            Arg::Obj(o) => {
                o.type_name().hash(h);
                o.hash_obj(h)
            }
        }
    }
}
impl fmt::Debug for Arg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}
impl From<Const> for Arg {
    fn from(c: Const) -> Arg {
        Arg::Const(c)
    }
}
impl From<DType> for Arg {
    fn from(d: DType) -> Arg {
        Arg::DType(d)
    }
}
impl From<Ops> for Arg {
    fn from(o: Ops) -> Arg {
        Arg::Ops(o)
    }
}
impl From<i128> for Arg {
    fn from(i: i128) -> Arg {
        Arg::int(i)
    }
}
impl From<&str> for Arg {
    fn from(s: &str) -> Arg {
        Arg::Str(s.into())
    }
}
impl From<ParamArg> for Arg {
    fn from(p: ParamArg) -> Arg {
        Arg::Param(Rc::new(p))
    }
}
impl From<KernelInfo> for Arg {
    fn from(k: KernelInfo) -> Arg {
        Arg::Kernel(Rc::new(k))
    }
}

// ---------------------------------------------------------------------------------------------
// Python reprs

pub fn py_bool(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

/// `repr` of a constant as stored in an arg (`ConstFloat(1.0)` for floats).
pub fn const_repr(c: Const) -> String {
    match c {
        Const::Float(f) => format!("ConstFloat({})", py_float_repr(f)),
        other => other.to_string(),
    }
}

pub fn addrspace_repr(a: AddrSpace) -> String {
    format!(
        "AddrSpace.{}",
        match a {
            AddrSpace::Global => "GLOBAL",
            AddrSpace::Local => "LOCAL",
            AddrSpace::Reg => "REG",
            AddrSpace::Alu => "ALU",
        }
    )
}

pub fn py_tuple_repr(items: impl IntoIterator<Item = String>) -> String {
    let v: Vec<String> = items.into_iter().collect();
    match v.len() {
        1 => format!("({},)", v[0]),
        _ => format!("({})", v.join(", ")),
    }
}

/// Python `repr(str)`.
pub fn py_str_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c)
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

pub fn py_bytes_repr(b: &[u8]) -> String {
    let q = if b.contains(&b'\'') && !b.contains(&b'"') {
        '"'
    } else {
        '\''
    };
    let mut out = format!("b{q}");
    for &c in b {
        match c {
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            c if c as char == q => {
                out.push('\\');
                out.push(c as char)
            }
            0x20..=0x7e => out.push(c as char),
            c => out.push_str(&format!("\\x{c:02x}")),
        }
    }
    out.push(q);
    out
}

// ---------------------------------------------------------------------------------------------
// sint

/// `sint = int|UOp`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Sint {
    Int(i128),
    UOp(UOp),
}

impl Sint {
    pub fn as_int(&self) -> Option<i128> {
        if let Sint::Int(i) = self {
            Some(*i)
        } else {
            None
        }
    }
    pub fn to_uop(&self, dtype: DType) -> UOp {
        match self {
            Sint::Int(i) => UOp::konst(Const::Int(*i), Some(dtype)),
            Sint::UOp(u) => u.cast(dtype),
        }
    }
    /// `int(x.vmax) if isinstance(x, UOp) else x` (`to_max_shape` for one dim).
    pub fn max_int(&self) -> i128 {
        match self {
            Sint::Int(i) => *i,
            Sint::UOp(u) => u.vmax().as_int(),
        }
    }
    pub fn repr(&self) -> String {
        match self {
            Sint::Int(i) => i.to_string(),
            Sint::UOp(u) => format!("{u:?}"),
        }
    }
}
impl From<i128> for Sint {
    fn from(i: i128) -> Sint {
        Sint::Int(i)
    }
}
impl From<UOp> for Sint {
    fn from(u: UOp) -> Sint {
        Sint::UOp(u)
    }
}

pub type Shape = Rc<[Sint]>;

pub fn to_max_shape(shape: &[Sint]) -> Vec<i128> {
    shape.iter().map(Sint::max_int).collect()
}

/// `prod` over a shape: stays an int while every dim is one.
pub fn sint_prod(x: &[Sint]) -> Sint {
    let mut acc = Sint::Int(1);
    for s in x {
        acc = sint_mul(&acc, s);
    }
    acc
}

pub fn sint_mul(a: &Sint, b: &Sint) -> Sint {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => Sint::Int(x * y),
        _ => Sint::UOp(sint_uop(a).mul(sint_uop(b))),
    }
}

pub fn sint_add(a: &Sint, b: &Sint) -> Sint {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => Sint::Int(x + y),
        _ => Sint::UOp(sint_uop(a).add(sint_uop(b))),
    }
}

pub fn sint_neg(a: &Sint) -> Sint {
    match a {
        Sint::Int(x) => Sint::Int(-x),
        Sint::UOp(u) => Sint::UOp(u.neg()),
    }
}

/// `a - b` with Python's dispatch: `int - UOp` is `UOp.__rsub__`.
pub fn sint_sub(a: &Sint, b: &Sint) -> Sint {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => Sint::Int(x - y),
        (Sint::UOp(x), y) => Sint::UOp(x.sub(sint_uop(y))),
        (Sint::Int(x), Sint::UOp(y)) => Sint::UOp(y.sub_rev(*x)),
    }
}

/// `a // b` with Python's dispatch.
pub fn sint_floordiv(a: &Sint, b: &Sint) -> Sint {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => Sint::Int(floordiv(*x, *y)),
        (Sint::UOp(x), y) => Sint::UOp(x.floordiv(sint_uop(y))),
        (Sint::Int(x), Sint::UOp(y)) => Sint::UOp(y.floordiv_rev(*x)),
    }
}

/// `broadcast_axes(src_shape, out_shape)`: the out axes that are added or expanded.
pub fn broadcast_axes(src_shape: &[Sint], out_shape: &[Sint]) -> Vec<usize> {
    if out_shape.len() < src_shape.len() {
        panic!("RuntimeError: cannot broadcast {src_shape:?} into {out_shape:?}");
    }
    let nleft = out_shape.len() - src_shape.len();
    let mut ret: Vec<usize> = (0..nleft).collect();
    for (i, s) in src_shape.iter().enumerate() {
        // `s == 1` is identity for a UOp, never true
        if *s == Sint::Int(1)
            && resolve(
                &sint_cmp(Ops::CMPNE, &out_shape[nleft + i], &Sint::Int(1)),
                true,
            )
        {
            ret.push(nleft + i);
        }
    }
    ret
}

fn sint_uop(a: &Sint) -> UOp {
    match a {
        Sint::Int(i) => UOp::konst(Const::Int(*i), None),
        Sint::UOp(u) => u.clone(),
    }
}

/// A Python bool or a bool UOp: the result of comparing sints.
#[derive(Clone, Debug)]
pub enum SBool {
    Bool(bool),
    UOp(UOp),
}

pub fn sint_cmp(op: Ops, a: &Sint, b: &Sint) -> SBool {
    match (a, b) {
        (Sint::Int(x), Sint::Int(y)) => SBool::Bool(match op {
            Ops::CMPLT => x < y,
            Ops::CMPNE => x != y,
            Ops::CMPEQ => x == y,
            _ => panic!("{op} is not a comparison"),
        }),
        _ => {
            let (x, y) = (sint_uop(a), sint_uop(b));
            let (x, y) = broadcasted(&x, &y);
            SBool::UOp(x.alu_arg(op, &[y], Arg::None))
        }
    }
}

/// `resolve(x, default)`: a symbolic bool is decided when its bounds agree.
pub fn resolve(x: &SBool, default: bool) -> bool {
    match x {
        SBool::Bool(b) => *b,
        SBool::UOp(u) => {
            assert_eq!(u.dtype(), DType::Bool, "UOp in resolve must be bool");
            let sx = u.simplify();
            let (lo, hi) = sx.min_max();
            if lo.strict_eq(hi) {
                lo.truthy()
            } else {
                default
            }
        }
    }
}

/// `bool(x)`: a symbolic bool must simplify to one value (`UOp.__bool__`).
pub fn sbool_eval(x: &SBool) -> bool {
    match x {
        SBool::Bool(b) => *b,
        SBool::UOp(u) => u.eval_bool(),
    }
}

/// `ssimplify`.
pub fn ssimplify(u: &Sint) -> Sint {
    match u {
        Sint::Int(_) => u.clone(),
        Sint::UOp(u) => u.ssimplify(),
    }
}

// ---------------------------------------------------------------------------------------------
// the UOp node and its cache

/// One hash-consed UOp. Equality and hashing are by identity.
#[derive(Clone)]
pub struct UOp(Rc<UOpNode>);

pub struct UOpNode {
    op: Ops,
    src: Vec<UOp>,
    arg: Arg,
    c: Caches,
}

#[derive(Default)]
struct Caches {
    dtype: OnceCell<DType>,
    shape: OnceCell<Option<Shape>>,
    ranges: OnceCell<Rc<Vec<UOp>>>,
    min_max: OnceCell<(Const, Const)>,
    key: OnceCell<[u8; 32]>,
    device: OnceCell<Option<Device>>,
    addrspace: OnceCell<Option<AddrSpace>>,
    src_ops: OnceCell<OpSet>,
    simplified: OnceCell<Weak<UOpNode>>,
    bool_slice: OnceCell<Rc<std::collections::HashSet<UOp>>>,
    /// cached properties of modules outside this file, by name
    ext: RefCell<Vec<(&'static str, Rc<dyn Any>)>>,
}

#[derive(PartialEq, Eq, Hash)]
struct UKey {
    op: Ops,
    src: Vec<usize>,
    arg: Arg,
    ty: &'static str,
}

thread_local! {
    static UCACHE: RefCell<HashMap<UKey, Weak<UOpNode>>> = RefCell::new(HashMap::new());
    static DROP_QUEUE: RefCell<Vec<UOp>> = const { RefCell::new(Vec::new()) };
    static DRAINING: Cell<bool> = const { Cell::new(false) };
}

impl Drop for UOpNode {
    fn drop(&mut self) {
        let key = UKey {
            op: self.op,
            src: self.src.iter().map(UOp::addr).collect(),
            arg: self.arg.clone(),
            ty: self.arg.py_type(),
        };
        let _ = UCACHE.try_with(|c| {
            if let Ok(mut m) = c.try_borrow_mut()
                && m.get(&key).is_some_and(|w| w.strong_count() == 0)
            {
                m.remove(&key);
            }
        });
        // drop the sources iteratively: deep graphs must not overflow the stack
        let srcs = std::mem::take(&mut self.src);
        let _ = DROP_QUEUE.try_with(|q| q.borrow_mut().extend(srcs));
        if DRAINING.try_with(|d| d.replace(true)).unwrap_or(true) {
            return;
        }
        loop {
            let next = DROP_QUEUE.try_with(|q| q.borrow_mut().pop()).ok().flatten();
            match next {
                Some(u) => drop(u),
                None => break,
            }
        }
        let _ = DRAINING.try_with(|d| d.set(false));
    }
}

impl PartialEq for UOp {
    fn eq(&self, o: &UOp) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
}
impl Eq for UOp {}
impl Hash for UOp {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.addr().hash(h)
    }
}

/// `recursive_property`: compute in post order (srcs left to right) for `x` and every src that
/// lacks the value, without recursion.
fn recursive<T: Clone>(x: &UOp, cell: fn(&Caches) -> &OnceCell<T>, compute: fn(&UOp) -> T) -> T {
    if let Some(v) = cell(&x.0.c).get() {
        return v.clone();
    }
    let mut stack = vec![x.clone()];
    while let Some(node) = stack.last().cloned() {
        if cell(&node.0.c).get().is_some() {
            stack.pop();
            continue;
        }
        let missing: Vec<UOp> = node
            .src()
            .iter()
            .filter(|s| cell(&s.0.c).get().is_none())
            .cloned()
            .collect();
        if missing.is_empty() {
            let v = compute(&node);
            let _ = cell(&node.0.c).set(v);
            stack.pop();
        } else {
            stack.extend(missing.into_iter().rev());
        }
    }
    cell(&x.0.c).get().unwrap().clone()
}

// ---------------------------------------------------------------------------------------------
// dtype

pub fn promo_dtype(src: &[UOp]) -> DType {
    let dts: Vec<DType> = src.iter().map(UOp::dtype).collect();
    if helpers::all_same(&dts) {
        dts[0]
    } else {
        least_upper_dtype(&dts)
    }
}

/// `dtype_from_uop`: the dtype production rules, total over all Ops.
pub fn dtype_from_uop(op: Ops, src: &[UOp], arg: &Arg) -> DType {
    use Ops::*;
    if group::PASSTHROUGH_DTYPE.contains(op) {
        return src[0].dtype();
    }
    if group::PROMOTE_DTYPE.contains(op) {
        return promo_dtype(src);
    }
    match op {
        STORE | LINEAR | SINK | PROGRAM | SOURCE | BACKEDGE | BARRIER | IF | ENDIF | NOOP
        | REWRITE_ERROR | PYLITERAL => DType::Void,
        CALL | NATIVE => src[0].dtype(),
        INDEX => {
            let b = &src[0];
            if b.op() == PARAM && b.shape_opt().is_some_and(|s| is_image_shape_sint(&s)) {
                return DType::F32;
            }
            b.dtype()
        }
        CMPLT | CMPNE | CMPEQ => DType::Bool,
        SIN | LOG2 | EXP2 | SQRT | RECIP => {
            if src[0].base().is_invalid() {
                DType::Bool
            } else {
                least_upper_float(src[0].dtype())
            }
        }
        WHERE => {
            if src[0].dtype() != DType::Bool {
                panic!("where cond must be bool, got {}", src[0].dtype());
            }
            promo_dtype(&src[1..])
        }
        STACK => {
            if src.is_empty() {
                DType::Void
            } else {
                promo_dtype(src)
            }
        }
        WMMA => src[2].dtype(),
        GETADDR | THREEFRY => DType::U64,
        FDIV => least_upper_float(promo_dtype(src)),
        SHL | SHR => {
            if !src
                .iter()
                .all(|x| dtypes::is_int(x.dtype()) || x.base().is_invalid())
            {
                panic!(
                    "shift operands must be int, got {:?}",
                    src.iter().map(UOp::dtype).collect::<Vec<_>>()
                );
            }
            src[0].dtype()
        }
        BUFFER | ALLOC | EXTERN | PARAM | REFPARAM => arg.as_param().dtype,
        BINARY => DType::U8,
        CAST | BITCAST => arg.as_dtype(),
        CONST => match arg {
            // Invalid is always bool, the promo lattice bottom
            Arg::Const(Const::Invalid) | Arg::Const(Const::Bool(_)) => DType::Bool,
            Arg::Const(Const::Int(_)) => DType::WeakInt,
            Arg::Const(Const::Float(_)) => DType::WeakFloat,
            _ => panic!("no dtype for CONST with arg {}", arg.repr()),
        },
        _ => panic!("no dtype for {op} with arg {}", arg.repr()),
    }
}

pub(crate) fn is_image_shape_sint(s: &[Sint]) -> bool {
    s.len() == 3 && s[2] == Sint::Int(4)
}

// ---------------------------------------------------------------------------------------------
// shapes

pub fn align_left(shapes: &[Shape]) -> Vec<Vec<Sint>> {
    let max_dim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    shapes
        .iter()
        .map(|s| {
            std::iter::repeat_n(Sint::Int(1), max_dim - s.len())
                .chain(s.iter().cloned())
                .collect()
        })
        .collect()
}

/// `_broadcast_shape`: sizes of 1 broadcast to the others, which must all agree.
pub fn broadcast_shape(shapes: &[Shape]) -> Shape {
    if shapes.iter().all(|s| *s == shapes[0]) {
        return shapes[0].clone();
    }
    let aligned = align_left(shapes);
    let ndim = aligned[0].len();
    let mut ret = Vec::with_capacity(ndim);
    for d in 0..ndim {
        let rest = helpers::dedup(
            aligned
                .iter()
                .map(|s| s[d].clone())
                .filter(|s| !matches!(s, Sint::Int(1))),
        );
        if rest.len() > 1 {
            panic!(
                "IndexError: shape mismatch: objects cannot be broadcast to a single shape {shapes:?}"
            );
        }
        ret.push(rest.into_iter().next().unwrap_or(Sint::Int(1)));
    }
    ret.into()
}

fn compute_shape(u: &UOp) -> Option<Shape> {
    use Ops::*;
    let op = u.op();
    let src = u.src();
    if group::UNARY_ELEMENTWISE.contains(op) {
        assert_eq!(src.len(), 1, "unary ops must have 1 src");
        return src[0].shape_opt();
    }
    if group::BROADCASTABLE.contains(op) {
        let input_shapes: Vec<Option<Shape>> = src.iter().map(UOp::shape_opt).collect();
        assert!(
            !src.is_empty() && input_shapes.iter().all(Option::is_some),
            "None input shape not supported for {op}"
        );
        let input_shapes: Vec<Shape> = input_shapes.into_iter().map(Option::unwrap).collect();
        if helpers::DISALLOW_BROADCAST.on() && !helpers::all_same(&input_shapes) {
            panic!("shape mismatch at {op}: {input_shapes:?}");
        }
        return Some(broadcast_shape(&input_shapes));
    }
    match op {
        IF | BARRIER | SINK | REWRITE_ERROR | ENDIF | BACKEDGE | LINEAR | PROGRAM | SOURCE => {
            return None;
        }
        RESHAPE if src[0].op() == NOOP => return Some(u.marg().as_shape().into()),
        NOOP => {
            return if src.is_empty() {
                None
            } else {
                src[0].shape_opt()
            };
        }
        INDEX => {
            let mut shp: Vec<Sint> = vec![];
            for s in &src[1..] {
                shp.extend(s.shape().iter().cloned());
            }
            let b = src[0].shape();
            shp.extend(b.iter().skip(src.len() - 1).cloned());
            return Some(shp.into());
        }
        STACK => {
            if src.is_empty() {
                return Some(Rc::new([]));
            }
            let mut shp = vec![Sint::Int(src.len() as i128)];
            shp.extend(src[0].shape().iter().cloned());
            return Some(shp.into());
        }
        CONST | GETADDR | RANGE | SPECIAL => return Some(Rc::new([])),
        BINARY => {
            let Arg::Bytes(b) = u.arg() else {
                panic!("BINARY arg must be bytes")
            };
            return Some(Rc::new([Sint::Int(b.len() as i128)]));
        }
        BUFFER | ALLOC | EXTERN | PARAM | REFPARAM => {
            let a = src[0].as_shape();
            assert!(a.len() <= 1);
            if let Some((h, w)) = u.arg().as_param().image {
                return Some(Rc::new([Sint::Int(h), Sint::Int(w), Sint::Int(4)]));
            }
            return Some(a.into());
        }
        PYLITERAL => return None,
        STAGE => {
            let mut shp: Vec<Sint> = src[1..]
                .iter()
                .map(|r| Sint::Int(r.vmax().as_int() + 1))
                .collect();
            shp.extend(src[0].shape().iter().cloned());
            return Some(shp.into());
        }
        WMMA => {
            // Python's `shape[:-1]`: `()` stays `()`
            let cut = |s: &Shape| -> Shape { s[..s.len().saturating_sub(1)].to_vec().into() };
            let (a, b, c) = (src[0].shape(), src[1].shape(), src[2].shape());
            let mut w = broadcast_shape(&[cut(&a), cut(&b), cut(&c)]).to_vec();
            w.push(c[c.len() - 1].clone());
            return Some(w.into());
        }
        MSTACK | MSELECT | DETACH | CONTIGUOUS_BACKWARD | AFTER | LOAD | COPY | ALLREDUCE
        | STORE | END | CALL | NATIVE => {
            return src[0].shape_opt();
        }
        BITCAST => {
            let ps = src[0].shape_opt()?;
            let (output_sz, input_sz) = (
                u.dtype().itemsize() as i128,
                src[0].dtype().itemsize() as i128,
            );
            if output_sz != input_sz {
                let last = ps.last();
                if ps.is_empty()
                    || last
                        .and_then(Sint::as_int)
                        .is_some_and(|l| (l * input_sz) % output_sz != 0)
                {
                    panic!("unsupported size in bitcast");
                }
                let mut v = ps[..ps.len() - 1].to_vec();
                let l = last.unwrap();
                v.push(match l {
                    Sint::Int(i) => Sint::Int(floordiv(i * input_sz, output_sz)),
                    Sint::UOp(x) => ssimplify(&Sint::UOp(x.mul(input_sz).floordiv(output_sz))),
                });
                return Some(v.into());
            }
            return Some(ps);
        }
        _ => {}
    }
    if group::SHAPE_CHANGING.contains(op) {
        let ps = src[0].shape_opt().unwrap_or_else(|| {
            panic!(
                "movement op {op} requires shape, {} doesn't have one",
                src[0].op()
            )
        });
        return Some(match op {
            RESHAPE => {
                let marg = u.marg().as_shape();
                if !marg
                    .iter()
                    .all(|x| !sbool_eval(&sint_cmp(CMPLT, x, &Sint::Int(0))))
                {
                    panic!("ValueError: shape can't contain negative numbers {marg:?}");
                }
                if resolve(&sint_cmp(CMPNE, &sint_prod(&ps), &sint_prod(&marg)), false) {
                    panic!("ValueError: bad reshape: {ps:?} -> {marg:?}");
                }
                marg.into()
            }
            EXPAND => {
                let mut v = u.marg().as_shape();
                v.extend(ps.iter().cloned());
                v.into()
            }
            PERMUTE => {
                let m = u.marg().as_ints();
                let mut sorted = m.clone();
                sorted.sort();
                if sorted != (0..ps.len() as i128).collect::<Vec<_>>() {
                    panic!("ValueError: invalid permutation {m:?} of len {}", ps.len());
                }
                m.iter().map(|&i| ps[i as usize].clone()).collect()
            }
            PAD => {
                let m = u.marg().as_pairs();
                let ok = ps.len() == m.len()
                    && ps.iter().zip(m.iter()).all(|(s, (o, sz))| {
                        !resolve(&sint_cmp(CMPLT, sz, &Sint::Int(0)), false)
                            && !resolve(&sint_cmp(CMPLT, o, &Sint::Int(0)), false)
                            && !resolve(&sint_cmp(CMPLT, sz, &sint_add(o, s)), false)
                    });
                if !ok {
                    panic!("ValueError: invalid pad {m:?} for {ps:?}");
                }
                m.into_iter().map(|(_, sz)| sz).collect()
            }
            SHRINK => {
                let m = u.marg().as_pairs();
                let ok = ps.len() == m.len()
                    && ps.iter().zip(m.iter()).all(|(s, (o, sz))| {
                        !resolve(&sint_cmp(CMPLT, o, &Sint::Int(0)), false)
                            && !resolve(&sint_cmp(CMPLT, sz, &Sint::Int(0)), false)
                            && !resolve(&sint_cmp(CMPLT, s, &sint_add(o, sz)), false)
                    });
                if !ok {
                    panic!("ValueError: invalid shrink {m:?} for {ps:?}");
                }
                m.into_iter().map(|(_, sz)| sz).collect()
            }
            UNSHARD => {
                let axes: Vec<i128> = u.arg().as_tuple().iter().map(Arg::as_int).collect();
                ps.iter()
                    .enumerate()
                    .map(|(a, s)| match axes.iter().position(|&x| x == a as i128) {
                        Some(i) => sint_mul(s, &Sint::Int(src[1 + i].vmax().as_int() + 1)),
                        None => s.clone(),
                    })
                    .collect()
            }
            REDUCE => {
                let num_axes = u.arg().as_tuple()[1].as_int();
                if num_axes < 0 || num_axes as usize > ps.len() {
                    panic!("ValueError: invalid type for axis: {num_axes}");
                }
                ps[num_axes as usize..].to_vec().into()
            }
            _ => unreachable!(),
        });
    }
    panic!("no shape handling for {op} with {}", u.dtype())
}

/// `marg`: a movement op's argument, decoded from its shape srcs.
#[derive(Clone, Debug)]
pub enum MArg {
    Shape(Vec<Sint>),
    Pairs(Vec<(Sint, Sint)>),
}

impl MArg {
    pub fn as_shape(&self) -> Vec<Sint> {
        match self {
            MArg::Shape(s) => s.clone(),
            MArg::Pairs(_) => panic!("marg is pairs"),
        }
    }
    pub fn as_ints(&self) -> Vec<i128> {
        self.as_shape()
            .iter()
            .map(|s| s.as_int().expect("marg must be concrete"))
            .collect()
    }
    pub fn as_pairs(&self) -> Vec<(Sint, Sint)> {
        match self {
            MArg::Pairs(p) => p.clone(),
            MArg::Shape(_) => panic!("marg is a shape"),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// UOp

/// The ops that are a range's start index in `src` (`range_start`).
fn range_start(op: Ops) -> Option<usize> {
    match op {
        Ops::STAGE | Ops::REDUCE | Ops::END => Some(1),
        Ops::LINEAR => Some(0),
        _ => None,
    }
}

impl UOp {
    /// `UOp(op, src, arg)`: the one live node with this `(op, src, arg)`.
    pub fn new(op: Ops, src: Vec<UOp>, arg: Arg) -> UOp {
        let key = UKey {
            op,
            src: src.iter().map(UOp::addr).collect(),
            ty: arg.py_type(),
            arg,
        };
        UCACHE.with(|c| {
            let mut m = c.borrow_mut();
            if let Some(w) = m.get(&key)
                && let Some(rc) = w.upgrade()
            {
                return UOp(rc);
            }
            let node = Rc::new(UOpNode {
                op,
                src,
                arg: key.arg.clone(),
                c: Caches::default(),
            });
            m.insert(key, Rc::downgrade(&node));
            UOp(node)
        })
    }
    pub fn op(&self) -> Ops {
        self.0.op
    }
    pub fn src(&self) -> &[UOp] {
        &self.0.src
    }
    pub fn arg(&self) -> &Arg {
        &self.0.arg
    }
    pub fn addr(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }
    /// The number of live UOps on this thread (for tests of the cache's cleanup).
    pub fn live_count() -> usize {
        UCACHE.with(|c| c.borrow().values().filter(|w| w.strong_count() > 0).count())
    }

    /// A cached property of another module, computed once per node.
    pub fn cached<T: Any>(&self, name: &'static str, f: impl FnOnce(&UOp) -> T) -> Rc<T> {
        if let Some((_, v)) = self.0.c.ext.borrow().iter().find(|(n, _)| *n == name) {
            return v.clone().downcast::<T>().expect("cached property type");
        }
        let v: Rc<T> = Rc::new(f(self));
        self.0
            .c
            .ext
            .borrow_mut()
            .push((name, v.clone() as Rc<dyn Any>));
        v
    }

    pub fn replace(&self, op: Option<Ops>, src: Option<Vec<UOp>>, arg: Option<Arg>) -> UOp {
        let op = op.unwrap_or(self.op());
        let arg = arg.unwrap_or_else(|| self.arg().clone());
        match src {
            Some(src) => {
                if op == self.op() && src.as_slice() == self.src() && arg == *self.arg() {
                    return self.clone();
                }
                UOp::new(op, src, arg)
            }
            None => {
                if op == self.op() && arg == *self.arg() {
                    return self.clone();
                }
                UOp::new(op, self.src().to_vec(), arg)
            }
        }
    }
    pub fn with_src(&self, src: Vec<UOp>) -> UOp {
        self.replace(None, Some(src), None)
    }
    pub fn with_arg(&self, arg: Arg) -> UOp {
        self.replace(None, None, Some(arg))
    }

    pub fn dtype(&self) -> DType {
        recursive(
            self,
            |c| &c.dtype,
            |u| dtype_from_uop(u.op(), u.src(), u.arg()),
        )
    }

    /// `val`: the value of a CONST (or a CAST of one).
    pub fn val(&self) -> Const {
        if self.op() == Ops::CONST {
            return self.arg().as_const().unwrap();
        }
        assert!(
            self.op() == Ops::CAST && self.src()[0].op() == Ops::CONST,
            "val is only for consts, got {}",
            self.op()
        );
        self.src()[0].val()
    }
    pub fn is_invalid(&self) -> bool {
        self.op() == Ops::CONST && matches!(self.arg(), Arg::Const(Const::Invalid))
    }

    /// `key`: sha256 over `str((op, dtype, arg))` and the srcs' keys.
    pub fn key(&self) -> [u8; 32] {
        recursive(
            self,
            |c| &c.key,
            |u| {
                let mut data =
                    format!("({}, {}, {})", u.op(), u.dtype(), u.arg().repr()).into_bytes();
                for s in u.src() {
                    data.extend_from_slice(&s.key());
                }
                sha256(&data)
            },
        )
    }

    pub fn argstr(&self) -> String {
        if self.op() == Ops::REDUCE {
            return format!(
                "({})",
                self.arg()
                    .as_tuple()
                    .iter()
                    .map(|a| a.repr())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        self.arg().repr()
    }

    /// `src_without_body`: a CALL's body is not one of its srcs for traversal.
    pub fn src_without_body(&self) -> &[UOp] {
        if self.op() == Ops::CALL {
            &self.src()[1..]
        } else {
            self.src()
        }
    }

    /// `toposort(gate, enter_calls)`.
    pub fn toposort_gated(
        &self,
        gate: Option<&dyn Fn(&UOp) -> bool>,
        enter_calls: bool,
    ) -> Vec<UOp> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((node, visited)) = stack.pop() {
            if seen.contains(&node) {
                continue;
            }
            if !visited {
                if gate.is_none_or(|g| g(&node)) {
                    stack.push((node.clone(), true));
                    let srcs = if enter_calls {
                        node.src()
                    } else {
                        node.src_without_body()
                    };
                    for s in srcs.iter().rev() {
                        stack.push((s.clone(), false));
                    }
                }
            } else {
                seen.insert(node.clone());
                out.push(node);
            }
        }
        out
    }
    pub fn toposort(&self) -> Vec<UOp> {
        self.toposort_gated(None, false)
    }
    pub fn backward_slice(&self) -> Vec<UOp> {
        let mut t = self.toposort();
        t.pop();
        t
    }
    pub fn backward_slice_with_self(&self) -> Vec<UOp> {
        let mut t = self.toposort();
        let me = t.pop().unwrap();
        t.insert(0, me);
        t
    }
    pub fn op_in_backward_slice_with_self(&self, ops: OpSet) -> bool {
        ops.contains(self.op()) || self.backward_slice().iter().any(|x| ops.contains(x.op()))
    }
    /// The set of the srcs' ops (`_src_ops`), for early rejects in the pattern matcher.
    /// `kernel_params`: a PROGRAM's params in slot order. The LINEAR keeps two IMAGE params of one slot in order;
    /// isel and packing replace PARAMs.
    pub fn kernel_params(&self) -> Vec<UOp> {
        let pi = self.arg().as_obj::<ProgramInfo>();
        let mut params: Vec<UOp> = self.src()[1]
            .src()
            .iter()
            .filter(|u| pi.params.contains(u))
            .cloned()
            .collect();
        let slots: std::collections::HashSet<i128> =
            params.iter().map(|u| u.arg().as_param().slot).collect();
        params.extend(
            pi.params
                .iter()
                .filter(|p| !slots.contains(&p.arg().as_param().slot))
                .cloned(),
        );
        // Python's sorted is stable, as sort_by_key is
        params.sort_by_key(|p| p.arg().as_param().slot);
        params
    }

    pub fn src_ops(&self) -> OpSet {
        *self
            .0
            .c
            .src_ops
            .get_or_init(|| OpSet::of(&self.src().iter().map(UOp::op).collect::<Vec<_>>()))
    }

    // *** shape ***

    pub fn shape_opt(&self) -> Option<Shape> {
        recursive(self, |c| &c.shape, compute_shape)
    }
    pub fn shape(&self) -> Shape {
        self.shape_opt()
            .unwrap_or_else(|| panic!("shape requested, but {} doesn't have a shape", self.op()))
    }
    pub fn ndim(&self) -> usize {
        self.shape().len()
    }

    // *** ranges ***

    pub fn ended_ranges(&self) -> Vec<UOp> {
        match self.op() {
            Ops::END => self.src()[1..]
                .iter()
                .filter(|r| r.op() == Ops::RANGE)
                .cloned()
                .collect(),
            Ops::BACKEDGE => self.src()[1..2].to_vec(),
            Ops::AFTER => self.src()[1..].iter().flat_map(UOp::ended_ranges).collect(),
            Ops::BARRIER => self.src().iter().flat_map(UOp::ended_ranges).collect(),
            Ops::UNSHARD => self.src()[1..].to_vec(),
            op => match range_start(op) {
                Some(i) => self.src()[i..].to_vec(),
                None => vec![],
            },
        }
    }
    fn compute_ranges(u: &UOp) -> Rc<Vec<UOp>> {
        let mut ret: Vec<UOp> = Vec::new();
        for s in u.src() {
            for r in s.ranges() {
                if !ret.contains(&r) {
                    ret.push(r);
                }
            }
        }
        for er in u.ended_ranges() {
            if er.op() == Ops::RANGE {
                ret.retain(|x| *x != er);
            } else {
                let rs = er.ranges();
                ret.retain(|x| !rs.contains(x));
            }
        }
        Rc::new(ret)
    }
    /// `ranges`: the ranges this UOp is inside, in order.
    pub fn ranges(&self) -> Vec<UOp> {
        let r = recursive(self, |c| &c.ranges, UOp::compute_ranges);
        if self.op() == Ops::RANGE {
            let mut v = vec![self.clone()];
            v.extend(r.iter().filter(|x| *x != self).cloned());
            return v;
        }
        r.to_vec()
    }
    pub fn axis_id(&self) -> Vec<i128> {
        assert_eq!(
            self.op(),
            Ops::RANGE,
            "axis_id is only for RANGE, not {}",
            self.op()
        );
        self.arg().as_tuple()[1..].iter().map(Arg::as_int).collect()
    }
    pub fn axis_type(&self) -> AxisType {
        assert_eq!(
            self.op(),
            Ops::RANGE,
            "axis_type is only for RANGE, not {}",
            self.op()
        );
        match self.arg().as_tuple()[0] {
            Arg::Axis(a) => a,
            ref other => panic!("bad RANGE arg {}", other.repr()),
        }
    }

    // *** movement ***

    pub fn base(&self) -> UOp {
        let mut u = self.clone();
        while group::MOVEMENT.contains(u.op()) || u.op() == Ops::DETACH {
            u = u.src()[0].clone();
        }
        u
    }
    pub fn unsharded_base(&self) -> UOp {
        if self.op() == Ops::UNSHARD {
            self.src()[0].base()
        } else {
            self.base()
        }
    }
    pub fn storage_base(&self) -> UOp {
        let mut u = self.clone();
        while group::MOVEMENT
            .with(&[Ops::DETACH, Ops::BITCAST, Ops::AFTER, Ops::UNSHARD])
            .contains(u.op())
        {
            u = u.src()[0].clone();
        }
        u
    }
    /// `as_shape`: a shape src as a tuple of sints.
    pub fn as_shape(&self) -> Vec<Sint> {
        match self.op() {
            Ops::CONST => vec![Sint::Int(self.val().as_int())],
            Ops::STACK => self
                .src()
                .iter()
                .map(|s| {
                    if s.op() == Ops::CONST {
                        Sint::Int(s.val().as_int())
                    } else {
                        s.ssimplify()
                    }
                })
                .collect(),
            _ => vec![self.ssimplify()],
        }
    }
    pub fn marg(&self) -> MArg {
        match self.op() {
            Ops::RESHAPE | Ops::EXPAND | Ops::PERMUTE => MArg::Shape(self.src()[1].as_shape()),
            Ops::PAD | Ops::SHRINK => MArg::Pairs(
                self.src()[1]
                    .as_shape()
                    .into_iter()
                    .zip(self.src()[2].as_shape())
                    .collect(),
            ),
            op => panic!("{op} is not a MovementOp"),
        }
    }

    // *** device and address space ***

    pub fn device(&self) -> Option<Device> {
        recursive(
            self,
            |c| &c.device,
            |u| {
                let a = u.arg();
                match u.op() {
                    Ops::PARAM | Ops::BUFFER | Ops::ALLOC | Ops::EXTERN => {
                        a.as_param().device.clone()
                    }
                    Ops::STAGE => {
                        if a.is_none() {
                            u.src()[0].device()
                        } else {
                            a.as_bufferize().device.clone()
                        }
                    }
                    Ops::AFTER => u.src()[0].device(),
                    Ops::MSELECT => match u.src()[0].device() {
                        Some(Device::Multi(v)) => Some(Device::One(v[a.as_int() as usize].clone())),
                        d => panic!("mselect must be on tuple device, getting {d:?}"),
                    },
                    Ops::MSTACK => Some(Device::Multi(
                        u.src()
                            .iter()
                            .map(|x| match x.device() {
                                Some(Device::One(s)) => s,
                                d => panic!("MSTACK src device {d:?}"),
                            })
                            .collect(),
                    )),
                    Ops::COPY => match a {
                        Arg::Device(d) => Some(d.clone()),
                        Arg::Str(s) => Some(Device::One(s.clone())),
                        _ => None,
                    },
                    Ops::ALLREDUCE => match &a.as_tuple()[1] {
                        Arg::Device(d) => Some(d.clone()),
                        Arg::Str(s) => Some(Device::One(s.clone())),
                        _ => None,
                    },
                    Ops::CALL if u.src()[0].op() == Ops::STORE => u.src()[2].device(),
                    _ => u.src().iter().find_map(UOp::device),
                }
            },
        )
    }
    pub fn is_virtual(&self) -> bool {
        self.device().is_none() || dtypes::WEAKS.contains(&self.dtype())
    }
    pub fn addrspace(&self) -> Option<AddrSpace> {
        recursive(
            self,
            |c| &c.addrspace,
            |u| {
                use Ops::*;
                if u.dtype() == DType::Void {
                    return Some(AddrSpace::Alu);
                }
                match u.op() {
                    PARAM | REFPARAM | BUFFER | ALLOC | EXTERN => {
                        Some(u.arg().as_param().addrspace)
                    }
                    SPECIAL | RANGE | CONST | LOAD => Some(AddrSpace::Alu),
                    BINARY => Some(AddrSpace::Global),
                    INDEX | CAST | AFTER | REDUCE | MSTACK | MSELECT | END | UNSHARD => {
                        u.src()[0].addrspace()
                    }
                    op if group::MOVEMENT.contains(op) => u.src()[0].addrspace(),
                    op if op == STACK || op == WMMA || group::ELEMENTWISE.contains(op) => {
                        let ad: Vec<AddrSpace> =
                            u.src().iter().filter_map(UOp::addrspace).collect();
                        if ad.is_empty() || !helpers::all_same(&ad) {
                            None
                        } else {
                            Some(ad[0])
                        }
                    }
                    _ => None,
                }
            },
        )
    }
    pub fn without_after(&self) -> UOp {
        let mut u = self.clone();
        while u.op() == Ops::AFTER {
            u = u.src()[0].clone();
        }
        u
    }
    pub fn buf_uop(&self) -> UOp {
        if self.op() == Ops::MSELECT {
            return self.src()[0].buf_uop().mselect(self.arg().as_int());
        }
        if self.op() == Ops::MSTACK {
            return UOp::new(
                Ops::MSTACK,
                self.src().iter().map(UOp::buf_uop).collect(),
                Arg::None,
            );
        }
        if self.base().op() == Ops::AFTER {
            return self.base().src()[0].buf_uop().base();
        }
        let mut s = self.clone();
        while !s.src().is_empty()
            && !group::DEFINES
                .with(&[Ops::STAGE, Ops::MSTACK])
                .contains(s.op())
        {
            s = s.src()[0].clone();
        }
        s
    }
    pub fn has_buffer_identity(&self, after_ok: bool) -> bool {
        match self.op() {
            Ops::RESHAPE | Ops::UNSHARD | Ops::MSELECT => {
                self.src()[0].has_buffer_identity(after_ok)
            }
            Ops::AFTER if after_ok => self.src()[0].has_buffer_identity(after_ok),
            op => group::DEFINES.contains(op),
        }
    }

    // *** variables ***

    /// `UOp.variable`: a scalar ALU PARAM with a name and a value range.
    pub fn variable(name: &str, min_val: Const, max_val: Const, dtype: DType) -> UOp {
        let mut p = ParamArg::new(-1, dtype);
        p.name = Some(name.into());
        p.vmin_vmax = Some((min_val, max_val));
        p.addrspace = AddrSpace::Alu;
        UOp::new(
            Ops::PARAM,
            vec![UOp::new(Ops::STACK, vec![], Arg::None)],
            p.into(),
        )
    }
    pub fn is_variable(&self) -> bool {
        matches!(self.op(), Ops::PARAM | Ops::EXTERN)
            && self.arg().as_param().vmin_vmax.is_some()
            && self.arg().as_param().addrspace == AddrSpace::Alu
            && self.shape_opt().is_some_and(|s| s.is_empty())
    }
    pub fn is_bound_var(&self) -> bool {
        self.is_variable() && self.arg().as_param().val.is_some()
    }
    pub fn expr(&self) -> String {
        assert!(matches!(self.op(), Ops::PARAM | Ops::BUFFER | Ops::EXTERN));
        let p = self.arg().as_param();
        if self.op() == Ops::EXTERN {
            return format!("e{}", p.slot);
        }
        p.name
            .as_ref()
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("p{}", p.slot))
    }
    pub fn bind(&self, val: Const) -> UOp {
        assert!(
            self.op() == Ops::PARAM && self.is_variable() && !self.is_bound_var(),
            "need an unbound Variable"
        );
        let (lo, hi) = self.min_max();
        assert!(
            lo.py_le(val) && val.py_le(hi),
            "bind {val} not in range [{lo}, {hi}]"
        );
        let mut p = self.arg().as_param().clone();
        p.val = Some(val);
        self.with_arg(p.into())
    }
    pub fn unbound(&self) -> UOp {
        assert!(self.is_variable(), "op is {}, need Variable", self.op());
        let mut p = self.arg().as_param().clone();
        p.val = None;
        self.with_arg(p.into())
    }
    pub fn unbind(&self) -> (UOp, Const) {
        assert!(self.is_bound_var(), "can't unbind {self:?}");
        (self.unbound(), self.arg().as_param().val.unwrap())
    }

    // *** constructors ***

    /// `UOp.const(b, dtype)`: a bare CONST at the dtype its value derives, cast to `dtype`.
    pub fn konst(b: Const, dtype: Option<DType>) -> UOp {
        let dtype = match dtype {
            Some(d) if b != Const::Invalid => d,
            _ => super::super::dtype::from_py(b),
        };
        UOp::new(Ops::CONST, vec![], Arg::Const(dtype.konst(b))).cast(dtype)
    }
    pub fn konst_int(i: i128) -> UOp {
        UOp::konst(Const::Int(i), None)
    }
    pub fn konst_tuple(b: &[Const], dtype: DType) -> UOp {
        UOp::stack(b.iter().map(|&c| UOp::konst(c, Some(dtype))).collect())
    }
    /// `cconst`: a forced CAST, for bool whose `.cast` folds.
    pub fn cconst(b: Const, dtype: DType) -> UOp {
        UOp::new(Ops::CAST, vec![UOp::konst(b, None)], Arg::DType(dtype))
    }
    /// `ccast`: rebuild a CONST at the dtype, cast anything else.
    pub fn ccast(&self, dtype: DType) -> UOp {
        if self.op() == Ops::CONST {
            UOp::konst(self.val(), Some(dtype))
        } else {
            self.cast(dtype)
        }
    }
    /// `commit_dtype`.
    pub fn commit_dtype(&self, default_int: Option<DType>) -> DType {
        if self.dtype() == DType::WeakInt {
            let (lo, hi) = self.min_max();
            super::super::dtype::commit_int(lo, hi, default_int)
        } else {
            strong_dtype(self.dtype())
        }
    }
    pub fn alu_arg(&self, op: Ops, src: &[UOp], arg: Arg) -> UOp {
        let mut v = Vec::with_capacity(1 + src.len());
        v.push(self.clone());
        v.extend_from_slice(src);
        UOp::new(op, v, arg)
    }
    pub fn sink(srcs: Vec<UOp>, arg: Arg) -> UOp {
        UOp::new(Ops::SINK, srcs, arg)
    }
    /// `UOp.stack(*srcs)`: `MovementMixin.stack` at dim 0, through `_mop(Ops.STACK)`, which casts
    /// every lane but an Invalid to the promoted dtype.
    pub fn stack(srcs: Vec<UOp>) -> UOp {
        let s0 = srcs[0].shape();
        assert!(
            srcs.iter().all(|t| t.shape() == s0),
            "all shapes must match for stack"
        );
        let dtype = dtype_from_uop(Ops::STACK, &srcs, &Arg::None);
        UOp::new(
            Ops::STACK,
            srcs.into_iter()
                .map(|u| {
                    if u.base().is_invalid() {
                        u
                    } else {
                        u.ccast(dtype)
                    }
                })
                .collect(),
            Arg::None,
        )
    }
    /// `MovementMixin.stack(*srcs, dim=dim)`: the STACK on a new leading axis, then that axis moved to `dim`.
    pub fn stack_dim(srcs: Vec<UOp>, dim: isize) -> UOp {
        let dim = srcs[0].resolve_dim(dim, 1) as isize;
        let ret = UOp::stack(srcs);
        let mut order: Vec<isize> = (1..dim + 1).collect();
        order.push(0);
        order.extend(dim + 1..ret.ndim() as isize);
        ret.permute(&order)
    }
    /// `UOp.const(b, dtype)` for a tuple: a STACK of CONSTs.
    pub fn konst_v(b: &ConstLike, dtype: Option<DType>) -> UOp {
        match b {
            ConstLike::C(c) => UOp::konst(*c, dtype),
            ConstLike::T(t) => {
                let dtype =
                    dtype.unwrap_or_else(|| super::super::dtype::from_py_list(&flat_consts(b)));
                UOp::stack(t.iter().map(|c| UOp::konst_v(c, Some(dtype))).collect())
            }
        }
    }
    /// `const_like(b, dtype)` for a constant or a tuple.
    pub fn const_like_v(&self, b: &ConstLike, dtype: Option<DType>) -> UOp {
        let ret = UOp::konst_v(b, Some(dtype.unwrap_or(self.dtype())));
        match self.shape_opt() {
            Some(s) if !s.is_empty() && ret.shape_opt().as_deref() != Some(&s[..]) => {
                ret.expand_to(&s)
            }
            _ => ret,
        }
    }
    pub fn broadcast(&self, count: usize) -> UOp {
        if count == 1 {
            self.clone()
        } else {
            UOp::new(Ops::STACK, vec![self.clone(); count], Arg::None)
        }
    }
    pub fn group(srcs: Vec<UOp>) -> UOp {
        if srcs.len() == 1 {
            return srcs[0].clone();
        }
        UOp::new(Ops::STACK, vec![], Arg::None).after(&srcs)
    }
    pub fn load(&self, src: &[UOp]) -> UOp {
        self.alu_arg(Ops::LOAD, src, Arg::None)
    }
    pub fn end(&self, src: &[UOp]) -> UOp {
        if src.is_empty() {
            self.clone()
        } else {
            self.alu_arg(Ops::END, src, Arg::None)
        }
    }
    pub fn after(&self, src: &[UOp]) -> UOp {
        if src.is_empty() {
            self.clone()
        } else {
            self.alu_arg(Ops::AFTER, src, Arg::None)
        }
    }
    pub fn barrier(&self, src: &[UOp]) -> UOp {
        self.alu_arg(Ops::BARRIER, src, Arg::None)
    }
    pub fn backedge(&self, l: &UOp, cond: &UOp) -> UOp {
        UOp::new(
            Ops::BACKEDGE,
            vec![self.clone(), l.clone(), cond.clone()],
            Arg::None,
        )
    }
    pub fn mselect(&self, arg: i128) -> UOp {
        UOp::new(Ops::MSELECT, vec![self.clone()], Arg::int(arg))
    }
    /// `UOp.range(end, axis_id, axis_type)`: the arg is `(axis_type, axis_id)`, a tuple id nested.
    pub fn range(end: Sint, axis_id: impl Into<Arg>, axis_type: AxisType, dtype: DType) -> UOp {
        UOp::new(
            Ops::RANGE,
            vec![end.to_uop(dtype)],
            Arg::tuple([Arg::Axis(axis_type), axis_id.into()]),
        )
    }
    pub fn special(end: Sint, name: &str) -> UOp {
        UOp::new(
            Ops::SPECIAL,
            vec![end.to_uop(DType::WeakInt)],
            Arg::str(name),
        )
    }
    pub fn wmma(
        a: &UOp,
        b: &UOp,
        acc: &UOp,
        dims: (i128, i128, i128),
        threads: i128,
        tc_upcast_axes: Arg,
    ) -> UOp {
        let dims = Arg::tuple([Arg::int(dims.0), Arg::int(dims.1), Arg::int(dims.2)]);
        UOp::new(
            Ops::WMMA,
            vec![a.clone(), b.clone(), acc.clone()],
            Arg::tuple([
                dims,
                Arg::DType(a.dtype()),
                Arg::int(threads),
                tc_upcast_axes,
            ]),
        )
    }
    pub fn invalid() -> UOp {
        UOp::konst(Const::Invalid, None)
    }
    pub fn valid(&self, cond: &UOp) -> UOp {
        cond.where_(self, UOp::invalid())
    }
    pub fn get_idx(&self) -> UOp {
        if self.op() == Ops::STACK {
            return UOp::stack(self.src().iter().map(UOp::get_idx).collect());
        }
        if self.op() == Ops::WHERE && self.src()[2].is_invalid() {
            self.src()[1].clone()
        } else {
            self.clone()
        }
    }
    pub fn get_valid(&self) -> UOp {
        if self.op() == Ops::STACK {
            return UOp::stack(self.src().iter().map(UOp::get_valid).collect());
        }
        if self.op() == Ops::WHERE && self.src()[2].is_invalid() {
            self.src()[0].clone()
        } else {
            UOp::konst(Const::Bool(!self.is_invalid()), None)
        }
    }
    pub fn reduce_op(&self, src: &[UOp], arg: Arg) -> UOp {
        let arg = match arg {
            Arg::Ops(o) => Arg::tuple([Arg::Ops(o), Arg::int(0)]),
            a => a,
        };
        self.alu_arg(Ops::REDUCE, src, arg)
    }
    /// `expand` to a full shape (the movement mixin's `_mop(EXPAND, shape)` on a scalar).
    pub fn expand_to(&self, shape: &[Sint]) -> UOp {
        self.mop_(Ops::EXPAND, MArg::Shape(shape.to_vec()))
    }

    /// `_mop`: build a movement op with its argument as shape srcs.
    pub fn mop_(&self, op: Ops, arg: MArg) -> UOp {
        if matches!(op, Ops::SHRINK | Ops::PAD) && matches!(&arg, MArg::Pairs(p) if p.is_empty()) {
            assert!(
                self.shape().is_empty(),
                "0 len arg only valid on zero length shape"
            );
            return self.clone();
        }
        if op == Ops::PERMUTE
            && let MArg::Shape(s) = &arg
            && s.iter()
                .enumerate()
                .all(|(i, x)| *x == Sint::Int(i as i128))
            && s.len() == self.ndim()
        {
            return self.clone();
        }
        let src_args: Vec<Vec<Sint>> = match (&arg, op) {
            (MArg::Shape(s), Ops::RESHAPE | Ops::EXPAND | Ops::PERMUTE) => vec![s.clone()],
            (MArg::Pairs(p), Ops::PAD | Ops::SHRINK) => {
                vec![
                    p.iter().map(|x| x.0.clone()).collect(),
                    p.iter().map(|x| x.1.clone()).collect(),
                ]
            }
            _ => panic!("{op} is not a MovementOp"),
        };
        let usrcs: Vec<UOp> = src_args.iter().map(|a| shape_to_shape_arg(a)).collect();
        let simplified = UOp::sink(usrcs, Arg::None).simplify();
        let mut src = vec![self.clone()];
        src.extend(simplified.src().iter().cloned());
        let ret = UOp::new(op, src, Arg::None);
        if op != Ops::PERMUTE && ret.shape() == self.shape() {
            let keep = match op {
                Ops::RESHAPE | Ops::EXPAND => true,
                _ => ret
                    .marg()
                    .as_pairs()
                    .iter()
                    .all(|(o, _)| *o == Sint::Int(0)),
            };
            if keep {
                return self.clone();
            }
        }
        ret
    }

    // *** symbolic ***

    /// `simplify`: rewrite with the symbolic rules.
    pub fn simplify(&self) -> UOp {
        if self.op() == Ops::CONST {
            return self.clone();
        }
        if self.op() == Ops::SINK
            && self.src().iter().all(|s| {
                s.op() == Ops::CONST
                    || (s.op() == Ops::STACK && s.src().iter().all(|x| x.op() == Ops::CONST))
            })
        {
            return self.clone();
        }
        if let Some(w) = self.0.c.simplified.get()
            && let Some(rc) = w.upgrade()
        {
            return UOp(rc);
        }
        let _c = helpers::Context::new(&[(&helpers::TRACK_MATCH_STATS, helpers::CVal::Int(0))]);
        let ret = super::pattern::graph_rewrite(
            self,
            &super::symbolic::symbolic(),
            None,
            false,
            Some("simplify"),
        );
        let _ = self.0.c.simplified.set(Rc::downgrade(&ret.0));
        ret
    }
    /// `ssimplify`: an int when the simplified UOp is a constant.
    pub fn ssimplify(&self) -> Sint {
        let ret = self.simplify();
        if ret.op() == Ops::CAST && ret.src()[0].op() == Ops::CONST {
            return Sint::Int(ret.dtype().konst(ret.src()[0].val()).as_int());
        }
        if ret.op() == Ops::CONST {
            Sint::Int(ret.val().as_int())
        } else {
            Sint::UOp(ret)
        }
    }
    pub fn substitute(&self, dvars: &HashMap<UOp, UOp>, name: Option<&str>, walk: bool) -> UOp {
        let dvars: HashMap<UOp, UOp> = dvars
            .iter()
            .filter(|(k, v)| k != v)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if dvars.is_empty() {
            return self.clone();
        }
        super::pattern::substitute(self, dvars, name, walk)
    }

    pub fn const_factor(&self) -> i128 {
        match self.op() {
            Ops::CONST => self.val().as_int(),
            Ops::ADD => num_gcd(self.src()[0].const_factor(), self.src()[1].const_factor()),
            Ops::MUL => {
                if self.src()[0].op() == Ops::CONST {
                    self.src()[0].val().as_int()
                } else if self.src()[1].op() == Ops::CONST {
                    self.src()[1].val().as_int()
                } else {
                    1
                }
            }
            _ => 1,
        }
    }
    pub fn divides(&self, v: i128) -> Option<UOp> {
        if v == 1 {
            return Some(self.clone());
        }
        match self.op() {
            Ops::CONST => {
                let x = self.val().as_int();
                if x.rem_euclid(v) == 0 {
                    Some(self.const_like(Const::Int(floordiv(x, v))))
                } else {
                    None
                }
            }
            Ops::ADD => {
                let d0 = self.src()[0].divides(v)?;
                let d1 = self.src()[1].divides(v)?;
                Some(d0.add(&d1))
            }
            Ops::MUL => {
                if let Some(d0) = self.src()[0].divides(v) {
                    return Some(d0.mul(&self.src()[1]));
                }
                self.src()[1].divides(v).map(|d1| self.src()[0].mul(&d1))
            }
            _ => None,
        }
    }
    /// `pop_const`: (rest, constant) of `x op c`.
    pub fn pop_const(&self, op: Ops) -> (UOp, Const) {
        if self.op() == op && self.src()[1].op() == Ops::CONST {
            (self.src()[0].clone(), self.src()[1].val())
        } else {
            (self.clone(), identity_element(op, self.dtype()))
        }
    }
    pub fn split_uop(&self, sep: Ops) -> Vec<UOp> {
        let mut out = vec![];
        let mut stack = vec![self.clone()];
        while let Some(u) = stack.pop() {
            if u.op() == sep {
                stack.extend(u.src().iter().rev().cloned());
            } else {
                out.push(u);
            }
        }
        out
    }

    /// `_eval`: the single value of a UOp whose bounds agree.
    pub fn eval_const(&self) -> Const {
        let simple = self.simplify();
        let (lo, hi) = simple.min_max();
        if !lo.py_eq(hi) {
            panic!(
                "ValueError: eval failed to be a single number, range is {lo} to {hi} in {simple:?}"
            );
        }
        lo
    }
    /// `bool(uop)`
    pub fn eval_bool(&self) -> bool {
        assert_eq!(self.dtype(), DType::Bool, "eval with wrong dtype {self:?}");
        self.eval_const().truthy()
    }
    /// `int(uop)`
    pub fn eval_int(&self) -> i128 {
        assert!(
            dtypes::WINTS.contains(&self.dtype()),
            "eval with wrong dtype {self:?}"
        );
        self.eval_const().as_int()
    }

    pub fn vmin(&self) -> Const {
        self.min_max().0
    }
    pub fn vmax(&self) -> Const {
        self.min_max().1
    }
    pub fn overflows(&self, dtype: DType) -> bool {
        self.vmin().py_lt(dtype.min_value()) || dtype.max_value().py_lt(self.vmax())
    }
    /// `_min_max`: the value bounds.
    pub fn min_max(&self) -> (Const, Const) {
        if let Some(v) = self.0.c.min_max.get() {
            return *v;
        }
        // `_min_max` is a lazy cached_property: compute first, in post order, just the srcs its rule
        // reads, so deep graphs don't recurse and unread srcs are never evaluated
        let mut stack = vec![self.clone()];
        while let Some(node) = stack.last().cloned() {
            if node.0.c.min_max.get().is_some() {
                stack.pop();
                continue;
            }
            let missing: Vec<UOp> = min_max_deps(&node)
                .iter()
                .filter(|s| s.0.c.min_max.get().is_none())
                .cloned()
                .collect();
            if missing.is_empty() {
                let v = compute_min_max(&node);
                let _ = node.0.c.min_max.set(v);
                stack.pop();
            } else {
                stack.extend(missing.into_iter().rev());
            }
        }
        *self.0.c.min_max.get().unwrap()
    }
}

impl UOp {
    /// `const_like(b, dtype)`: a CONST at `dtype`, expanded to this shape.
    pub fn const_like_dt(&self, b: Const, dtype: DType) -> UOp {
        let ret = UOp::konst(b, Some(dtype));
        match self.shape_opt() {
            Some(s) if !s.is_empty() && ret.shape_opt().as_deref() != Some(&s[..]) => {
                ret.expand_to(&s)
            }
            _ => ret,
        }
    }
    /// `x.tuplize < y.tuplize`: compare `(op.value, repr(arg), dtype, *src.tuplize)` as Python
    /// tuples, where equal subtrees are the same node.
    pub fn tuplize_cmp(&self, o: &UOp) -> std::cmp::Ordering {
        use std::cmp::Ordering::*;
        if self == o {
            return Equal;
        }
        let c = self
            .op()
            .value()
            .cmp(&o.op().value())
            .then_with(|| self.arg().repr().cmp(&o.arg().repr()));
        let c = c.then_with(|| self.dtype().cmp(&o.dtype()));
        if c != Equal {
            return c;
        }
        for (a, b) in self.src().iter().zip(o.src()) {
            if a != b {
                return a.tuplize_cmp(b);
            }
        }
        self.src().len().cmp(&o.src().len())
    }
    /// `_bool_slice`: the bool UOps in the backward slice.
    fn bool_slice_inner(&self) -> Rc<std::collections::HashSet<UOp>> {
        recursive(
            self,
            |c| &c.bool_slice,
            |u| {
                let mut set = std::collections::HashSet::new();
                for s in u.src() {
                    set.extend(s.bool_slice().iter().cloned());
                }
                Rc::new(set)
            },
        )
    }
    /// `bool_slice`: the bool UOps in the backward slice with self.
    pub fn bool_slice(&self) -> Rc<std::collections::HashSet<UOp>> {
        let inner = self.bool_slice_inner();
        if self.dtype() == DType::Bool {
            let mut set = (*inner).clone();
            set.insert(self.clone());
            Rc::new(set)
        } else {
            inner
        }
    }
    /// `UOp.gcd(*uops)`: the common factor, the explicit coefficients stripped.
    pub fn gcd(uops: &[UOp]) -> UOp {
        let (terms, mut factors): (Vec<UOp>, Vec<i128>) = uops
            .iter()
            .map(|u| {
                let (t, f) = u.pop_const(Ops::MUL);
                (t, f.as_int())
            })
            .unzip();
        // a Counter intersection keeps the first counter's order
        let mut count: Vec<(UOp, usize)> = counter(&terms[0].split_uop(Ops::MUL));
        for t in &terms[1..] {
            let other = counter(&t.split_uop(Ops::MUL));
            count = count
                .into_iter()
                .filter_map(|(e, n)| {
                    let m = other
                        .iter()
                        .find(|(x, _)| *x == e)
                        .map(|(_, m)| *m)
                        .unwrap_or(0);
                    let k = n.min(m);
                    (k > 0).then_some((e, k))
                })
                .collect();
        }
        if count.is_empty() {
            factors = uops.iter().map(UOp::const_factor).collect();
        }
        let g = factors.iter().fold(0i128, |a, &b| num_gcd(a, b));
        let mut ret = uops[0].const_like(Const::Int(g));
        for (e, n) in count {
            for _ in 0..n {
                ret = ret.mul(&e);
            }
        }
        ret
    }
    pub fn divide_exact(&self, v: &UOp) -> Option<UOp> {
        if self == v {
            return Some(self.const_like(Const::Int(1)));
        }
        if v.op() == Ops::CONST {
            return self.divides(v.val().as_int());
        }
        if self.op() == Ops::ADD {
            let s0 = self.src()[0].divide_exact(v)?;
            let s1 = self.src()[1].divide_exact(v)?;
            return Some(s0.add(&s1));
        }
        if self.op() == Ops::MUL {
            let ((fac, c), (div_fac, div_c)) = (self.pop_const(Ops::MUL), v.pop_const(Ops::MUL));
            let (c, div_c) = (c.as_int(), div_c.as_int());
            let mut new_count: Vec<(UOp, i64)> = counter(&fac.split_uop(Ops::MUL))
                .into_iter()
                .map(|(u, n)| (u, n as i64))
                .collect();
            for d in div_fac.split_uop(Ops::MUL) {
                match new_count.iter_mut().find(|(u, _)| *u == d) {
                    Some((_, n)) => *n -= 1,
                    None => new_count.push((d, -1)),
                }
            }
            if floormod(c, div_c) == 0 && new_count.iter().all(|(_, n)| *n >= 0) {
                let mut ret = self.const_like(Const::Int(floordiv(c, div_c)));
                for (e, n) in new_count {
                    for _ in 0..n {
                        ret = ret.mul(&e);
                    }
                }
                return Some(ret);
            }
        }
        None
    }
    /// `index(*srcs)`: an INDEX, or a lane of a STACK for a const index.
    pub fn index(&self, srcs: &[UOp]) -> UOp {
        if srcs.len() == 1 && srcs[0].op() == Ops::CONST && self.op() == Ops::STACK {
            return self.src()[srcs[0].val().as_int() as usize].clone();
        }
        let mut v = vec![self.clone()];
        v.extend_from_slice(srcs);
        let ret = UOp::new(Ops::INDEX, v, Arg::None);
        if self.base().is_invalid() {
            UOp::invalid().expand(&ret.shape())
        } else {
            ret
        }
    }
    /// `shard_shape`: the shape of one shard.
    pub fn shard_shape(&self) -> Shape {
        match self.device() {
            Some(Device::Multi(_)) => panic!("not ported yet: shard_shape of a multi-device UOp"),
            _ => self.shape(),
        }
    }
    pub fn max_shard_shape(&self) -> Vec<i128> {
        to_max_shape(&self.shard_shape())
    }
    /// `UOp.alloc(shape, dtype, slot, addrspace)` on one device, with the slot given.
    pub fn alloc(shape: &[Sint], dtype: DType, slot: i128, addrspace: AddrSpace) -> UOp {
        let size: i128 = to_max_shape(shape).into_iter().product();
        let mut p = ParamArg::new(slot, super::super::dtype::strong_dtype(dtype));
        p.addrspace = addrspace;
        let ret = UOp::new(
            Ops::ALLOC,
            vec![shape_to_shape_arg(&[Sint::Int(size)])],
            p.into(),
        );
        if shape.is_empty() {
            ret.reshape(&[])
        } else {
            ret.view_as(shape)
        }
    }
    /// `alloc_like(slot, addrspace)`
    pub fn alloc_like(&self, slot: i128, addrspace: AddrSpace) -> UOp {
        let shape: Vec<Sint> = self.max_shard_shape().into_iter().map(Sint::Int).collect();
        UOp::alloc(&shape, self.dtype(), slot, addrspace)
    }
    /// `view_as(shape)`: flat storage viewed as `shape` (the sharded `axis` form is not ported yet).
    pub fn view_as(&self, shape: &[Sint]) -> UOp {
        let max_shape: Vec<Sint> = to_max_shape(shape).into_iter().map(Sint::Int).collect();
        let mut ret = if shape.is_empty() {
            self.clone()
        } else {
            self.reshape(&max_shape)
        };
        if max_shape != shape {
            ret = ret.shrink_to(&shape.iter().cloned().map(Some).collect::<Vec<_>>());
        }
        ret
    }
    /// `bufferize(*args, arg=arg)`
    pub fn bufferize(&self, srcs: &[UOp], arg: Arg) -> UOp {
        let mut v = vec![self.clone()];
        v.extend_from_slice(srcs);
        UOp::new(Ops::STAGE, v, arg)
    }
    /// `vconst_like(b)`: for use after movement ops have been removed
    pub fn vconst_like(&self, b: Const) -> UOp {
        UOp::konst(b, Some(self.dtype())).broadcast(self.max_numel() as usize)
    }
    /// `index(*ints)`: each int a weakint CONST.
    pub fn index_ints(&self, idx: &[i128]) -> UOp {
        self.index(&idx.iter().map(|&i| UOp::konst_int(i)).collect::<Vec<_>>())
    }
    /// `reduce(*src, arg=op)`: an `Ops` arg becomes `(op, 0)`.
    pub fn reduce(&self, srcs: &[UOp], op: Ops) -> UOp {
        self.reduce_arg(srcs, Arg::tuple([Arg::Ops(op), Arg::int(0)]))
    }
    /// `reduce(*src, arg=arg)`
    pub fn reduce_arg(&self, srcs: &[UOp], arg: Arg) -> UOp {
        let mut v = vec![self.clone()];
        v.extend_from_slice(srcs);
        UOp::new(Ops::REDUCE, v, arg)
    }
    /// `body`: the body of a CALL, the program, copy or function reference being called (its first src)
    pub fn body(&self) -> UOp {
        assert!(
            self.op() == Ops::CALL,
            "RuntimeError: body requested, but {} is not a CALL",
            self.op()
        );
        self.src()[0].clone()
    }
    /// `is_inline_call`
    pub fn is_inline_call(&self) -> bool {
        self.op() == Ops::CALL
            && self.src()[0].op() == Ops::SINK
            && self.src()[0].arg().is_none()
            && !self.arg().as_call().precompile
    }
    /// `index(*srcs, arg=arg)`
    pub fn index_with(&self, srcs: &[UOp], arg: Arg) -> UOp {
        if srcs.len() == 1 && srcs[0].op() == Ops::CONST && self.op() == Ops::STACK {
            return self.src()[srcs[0].val().as_int() as usize].clone();
        }
        let mut v = vec![self.clone()];
        v.extend_from_slice(srcs);
        let ret = UOp::new(Ops::INDEX, v, arg);
        if self.base().is_invalid() {
            UOp::invalid().expand(&ret.shape())
        } else {
            ret
        }
    }
    /// `store(src, gate)`: a value broadcasts to its target.
    pub fn store(&self, src: &UOp, gate: Option<&UOp>) -> UOp {
        let src = if src.shape_opt().is_some() {
            src.broadcast_to(&self.shape())
        } else {
            src.clone()
        };
        let mut v = vec![self.clone(), src];
        v.extend(gate.cloned());
        UOp::new(Ops::STORE, v, Arg::None)
    }
    pub fn store_const(&self, c: Const, gate: Option<&UOp>) -> UOp {
        let mut v = vec![self.clone(), self.const_like(c)];
        v.extend(gate.cloned());
        UOp::new(Ops::STORE, v, Arg::None)
    }
}

/// `collections.Counter(items)` in insertion order.
fn counter(items: &[UOp]) -> Vec<(UOp, usize)> {
    let mut out: Vec<(UOp, usize)> = vec![];
    for u in items {
        match out.iter_mut().find(|(x, _)| x == u) {
            Some((_, n)) => *n += 1,
            None => out.push((u.clone(), 1)),
        }
    }
    out
}

impl MovementMixin for UOp {
    fn mop(&self, op: Ops, arg: MArg) -> UOp {
        self.mop_(op, arg)
    }
    fn shape(&self) -> Shape {
        UOp::shape(self)
    }
}

impl DTypeMixin for UOp {
    fn dtype(&self) -> DType {
        UOp::dtype(self)
    }
    /// `DTypeMixin.cast`: a CAST unless the dtype already matches.
    fn cast(&self, dtype: DType) -> UOp {
        if UOp::dtype(self) == dtype {
            self.clone()
        } else {
            self.alu_arg(Ops::CAST, &[], Arg::DType(dtype))
        }
    }
    fn bitcast(&self, dtype: DType) -> UOp {
        let dt = UOp::dtype(self);
        if dtypes::WEAKS.contains(&dt) || dtypes::WEAKS.contains(&dtype) {
            panic!("RuntimeError: bitcast requires concrete dtypes, got {dt} -> {dtype}");
        }
        if dt == dtype {
            self.clone()
        } else {
            self.alu_arg(Ops::BITCAST, &[], Arg::DType(dtype))
        }
    }
}

impl ElementwiseMixin for UOp {
    fn alu(&self, op: Ops, src: &[UOp]) -> UOp {
        self.alu_arg(op, src, Arg::None)
    }
    /// `UOp.ufix`: only a Python constant becomes a CONST.
    fn ufix(&self, x: Operand<UOp>) -> UOp {
        match x {
            Operand::T(u) => u,
            Operand::C(c) => UOp::konst(c, None),
        }
    }
    fn broadcasted(&self, y: Operand<UOp>, reverse: bool) -> (UOp, UOp) {
        let y = self.ufix(y);
        let (x, y) = if reverse {
            (y, self.clone())
        } else {
            (self.clone(), y)
        };
        broadcasted(&x, &y)
    }
    /// `UOp.const_like(b)`: a CONST at this dtype, expanded to this shape.
    fn const_like(&self, b: Const) -> UOp {
        let ret = UOp::konst(b, Some(UOp::dtype(self)));
        match self.shape_opt() {
            Some(s) if !s.is_empty() && ret.shape_opt().as_deref() != Some(&s[..]) => {
                ret.expand_to(&s)
            }
            _ => ret,
        }
    }
}

impl From<UOp> for Operand<UOp> {
    fn from(u: UOp) -> Self {
        Operand::T(u)
    }
}

/// `ElementwiseMixin._broadcasted` with `_promote`, for two UOps.
pub fn broadcasted(x: &UOp, y: &UOp) -> (UOp, UOp) {
    let out = least_upper_dtype(&[x.dtype(), y.dtype()]);
    (promote(x, out), promote(y, out))
}

fn remint(u: &UOp, dt: DType) -> UOp {
    if u.op() == Ops::CONST {
        return u.ccast(dt);
    }
    let mut src = u.src().to_vec();
    src[0] = remint(&src[0], dt);
    u.with_src(src)
}

/// `_promote`: weak consts stay weak (possibly weakint -> weakfloat); anything else casts.
pub fn promote(t: &UOp, out: DType) -> UOp {
    if t.dtype() == out || t.base().is_invalid() {
        return t.clone();
    }
    if dtypes::WEAKS.contains(&t.dtype()) && t.base().op() == Ops::CONST {
        let dt = super::super::dtype::weak_dtype(out);
        return if t.dtype() == dt {
            t.clone()
        } else {
            remint(t, dt)
        };
    }
    t.cast(out)
}

fn num_gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `shape_to_shape_arg`: a shape as one CONST/sint UOp or a STACK of them.
pub fn shape_to_shape_arg(arg: &[Sint]) -> UOp {
    let src: Vec<UOp> = arg
        .iter()
        .map(|x| match x {
            Sint::UOp(u) => u.clone(),
            Sint::Int(i) => UOp::konst_int(*i),
        })
        .collect();
    for x in &src {
        if !dtypes::is_int(x.dtype()) {
            panic!("shape must be int, got {} in {arg:?}", x.dtype());
        }
    }
    if src.len() == 1 {
        src[0].clone()
    } else {
        UOp::new(Ops::STACK, src, Arg::None)
    }
}

/// `identity_element(op, dt)`.
pub fn identity_element(op: Ops, dt: DType) -> Const {
    dt.konst(match op {
        Ops::ADD => Const::Int(0),
        Ops::MUL => Const::Int(1),
        Ops::MAX => dt.min_value(),
        _ => panic!("no identity element for {op}"),
    })
}

/// `wrapped`: unsigned arithmetic wraps mod 2^n, so its interval holds only if it fits.
fn wrapped(dt: DType, lo: Const, hi: Const) -> (Const, Const) {
    if !dtypes::is_unsigned(dt) || (Const::Int(0).py_le(lo) && hi.py_le(dt.max_value())) {
        (lo, hi)
    } else {
        (dt.min_value(), dt.max_value())
    }
}

fn cmin(v: &[Const]) -> Const {
    v.iter()
        .copied()
        .reduce(|a, b| if b.py_lt(a) { b } else { a })
        .unwrap()
}
fn cmax(v: &[Const]) -> Const {
    v.iter()
        .copied()
        .reduce(|a, b| if a.py_lt(b) { b } else { a })
        .unwrap()
}

/// The srcs whose bounds `compute_min_max` reads for this node.
fn min_max_deps(u: &UOp) -> &[UOp] {
    use Ops::*;
    let (op, src) = (u.op(), u.src());
    if group::BINARY.contains(op) && !dtypes::is_float(u.dtype()) {
        return &src[..2];
    }
    if op == WHERE {
        return &src[1..3];
    }
    if group::DEFINES.contains(op) && matches!(u.arg(), Arg::Param(p) if p.vmin_vmax.is_some()) {
        return &[];
    }
    if matches!(op, RANGE | SPECIAL) && u.dtype() != DType::Void {
        return &src[..1];
    }
    if op == STACK {
        return src;
    }
    if op == CONST || op == LOAD {
        return &[];
    }
    if op == PAD
        || op == CAST
        || group::MOVEMENT
            .with(&[INDEX, STAGE, AFTER, DETACH, COPY, CONTIGUOUS_BACKWARD])
            .contains(op)
    {
        return &src[..1];
    }
    &[]
}

fn compute_min_max(u: &UOp) -> (Const, Const) {
    use Const::*;
    use Ops::*;
    let dt = u.dtype();
    let src = u.src();
    let op = u.op();
    if group::BINARY.contains(op) && !dtypes::is_float(dt) {
        let ((s0_vmin, s0_vmax), (s1_vmin, s1_vmax)) = (src[0].min_max(), src[1].min_max());
        let all_int = |v: &[Const]| v.iter().all(|c| matches!(c, Int(_) | Bool(_)));
        let i = Const::as_int;
        match op {
            ADD => return wrapped(dt, s0_vmin.py_add(s1_vmin), s0_vmax.py_add(s1_vmax)),
            SUB => return wrapped(dt, s0_vmin.py_sub(s1_vmax), s0_vmax.py_sub(s1_vmin)),
            AND if dtypes::is_int(dt)
                && s1_vmin.strict_eq(s1_vmax)
                && (Int(0).py_le(s0_vmin) || Int(0).py_le(s1_vmax)) =>
            {
                return if s0_vmin.py_lt(Int(0)) {
                    (Int(0), s1_vmax)
                } else {
                    let m = i(s1_vmax) & ((1i128 << helpers::bit_length(i(s0_vmax))) - 1);
                    (Int(0), cmin(&[s0_vmax, Int(m)]))
                };
            }
            MUL => {
                let vals = [
                    s0_vmin.py_mul(s1_vmin),
                    s0_vmin.py_mul(s1_vmax),
                    s0_vmax.py_mul(s1_vmin),
                    s0_vmax.py_mul(s1_vmax),
                ];
                return wrapped(dt, cmin(&vals), cmax(&vals));
            }
            SHL if s1_vmin.strict_eq(s1_vmax) && all_int(&[s0_vmin, s0_vmax, s1_vmin]) => {
                let sh = i(s1_vmin);
                let shl = |x: i128| {
                    if (0..127).contains(&sh) {
                        x.checked_shl(sh as u32).unwrap_or(i128::MAX)
                    } else {
                        x
                    }
                };
                return wrapped(dt, Int(shl(i(s0_vmin))), Int(shl(i(s0_vmax))));
            }
            SHR if s1_vmin.strict_eq(s1_vmax) && all_int(&[s0_vmin, s0_vmax, s1_vmin]) => {
                let sh = i(s1_vmin).clamp(0, 127) as u32;
                return (Int(i(s0_vmin) >> sh), Int(i(s0_vmax) >> sh));
            }
            TRUNCMOD => {
                let c = s1_vmin;
                if c.strict_eq(s1_vmax) && Int(0).py_lt(c) {
                    let c = i(c);
                    let (a, b) = (i(s0_vmin), i(s0_vmax));
                    return (
                        Int(if a > 0 {
                            0
                        } else if 0 >= a && a > -c {
                            a
                        } else {
                            -(c - 1)
                        }),
                        Int(if b < 0 {
                            0
                        } else if 0 <= b && b < c {
                            b
                        } else {
                            c - 1
                        }),
                    );
                }
                if Int(0).py_lt(s1_vmin) {
                    let m = i(s1_vmax) - 1;
                    return if Int(0).py_le(s0_vmin) {
                        (Int(0), Int(m))
                    } else if s0_vmax.py_le(Int(0)) {
                        (Int(-m), Int(0))
                    } else {
                        (Int(-m), Int(m))
                    };
                }
                if s1_vmax.py_lt(Int(0)) {
                    let m = -i(s1_vmin) - 1;
                    return if Int(0).py_le(s0_vmin) {
                        (Int(0), Int(m))
                    } else if s0_vmax.py_le(Int(0)) {
                        (Int(-m), Int(0))
                    } else {
                        (Int(-m), Int(m))
                    };
                }
            }
            TRUNCDIV => {
                assert!(all_int(&[s0_vmin, s0_vmax, s1_vmin, s1_vmax]));
                if i(s1_vmin) * i(s1_vmax) > 0 {
                    let vals: Vec<Const> = [
                        (s0_vmin, s1_vmin),
                        (s0_vmin, s1_vmax),
                        (s0_vmax, s1_vmin),
                        (s0_vmax, s1_vmax),
                    ]
                    .iter()
                    .map(|(a, b)| Int(cdiv(i(*a), i(*b))))
                    .collect();
                    return (cmin(&vals), cmax(&vals));
                }
            }
            DIV => {
                assert!(all_int(&[s0_vmin, s0_vmax, s1_vmin, s1_vmax]));
                if i(s0_vmin) > i(s0_vmax) {
                    return (Int(0), Int(0));
                }
                if i(s1_vmin) * i(s1_vmax) > 0 {
                    let vals: Vec<Const> = [
                        (s0_vmin, s1_vmin),
                        (s0_vmin, s1_vmax),
                        (s0_vmax, s1_vmin),
                        (s0_vmax, s1_vmax),
                    ]
                    .iter()
                    .map(|(a, b)| Int(floordiv(i(*a), i(*b))))
                    .collect();
                    return (cmin(&vals), cmax(&vals));
                }
            }
            MOD => {
                assert!(all_int(&[s0_vmin, s0_vmax, s1_vmin, s1_vmax]));
                let (a, b) = (i(s0_vmin), i(s0_vmax));
                if a > b {
                    return (Int(0), Int(0));
                }
                let c = i(s1_vmin);
                if c == i(s1_vmax) && c > 0 {
                    return if floordiv(a, c) == floordiv(b, c) {
                        (Int(floormod(a, c)), Int(floormod(b, c)))
                    } else {
                        (Int(0), Int(c - 1))
                    };
                }
                if c == i(s1_vmax) && c < 0 {
                    return if floordiv(a, c) == floordiv(b, c) {
                        (Int(floormod(a, c)), Int(floormod(b, c)))
                    } else {
                        (Int(c + 1), Int(0))
                    };
                }
                if c > 0 {
                    return (Int(0), Int(i(s1_vmax) - 1));
                }
                if i(s1_vmax) < 0 {
                    return (Int(c + 1), Int(0));
                }
            }
            _ => {}
        }
        if op == XOR
            && s1_vmin.strict_eq(Int(-1))
            && s1_vmax.strict_eq(Int(-1))
            && matches!(s0_vmin, Int(_))
            && matches!(s0_vmax, Int(_))
        {
            return wrapped(dt, Int(!i(s0_vmax)), Int(!i(s0_vmin)));
        }
        if matches!(op, OR | XOR)
            && dtypes::is_int(dt)
            && Int(0).py_le(s0_vmin)
            && Int(0).py_le(s1_vmin)
        {
            let m = i(cmax(&[s0_vmax, s1_vmax]));
            return (Int(0), Int((1i128 << helpers::bit_length(m)) - 1));
        }
        if op == MAX {
            return (cmax(&[s0_vmin, s1_vmin]), cmax(&[s0_vmax, s1_vmax]));
        }
        let src_float = dtypes::is_float(src[0].dtype());
        if op == CMPLT {
            return (
                Bool(s0_vmax.py_lt(s1_vmin) && !src_float),
                Bool(s0_vmin.py_lt(s1_vmax)),
            );
        }
        if op == CMPEQ {
            let all_eq = s0_vmin.py_eq(s0_vmax) && s0_vmax.py_eq(s1_vmin) && s1_vmin.py_eq(s1_vmax);
            return (
                Bool(all_eq && !src_float),
                Bool(!(s0_vmax.py_lt(s1_vmin) || s1_vmax.py_lt(s0_vmin))),
            );
        }
        if op == OR && dt == DType::Bool {
            return (py_or(s0_vmin, s1_vmin), py_or(s0_vmax, s1_vmax));
        }
        if op == AND && dt == DType::Bool {
            return (py_and(s0_vmin, s1_vmin), py_and(s0_vmax, s1_vmax));
        }
    }
    if op == WHERE {
        if dtypes::is_int(dt) && src[0].op() == CMPLT && src[0].src() == &src[1..] {
            return (
                cmin(&[src[1].vmin(), src[2].vmin()]),
                cmin(&[src[1].vmax(), src[2].vmax()]),
            );
        }
        return (
            cmin(&[src[1].vmin(), src[2].vmin()]),
            cmax(&[src[1].vmax(), src[2].vmax()]),
        );
    }
    if op == Ops::BINARY {
        // tinygrad reads `self.arg.vmin_vmax` off the BINARY's bytes
        panic!("AttributeError: 'bytes' object has no attribute 'vmin_vmax'");
    }
    if group::DEFINES.contains(op)
        && let Arg::Param(p) = u.arg()
        && let Some(v) = p.vmin_vmax
    {
        return v;
    }
    if matches!(op, RANGE | SPECIAL) && dt != DType::Void {
        return (Int(0), src[0].sub(1).vmax());
    }
    if op == STACK {
        let mins: Vec<Const> = src.iter().map(UOp::vmin).collect();
        let maxs: Vec<Const> = src.iter().map(UOp::vmax).collect();
        return (cmin(&mins), cmax(&maxs));
    }
    if op == LOAD
        && src.len() == 1
        && src[0].op() == INDEX
        && src[0].buf_uop().op() == Ops::BINARY
        && src[0].src()[1..]
            .iter()
            .all(|c| c.get_valid() == UOp::konst(Bool(true), None))
        && let Arg::Bytes(b) = src[0].buf_uop().arg()
    {
        let vals = unpack_scalars(b, dt);
        return (cmin(&vals), cmax(&vals));
    }
    if op == CONST {
        let v = u.val();
        if v != Invalid && !matches!(v, Float(f) if f.is_nan()) {
            return (v, v);
        }
    }
    if op == PAD
        || (op == INDEX
            && !src[1..]
                .iter()
                .all(|c| c.get_valid() == UOp::konst(Bool(true), None)))
    {
        return (
            cmin(&[src[0].vmin(), Int(0)]),
            cmax(&[src[0].vmax(), Int(0)]),
        );
    }
    if group::MOVEMENT
        .with(&[INDEX, STAGE, AFTER, DETACH, COPY, CONTIGUOUS_BACKWARD])
        .contains(op)
    {
        return src[0].min_max();
    }
    if op == CAST && dtypes::is_float(dt) {
        let (a, b) = src[0].min_max();
        let (smin, smax) = (
            truncate(dt, Float(a.as_float())).as_float(),
            truncate(dt, Float(b.as_float())).as_float(),
        );
        if !smin.is_nan() && !smax.is_nan() {
            return (Float(smin), Float(smax));
        }
    }
    if op == CAST && dtypes::is_int(dt) {
        let (a, b) = src[0].min_max();
        let tr = |v: Const| match v {
            Float(f) if f.is_finite() => Int(f.trunc() as i128),
            Bool(b) => Int(b as i128),
            other => other,
        };
        let (smin, smax) = (tr(a), tr(b));
        if dt.min_value().py_le(smin) && smax.py_le(dt.max_value()) {
            return (smin, smax);
        }
        if dtypes::is_float(src[0].dtype())
            && !dtypes::is_unsigned(dt)
            && smin.py_le(dt.max_value())
            && dt.min_value().py_le(smax)
        {
            return (cmax(&[dt.min_value(), smin]), cmin(&[smax, dt.max_value()]));
        }
    }
    (dt.min_value(), dt.max_value())
}

fn py_or(a: Const, b: Const) -> Const {
    if a.truthy() { a } else { b }
}
fn py_and(a: Const, b: Const) -> Const {
    if a.truthy() { b } else { a }
}

fn unpack_scalars(b: &[u8], dt: DType) -> Vec<Const> {
    let n = dt.itemsize();
    b.chunks_exact(n)
        .map(|c| {
            let mut bits = 0u64;
            for (k, byte) in c.iter().enumerate() {
                bits |= (*byte as u64) << (8 * k);
            }
            super::super::dtype::bitcast(Const::Int(bits as i128), uint_of(n), dt)
        })
        .collect()
}

fn uint_of(n: usize) -> DType {
    match n {
        1 => DType::U8,
        2 => DType::U16,
        4 => DType::U32,
        _ => DType::U64,
    }
}

// ---------------------------------------------------------------------------------------------
// ops in python

/// A Python constant or a tuple of them (`ConstLike` without the Variable): a STACK of CONSTs
/// is a tuple.
#[derive(Clone, Debug, PartialEq)]
pub enum ConstLike {
    C(Const),
    T(Vec<ConstLike>),
}

impl From<Const> for ConstLike {
    fn from(c: Const) -> Self {
        ConstLike::C(c)
    }
}

fn flat_consts(b: &ConstLike) -> Vec<Const> {
    match b {
        ConstLike::C(c) => vec![*c],
        ConstLike::T(t) => t.iter().flat_map(flat_consts).collect(),
    }
}

impl ConstLike {
    pub fn scalar(&self) -> Const {
        match self {
            ConstLike::C(c) => *c,
            ConstLike::T(_) => panic!("expected a scalar, got a tuple"),
        }
    }
}

/// `exec_alu(op, dtype, operands)`: tuples evaluate lane by lane.
pub fn exec_alu_v(op: Ops, dtype: DType, operands: &[ConstLike]) -> ConstLike {
    let count = operands
        .iter()
        .filter_map(|x| {
            if let ConstLike::T(t) = x {
                Some(t.len())
            } else {
                None
            }
        })
        .max();
    match count {
        None => ConstLike::C(exec_alu(
            op,
            dtype,
            &operands.iter().map(ConstLike::scalar).collect::<Vec<_>>(),
        )),
        Some(n) => ConstLike::T(
            (0..n)
                .map(|i| {
                    let lane: Vec<ConstLike> = operands
                        .iter()
                        .map(|x| {
                            if let ConstLike::T(t) = x {
                                t[i].clone()
                            } else {
                                x.clone()
                            }
                        })
                        .collect();
                    exec_alu_v(op, dtype, &lane)
                })
                .collect(),
        ),
    }
}

/// `exec_alu` on scalars: `python_alu` with plain Python floats (nan != nan), truncated to `dtype`.
///
/// Ints are Python's unbounded ints: a concrete int dtype truncates the result, and wrapping
/// `i128` arithmetic gives the same low bits. A weak dtype keeps the value, saturated at `i128`.
/// helpers.cdiv: `abs(x)//abs(y)*(1,-1)[x*y<0] if y != 0 else 0`.
fn py_cdiv(x: Const, y: Const) -> Const {
    if y.py_eq(Const::Int(0)) {
        return Const::Int(0);
    }
    let neg = x.py_mul(y).py_lt(Const::Int(0));
    x.py_abs()
        .py_floordiv(y.py_abs())
        .py_mul(Const::Int(if neg { -1 } else { 1 }))
}

/// helpers.floordiv: `x//y if y != 0 else 0`.
fn py_floordiv0(x: Const, y: Const) -> Const {
    if y.py_eq(Const::Int(0)) {
        Const::Int(0)
    } else {
        x.py_floordiv(y)
    }
}

pub fn exec_alu(op: Ops, dtype: DType, operands: &[Const]) -> Const {
    use Const::*;
    use Ops::*;
    if group::BINARY.contains(op) && operands.contains(&Invalid) {
        return Invalid;
    }
    let wrap = dtypes::INTS.contains(&dtype);
    let f = |c: Const| c.as_float();
    let intlike = |c: Const| matches!(c, Int(_) | Bool(_));
    let arith = |a: Const,
                 b: Const,
                 iop: fn(i128, i128) -> (i128, bool),
                 sat: fn(i128, i128) -> i128,
                 fop: fn(f64, f64) -> f64| {
        if intlike(a) && intlike(b) {
            Int(if wrap {
                iop(a.as_int(), b.as_int()).0
            } else {
                sat(a.as_int(), b.as_int())
            })
        } else {
            Float(fop(f(a), f(b)))
        }
    };
    let ieee_eq = |a: Const, b: Const| {
        if intlike(a) && intlike(b) {
            a.as_int() == b.as_int()
        } else {
            f(a) == f(b)
        }
    };
    let ret = match op {
        LOG2 => {
            let x = f(operands[0]);
            Float(if x > 0.0 {
                x.log2()
            } else if x == 0.0 {
                f64::NEG_INFINITY
            } else {
                f64::NAN
            })
        }
        EXP2 => match operands[0] {
            x if intlike(x) && x.as_int() >= 0 => {
                let i = x.as_int();
                if i < 127 {
                    Int(1i128 << i)
                } else if wrap {
                    // 2**i keeps no bits below the dtype's width
                    Int(0)
                } else if dtype == DType::WeakInt {
                    // a Python int past i128: the saturated stand-in
                    Int(i128::MAX)
                } else {
                    Float(2f64.powi(i.min(2000) as i32))
                }
            }
            x => Float(2f64.powf(f(x))),
        },
        SQRT => {
            let x = f(operands[0]);
            Float(if x >= 0.0 { x.sqrt() } else { f64::NAN })
        }
        RECIP => {
            let x = f(operands[0]);
            Float(if x != 0.0 {
                1.0 / x
            } else {
                f64::INFINITY.copysign(x)
            })
        }
        SIN => {
            let x = f(operands[0]);
            Float(if x.is_infinite() { f64::NAN } else { x.sin() })
        }
        POW => safe_pow(operands[0], operands[1], wrap),
        TRUNC => match operands[0] {
            Float(x) => Float(x.trunc()),
            x => x,
        },
        NEG => match operands[0] {
            Float(x) => Float(-x),
            x => Int(if wrap {
                x.as_int().wrapping_neg()
            } else {
                x.as_int().saturating_neg()
            }),
        },
        ADD => arith(
            operands[0],
            operands[1],
            i128::overflowing_add,
            i128::saturating_add,
            |a, b| a + b,
        ),
        SUB => arith(
            operands[0],
            operands[1],
            i128::overflowing_sub,
            i128::saturating_sub,
            |a, b| a - b,
        ),
        MUL => arith(
            operands[0],
            operands[1],
            i128::overflowing_mul,
            i128::saturating_mul,
            |a, b| a * b,
        ),
        CMPNE => Bool(!ieee_eq(operands[0], operands[1])),
        CMPEQ => Bool(ieee_eq(operands[0], operands[1])),
        CMPLT => Bool(operands[0].py_lt(operands[1])),
        XOR => operands[0].py_bitop(operands[1], |a, b| a ^ b, |a, b| a ^ b),
        OR => operands[0].py_bitop(operands[1], |a, b| a | b, |a, b| a || b),
        AND => operands[0].py_bitop(operands[1], |a, b| a & b, |a, b| a && b),
        SHR => {
            let s = operands[1].as_int();
            if s < 0 {
                panic!("ValueError: negative shift count");
            }
            Int(operands[0].as_int() >> s.min(127))
        }
        SHL => {
            let s = operands[1].as_int();
            if s < 0 {
                panic!("ValueError: negative shift count");
            }
            Int(if s < 127 {
                operands[0].as_int().wrapping_shl(s as u32)
            } else {
                0
            })
        }
        // max(a, b): b only if b > a
        MAX => {
            if operands[0].py_lt(operands[1]) {
                operands[1]
            } else {
                operands[0]
            }
        }
        TRUNCMOD | TRUNCDIV | DIV | MOD if intlike(operands[0]) && intlike(operands[1]) => {
            let (a, b) = (operands[0].as_int(), operands[1].as_int());
            Int(match op {
                TRUNCMOD => cmod(a, b),
                TRUNCDIV => cdiv(a, b),
                DIV => floordiv(a, b),
                _ => floormod(a, b),
            })
        }
        // helpers.cdiv, cmod, floordiv and floormod on floats
        TRUNCDIV => py_cdiv(operands[0], operands[1]),
        TRUNCMOD => operands[0].py_sub(py_cdiv(operands[0], operands[1]).py_mul(operands[1])),
        DIV => py_floordiv0(operands[0], operands[1]),
        MOD => operands[0].py_sub(py_floordiv0(operands[0], operands[1]).py_mul(operands[1])),
        MULACC => {
            let m = arith(
                operands[0],
                operands[1],
                i128::overflowing_mul,
                i128::saturating_mul,
                |a, b| a * b,
            );
            arith(
                m,
                operands[2],
                i128::overflowing_add,
                i128::saturating_add,
                |a, b| a + b,
            )
        }
        WHERE => {
            if operands[0].truthy() {
                operands[1]
            } else {
                operands[2]
            }
        }
        _ => panic!("KeyError: no python alu for {op}"),
    };
    // `truncate.get(dtype)`: bool, the ints and the concrete floats
    if matches!(dtype, DType::WeakInt | DType::WeakFloat | DType::Void) {
        return ret;
    }
    truncate(dtype, ret)
}

/// `safe_pow(x, y)`.
fn safe_pow(x: Const, y: Const, wrap: bool) -> Const {
    use Const::*;
    let intlike = |c: Const| matches!(c, Int(_) | Bool(_));
    if intlike(x) && intlike(y) {
        let (a, b) = (x.as_int(), y.as_int());
        if b < 0 {
            return Int(if a.abs() == 1 {
                if b.rem_euclid(2) == 1 { a } else { 1 }
            } else {
                0
            });
        }
        // square and multiply: exact while it fits, the low bits when the dtype truncates
        let (mut acc, mut base, mut e, mut overflow) = (1i128, a, b, false);
        while e > 0 {
            if e & 1 == 1 {
                let (v, o) = acc.overflowing_mul(base);
                acc = v;
                overflow |= o;
            }
            e >>= 1;
            if e > 0 {
                let (v, o) = base.overflowing_mul(base);
                base = v;
                overflow |= o;
            }
        }
        if overflow && !wrap {
            return Int(if (a < 0) && (b % 2 == 1) {
                i128::MIN
            } else {
                i128::MAX
            });
        }
        return Int(acc);
    }
    let (a, b) = (x.as_float(), y.as_float());
    if a == 0.0 && b < 0.0 {
        // ZeroDivisionError
        return Float(f64::INFINITY);
    }
    // a negative base with a fractional exponent is complex in Python: nan
    Float(a.powf(b))
}

// ---------------------------------------------------------------------------------------------
// sha256 (`hashlib.sha256`), for `UOp.key`

pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// `UOp.__repr__`: `pretty_print`
impl fmt::Debug for UOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&super::render::pretty_print(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_consing_and_cleanup() {
        let before = UOp::live_count();
        {
            let a = UOp::konst_int(3);
            let b = UOp::konst_int(3);
            assert_eq!(a, b);
            let f = UOp::konst(Const::Float(3.0), None);
            assert_ne!(a, f, "int and float consts are different nodes");
            let t = UOp::konst(Const::Bool(true), None);
            assert_ne!(t, UOp::konst_int(1), "True and 1 are different nodes");
            assert_eq!(a.dtype(), DType::WeakInt);
            assert_eq!(f.dtype(), DType::WeakFloat);
            let c = UOp::konst(Const::Int(3), Some(DType::I32));
            assert_eq!(c.op(), Ops::CAST);
            assert_eq!(c.dtype(), DType::I32);
            assert_eq!(c.src()[0], a);
        }
        assert_eq!(UOp::live_count(), before);
    }

    #[test]
    fn deep_graph_drops_without_overflow() {
        let mut x = UOp::variable("x", Const::Int(0), Const::Int(10), DType::WeakInt);
        for _ in 0..200_000 {
            x = UOp::new(Ops::ADD, vec![x.clone(), UOp::konst_int(1)], Arg::None);
        }
        assert_eq!(x.dtype(), DType::WeakInt);
        assert_eq!(x.vmax(), Const::Int(200_010));
        drop(x);
    }

    #[test]
    fn min_max_and_keys() {
        let x = UOp::variable("x", Const::Int(0), Const::Int(10), DType::WeakInt);
        let y = UOp::new(Ops::MOD, vec![x.clone(), UOp::konst_int(4)], Arg::None);
        assert_eq!(y.min_max(), (Const::Int(0), Const::Int(3)));
        let z = UOp::new(Ops::DIV, vec![x.clone(), UOp::konst_int(4)], Arg::None);
        assert_eq!(z.min_max(), (Const::Int(0), Const::Int(2)));
        let r = UOp::range(Sint::Int(16), 0, AxisType::LOOP, DType::WeakInt);
        assert_eq!(r.min_max(), (Const::Int(0), Const::Int(15)));
        assert_eq!(r.ranges(), vec![r.clone()]);
        let e = r.add(1);
        assert_eq!(e.ranges(), vec![r.clone()]);
        assert_eq!(sha256(b"abc")[..4], [0xba, 0x78, 0x16, 0xbf]);
        assert_eq!(
            exec_alu(Ops::DIV, DType::I32, &[Const::Int(-7), Const::Int(2)]),
            Const::Int(-4)
        );
        assert_eq!(
            exec_alu(Ops::TRUNCDIV, DType::I32, &[Const::Int(-7), Const::Int(2)]),
            Const::Int(-3)
        );
        assert_eq!(
            exec_alu(Ops::ADD, DType::U8, &[Const::Int(250), Const::Int(10)]),
            Const::Int(4)
        );
    }
}

crate::tiny_math_ops!(UOp);
