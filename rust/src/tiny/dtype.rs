//! Port of `tinygrad/dtype.py` at tinygrad `cdabdcba`.
//!
//! In that version every dtype is one of a fixed set of scalar singletons: there are no
//! vector or pointer dtypes (vectors are `STACK`s and pointers are `PARAM`s with an
//! `AddrSpace`). A Rust enum is therefore an exact model of `DTypeMetaClass`'s cache.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

/// `AddrSpace`: where a `PARAM`'s storage lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AddrSpace {
    Global = 1,
    Local = 2,
    Reg = 3,
    Alu = 4,
}

/// `FmtStr`: the `struct` module format character of a dtype.
pub type FmtStr = char;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Void,
    WeakInt,
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    WeakFloat,
    Fp8E4M3,
    Fp8E5M2,
    Fp8E4M3Fnuz,
    Fp8E5M2Fnuz,
    F16,
    BF16,
    F32,
    F64,
}

use DType::*;

/// `DTypes.all` and friends, in tinygrad's tuple order.
pub mod dtypes {
    use super::DType::{self, *};
    pub const FP8_OCP: [DType; 2] = [Fp8E4M3, Fp8E5M2];
    pub const FP8_FNUZ: [DType; 2] = [Fp8E4M3Fnuz, Fp8E5M2Fnuz];
    pub const FP8S: [DType; 4] = [Fp8E4M3, Fp8E5M2, Fp8E4M3Fnuz, Fp8E5M2Fnuz];
    pub const FLOATS: [DType; 8] = [
        Fp8E4M3,
        Fp8E5M2,
        Fp8E4M3Fnuz,
        Fp8E5M2Fnuz,
        F16,
        BF16,
        F32,
        F64,
    ];
    pub const INT8S: [DType; 2] = [U8, I8];
    pub const INT16S: [DType; 2] = [U16, I16];
    pub const INT32S: [DType; 2] = [U32, I32];
    pub const INT64S: [DType; 2] = [U64, I64];
    pub const UINTS: [DType; 4] = [U8, U16, U32, U64];
    pub const SINTS: [DType; 4] = [I8, I16, I32, I64];
    pub const INTS: [DType; 8] = [U8, U16, U32, U64, I8, I16, I32, I64];
    pub const WINTS: [DType; 9] = [U8, U16, U32, U64, I8, I16, I32, I64, WeakInt];
    pub const WEAKS: [DType; 2] = [WeakInt, WeakFloat];
    pub const ALL: [DType; 17] = [
        Fp8E4M3,
        Fp8E5M2,
        Fp8E4M3Fnuz,
        Fp8E5M2Fnuz,
        F16,
        BF16,
        F32,
        F64,
        U8,
        U16,
        U32,
        U64,
        I8,
        I16,
        I32,
        I64,
        Bool,
    ];
    /// Every dtype, `void` and the weak ones included.
    pub const EVERY: [DType; 20] = [
        Void,
        WeakInt,
        Bool,
        I8,
        U8,
        I16,
        U16,
        I32,
        U32,
        I64,
        U64,
        WeakFloat,
        Fp8E4M3,
        Fp8E5M2,
        Fp8E4M3Fnuz,
        Fp8E5M2Fnuz,
        F16,
        BF16,
        F32,
        F64,
    ];

    pub fn is_float(x: DType) -> bool {
        FLOATS.contains(&x) || x == WeakFloat
    }
    pub fn is_int(x: DType) -> bool {
        WINTS.contains(&x)
    }
    pub fn is_unsigned(x: DType) -> bool {
        UINTS.contains(&x)
    }
    pub fn is_bool(x: DType) -> bool {
        x == Bool
    }
    /// `DTypes.finfo`: (exponent, mantissa) bits.
    pub fn finfo(dtype: DType) -> (u32, u32) {
        match dtype {
            F16 => (5, 10),
            BF16 => (8, 7),
            F32 => (8, 23),
            F64 => (11, 52),
            Fp8E4M3 | Fp8E4M3Fnuz => (4, 3),
            Fp8E5M2 | Fp8E5M2Fnuz => (5, 2),
            _ => panic!("{dtype:?} is not a floating point type"),
        }
    }
    /// `dtypes.default_float`, from `DEFAULT_FLOAT` (default `float32`).
    pub fn default_float() -> DType {
        super::defaults().0
    }
    /// `dtypes.default_int`, from `DEFAULT_INT` (default `int32`).
    pub fn default_int() -> DType {
        super::defaults().1
    }
}

fn defaults() -> (DType, DType) {
    static D: OnceLock<(DType, DType)> = OnceLock::new();
    *D.get_or_init(|| {
        let f = to_dtype(&std::env::var("DEFAULT_FLOAT").unwrap_or_else(|_| "float32".into()));
        let i = to_dtype(&std::env::var("DEFAULT_INT").unwrap_or_else(|_| "int32".into()));
        assert!(dtypes::is_float(f), "{} is not a float dtype", f.name());
        assert!(dtypes::is_int(i), "{} is not an int dtype", i.name());
        (f, i)
    })
}

impl DType {
    /// Upcasting priority.
    pub const fn priority(self) -> i32 {
        match self {
            Void => -1,
            WeakInt | Bool => 0,
            I8 => 1,
            U8 => 2,
            I16 => 3,
            U16 => 4,
            I32 => 5,
            U32 => 6,
            I64 => 7,
            U64 => 8,
            WeakFloat => 9,
            Fp8E4M3 | Fp8E4M3Fnuz => 10,
            Fp8E5M2 | Fp8E5M2Fnuz => 11,
            F16 => 12,
            BF16 => 13,
            F32 => 14,
            F64 => 15,
        }
    }
    pub const fn bitsize(self) -> u32 {
        match self {
            Void => 0,
            Bool => 1,
            WeakInt | WeakFloat => 800,
            I8 | U8 | Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => 8,
            I16 | U16 | F16 | BF16 => 16,
            I32 | U32 | F32 => 32,
            I64 | U64 | F64 => 64,
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            Void => "void",
            WeakInt => "weakint",
            Bool => "bool",
            I8 => "i8",
            U8 => "u8",
            I16 => "i16",
            U16 => "u16",
            I32 => "i32",
            U32 => "u32",
            I64 => "i64",
            U64 => "u64",
            WeakFloat => "weakfloat",
            Fp8E4M3 => "fp8e4m3",
            Fp8E5M2 => "fp8e5m2",
            Fp8E4M3Fnuz => "fp8e4m3fnuz",
            Fp8E5M2Fnuz => "fp8e5m2fnuz",
            F16 => "f16",
            BF16 => "bf16",
            F32 => "f32",
            F64 => "f64",
        }
    }
    pub const fn fmt(self) -> Option<FmtStr> {
        match self {
            Bool => Some('?'),
            I8 => Some('b'),
            U8 => Some('B'),
            I16 => Some('h'),
            U16 => Some('H'),
            I32 => Some('i'),
            U32 => Some('I'),
            I64 => Some('q'),
            U64 => Some('Q'),
            F16 => Some('e'),
            F32 => Some('f'),
            F64 => Some('d'),
            _ => None,
        }
    }
    pub const fn itemsize(self) -> usize {
        (self.bitsize() as usize).div_ceil(8)
    }
    /// `DType.min` (named apart from `Ord::min`).
    ///
    /// weakint's limits are +-2**799 in Python. Every int here is an `i128`, so the `i128` limits
    /// stand in for them: they compare the same way against any value this port holds.
    pub fn min_value(self) -> Const {
        if self == WeakInt {
            return Const::Int(i128::MIN);
        }
        if dtypes::is_int(self) {
            return Const::Int(if dtypes::is_unsigned(self) {
                0
            } else {
                -(1i128 << (self.bitsize() - 1))
            });
        }
        if dtypes::is_float(self) {
            return match self.max_value() {
                Const::Float(f) => Const::Float(-f),
                _ => unreachable!(),
            };
        }
        Const::Bool(false)
    }
    /// `DType.max` (named apart from `Ord::max`).
    pub fn max_value(self) -> Const {
        if self == WeakInt {
            return Const::Int(i128::MAX);
        }
        if dtypes::is_int(self) {
            let Const::Int(min) = self.min_value() else {
                unreachable!()
            };
            return Const::Int((1i128 << self.bitsize()) - 1 + min);
        }
        // e4m3 and the fnuz fp8s have no inf: their largest value is the largest normal
        if dtypes::FP8S.contains(&self) && self != Fp8E5M2 {
            return Const::Float(fp8_to_float(fp8_cfg(self).5, self));
        }
        if dtypes::is_float(self) {
            Const::Float(f64::INFINITY)
        } else {
            Const::Bool(true)
        }
    }
    /// `DType.const`: canonicalize a Python value for this dtype.
    pub fn konst(self, val: Const) -> Const {
        if val == Const::Invalid {
            return val;
        }
        if dtypes::INTS.contains(&self) {
            let v = match val {
                Const::Float(f) if !f.is_finite() => {
                    if f.is_nan() {
                        0
                    } else if f > 0.0 {
                        self.max_value().as_int()
                    } else {
                        self.min_value().as_int()
                    }
                }
                // `int(val)` is exact; past 2**127 its low 64 bits, all truncate keeps, are zero
                Const::Float(f) if f.abs() >= 2f64.powi(127) => 0,
                other => other.as_int(),
            };
            return Const::Int(truncate_int(self, v));
        }
        if dtypes::is_float(self) {
            let f = val.as_float();
            // NaN is canonicalized; -0.0 stays distinct from 0.0 in `Const`'s equality
            let f = if f.is_nan() { f64::NAN } else { f };
            return Const::Float(truncate_float(self, f));
        }
        if self == Bool {
            Const::Bool(val.truthy())
        } else {
            Const::Int(val.as_int())
        }
    }
}

impl fmt::Debug for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dtypes.{}", self.name())
    }
}
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dtypes.{}", self.name())
    }
}

/// `DType.__lt__`: (priority, bitsize, name, fmt).
impl Ord for DType {
    fn cmp(&self, o: &Self) -> Ordering {
        (self.priority(), self.bitsize(), self.name(), self.fmt()).cmp(&(
            o.priority(),
            o.bitsize(),
            o.name(),
            o.fmt(),
        ))
    }
}
impl PartialOrd for DType {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// `ConstType`: a Python `bool`, `int` or `float` (as `ConstFloat`), or `Invalid`.
///
/// Floats compare by `ConstFloat` rules: NaN equals NaN and -0.0 differs from 0.0 in
/// hashing. Python ints are unbounded; every dtype's range fits in `i128`.
#[derive(Clone, Copy, Debug)]
pub enum Const {
    Bool(bool),
    Int(i128),
    Float(f64),
    Invalid,
}

/// `2**799`, weakint's bound: `dtypes.weakint.min` is `-2**799` and `.max` is `2**799 - 1`.
///
/// Python ints are unbounded and this port's are `i128`. `i128::MIN` and `i128::MAX` stand in for
/// weakint's min and max: they print, hash and convert to float as those values, and they keep
/// their low 64 bits (all zeros and all ones), so truncating either to a concrete int dtype gives
/// what Python gives. Arithmetic that moves off them saturates instead of growing.
pub const WEAKINT_LIMIT: &str = "3334007216439927137039925895360628898572379161157954080198128905882018618908816035760716100435777145371464955296716620222944400827059682540181678026165415023047578789757007279231539142955907012364482508067943300990845374018738230645581938688";
const WEAKINT_LIMIT_F64: f64 = 3.334007216439927e240;

/// An int against a float, exactly (`float_richcompare`).
fn int_float_cmp(i: i128, f: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering::*;
    if f.is_nan() {
        return None;
    }
    // the weakint stand-ins: -2**799 is a float exactly; no float lies in (2**799 - 1, 2**799)
    if i == i128::MIN {
        return (-WEAKINT_LIMIT_F64).partial_cmp(&f);
    }
    if i == i128::MAX {
        return Some(if f >= WEAKINT_LIMIT_F64 {
            Less
        } else {
            Greater
        });
    }
    if f.is_infinite() {
        return Some(if f > 0.0 { Less } else { Greater });
    }
    let fl = f.floor();
    // every i128 is below 2**127 in magnitude
    if fl >= 2f64.powi(127) {
        return Some(Less);
    }
    if fl < -(2f64.powi(127)) {
        return Some(Greater);
    }
    match i.cmp(&(fl as i128)) {
        Equal if f > fl => Some(Less),
        o => Some(o),
    }
}

impl PartialEq for Const {
    fn eq(&self, o: &Self) -> bool {
        match (self, o) {
            (Const::Float(a), Const::Float(b)) => (a.is_nan() && b.is_nan()) || a == b,
            (Const::Bool(a), Const::Bool(b)) => a == b,
            (Const::Int(a), Const::Int(b)) => a == b,
            (Const::Invalid, Const::Invalid) => true,
            // Python: True == 1 == 1.0
            (Const::Bool(_) | Const::Int(_), Const::Bool(_) | Const::Int(_)) => {
                self.as_int() == o.as_int()
            }
            (Const::Float(f), Const::Bool(_) | Const::Int(_))
            | (Const::Bool(_) | Const::Int(_), Const::Float(f)) => {
                let i = if let Const::Float(_) = self {
                    o.as_int()
                } else {
                    self.as_int()
                };
                int_float_cmp(i, *f) == Some(std::cmp::Ordering::Equal)
            }
            _ => false,
        }
    }
}
impl Eq for Const {}
impl Hash for Const {
    fn hash<H: Hasher>(&self, h: &mut H) {
        // The UOp cache keys on (value, type(value)), so hashing within one variant is enough.
        std::mem::discriminant(self).hash(h);
        match self {
            Const::Bool(b) => b.hash(h),
            Const::Int(i) => i.hash(h),
            Const::Float(f) => (if f.is_nan() { f64::NAN } else { *f }).to_bits().hash(h),
            Const::Invalid => {}
        }
    }
}

impl Const {
    pub fn as_int(self) -> i128 {
        match self {
            Const::Bool(b) => b as i128,
            Const::Int(i) => i,
            Const::Float(f) => f.trunc() as i128,
            Const::Invalid => panic!("Invalid has no int value"),
        }
    }
    pub fn as_float(self) -> f64 {
        match self {
            Const::Bool(b) => b as i128 as f64,
            // the stand-ins for weakint's limits convert as those limits do
            Const::Int(i128::MIN) => -WEAKINT_LIMIT_F64,
            Const::Int(i128::MAX) => WEAKINT_LIMIT_F64,
            Const::Int(i) => i as f64,
            Const::Float(f) => f,
            Const::Invalid => panic!("Invalid has no float value"),
        }
    }
    pub fn truthy(self) -> bool {
        match self {
            Const::Bool(b) => b,
            Const::Int(i) => i != 0,
            Const::Float(f) => f != 0.0,
            Const::Invalid => true,
        }
    }
    /// Same Python type and value, as the UOp cache key compares (`-0.0` differs from `0.0`).
    pub fn strict_eq(self, o: Const) -> bool {
        match (self, o) {
            (Const::Bool(a), Const::Bool(b)) => a == b,
            (Const::Int(a), Const::Int(b)) => a == b,
            (Const::Float(a), Const::Float(b)) => {
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
            }
            (Const::Invalid, Const::Invalid) => true,
            _ => false,
        }
    }
    /// Python `==` (`True == 1 == 1.0`; a `ConstFloat` nan equals nan).
    pub fn py_eq(self, o: Const) -> bool {
        self == o
    }
    fn is_intlike(self) -> bool {
        matches!(self, Const::Bool(_) | Const::Int(_))
    }
    /// Python's ordering of two numbers: exact between an int and a float, `None` with a NaN.
    pub fn py_cmp(self, o: Const) -> Option<std::cmp::Ordering> {
        match (self.is_intlike(), o.is_intlike()) {
            (true, true) => Some(self.as_int().cmp(&o.as_int())),
            (false, false) => self.as_float().partial_cmp(&o.as_float()),
            (true, false) => int_float_cmp(self.as_int(), o.as_float()),
            (false, true) => {
                int_float_cmp(o.as_int(), self.as_float()).map(std::cmp::Ordering::reverse)
            }
        }
    }
    /// Python `<`.
    pub fn py_lt(self, o: Const) -> bool {
        self.py_cmp(o) == Some(std::cmp::Ordering::Less)
    }
    /// Python `<=`.
    pub fn py_le(self, o: Const) -> bool {
        matches!(
            self.py_cmp(o),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        )
    }
    /// Python `+` (bools add as ints). Ints saturate at the `i128` range, past any dtype's.
    pub fn py_add(self, o: Const) -> Const {
        if self.is_intlike() && o.is_intlike() {
            Const::Int(self.as_int().saturating_add(o.as_int()))
        } else {
            Const::Float(self.as_float() + o.as_float())
        }
    }
    pub fn py_sub(self, o: Const) -> Const {
        if self.is_intlike() && o.is_intlike() {
            Const::Int(self.as_int().saturating_sub(o.as_int()))
        } else {
            Const::Float(self.as_float() - o.as_float())
        }
    }
    pub fn py_mul(self, o: Const) -> Const {
        if self.is_intlike() && o.is_intlike() {
            Const::Int(self.as_int().saturating_mul(o.as_int()))
        } else {
            Const::Float(self.as_float() * o.as_float())
        }
    }
    /// Python `abs`.
    pub fn py_abs(self) -> Const {
        match self {
            Const::Float(f) => Const::Float(f.abs()),
            x => Const::Int(x.as_int().saturating_abs()),
        }
    }
    /// Python `//`: floor division, CPython's `float_divmod` when either side is a float.
    pub fn py_floordiv(self, o: Const) -> Const {
        if self.is_intlike() && o.is_intlike() {
            assert!(
                o.as_int() != 0,
                "ZeroDivisionError: integer division or modulo by zero"
            );
            return Const::Int(crate::tiny::helpers::floordiv(self.as_int(), o.as_int()));
        }
        let (x, y) = (self.as_float(), o.as_float());
        assert!(y != 0.0, "ZeroDivisionError: float floor division by zero");
        let m = x % y;
        let mut div = (x - m) / y;
        if m != 0.0 && ((y < 0.0) != (m < 0.0)) {
            div -= 1.0;
        }
        Const::Float(if div != 0.0 {
            let f = div.floor();
            if div - f > 0.5 { f + 1.0 } else { f }
        } else {
            0f64.copysign(x / y)
        })
    }
    /// Python `%`: the floor modulo, CPython's `float_divmod` when either side is a float.
    pub fn py_mod(self, o: Const) -> Const {
        if self.is_intlike() && o.is_intlike() {
            assert!(
                o.as_int() != 0,
                "ZeroDivisionError: integer division or modulo by zero"
            );
            return Const::Int(crate::tiny::helpers::floormod(self.as_int(), o.as_int()));
        }
        let (x, y) = (self.as_float(), o.as_float());
        assert!(y != 0.0, "ZeroDivisionError: float modulo");
        let mut m = x % y;
        if m != 0.0 {
            if (y < 0.0) != (m < 0.0) {
                m += y;
            }
        } else {
            m = 0f64.copysign(y);
        }
        Const::Float(m)
    }
    pub fn py_neg(self) -> Const {
        match self {
            Const::Float(f) => Const::Float(-f),
            x => Const::Int(-x.as_int()),
        }
    }
    /// Python `&`, `|`, `^`: bool with bool stays bool.
    pub fn py_bitop(
        self,
        o: Const,
        ints: fn(i128, i128) -> i128,
        bools: fn(bool, bool) -> bool,
    ) -> Const {
        match (self, o) {
            (Const::Bool(a), Const::Bool(b)) => Const::Bool(bools(a, b)),
            (a, b) if a.is_intlike() && b.is_intlike() => Const::Int(ints(a.as_int(), b.as_int())),
            (a, b) => panic!(
                "TypeError: unsupported operand types for bitwise op: {} and {}",
                a.py_type(),
                b.py_type()
            ),
        }
    }
    /// The Python type name, for the UOp cache key's `type(arg)`.
    pub fn py_type(self) -> &'static str {
        match self {
            Const::Bool(_) => "bool",
            Const::Int(_) => "int",
            Const::Float(_) => "ConstFloat",
            Const::Invalid => "InvalidType",
        }
    }
}

impl fmt::Display for Const {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Const::Bool(b) => write!(f, "{}", if *b { "True" } else { "False" }),
            Const::Int(i128::MIN) => write!(f, "-{WEAKINT_LIMIT}"),
            Const::Int(i128::MAX) => write!(f, "{}7", &WEAKINT_LIMIT[..WEAKINT_LIMIT.len() - 1]),
            Const::Int(i) => write!(f, "{i}"),
            Const::Float(x) => write!(f, "{}", py_float_repr(*x)),
            Const::Invalid => write!(f, "Invalid"),
        }
    }
}

/// Python's `float.__repr__`: the shortest round-tripping decimal, with `.0` on integers.
pub fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{x:?}");
    // Rust's Debug is shortest round-trip like Python's repr, but switches to exponent
    // notation at different thresholds: Python uses 1e16 and 1e-4.
    let a = x.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let e = format!("{x:e}");
        let (m, exp) = e.split_once('e').unwrap();
        let exp: i32 = exp.parse().unwrap();
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{m}e{sign}{:02}", exp.abs());
    }
    if s.contains('e') {
        // Rust printed an exponent inside Python's plain range: expand it
        let v = format!("{x:.17}");
        let t = v.trim_end_matches('0');
        return if t.ends_with('.') {
            format!("{t}0")
        } else {
            t.to_string()
        };
    }
    s
}

/// `DTypes.from_py` for a scalar.
pub fn from_py(x: Const) -> DType {
    match x {
        Const::Bool(_) | Const::Invalid => Bool,
        Const::Float(_) => WeakFloat,
        Const::Int(_) => WeakInt,
    }
}

/// `DTypes.from_py` for a list.
pub fn from_py_list(x: &[Const]) -> DType {
    if x.is_empty() {
        return WeakFloat;
    }
    let dt = x.iter().map(|&v| from_py(v)).max().unwrap();
    if dt != WeakInt {
        return strong_dtype(dt);
    }
    // a vconst also holds Invalid
    let ints: Vec<i128> = x
        .iter()
        .filter_map(|v| {
            if let Const::Int(i) = v {
                Some(*i)
            } else {
                None
            }
        })
        .collect();
    commit_int(
        Const::Int(*ints.iter().min().unwrap()),
        Const::Int(*ints.iter().max().unwrap()),
        None,
    )
}

/// `to_dtype`: by name, including the legacy aliases.
pub fn to_dtype(name: &str) -> DType {
    match name.to_lowercase().as_str() {
        "void" => Void,
        "weakint" => WeakInt,
        "bool" => Bool,
        "i8" | "int8" | "char" => I8,
        "u8" | "uint8" | "uchar" => U8,
        "i16" | "int16" | "short" => I16,
        "u16" | "uint16" | "ushort" => U16,
        "i32" | "int32" | "int" => I32,
        "u32" | "uint32" | "uint" => U32,
        "i64" | "int64" | "long" => I64,
        "u64" | "uint64" | "ulong" => U64,
        "weakfloat" => WeakFloat,
        "fp8e4m3" => Fp8E4M3,
        "fp8e5m2" => Fp8E5M2,
        "fp8e4m3fnuz" => Fp8E4M3Fnuz,
        "fp8e5m2fnuz" => Fp8E5M2Fnuz,
        "f16" | "float16" | "half" => F16,
        "bf16" | "bfloat16" => BF16,
        "f32" | "float32" | "float" => F32,
        "f64" | "float64" | "double" => F64,
        other => panic!("'DTypes' object has no attribute '{other}'"),
    }
}

pub fn strong_dtype(dtype: DType) -> DType {
    match dtype {
        WeakInt => dtypes::default_int(),
        WeakFloat => dtypes::default_float(),
        d => d,
    }
}

/// `commit_int`: the first int dtype on the ladder that holds `[lo, hi]`, compared the way Python
/// compares an int (or float) bound with an int limit.
pub fn commit_int(lo: Const, hi: Const, default_int: Option<DType>) -> DType {
    if lo.py_eq(hi) && !(I64.min_value().py_le(lo) && lo.py_le(U64.max_value())) {
        panic!("OverflowError: {lo:?} does not fit any int");
    }
    let ladder = [
        default_int.unwrap_or_else(dtypes::default_int),
        I32,
        I64,
        U64,
    ];
    ladder
        .into_iter()
        .find(|dt| dt.min_value().py_le(lo) && hi.py_le(dt.max_value()))
        .unwrap_or(I64)
}

pub fn weak_dtype(dtype: DType) -> DType {
    if dtypes::is_float(dtype) {
        WeakFloat
    } else if dtypes::is_int(dtype) {
        WeakInt
    } else {
        dtype
    }
}

/// `promo_lattice`, after JAX's type promotion.
fn promo_lattice(d: DType) -> &'static [DType] {
    match d {
        Bool => &[WeakInt],
        WeakInt => &[I8, U8],
        I8 => &[I16],
        I16 => &[I32],
        I32 => &[I64],
        I64 => &[WeakFloat],
        U8 => &[I16, U16],
        U16 => &[I32, U32],
        U32 => &[I64, U64],
        U64 => &[WeakFloat],
        WeakFloat => &[Fp8E4M3, Fp8E5M2, Fp8E4M3Fnuz, Fp8E5M2Fnuz],
        Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => &[F16, BF16],
        F16 | BF16 => &[F32],
        F32 => &[F64],
        F64 | Void => &[],
    }
}

fn recursive_parents(d: DType) -> u32 {
    // a bitset over `dtypes::EVERY`
    let bit = |d: DType| 1u32 << dtypes::EVERY.iter().position(|&x| x == d).unwrap();
    if d == F64 {
        return bit(F64);
    }
    promo_lattice(d)
        .iter()
        .fold(bit(d), |acc, &p| acc | recursive_parents(p))
}

/// `least_upper_dtype`: the least common ancestor in the promotion lattice.
pub fn least_upper_dtype(ds: &[DType]) -> DType {
    let common = ds
        .iter()
        .fold(u32::MAX, |acc, &d| acc & recursive_parents(d));
    dtypes::EVERY
        .iter()
        .copied()
        .filter(|d| common & (1 << dtypes::EVERY.iter().position(|x| x == d).unwrap()) != 0)
        .min()
        .unwrap()
}

pub fn least_upper_float(dt: DType) -> DType {
    if dt == WeakInt {
        WeakFloat
    } else if dtypes::is_float(dt) {
        dt
    } else {
        least_upper_dtype(&[dt, dtypes::default_float()])
    }
}

/// `can_lossless_cast`: whether `dt1` preserves every value of `dt0`.
pub fn can_lossless_cast(dt0: DType, dt1: DType) -> bool {
    if dt0 == dt1 || dt0 == Bool {
        return true;
    }
    if dtypes::is_int(dt1) {
        return dtypes::is_int(dt0)
            && dt1.min_value().as_float() <= dt0.min_value().as_float()
            && dt0.max_value().as_float() <= dt1.max_value().as_float();
    }
    if !dtypes::FLOATS.contains(&dt1) {
        return false;
    }
    let (e1, m1) = dtypes::finfo(dt1);
    if dtypes::is_int(dt0) {
        return dt0.bitsize() - dtypes::SINTS.contains(&dt0) as u32 <= m1 + 1;
    }
    if !dtypes::FLOATS.contains(&dt0) {
        return false;
    }
    let (e0, m0) = dtypes::finfo(dt0);
    e0 <= e1 && m0 <= m1 && (e0, m0) != (e1, m1)
}

/// `sum_acc_dtype`: the default accumulator of a sum.
pub fn sum_acc_dtype(dt: DType) -> DType {
    if dtypes::is_unsigned(dt) {
        return least_upper_dtype(&[dt, U32]);
    }
    if dtypes::is_int(dt) || dt == Bool {
        return least_upper_dtype(&[dt, I32]);
    }
    let acc = to_dtype(&std::env::var("SUM_DTYPE").unwrap_or_else(|_| "float32".into()));
    least_upper_dtype(&[dt, acc])
}

/// `float_to_fp16`: round to half, overflowing to a signed infinity.
pub fn float_to_fp16(x: f64) -> f64 {
    f16_bits_to_f64(f64_to_f16_bits(x))
}

/// Python's `struct.pack('e', x)` (`PyFloat_Pack2`): rounds the double directly to the
/// nearest half, ties to even. Overflow gives a signed infinity, as `float_to_fp16` returns.
pub fn f64_to_f16_bits(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    if x.is_nan() {
        return sign | 0x7e00;
    }
    if x.is_infinite() {
        return sign | 0x7c00;
    }
    if x == 0.0 {
        return sign;
    }
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = bits & ((1u64 << 52) - 1);
    if e > 15 {
        return sign | 0x7c00;
    }
    if e >= -14 {
        let mut q = m >> 42;
        let rem = m & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        if rem > half || (rem == half && q & 1 == 1) {
            q += 1;
        }
        if q == 1024 {
            q = 0;
            e += 1;
            if e > 15 {
                return sign | 0x7c00;
            }
        }
        return sign | (((e + 15) as u16) << 10) | q as u16;
    }
    if e < -25 {
        // below half the smallest subnormal (2^-25), and double subnormals are far below it
        return sign;
    }
    let full = (1u64 << 52) | m;
    let shift = (28 - e) as u32; // 43..=53
    let mut q = full >> shift;
    let rem = full & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if rem > half || (rem == half && q & 1 == 1) {
        q += 1;
    }
    sign | q as u16
}

pub fn f16_bits_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f64;
    sign * match e {
        0 => m * 2f64.powi(-24),
        31 => {
            if m == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

/// `float_to_bf16`: round to nearest even through f32.
pub fn float_to_bf16(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let u = (x as f32).to_bits();
    let u = (u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) & 0xFFFF_0000;
    f32::from_bits(u) as f64
}

/// `_fp8_cfg`: (bias, sig_bits, mant_mask, min_denorm_half, ovf_threshold, max_norm, min_norm).
fn fp8_cfg(d: DType) -> (i64, u32, u64, u64, u64, u64, u64) {
    match d {
        Fp8E4M3 => (
            7,
            4,
            0x7,
            0x3F50000000000000,
            0x407D000000000000,
            0x7E,
            0x3F90000000000000,
        ),
        Fp8E5M2 => (
            15,
            3,
            0x3,
            0x3EE0000000000000,
            0x40EE000000000000 - 1,
            0x7B,
            0x3F10000000000000,
        ),
        Fp8E4M3Fnuz => (
            8,
            4,
            0x7,
            0x3F40000000000000,
            0x406F000000000000 - 1,
            0x7F,
            0x3F80000000000000,
        ),
        Fp8E5M2Fnuz => (
            16,
            3,
            0x3,
            0x3ED0000000000000,
            0x40EE000000000000 - 1,
            0x7F,
            0x3F00000000000000,
        ),
        _ => panic!("Only for fp8s"),
    }
}

pub fn float_to_fp8(x: f64, dtype: DType) -> u64 {
    assert!(dtypes::FP8S.contains(&dtype), "Only for fp8s");
    if dtypes::FP8_FNUZ.contains(&dtype) && !x.is_finite() {
        return 0x80;
    }
    if dtype == Fp8E4M3 && !x.is_finite() {
        return if x.is_sign_positive() { 0x7f } else { 0xff };
    }
    if dtype == Fp8E5M2 && !x.is_finite() {
        return (if x.is_sign_positive() { 0 } else { 0x80 })
            | (if x.is_infinite() { 0x7c } else { 0x7f });
    }
    let (bias, sig_bits, mant_mask, min_denorm_half, ovf_threshold, max_norm, min_norm) =
        fp8_cfg(dtype);
    let xbits = x.to_bits();
    let half_ulp = 1u64 << (52 - sig_bits);
    let sign = ((xbits >> 63) & 1) << 7;
    let exp = ((xbits >> 52) & 0x7FF) as i64 - 1023 + bias;
    let mut mantissa = (xbits >> (53 - sig_bits)) & mant_mask;
    let absx = xbits & 0x7FFF_FFFF_FFFF_FFFF;
    let res = if absx <= min_denorm_half {
        0
    } else if absx > ovf_threshold {
        max_norm
    } else if absx >= min_norm {
        let mut res = ((exp as u64) << (sig_bits - 1)) | mantissa;
        let round_bits = xbits & ((half_ulp << 1) - 1);
        if round_bits > half_ulp || (round_bits == half_ulp && mantissa & 1 == 1) {
            res += 1;
        }
        res
    } else {
        let shift = (1 - exp) as u32;
        mantissa |= 1 << (sig_bits - 1);
        let mut res = mantissa >> shift;
        let half = half_ulp << shift;
        let round_bits = (xbits | (1 << 52)) & ((half << 1) - 1);
        if round_bits > half || (round_bits == half && res & 1 == 1) {
            res += 1;
        }
        res
    };
    // fnuz has no negative zero
    if dtypes::FP8_FNUZ.contains(&dtype) && res == 0 {
        0
    } else {
        res | sign
    }
}

pub fn fp8_to_float(x: u64, dtype: DType) -> f64 {
    assert!(dtypes::FP8S.contains(&dtype), "Only for fp8s");
    if dtypes::FP8_FNUZ.contains(&dtype) && x == 0x80 {
        return f64::NAN;
    }
    if x & 0x7F == 0 {
        return if x & 0x80 != 0 { -0.0 } else { 0.0 };
    }
    let (bias, sig_bits, ..) = fp8_cfg(dtype);
    let (mant_bits, exp_bits) = (sig_bits - 1, 8 - sig_bits);
    let (exp_max, mant_max) = ((1u64 << exp_bits) - 1, (1u64 << mant_bits) - 1);
    let (sign, exp, mantissa) = ((x >> 7) & 1, (x >> mant_bits) & exp_max, x & mant_max);
    if !dtypes::FP8_FNUZ.contains(&dtype) && exp == exp_max {
        if dtype == Fp8E5M2 {
            let v = if mantissa != 0 {
                f64::NAN
            } else {
                f64::INFINITY
            };
            return if sign == 1 { -v } else { v };
        }
        if mantissa == mant_max {
            return f64::NAN;
        }
    }
    let m = mantissa as f64 / (mant_max + 1) as f64;
    let val = if exp == 0 {
        m * 2f64.powi((1 - bias) as i32)
    } else {
        (1.0 + m) * 2f64.powi(exp as i32 - bias as i32)
    };
    if sign == 1 { -val } else { val }
}

/// `truncate[dtype]` for ints: C wraparound of `ctypes.c_<type>(x).value`.
pub fn truncate_int(dtype: DType, v: i128) -> i128 {
    match dtype {
        I8 => v as i8 as i128,
        I16 => v as i16 as i128,
        I32 => v as i32 as i128,
        I64 => v as i64 as i128,
        U8 => v as u8 as i128,
        U16 => v as u16 as i128,
        U32 => v as u32 as i128,
        U64 => v as u64 as i128,
        _ => v,
    }
}

/// `truncate[dtype]` for floats.
pub fn truncate_float(dtype: DType, v: f64) -> f64 {
    match dtype {
        F16 => float_to_fp16(v),
        BF16 => float_to_bf16(v),
        F32 => v as f32 as f64,
        d if dtypes::FP8S.contains(&d) => fp8_to_float(float_to_fp8(v, d), d),
        _ => v,
    }
}

/// `truncate[dtype](x)` over any constant.
pub fn truncate(dtype: DType, x: Const) -> Const {
    match dtype {
        Bool => Const::Bool(x.truthy()),
        d if dtypes::INTS.contains(&d) => Const::Int(truncate_int(d, x.as_int())),
        d if dtypes::is_float(d) => Const::Float(truncate_float(d, x.as_float())),
        _ => x,
    }
}

/// Raw storage bits of a scalar (`to_storage_scalar` packed with `storage_fmt_for_dtype`).
fn to_bits(x: Const, dtype: DType) -> u64 {
    match dtype {
        F16 => f64_to_f16_bits(x.as_float()) as u64,
        BF16 => ((float_to_bf16(x.as_float()) as f32).to_bits() >> 16) as u64 & 0xFFFF,
        d if dtypes::FP8S.contains(&d) => float_to_fp8(x.as_float(), d),
        F32 => (x.as_float() as f32).to_bits() as u64,
        F64 => x.as_float().to_bits(),
        Bool => x.truthy() as u64,
        d => (truncate_int(d, x.as_int()) as u64) & (u64::MAX >> (64 - d.bitsize())),
    }
}

fn from_bits(b: u64, dtype: DType) -> Const {
    match dtype {
        F16 => Const::Float(f16_bits_to_f64(b as u16)),
        BF16 => Const::Float(f32::from_bits(((b & 0xFFFF) as u32) << 16) as f64),
        d if dtypes::FP8S.contains(&d) => Const::Float(fp8_to_float(b, d)),
        F32 => Const::Float(f32::from_bits(b as u32) as f64),
        F64 => Const::Float(f64::from_bits(b)),
        Bool => Const::Bool(b != 0),
        d => Const::Int(truncate_int(d, b as i128)),
    }
}

/// `bitcast(x, in_dtype, out_dtype)` on a constant.
pub fn bitcast(x: Const, in_dtype: DType, out_dtype: DType) -> Const {
    assert_eq!(
        in_dtype.itemsize(),
        out_dtype.itemsize(),
        "bitcast itemsize mismatch"
    );
    from_bits(to_bits(x, in_dtype), out_dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lattice() {
        assert_eq!(least_upper_dtype(&[I8, U8]), I16);
        assert_eq!(least_upper_dtype(&[U32, I32]), I64);
        assert_eq!(least_upper_dtype(&[U64, I64]), WeakFloat);
        assert_eq!(least_upper_dtype(&[F16, BF16]), F32);
        assert_eq!(least_upper_dtype(&[Bool, WeakInt]), WeakInt);
        assert_eq!(least_upper_dtype(&[WeakInt, F16]), F16);
        assert_eq!(least_upper_dtype(&[Fp8E4M3, Fp8E5M2]), F16);
        assert_eq!(least_upper_float(I32), F32);
        assert_eq!(sum_acc_dtype(U8), U32);
        assert_eq!(sum_acc_dtype(Bool), I32);
        assert_eq!(sum_acc_dtype(F16), F32);
    }

    #[test]
    fn limits_and_casts() {
        assert_eq!(I8.min_value(), Const::Int(-128));
        assert_eq!(U64.max_value(), Const::Int(u64::MAX as i128));
        assert_eq!(Fp8E4M3.max_value(), Const::Float(448.0));
        assert_eq!(Fp8E5M2.max_value(), Const::Float(f64::INFINITY));
        assert!(can_lossless_cast(I16, F32));
        assert!(!can_lossless_cast(I32, F32));
        assert!(can_lossless_cast(F16, F32));
        assert!(!can_lossless_cast(F16, BF16));
        assert_eq!(I8.konst(Const::Int(200)), Const::Int(-56));
        assert_eq!(U8.konst(Const::Float(f64::INFINITY)), Const::Int(255));
        assert_eq!(
            bitcast(Const::Float(1.0), F32, U32),
            Const::Int(0x3f80_0000)
        );
        assert_eq!(float_to_fp8(1.0, Fp8E4M3), 0x38);
        assert_eq!(fp8_to_float(0x38, Fp8E4M3), 1.0);
        assert_eq!(py_float_repr(1e16), "1e+16");
        assert_eq!(py_float_repr(0.0001), "0.0001");
        assert_eq!(py_float_repr(1.0), "1.0");
        assert_eq!(f64_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f64_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f64_to_f16_bits(65520.0), 0x7c00);
        assert_eq!(f64_to_f16_bits(2f64.powi(-24)), 1);
        assert_eq!(f64_to_f16_bits(2f64.powi(-25)), 0);
        assert_eq!(f64_to_f16_bits(1.5 * 2f64.powi(-25)), 1);
        assert_eq!(float_to_fp16(0.1), 0.0999755859375);
    }
}
