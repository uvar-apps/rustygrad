//! Concrete storage types and numeric conversions from tinygrad/dtype.py.
//! Host buffers use little-endian values, including for bitcasts and file I/O.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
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

impl DType {
    pub const ALL: [Self; 17] = [
        Bool,
        I8,
        U8,
        I16,
        U16,
        I32,
        U32,
        I64,
        U64,
        Fp8E4M3,
        Fp8E5M2,
        Fp8E4M3Fnuz,
        Fp8E5M2Fnuz,
        F16,
        BF16,
        F32,
        F64,
    ];

    pub const fn itemsize(self) -> usize {
        match self {
            Bool | U8 | I8 | Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => 1,
            U16 | I16 | BF16 | F16 => 2,
            U32 | I32 | F32 => 4,
            U64 | I64 | F64 => 8,
        }
    }

    pub const fn is_unsigned(self) -> bool {
        matches!(self, U8 | U16 | U32 | U64)
    }
    pub const fn is_int(self) -> bool {
        self.is_unsigned() || matches!(self, I8 | I16 | I32 | I64)
    }
    pub const fn is_float(self) -> bool {
        !self.is_int() && !matches!(self, Bool)
    }

    /// Number of exponent and fraction bits.
    pub const fn finfo(self) -> Option<(u32, u32)> {
        match self {
            Fp8E4M3 | Fp8E4M3Fnuz => Some((4, 3)),
            Fp8E5M2 | Fp8E5M2Fnuz => Some((5, 2)),
            F16 => Some((5, 10)),
            BF16 => Some((8, 7)),
            F32 => Some((8, 23)),
            F64 => Some((11, 52)),
            _ => None,
        }
    }

    pub fn can_lossless_cast(self, to: Self) -> bool {
        if self == to || self == Bool {
            return true;
        }
        if let Some((e, m)) = to.finfo() {
            if let Some((se, sm)) = self.finfo() {
                return se <= e && sm <= m && (e, m) != (se, sm);
            }
            return self.itemsize() as u32 * 8 - u32::from(!self.is_unsigned()) <= m + 1;
        }
        self.is_int()
            && to.is_int()
            && self.int_min() >= to.int_min()
            && self.int_max() <= to.int_max()
    }

    /// Least upper type in tinygrad's promotion lattice, committing the
    /// weak float join of u64 and signed integers to the default float.
    pub fn promote(self, rhs: Self) -> Self {
        if self == rhs || rhs == Bool {
            return self;
        }
        if self == Bool {
            return rhs;
        }
        if self.is_float() || rhs.is_float() {
            if !self.is_float() {
                return rhs;
            }
            if !rhs.is_float() {
                return self;
            }
            if self.can_lossless_cast(rhs) {
                return rhs;
            }
            if rhs.can_lossless_cast(self) {
                return self;
            }
            if self.itemsize() == 1 && rhs.itemsize() == 1 {
                return F16;
            }
            return F32;
        }
        [I8, U8, I16, U16, I32, U32, I64, U64]
            .into_iter()
            .find(|&t| self.can_lossless_cast(t) && rhs.can_lossless_cast(t))
            .unwrap_or(F32)
    }

    pub fn sum_acc_dtype(self) -> Self {
        self.promote(if self.is_unsigned() {
            U32
        } else if self.is_float() {
            F32
        } else {
            I32
        })
    }

    pub(crate) fn int_min(self) -> i128 {
        if self.is_unsigned() || self == Bool {
            0
        } else {
            -(1i128 << (self.itemsize() * 8 - 1))
        }
    }

    fn int_max(self) -> i128 {
        if self == Bool {
            1
        } else {
            self.int_min() + (1i128 << (self.itemsize() * 8)) - 1
        }
    }

    pub(crate) fn min_value(self) -> Scalar {
        match self {
            Fp8E4M3 => Scalar::Float(-448.),
            Fp8E4M3Fnuz => Scalar::Float(-240.),
            Fp8E5M2Fnuz => Scalar::Float(-57344.),
            t if t.is_float() => Scalar::Float(f64::NEG_INFINITY),
            _ => Scalar::Int(self.int_min()),
        }
    }

    pub(crate) fn compact(self) -> Option<Format> {
        let (exponent, mantissa) = self.finfo()?;
        if self.itemsize() >= 4 {
            return None;
        }
        let fnuz = matches!(self, Fp8E4M3Fnuz | Fp8E5M2Fnuz);
        let bias = (1 << (exponent - 1)) - 1 + i32::from(fnuz);
        let sign = 1 << (exponent + mantissa);
        let inf = match self {
            Fp8E4M3 => 127,
            _ if fnuz => sign,
            _ => sign - (1 << mantissa),
        };
        Some(Format {
            mantissa,
            bias,
            sign,
            inf,
            fnuz,
        })
    }

    pub(crate) fn decode(self, bytes: &[u8]) -> Scalar {
        let n = self.itemsize();
        let mut raw = [0u8; 8];
        raw[..n].copy_from_slice(&bytes[..n]);
        let bits = u64::from_le_bytes(raw);
        match self {
            F32 => Scalar::Float(f32::from_bits(bits as u32) as f64),
            F64 => Scalar::Float(f64::from_bits(bits)),
            t if t.is_float() => Scalar::Float(t.compact().unwrap().decode(bits as u32)),
            _ => self.cast(Scalar::Int(bits as i128)),
        }
    }

    pub(crate) fn encode(self, value: Scalar, bytes: &mut [u8]) {
        let bits = match self {
            F32 => (value.float() as f32).to_bits() as u64,
            F64 => value.float().to_bits(),
            t if t.is_float() => t.compact().unwrap().encode(value.float()) as u64,
            _ => self.cast(value).int() as u64,
        };
        let n = self.itemsize();
        bytes[..n].copy_from_slice(&bits.to_le_bytes()[..n]);
    }

    pub(crate) fn cast(self, x: Scalar) -> Scalar {
        match self {
            F64 => Scalar::Float(x.float()),
            F32 => Scalar::Float(match x {
                Scalar::Int(i) => i as f32,
                Scalar::Float(f) => f as f32,
            } as f64),
            t if t.is_float() => {
                let fmt = t.compact().unwrap();
                Scalar::Float(fmt.decode(fmt.encode(x.float())))
            }
            Bool => Scalar::Int(i128::from(x.truth())),
            _ => {
                let i = match x {
                    Scalar::Int(i) => i,
                    Scalar::Float(f) if f.is_infinite() => {
                        if f.is_sign_negative() {
                            self.int_min()
                        } else {
                            self.int_max()
                        }
                    }
                    Scalar::Float(f) => f as i128,
                };
                let bits = self.itemsize() * 8;
                if self.is_unsigned() {
                    Scalar::Int(i & ((1i128 << bits) - 1))
                } else {
                    Scalar::Int((i << (128 - bits)) >> (128 - bits))
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Scalar {
    Int(i128),
    Float(f64),
}

impl Scalar {
    pub fn float(self) -> f64 {
        match self {
            Self::Float(v) => v,
            Self::Int(i) => i as f64,
        }
    }
    pub fn int(self) -> i128 {
        match self {
            Self::Int(i) => i,
            Self::Float(v) => v as i128,
        }
    }
    pub fn truth(self) -> bool {
        match self {
            Self::Int(i) => i != 0,
            Self::Float(v) => v != 0.,
        }
    }
}

// The 8-bit formats saturate finite overflow and have different special
// values. The 16-bit formats round to infinity on overflow.
#[derive(Clone, Copy)]
pub(crate) struct Format {
    pub mantissa: u32,
    pub bias: i32,
    pub sign: u32,
    pub inf: u32,
    pub fnuz: bool,
}

impl Format {
    fn decode(self, bits: u32) -> f64 {
        let abs = bits & (self.sign - 1);
        let negative = bits & self.sign != 0;
        if (self.fnuz && bits == self.sign) || abs > self.inf || (self.inf == 127 && abs == 127) {
            return f64::NAN;
        }
        let exp = (abs >> self.mantissa) as i32;
        let unit = 1 << self.mantissa;
        let mant = abs & (unit - 1);
        let val = if abs == self.inf {
            f64::INFINITY
        } else {
            (mant + if exp == 0 { 0 } else { unit }) as f64
                * 2f64.powi(exp.max(1) - self.bias - self.mantissa as i32)
        };
        if negative { -val } else { val }
    }

    fn encode(self, x: f64) -> u32 {
        let sign = if x.is_sign_negative() { self.sign } else { 0 };
        if !x.is_finite() {
            if self.fnuz {
                return self.sign;
            }
            return sign | if x.is_nan() { self.sign - 1 } else { self.inf };
        }
        let x = x.abs();
        let exp = ((x.to_bits() >> 52) as i32 - 1023 + self.bias).max(1);
        let max = self.inf - u32::from(self.sign == 128);
        let bits = if exp > (max >> self.mantissa) as i32 {
            max
        } else {
            let scaled = x * 2f64.powi(self.bias + self.mantissa as i32 - exp);
            (((exp as u32 - 1) << self.mantissa) + scaled.round_ties_even() as u32).min(max)
        };
        if self.fnuz && bits == 0 {
            0
        } else {
            bits | sign
        }
    }
}

/// Native Rust types that can be copied to and from tensor storage.
pub trait Element: Copy {
    const DTYPE: DType;
    fn write(self, bytes: &mut [u8]);
    fn read(bytes: &[u8]) -> Self;
}

macro_rules! elements {
    ($($ty:ty => $dt:ident),*) => {$(
        impl Element for $ty {
            const DTYPE: DType = $dt;
            fn write(self, bytes: &mut [u8]) { bytes.copy_from_slice(&self.to_le_bytes()); }
            fn read(bytes: &[u8]) -> Self { Self::from_le_bytes(bytes.try_into().unwrap()) }
        }
    )*};
}
elements!(i8=>I8,u8=>U8,i16=>I16,u16=>U16,i32=>I32,u32=>U32,i64=>I64,u64=>U64,f32=>F32,f64=>F64);
impl Element for bool {
    const DTYPE: DType = Bool;
    fn write(self, bytes: &mut [u8]) {
        bytes[0] = self as u8;
    }
    fn read(bytes: &[u8]) -> Self {
        bytes[0] != 0
    }
}

impl DType {
    pub fn commit_int(lo: i128, hi: i128, default_int: Option<Self>) -> Self {
        assert!(lo <= hi, "invalid integer range");
        let first = default_int.unwrap_or(I32);
        assert!(first.is_int());
        [first, I32, I64, U64]
            .into_iter()
            .find(|dt| dt.int_min() <= lo && hi <= dt.int_max())
            .unwrap_or_else(|| {
                assert_ne!(lo, hi, "integer literal outside all storage formats");
                I64
            })
    }
}
