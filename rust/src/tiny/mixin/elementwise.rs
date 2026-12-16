//! Port of `tinygrad/mixin/elementwise.py` at `cdabdcba`: `ElementwiseMixin`.
//!
//! Python's operators map to methods: `+` is `add`, `x + y` with `y` on the left (`__radd__`) is
//! `add_rev`, `//` is `floordiv`, `%` is `mod_`, `^` is `bitwise_xor`, `<` is `lt`, `.eq` is
//! `eq_`, `.where` is `where_`. `std::ops` operators on `&UOp` and `&UPat` call the same methods.

use std::f64::consts::{LN_2, LOG10_2, PI};

use super::super::dtype::{Const, DType, dtypes, least_upper_dtype, least_upper_float};
use super::super::uop::Ops;
use super::dtype::DTypeMixin;
use super::{Operand, poly_n};

/// `rounding_mode` of `div`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rounding {
    None,
    Trunc,
    Floor,
}

pub trait ElementwiseMixin: DTypeMixin {
    // ** required **

    /// `alu(op, *src)`
    fn alu(&self, op: Ops, src: &[Self]) -> Self;
    /// `ufix(x)`: a Python constant becomes a value of this kind.
    fn ufix(&self, x: Operand<Self>) -> Self;
    /// `_broadcasted(y, reverse)`: the two operands of a binary op, promoted to a common dtype.
    fn broadcasted(&self, y: Operand<Self>, reverse: bool) -> (Self, Self);
    fn const_like(&self, b: Const) -> Self;

    // ** great functions you get! **

    fn binop(&self, op: Ops, x: Operand<Self>, reverse: bool) -> Self {
        let (lhs, rhs) = self.broadcasted(x, reverse);
        lhs.alu(op, &[rhs])
    }
    fn usum(&self, uops: &[Self]) -> Self {
        uops.iter().fold(self.clone(), |acc, u| acc.add(u))
    }
    fn uprod(&self, uops: &[Self]) -> Self {
        uops.iter().fold(self.clone(), |acc, u| acc.mul(u))
    }
    fn uand(&self, uops: &[Self]) -> Self {
        uops.iter().fold(self.clone(), |acc, u| acc.bitwise_and(u))
    }
    fn detach(&self) -> Self {
        self.alu(Ops::DETACH, &[])
    }
    fn logical_not(&self) -> Self {
        self.cast(DType::Bool).eq_(false)
    }
    fn contiguous_backward(&self) -> Self {
        self.alu(Ops::CONTIGUOUS_BACKWARD, &[])
    }
    fn neg(&self) -> Self {
        if self.dtype() == DType::Bool {
            self.logical_not()
        } else {
            self.mul(-1)
        }
    }
    fn add(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::ADD, x.into(), false)
    }
    fn add_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::ADD, x.into(), true)
    }
    fn sub_(&self, x: Operand<Self>, reverse: bool) -> Self {
        let (a, b) = self.broadcasted(x, reverse);
        // alu, not +: the operands are promoted already, and a second promote would cast -b
        a.alu(Ops::ADD, &[b.neg()])
    }
    fn sub(&self, x: impl Into<Operand<Self>>) -> Self {
        self.sub_(x.into(), false)
    }
    fn sub_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.sub_(x.into(), true)
    }
    fn mul(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::MUL, x.into(), false)
    }
    fn mul_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::MUL, x.into(), true)
    }
    fn bitwise_not(&self) -> Self {
        let dt = self.dtype();
        if dt == DType::Bool {
            return self.logical_not();
        }
        if dtypes::is_unsigned(dt) {
            self.bitwise_xor(dt.max_value())
        } else {
            self.bitwise_xor(-1)
        }
    }
    fn bitwise_and(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::AND, x.into(), false)
    }
    fn bitwise_or(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::OR, x.into(), false)
    }
    fn bitwise_xor(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::XOR, x.into(), false)
    }
    fn bitwise_and_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::AND, x.into(), true)
    }
    fn bitwise_or_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::OR, x.into(), true)
    }
    fn bitwise_xor_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::XOR, x.into(), true)
    }
    /// `mod(x, reverse)`, Python's `%`.
    fn mod_r(&self, x: Operand<Self>, reverse: bool) -> Self {
        let (a, b) = self.broadcasted(x, reverse);
        if dtypes::is_int(a.dtype()) && dtypes::is_int(b.dtype()) {
            return a.alu(Ops::MOD, &[b]);
        }
        a.sub(
            &a.div_r(Operand::T(b.clone()), false, Rounding::Floor)
                .mul(&b),
        )
    }
    fn mod_(&self, x: impl Into<Operand<Self>>) -> Self {
        self.mod_r(x.into(), false)
    }
    fn fmod(&self, x: impl Into<Operand<Self>>) -> Self {
        let (a, b) = self.broadcasted(x.into(), false);
        if dtypes::is_int(a.dtype()) && dtypes::is_int(b.dtype()) {
            return a.alu(Ops::TRUNCMOD, &[b]);
        }
        a.sub(
            &a.div_r(Operand::T(b.clone()), false, Rounding::Trunc)
                .mul(&b),
        )
    }
    /// `div(x, reverse, rounding_mode)`
    fn div_r(&self, x: Operand<Self>, reverse: bool, rounding: Rounding) -> Self {
        let (mut a, b) = self.broadcasted(x, reverse);
        if dtypes::is_int(a.dtype()) && dtypes::is_int(b.dtype()) {
            match rounding {
                Rounding::Trunc => return a.alu(Ops::TRUNCDIV, &[b]),
                Rounding::Floor => return a.alu(Ops::DIV, &[b]),
                Rounding::None => {}
            }
        }
        if dtypes::is_int(a.dtype()) || a.dtype() == DType::Bool {
            a = a.cast(dtypes::default_float());
        }
        // alu, not *: a second promote would cast 1/b
        let d = a.alu(Ops::MUL, &[b.reciprocal()]);
        match rounding {
            Rounding::None => d,
            Rounding::Trunc => d.trunc(),
            Rounding::Floor => d.floor(),
        }
    }
    /// `/`
    fn div(&self, x: impl Into<Operand<Self>>) -> Self {
        self.div_r(x.into(), false, Rounding::None)
    }
    fn div_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.div_r(x.into(), true, Rounding::None)
    }
    /// `//`
    fn floordiv(&self, x: impl Into<Operand<Self>>) -> Self {
        self.div_r(x.into(), false, Rounding::Floor)
    }
    fn floordiv_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.div_r(x.into(), true, Rounding::Floor)
    }
    /// `<`
    fn lt(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::CMPLT, x.into(), false)
    }
    /// `>`
    fn gt(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::CMPLT, x.into(), true)
    }
    /// `>=`
    fn ge(&self, x: impl Into<Operand<Self>>) -> Self {
        self.lt(x).logical_not()
    }
    /// `<=`
    fn le(&self, x: impl Into<Operand<Self>>) -> Self {
        self.gt(x).logical_not()
    }
    /// `.ne`, also `!=`
    fn ne_(&self, x: impl Into<Operand<Self>>) -> Self {
        self.eq_(x).logical_not()
    }
    /// `.eq`
    fn eq_(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::CMPEQ, x.into(), false)
    }
    fn lshift(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::SHL, x.into(), false)
    }
    fn rshift(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::SHR, x.into(), false)
    }
    fn lshift_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::SHL, x.into(), true)
    }
    fn rshift_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::SHR, x.into(), true)
    }
    fn maximum(&self, x: impl Into<Operand<Self>>) -> Self {
        self.binop(Ops::MAX, x.into(), false)
    }
    fn minimum(&self, x: impl Into<Operand<Self>>) -> Self {
        let (t, x) = self.broadcasted(x.into(), false);
        let dt = least_upper_dtype(&[t.dtype(), x.dtype()]);
        if dtypes::is_float(dt) {
            return t.neg().alu(Ops::MAX, &[x.neg()]).neg();
        }
        // the int inverse is done in Python ints, since a const has a weak dtype without width
        let k = dt.konst(dt.min_value().py_add(dt.max_value()));
        t.bitwise_xor(k)
            .alu(Ops::MAX, &[x.bitwise_xor(k)])
            .bitwise_xor(k)
    }
    fn copysign(&self, other: impl Into<Operand<Self>>) -> Self {
        let (a, b) = self.broadcasted(other.into(), false);
        let mag = a.abs();
        b.lt(0)
            .bitwise_or(&b.reciprocal().lt(0))
            .where_(&mag.neg(), &mag)
    }
    fn logaddexp(&self, other: impl Into<Operand<Self>>) -> Self {
        let (a, b) = self.broadcasted(other.into(), false);
        let mx = a.maximum(&b);
        let m = mx.isfinite().where_(&mx, 0);
        a.sub(&m).exp().add(&b.sub(&m).exp()).log().add(&m)
    }
    /// `where(x, y)`
    fn where_(&self, x: impl Into<Operand<Self>>, y: impl Into<Operand<Self>>) -> Self {
        let (x, y) = self.ufix(x.into()).broadcasted(y.into(), false);
        self.alu(Ops::WHERE, &[x, y])
    }
    fn masked_fill(&self, mask: &Self, value: impl Into<Operand<Self>>) -> Self {
        mask.where_(value, self)
    }
    fn threefry(&self, seed: &Self) -> Self {
        self.alu(Ops::THREEFRY, std::slice::from_ref(seed))
    }
    fn reciprocal(&self) -> Self {
        self.alu(Ops::RECIP, &[])
    }
    fn trunc(&self) -> Self {
        self.alu(Ops::TRUNC, &[])
    }
    fn sqrt(&self) -> Self {
        self.alu(Ops::SQRT, &[])
    }
    fn sin(&self) -> Self {
        self.alu(Ops::SIN, &[])
    }
    fn cos(&self) -> Self {
        let s = self.cast(least_upper_float(self.dtype()));
        s.cast(least_upper_dtype(&[s.dtype(), DType::F32]))
            .sub_rev(PI / 2.0)
            .sin()
            .cast(s.dtype())
    }
    fn exp(&self) -> Self {
        let s = self.cast(least_upper_float(self.dtype()));
        s.cast(least_upper_dtype(&[s.dtype(), DType::F32]))
            .mul(1.0 / LN_2)
            .exp2()
            .cast(s.dtype())
    }
    fn log2(&self) -> Self {
        self.alu(Ops::LOG2, &[])
    }
    fn exp2(&self) -> Self {
        self.alu(Ops::EXP2, &[])
    }
    fn pow_r(&self, x: Operand<Self>, reverse: bool) -> Self {
        let neg_int = matches!(x, Operand::C(Const::Int(i)) if i < 0);
        let (base, exponent) = self.broadcasted(x, reverse);
        if !reverse
            && neg_int
            && !dtypes::is_float(least_upper_dtype(&[base.dtype(), exponent.dtype()]))
        {
            panic!("RuntimeError: integers to negative integer powers are not allowed");
        }
        base.alu(Ops::POW, &[exponent])
    }
    fn pow(&self, x: impl Into<Operand<Self>>) -> Self {
        self.pow_r(x.into(), false)
    }
    fn pow_rev(&self, x: impl Into<Operand<Self>>) -> Self {
        self.pow_r(x.into(), true)
    }
    fn square(&self) -> Self {
        self.mul(self)
    }
    fn clamp(&self, min_: Option<Operand<Self>>, max_: Option<Operand<Self>>) -> Self {
        if min_.is_none() && max_.is_none() {
            panic!("RuntimeError: at least one of 'min_' or 'max_' must not be None");
        }
        let ret = match min_ {
            Some(m) => self.lt(m.clone()).where_(m, self),
            None => self.clone(),
        };
        match max_ {
            Some(m) => ret.gt(m.clone()).where_(m, &ret),
            None => ret,
        }
    }
    fn clip(&self, min_: Option<Operand<Self>>, max_: Option<Operand<Self>>) -> Self {
        self.clamp(min_, max_)
    }
    fn isnan(&self) -> Self {
        self.ne_(self)
    }
    fn isinf(&self, detect_positive: bool, detect_negative: bool) -> Self {
        self.eq_(f64::INFINITY)
            .mul(detect_positive)
            .add(&self.eq_(f64::NEG_INFINITY).mul(detect_negative))
    }
    fn isfinite(&self) -> Self {
        self.isinf(true, true)
            .bitwise_or(&self.isnan())
            .logical_not()
    }
    fn isclose(
        &self,
        other: impl Into<Operand<Self>>,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> Self {
        let other = self.ufix(other.into());
        let is_finite_close = self.isfinite().bitwise_and(&other.isfinite()).bitwise_and(
            &self
                .sub(&other)
                .abs()
                .le(&other.abs().mul_rev(rtol).add_rev(atol)),
        );
        let is_infinite_close = self
            .isinf(true, true)
            .bitwise_or(&other.isinf(true, true))
            .bitwise_and(&self.eq_(&other));
        let is_nan_close = self
            .isnan()
            .bitwise_and(&other.isnan())
            .bitwise_and(equal_nan);
        is_finite_close
            .bitwise_or(&is_infinite_close)
            .bitwise_or(&is_nan_close)
    }
    fn ceil(&self) -> Self {
        let b = self.trunc();
        self.gt(&b).where_(&b.add(1), &b)
    }
    fn floor(&self) -> Self {
        let b = self.trunc();
        self.lt(&b).where_(&b.sub(1), &b)
    }
    fn relu(&self) -> Self {
        // as self.maximum(0) the gradient would pass through half when self is 0
        self.gt(0).where_(self, 0)
    }
    fn sigmoid(&self) -> Self {
        self.mul(-1.0 / LN_2).exp2().add_rev(1).reciprocal()
    }
    fn relu6(&self) -> Self {
        let r = self.relu();
        r.lt(6).where_(&r, 6)
    }
    fn hardswish(&self) -> Self {
        self.mul(&self.add(3).relu6()).mul(1.0 / 6.0)
    }
    fn hardsigmoid(&self, alpha: f64, beta: f64) -> Self {
        let y = self.mul_rev(alpha).add(beta).relu();
        y.lt(1).where_(&y, 1)
    }
    fn hardtanh(
        &self,
        min_val: impl Into<Operand<Self>>,
        max_val: impl Into<Operand<Self>>,
    ) -> Self {
        self.clip(Some(min_val.into()), Some(max_val.into()))
    }
    fn leaky_relu(&self, neg_slope: f64) -> Self {
        self.lt(0).where_(&self.mul_rev(neg_slope), self)
    }
    fn tanh(&self) -> Self {
        self.mul_rev(2.0).sigmoid().mul_rev(2.0).sub(1.0)
    }
    fn quick_gelu(&self) -> Self {
        self.mul(&self.mul(1.702).sigmoid())
    }
    /// `gelu(approximate)`: "tanh" or "none".
    fn gelu(&self, approximate: &str) -> Self {
        match approximate {
            "tanh" => self.mul(
                &self
                    .add(&self.pow(3).mul_rev(0.044715))
                    .mul_rev((8.0 / PI).sqrt())
                    .sigmoid(),
            ),
            "none" => self.mul(0.5).mul(&self.div(2f64.sqrt()).erf().add_rev(1.0)),
            a => panic!("RuntimeError: approximate={a:?} is not supported"),
        }
    }
    fn swish(&self) -> Self {
        self.mul(&self.sigmoid())
    }
    fn silu(&self) -> Self {
        self.swish()
    }
    fn rsqrt(&self) -> Self {
        self.sqrt().reciprocal()
    }
    fn log(&self) -> Self {
        self.log2().mul(LN_2)
    }
    fn log10(&self) -> Self {
        self.log2().mul(LOG10_2)
    }
    fn atanh(&self) -> Self {
        self.add_rev(1).div(&self.sub_rev(1)).log().div(2)
    }
    fn asinh(&self) -> Self {
        let sg = self.lt(0).where_(-1.0, 1.0);
        sg.mul(&self.mul(&sg).add(&self.square().add(1).sqrt()).log())
    }
    fn acosh(&self) -> Self {
        self.add(&self.square().sub(1).sqrt()).log()
    }
    fn round(&self) -> Self {
        if !self.is_floating_point() {
            return self.clone();
        }
        let b = self.trunc().div(2.0);
        self.gt(0)
            .eq_(&b.trunc().eq_(&b))
            .where_(&self.sub(0.5).ceil(), &self.add(0.5).floor())
    }
    fn sign(&self) -> Self {
        self.ne_(0).where_(
            &self.lt(0).where_(
                &self.const_like(Const::Int(-1)),
                &self.const_like(Const::Int(1)),
            ),
            &self.const_like(Const::Int(0)),
        )
    }
    fn abs(&self) -> Self {
        self.mul(&self.sign())
    }
    fn tan(&self) -> Self {
        self.sin().div(&self.cos())
    }
    fn asin(&self) -> Self {
        // Abramowitz and Stegun 4.4.46, with a0 = pi/2 so asin(0) is exactly 0
        let coefficients = [
            -0.0012624911,
            0.0066700901,
            -0.0170881256,
            0.0308918810,
            -0.0501743046,
            0.0889789874,
            -0.2145988016,
            PI / 2.0,
        ];
        let s = self.ge(0).where_(1.0, -1.0);
        let a = s.mul(self);
        s.mul(
            &a.sub_rev(1.0)
                .sqrt()
                .mul(&poly_n(&a, &coefficients))
                .sub_rev(PI / 2.0),
        )
    }
    fn acos(&self) -> Self {
        self.asin().sub_rev(PI / 2.0)
    }
    fn atan(&self) -> Self {
        self.div(&self.mul(self).add_rev(1).sqrt()).asin()
    }
    fn elu(&self, alpha: f64) -> Self {
        self.gt(0)
            .where_(self, &self.sub(&self.relu()).exp().sub(1).mul_rev(alpha))
    }
    fn celu(&self, alpha: f64) -> Self {
        self.div(alpha).elu(1.0).mul_rev(alpha)
    }
    fn selu(&self, alpha: f64, gamma: f64) -> Self {
        self.elu(alpha).mul_rev(gamma)
    }
    fn softplus(&self, beta: f64) -> Self {
        self.mul(beta).logaddexp(0.0).mul_rev(1.0 / beta)
    }
    fn mish(&self) -> Self {
        self.mul(&self.softplus(1.0).tanh())
    }
    fn logsigmoid(&self) -> Self {
        self.neg().softplus(1.0).neg()
    }
    fn sinh(&self) -> Self {
        self.exp().sub(&self.neg().exp()).div(2)
    }
    fn cosh(&self) -> Self {
        self.exp().add(&self.neg().exp()).div(2)
    }
    fn erf(&self) -> Self {
        // Abramowitz and Stegun 7.1.26
        let s = self.ge(0).where_(1.0, -1.0);
        let t = s.mul(self).mul_rev(0.3275911).add_rev(1.0).div_rev(1.0);
        let p = poly_n(
            &t,
            &[
                1.061405429,
                -1.453152027,
                1.421413741,
                -0.284496736,
                0.254829592,
            ],
        );
        s.mul(&t.mul(&p).mul(&self.square().neg().exp()).sub_rev(1.0))
    }
    fn softsign(&self) -> Self {
        self.div(&self.abs().add_rev(1))
    }
}
