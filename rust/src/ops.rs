//! Composite tensor operations. Keep these in terms of graph primitives so
//! broadcasting, lowering and differentiation work across devices.
use crate::{
    Tensor,
    dtype::Scalar,
    tensor::{Binary, Unary},
};

impl Tensor {
    pub fn full_like(&self, value: f32) -> Self {
        self.scalar(value).expand(self.shape())
    }
    pub fn zeros_like(&self) -> Self {
        self.full_like(0.)
    }
    pub fn ones_like(&self) -> Self {
        self.full_like(1.)
    }

    pub fn logical_not(&self) -> Self {
        self.bool().equal(&self.scalar(0.).bool())
    }
    pub fn ne(&self, rhs: &Self) -> Self {
        self.equal(rhs).logical_not()
    }
    pub fn greater(&self, rhs: &Self) -> Self {
        rhs.less(self)
    }
    pub fn less_equal(&self, rhs: &Self) -> Self {
        self.less(rhs).bitwise_or(&self.equal(rhs))
    }
    pub fn greater_equal(&self, rhs: &Self) -> Self {
        rhs.less_equal(self)
    }

    fn integer_op(&self, rhs: &Self, op: Binary) -> Self {
        assert!(
            !self.dtype().promote(rhs.dtype()).is_float(),
            "integer operands required"
        );
        self.binary(rhs, op)
    }
    pub fn bitwise_and(&self, rhs: &Self) -> Self {
        self.integer_op(rhs, Binary::And)
    }
    pub fn bitwise_or(&self, rhs: &Self) -> Self {
        self.integer_op(rhs, Binary::Or)
    }
    pub fn bitwise_xor(&self, rhs: &Self) -> Self {
        self.integer_op(rhs, Binary::Xor)
    }
    pub fn bitwise_not(&self) -> Self {
        self.bitwise_xor(&self.constant(Scalar::Int(-1)))
    }
    pub fn lshift(&self, rhs: &Self) -> Self {
        self.integer_op(rhs, Binary::Shl)
    }
    pub fn rshift(&self, rhs: &Self) -> Self {
        self.integer_op(rhs, Binary::Shr)
    }
    pub fn trunc_div(&self, rhs: &Self) -> Self {
        if self.dtype().promote(rhs.dtype()).is_float() {
            (self / rhs).trunc()
        } else {
            self.integer_op(rhs, Binary::TruncDiv)
        }
    }
    pub fn fmod(&self, rhs: &Self) -> Self {
        if self.dtype().promote(rhs.dtype()).is_float() {
            self - self.trunc_div(rhs) * rhs
        } else {
            self.integer_op(rhs, Binary::TruncMod)
        }
    }
    pub fn modulo(&self, rhs: &Self) -> Self {
        let r = self.fmod(rhs);
        let z = r.scalar(0.);
        let adjust = r.less(&z).bitwise_xor(&rhs.less(&z)).bitwise_and(&r.ne(&z));
        adjust.where_cond(&(&r + rhs), &r)
    }
    pub fn pow(&self, rhs: &Self) -> Self {
        if !self.dtype().promote(rhs.dtype()).is_float() {
            return self
                .float()
                .binary(&rhs.float(), Binary::Pow)
                .cast(self.dtype().promote(rhs.dtype()));
        }
        self.binary(rhs, Binary::Pow)
    }
    pub fn powf(&self, exp: f32) -> Self {
        self.pow(&self.as_float().scalar(exp))
    }
    pub fn trunc(&self) -> Self {
        self.unary(Unary::Trunc)
    }
    pub fn ceil(&self) -> Self {
        let t = self.trunc();
        &t + t.less(self).cast(self.dtype())
    }
    pub fn floor(&self) -> Self {
        let t = self.trunc();
        &t - self.less(&t).cast(self.dtype())
    }
    pub fn round(&self) -> Self {
        if !self.is_floating_point() {
            return self.clone();
        }
        let t = self.trunc();
        let rem = (self - &t).abs();
        let half = self.scalar(0.5);
        let odd = t.fmod(&self.scalar(2.)).ne(&self.scalar(0.));
        let up = half
            .less(&rem)
            .bitwise_or(&rem.equal(&half).bitwise_and(&odd));
        up.where_cond(&(&t + self.sign()), &t)
    }
    pub fn abs(&self) -> Self {
        if self.dtype().is_unsigned() {
            self.clone()
        } else {
            self.maximum(&(-self))
        }
    }
    pub fn sign(&self) -> Self {
        let zero = self.scalar(0.);
        self.greater(&zero).cast(self.dtype()) - self.less(&zero).cast(self.dtype())
    }
    pub fn minimum(&self, rhs: &Self) -> Self {
        if self.dtype().is_unsigned() || rhs.dtype().is_unsigned() {
            self.less(rhs).where_cond(self, rhs)
        } else {
            -(-self).maximum(&(-rhs))
        }
    }
    pub fn clamp(&self, lo: f32, hi: f32) -> Self {
        self.maximum(&self.scalar(lo)).minimum(&self.scalar(hi))
    }
    pub fn isfinite(&self) -> Self {
        self.isnan().bitwise_or(&self.isinf()).logical_not()
    }
    pub fn isnan(&self) -> Self {
        self.ne(self)
    }
    pub fn isinf(&self) -> Self {
        if self.is_floating_point() {
            self.double()
                .abs()
                .equal(&self.double().scalar(f32::INFINITY))
        } else {
            self.zeros_like().bool()
        }
    }
    pub fn all(&self) -> Self {
        self.logical_not().max().logical_not()
    }
    pub fn any(&self) -> Self {
        self.bool().max()
    }
}
