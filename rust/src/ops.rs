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
        if self.dtype().is_unsigned() || self.dtype() == crate::DType::Bool {
            self.clone()
        } else {
            self.maximum(&(-self))
        }
    }
    pub fn copysign(&self, rhs: &Self) -> Self {
        let dtype = self.dtype().promote(rhs.dtype());
        let (mag, b) = (self.cast(dtype).abs(), rhs.cast(dtype));
        let neg = b
            .less(&b.scalar(0.))
            .bitwise_or(&b.reciprocal().less(&b.scalar(0.)));
        neg.where_cond(&(-&mag), &mag)
    }
    pub fn sign(&self) -> Self {
        let zero = self.scalar(0.);
        self.greater(&zero).cast(self.dtype()) - self.less(&zero).cast(self.dtype())
    }
    pub fn minimum(&self, rhs: &Self) -> Self {
        if !self.is_floating_point() || !rhs.is_floating_point() {
            self.less(rhs).where_cond(self, rhs)
        } else {
            -(-self).maximum(&(-rhs))
        }
    }
    pub fn clamp(&self, lo: impl Into<Option<f32>>, hi: impl Into<Option<f32>>) -> Self {
        let (lo, hi) = (lo.into(), hi.into());
        assert!(
            lo.is_some() || hi.is_some(),
            "clamp requires at least one bound"
        );
        // Strict comparisons keep gradients at both boundaries and pass NaNs through.
        let mut result = self.clone();
        if let Some(lo) = lo {
            let lower = self.scalar(lo);
            result = result.less(&lower).where_cond(&lower, &result);
        }
        if let Some(hi) = hi {
            let upper = self.scalar(hi);
            result = upper.less(&result).where_cond(&upper, &result);
        }
        result
    }
    pub fn isfinite(&self) -> Self {
        self.isnan().bitwise_or(&self.isinf()).logical_not()
    }
    pub fn isnan(&self) -> Self {
        self.ne(self)
    }
    pub fn isinf(&self) -> Self {
        if self.is_floating_point() {
            // All supported compact floats widen exactly to f32.
            let x = self.cast(self.dtype().promote(crate::DType::F32));
            x.abs().equal(&x.scalar(f32::INFINITY))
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

impl Tensor {
    pub fn dot(&self, rhs: &Self) -> Self {
        self.matmul(rhs)
    }
    pub fn linspace(start: f32, stop: f32, steps: usize) -> Self {
        if steps <= 1 {
            return Self::full([steps], start);
        }
        Self::arange(steps).float() * ((stop - start) / (steps - 1) as f32) + start
    }
    pub fn isclose(&self, other: &Self, rtol: f32, atol: f32, equal_nan: bool) -> Self {
        let near = (self - other)
            .abs()
            .less_equal(&(other.abs() * rtol + atol));
        let finite = self
            .isfinite()
            .bitwise_and(&other.isfinite())
            .bitwise_and(&near);
        let same = finite.bitwise_or(&self.equal(other));
        if equal_nan {
            same.bitwise_or(&self.isnan().bitwise_and(&other.isnan()))
        } else {
            same
        }
    }
    pub fn allclose(
        &self,
        other: &Self,
        rtol: f32,
        atol: f32,
        equal_nan: bool,
    ) -> crate::Result<bool> {
        self.isclose(other, rtol, atol, equal_nan)
            .all()
            .item_as::<bool>()
    }
    pub fn lerp(&self, end: &Self, weight: &Self) -> Self {
        self + (end - self) * weight
    }
    pub fn clip(&self, lo: impl Into<Option<f32>>, hi: impl Into<Option<f32>>) -> Self {
        self.clamp(lo, hi)
    }
    pub fn rsqrt(&self) -> Self {
        self.sqrt().reciprocal()
    }
    pub fn log10(&self) -> Self {
        self.log2() * std::f32::consts::LOG10_2
    }
    pub fn logaddexp(&self, other: &Self) -> Self {
        let mx = self.maximum(other);
        let m = mx.isfinite().where_cond(&mx, &mx.scalar(0.));
        ((self - &m).exp() + (other - &m).exp()).log() + m
    }
    pub fn logsumexp(&self, axis: isize, keepdim: bool) -> Self {
        let mx = self.max_axis(axis, true).detach();
        let m = mx.isfinite().where_cond(&mx, &mx.scalar(0.));
        let z = (self - &m).exp().sum_axis(axis, keepdim).log();
        z + if keepdim { m } else { m.squeeze(Some(axis)) }
    }
    pub fn logcumsumexp(&self, axis: isize) -> Self {
        if self.ndim() == 0 {
            return self.clone();
        }
        let x = self.as_float().transpose(axis, -1);
        let ids = Self::indices(x.size(-1), self.device());
        let mask = ids.less_equal(&ids.unsqueeze(-1));
        let z = mask.where_cond(&x.unsqueeze(-2), &x.scalar(f32::NEG_INFINITY));
        z.logsumexp(-1, false).transpose(-1, axis)
    }
    pub fn softmin(&self, axis: isize) -> Self {
        (-self).softmax(axis)
    }
    pub fn relu6(&self) -> Self {
        let r = self.relu();
        let six = r.scalar(6.);
        r.less(&six).where_cond(&r, &six)
    }
    pub fn hardswish(&self) -> Self {
        self * (self + 3.).relu6() * (1. / 6.)
    }
    pub fn hardsigmoid(&self, alpha: f32, beta: f32) -> Self {
        let r = (alpha * self + beta).relu();
        r.less(&r.scalar(1.)).where_cond(&r, &r.scalar(1.))
    }
    pub fn hardtanh(&self, lo: f32, hi: f32) -> Self {
        self.clamp(lo, hi)
    }
    pub fn leaky_relu(&self, negative_slope: f32) -> Self {
        self.less(&self.scalar(0.))
            .where_cond(&(negative_slope * self), self)
    }
    pub fn quick_gelu(&self) -> Self {
        self * (self * 1.702).sigmoid()
    }
    pub fn gelu(&self) -> Self {
        self * ((self + 0.044715 * self.square() * self) * (8. / std::f32::consts::PI).sqrt())
            .sigmoid()
    }
    pub fn gelu_erf(&self) -> Self {
        self * 0.5 * (1. + (self / std::f32::consts::SQRT_2).erf())
    }
    pub fn swish(&self) -> Self {
        self * self.sigmoid()
    }
    pub fn silu(&self) -> Self {
        self.swish()
    }
    pub fn elu(&self, alpha: f32) -> Self {
        self.greater(&self.scalar(0.))
            .where_cond(self, &(alpha * ((self - self.relu()).exp() - 1.)))
    }
    pub fn celu(&self, alpha: f32) -> Self {
        alpha * (self / alpha).elu(1.)
    }
    pub fn selu(&self) -> Self {
        1.050701 * self.elu(1.6732632)
    }
    pub fn softplus(&self, beta: f32) -> Self {
        let x = self * beta;
        x.logaddexp(&x.scalar(0.)) / beta
    }
    pub fn mish(&self) -> Self {
        self * self.softplus(1.).tanh()
    }
    pub fn logsigmoid(&self) -> Self {
        -(-self).softplus(1.)
    }
    pub fn softsign(&self) -> Self {
        self / (1. + self.abs())
    }
    pub fn sinh(&self) -> Self {
        (self.exp() - (-self).exp()) / 2.
    }
    pub fn cosh(&self) -> Self {
        (self.exp() + (-self).exp()) / 2.
    }
    pub fn tan(&self) -> Self {
        self.sin() / self.cos()
    }
    pub fn atanh(&self) -> Self {
        ((1. + self) / (1. - self)).log() / 2.
    }
    pub fn asinh(&self) -> Self {
        let s = self.polarity();
        &s * (self * &s + (self.square() + 1.).sqrt()).log()
    }
    pub fn acosh(&self) -> Self {
        (self + (self.square() - 1.).sqrt()).log()
    }

    fn polarity(&self) -> Self {
        let x = self.as_float();
        x.less(&x.scalar(0.))
            .where_cond(&x.scalar(-1.), &x.scalar(1.))
    }
    fn polynomial(&self, coefficients: &[f64]) -> Self {
        let c = |f| self.constant(Scalar::Float(f));
        coefficients[1..]
            .iter()
            .fold(c(coefficients[0]), |acc, &k| acc * self + c(k))
    }
    pub fn asin(&self) -> Self {
        let s = self.polarity();
        let a = &s * self;
        let p = a.polynomial(&[
            -0.0012624911,
            0.0066700901,
            -0.0170881256,
            0.0308918810,
            -0.0501743046,
            0.0889789874,
            -0.2145988016,
            std::f64::consts::FRAC_PI_2,
        ]);
        s * (std::f32::consts::FRAC_PI_2 - (1. - a).sqrt() * p)
    }
    pub fn acos(&self) -> Self {
        std::f32::consts::FRAC_PI_2 - self.asin()
    }
    pub fn atan(&self) -> Self {
        (self / (1. + self.square()).sqrt()).asin()
    }
    pub fn erf(&self) -> Self {
        let s = self.polarity();
        let t = (1. + 0.3275911 * (&s * self)).reciprocal();
        let p = t.polynomial(&[
            1.061405429,
            -1.453152027,
            1.421413741,
            -0.284496736,
            0.254829592,
        ]);
        s * (1. - t * p * (-self.square()).exp())
    }

    pub fn var(&self, axes: &[isize], keepdim: bool, correction: usize) -> Self {
        let x = self.as_float();
        let n = axes.iter().map(|&a| x.size(a)).product::<usize>();
        let squares = (&x - x.mean_axes(axes, true))
            .square()
            .cast(x.dtype().sum_acc_dtype());
        (squares.sum_axes(axes, keepdim) / n.saturating_sub(correction) as f32).cast(x.dtype())
    }
    pub fn var_mean(&self, axes: &[isize], keepdim: bool, correction: usize) -> (Self, Self) {
        (
            self.var(axes, keepdim, correction),
            self.mean_axes(axes, keepdim),
        )
    }
    pub fn std(&self, axes: &[isize], keepdim: bool, correction: usize) -> Self {
        self.var(axes, keepdim, correction).sqrt()
    }
    pub fn std_mean(&self, axes: &[isize], keepdim: bool, correction: usize) -> (Self, Self) {
        (
            self.std(axes, keepdim, correction),
            self.mean_axes(axes, keepdim),
        )
    }
    pub fn normalize(&self, p: f32, axis: isize, eps: f32) -> Self {
        let norm = if p == f32::INFINITY {
            self.abs().max_axis(axis, true)
        } else if p == f32::NEG_INFINITY {
            self.abs().min_axis(axis, true)
        } else if p == 0. {
            self.ne(&self.scalar(0.)).sum_axis(axis, true).float()
        } else {
            self.abs().powf(p).sum_axis(axis, true).powf(1. / p)
        };
        self / norm.maximum(&norm.scalar(eps))
    }
    pub fn rmsnorm(&self, axes: &[isize], eps: f32) -> Self {
        self * (self.square().mean_axes(axes, true) + eps).rsqrt()
    }
    pub fn layernorm(&self, axes: &[isize], eps: f32) -> Self {
        (self - self.mean_axes(axes, true)).rmsnorm(axes, eps)
    }
    pub fn batchnorm(
        &self,
        weight: Option<&Self>,
        bias: Option<&Self>,
        mean: &Self,
        invstd: &Self,
        axis: isize,
    ) -> Self {
        let mut dims = vec![1; self.ndim()];
        dims[crate::tensor::axis_index(axis, self.ndim())] = self.size(axis);
        let mut out = (self - mean.reshape(&dims)) * invstd.reshape(&dims);
        if let Some(w) = weight {
            out = out * w.reshape(&dims);
        }
        if let Some(b) = bias {
            out = out + b.reshape(&dims);
        }
        out
    }
}

impl Tensor {
    /// Odd-polynomial Newton–Schulz iteration over the final two axes.
    pub fn newton_schulz(&self, steps: usize, params: &[f32], eps: f32) -> Self {
        assert!(self.ndim() >= 2 && !params.is_empty());
        let d = self.ndim();
        if self.shape()[d - 2] > self.shape()[d - 1] {
            return self
                .transpose(-2, -1)
                .newton_schulz(steps, params, eps)
                .transpose(-2, -1);
        }
        let mut g = self / (self.square().sum_axes(&[-2, -1], true).sqrt() + eps);
        for _ in 0..steps {
            let gram = g.matmul(&g.transpose(-2, -1));
            let mut power = g;
            g = &power * params[0];
            for &c in &params[1..] {
                power = gram.matmul(&power);
                g = g + &power * c;
            }
        }
        g
    }
}
