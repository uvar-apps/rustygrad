//! Port of `tinygrad/mixin/` at `cdabdcba`: the math shared by `UOp`, `UPat` and `Tensor`.
//!
//! Each Python mixin class is a trait. A type implements the methods its Python class must
//! override and gets the rest as default methods. Arguments typed `Self|ConstType` in Python
//! are [`Operand`]s, so `x.add(1)`, `x.add(2.5)` and `x.add(&y)` all work.

pub mod dtype;
pub mod elementwise;
pub mod movement;

use super::dtype::Const;

/// `Self|ConstType`: a value of the same kind, or a Python constant.
#[derive(Clone, Debug)]
pub enum Operand<T> {
    T(T),
    C(Const),
}

impl<T: Clone> From<&T> for Operand<T> {
    fn from(t: &T) -> Self {
        Operand::T(t.clone())
    }
}
impl<T> From<Const> for Operand<T> {
    fn from(c: Const) -> Self {
        Operand::C(c)
    }
}
impl<T> From<bool> for Operand<T> {
    fn from(b: bool) -> Self {
        Operand::C(Const::Bool(b))
    }
}
impl<T> From<f64> for Operand<T> {
    fn from(f: f64) -> Self {
        Operand::C(Const::Float(f))
    }
}
macro_rules! int_operand {
    ($($t:ty),*) => {$(
        impl<T> From<$t> for Operand<T> {
            fn from(i: $t) -> Self {
                Operand::C(Const::Int(i as i128))
            }
        }
    )*};
}
int_operand!(i32, i64, i128, u32, u64, usize);

/// `polyN(x, p)`: Horner's rule, `((p0*x + p1)*x + p2)...`, each constant on the left.
pub fn poly_n<T: elementwise::ElementwiseMixin>(x: &T, p: &[f64]) -> T {
    // functools.reduce(lambda acc,c: acc*x+c, p): the float p[0] times x (`__rmul__`), plus p[1], then
    // acc*x+c for the rest. A single coefficient would return the float itself, which has no T.
    assert!(
        p.len() >= 2,
        "polyN of {} coefficients returns a float",
        p.len()
    );
    let mut acc = x.mul_rev(p[0]).add(p[1]);
    for &c in &p[2..] {
        acc = acc.mul(x).add(c);
    }
    acc
}

/// `std::ops` operators for a mixin type: `&a + &b`, `&a * 2`, `-&a`, `!&a` (bitwise not).
#[macro_export]
macro_rules! tiny_math_ops {
    ($t:ty) => {
        $crate::tiny_math_ops!(@bin $t, Add, add, add);
        $crate::tiny_math_ops!(@bin $t, Sub, sub, sub);
        $crate::tiny_math_ops!(@bin $t, Mul, mul, mul);
        $crate::tiny_math_ops!(@bin $t, Div, div, div);
        $crate::tiny_math_ops!(@bin $t, Rem, rem, mod_);
        $crate::tiny_math_ops!(@bin $t, BitAnd, bitand, bitwise_and);
        $crate::tiny_math_ops!(@bin $t, BitOr, bitor, bitwise_or);
        $crate::tiny_math_ops!(@bin $t, BitXor, bitxor, bitwise_xor);
        $crate::tiny_math_ops!(@bin $t, Shl, shl, lshift);
        $crate::tiny_math_ops!(@bin $t, Shr, shr, rshift);
        impl std::ops::Neg for &$t {
            type Output = $t;
            fn neg(self) -> $t {
                $crate::tiny::mixin::elementwise::ElementwiseMixin::neg(self)
            }
        }
        impl std::ops::Not for &$t {
            type Output = $t;
            fn not(self) -> $t {
                $crate::tiny::mixin::elementwise::ElementwiseMixin::bitwise_not(self)
            }
        }
    };
    (@bin $t:ty, $tr:ident, $f:ident, $m:ident) => {
        impl<R: Into<$crate::tiny::mixin::Operand<$t>>> std::ops::$tr<R> for &$t {
            type Output = $t;
            fn $f(self, rhs: R) -> $t {
                $crate::tiny::mixin::elementwise::ElementwiseMixin::$m(self, rhs)
            }
        }
        impl<R: Into<$crate::tiny::mixin::Operand<$t>>> std::ops::$tr<R> for $t {
            type Output = $t;
            fn $f(self, rhs: R) -> $t {
                $crate::tiny::mixin::elementwise::ElementwiseMixin::$m(&self, rhs)
            }
        }
    };
}
