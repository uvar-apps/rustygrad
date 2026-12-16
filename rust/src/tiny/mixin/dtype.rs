//! Port of `tinygrad/mixin/dtype.py` at `cdabdcba`: `DTypeMixin`.

use super::super::dtype::{DType, dtypes};

/// `DTypeMixin`. Implementors give `dtype`, `cast` and `bitcast`; `UOp` and `Tensor` cast through
/// an `Ops.CAST` unless the dtype already matches, `UPat` builds a CAST pattern.
pub trait DTypeMixin: Clone + Sized {
    fn dtype(&self) -> DType;
    fn cast(&self, dtype: DType) -> Self;
    fn bitcast(&self, dtype: DType) -> Self;

    fn element_size(&self) -> usize {
        if dtypes::WEAKS.contains(&self.dtype()) {
            panic!(
                "RuntimeError: element_size requires a concrete dtype, got {}",
                self.dtype()
            );
        }
        self.dtype().itemsize()
    }
    fn is_floating_point(&self) -> bool {
        dtypes::is_float(self.dtype())
    }
    fn float(&self) -> Self {
        self.cast(DType::F32)
    }
    fn half(&self) -> Self {
        self.cast(DType::F16)
    }
    fn int(&self) -> Self {
        self.cast(DType::I32)
    }
    fn bool_(&self) -> Self {
        self.cast(DType::Bool)
    }
    fn bfloat16(&self) -> Self {
        self.cast(DType::BF16)
    }
    fn double(&self) -> Self {
        self.cast(DType::F64)
    }
    fn long(&self) -> Self {
        self.cast(DType::I64)
    }
    fn short(&self) -> Self {
        self.cast(DType::I16)
    }
}
