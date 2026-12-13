//! rocBLAS is column major. Compute C^T = B^T A^T so row-major inputs
//! need no layout conversion, including a shared or pretransposed weight.
use super::{
    Target,
    ffi::{Ptr, blas},
};
use crate::{DType, Result, mma::Layout};
use std::{cell::RefCell, collections::HashMap, ptr::null_mut, rc::Rc};

struct Handle {
    target: Target,
    ptr: Ptr,
}
fn check(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("rocBLAS error {status}").into())
    }
}
impl Handle {
    fn get(target: Target) -> Result<Rc<Self>> {
        thread_local! {static HANDLES:RefCell<HashMap<usize,Rc<Handle>>>=RefCell::new(HashMap::new());}
        HANDLES.with_borrow_mut(|map| {
            if let Some(h) = map.get(&target.ordinal) {
                return Ok(h.clone());
            }
            let rt = target.runtime()?;
            let lib = blas()?;
            let mut ptr = null_mut();
            // SAFETY: initialize on the selected device and keep its stream
            // fixed for this thread's handle. Host scalar mode is the default.
            unsafe {
                check((lib.rocblas_create_handle)(&mut ptr))?;
                let h = Rc::new(Self { ptr, target });
                check((lib.rocblas_set_stream)(ptr, rt.compute))?;
                map.insert(target.ordinal, h.clone());
                Ok(h)
            }
        })
    }
}
impl Drop for Handle {
    fn drop(&mut self) {
        if let Ok(rt) = self.target.runtime() {
            let _ = rt.sync(rt.compute);
            // SAFETY: the final Rc uniquely owns this initialized handle.
            unsafe {
                (blas().unwrap().rocblas_destroy_handle)(self.ptr);
            }
        }
    }
}

pub(super) struct Gemm {
    handle: Rc<Handle>,
    layout: Layout,
    ty: i32,
}
const FP32: i32 = 151;
impl Gemm {
    pub fn new(target: Target, layout: Layout, dtype: DType) -> Result<Self> {
        if crate::gpu::option("DEBUG", 0) >= 3 {
            eprintln!(
                "rocBLAS {dtype:?} {}x{}x{} transposed {} shared {}",
                layout.m, layout.n, layout.k, layout.transposed, layout.shared_rhs
            );
        }
        let ty = match dtype {
            DType::F16 => 150,
            DType::F32 => FP32,
            DType::BF16 => 168,
            _ => return Err("unsupported rocBLAS input".into()),
        };
        Ok(Self {
            handle: Handle::get(target)?,
            layout,
            ty,
        })
    }
    pub fn run(&self, args: &[u64]) -> Result<()> {
        let &[out, lhs, rhs] = args else {
            return Err("invalid GEMM arity".into());
        };
        let Layout {
            m,
            n,
            k,
            batch,
            shared_rhs,
            transposed,
        } = self.layout;
        let (m, n, k) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(k)?);
        let (stride_l, stride_r, stride_out) = (
            m as i64 * k as i64,
            if shared_rhs { 0 } else { n as i64 * k as i64 },
            m as i64 * n as i64,
        );
        self.handle.target.activate()?;
        const N: i32 = 111;
        const T: i32 = 112;
        // SAFETY: Mma recognition checked both layouts and element counts.
        // C and D alias exactly, beta is zero, and the result is always FP32.
        unsafe {
            check((blas()?.rocblas_gemm_strided_batched_ex)(
                self.handle.ptr,
                if transposed { T } else { N },
                N,
                n,
                m,
                k,
                &1.,
                rhs as Ptr,
                self.ty,
                if transposed { k } else { n },
                stride_r,
                lhs as Ptr,
                self.ty,
                k,
                stride_l,
                &0.,
                out as Ptr,
                FP32,
                n,
                stride_out,
                out as Ptr,
                FP32,
                n,
                stride_out,
                batch.try_into()?,
                FP32,
                0,
                0,
                0,
            ))
        }
    }
}
