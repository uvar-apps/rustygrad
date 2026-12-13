//! HIP's stable C entry points. Load each component on first use so CPU-only
//! programs and HIP kernels without GEMMs do not need a BLAS installation.
#![allow(non_snake_case)]
use crate::Result;
use libloading::Library;
use std::{
    ffi::{CStr, c_char, c_void},
    path::PathBuf,
    sync::OnceLock,
};
pub(super) type Ptr = *mut c_void;

pub(super) fn root() -> PathBuf {
    std::env::var_os("ROCM_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| "/opt/rocm".into())
}

macro_rules! api {
    ($ty:ident,$load:ident,$lib:literal, $($name:ident($($arg:ty),*) -> $ret:ty;)*) => {
        pub(super) struct $ty {
            $(pub $name: unsafe extern "C" fn($($arg),*) -> $ret,)*
            _library: Library,
        }
        pub(super) fn $load()->Result<&'static $ty>{
            static API:OnceLock<std::result::Result<$ty,String>>=OnceLock::new();
            API.get_or_init(|| {
                // SAFETY: use the documented C ABI from hip_runtime_api.h,
                // hiprtc.h and rocblas.h. Keep the handle alive with the symbols.
                unsafe {
                    let lib=Library::new(root().join("lib").join($lib)).or_else(|_| Library::new($lib)).map_err(|e|e.to_string())?;
                    Ok($ty {
                        $($name:*lib.get(stringify!($name).as_bytes()).map_err(|e|e.to_string())?,)*
                        _library:lib,
                    })
                }
            }).as_ref().map_err(|s|s.clone().into())
        }
    };
}
api!(Hip,hip,"libamdhip64.so",
    hipGetErrorString(i32)->*const c_char;
    hipGetDeviceCount(*mut i32)->i32;
    hipSetDevice(i32)->i32;
    hipCtxGetCurrent(*mut Ptr)->i32;
    hipGetDevicePropertiesR0600(Ptr,i32)->i32;
    hipMemGetInfo(*mut usize,*mut usize)->i32;
    hipRuntimeGetVersion(*mut i32)->i32;
    hipStreamCreateWithFlags(*mut Ptr,u32)->i32;
    hipLaunchHostFunc(Ptr,unsafe extern "C" fn(Ptr),Ptr)->i32;
    hipStreamDestroy(Ptr)->i32;
    hipStreamSynchronize(Ptr)->i32;
    hipStreamWaitEvent(Ptr,Ptr,u32)->i32;
    hipStreamWriteValue32(Ptr,Ptr,u32,u32)->i32;
    hipStreamWaitValue32(Ptr,Ptr,u32,u32,u32)->i32;
    hipEventCreate(*mut Ptr)->i32;
    hipEventDestroy(Ptr)->i32;
    hipEventRecord(Ptr,Ptr)->i32;
    hipEventSynchronize(Ptr)->i32;
    hipEventElapsedTime(*mut f32,Ptr,Ptr)->i32;
    hipMallocAsync(*mut Ptr,usize,Ptr)->i32;
    hipFreeAsync(Ptr,Ptr)->i32;
    hipHostMalloc(*mut Ptr,usize,u32)->i32;
    hipHostFree(Ptr)->i32;
    hipHostRegister(Ptr,usize,u32)->i32;
    hipHostUnregister(Ptr)->i32;
    hipHostGetDevicePointer(*mut Ptr,Ptr,u32)->i32;
    hipMemcpyAsync(Ptr,Ptr,usize,i32,Ptr)->i32;
    hipMemcpyPeer(Ptr,i32,Ptr,i32,usize)->i32;
    hipMemsetAsync(Ptr,i32,usize,Ptr)->i32;
    hipModuleLoadData(*mut Ptr,Ptr)->i32;
    hipModuleGetFunction(*mut Ptr,Ptr,*const c_char)->i32;
    hipModuleUnload(Ptr)->i32;
    hipModuleLaunchKernel(Ptr,u32,u32,u32,u32,u32,u32,u32,Ptr,*mut Ptr,*mut Ptr)->i32;
);
impl Hip {
    pub fn check(&self, status: i32) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: HIP returns a static, NUL-terminated string for error codes.
        let msg = unsafe {
            let p = (self.hipGetErrorString)(status);
            if p.is_null() {
                "unknown".into()
            } else {
                CStr::from_ptr(p).to_string_lossy()
            }
        };
        Err(format!("HIP error {status}: {msg}").into())
    }
}
api!(Rtc,rtc,"libhiprtc.so",
    hiprtcVersion(*mut i32,*mut i32)->i32;
    hiprtcCreateProgram(*mut Ptr,*const c_char,*const c_char,i32,*const *const c_char,*const *const c_char)->i32;
    hiprtcCompileProgram(Ptr,i32,*const *const c_char)->i32;
    hiprtcGetProgramLogSize(Ptr,*mut usize)->i32;
    hiprtcGetProgramLog(Ptr,*mut u8)->i32;
    hiprtcGetCodeSize(Ptr,*mut usize)->i32;
    hiprtcGetCode(Ptr,*mut u8)->i32;
    hiprtcDestroyProgram(*mut Ptr)->i32;
);
api!(Blas,blas,"librocblas.so",
    rocblas_create_handle(*mut Ptr)->i32;
    rocblas_destroy_handle(Ptr)->i32;
    rocblas_set_stream(Ptr,Ptr)->i32;
    rocblas_gemm_strided_batched_ex(Ptr,i32,i32,i32,i32,i32,*const f32,Ptr,i32,i32,i64,Ptr,i32,i32,i64,*const f32,Ptr,i32,i32,i64,Ptr,i32,i32,i64,i32,i32,i32,i32,u32)->i32;
);
