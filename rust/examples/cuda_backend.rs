//! Optional C ABI for the upstream tinygrad command encoder. The paired
//! ctypes module owns every returned allocation token exactly once.
use rustygrad::{
    Result,
    cuda::{self, CudaBuffer as GpuBuffer, Kernel, Queue, Renderer, Target},
};
use std::{
    ffi::{CStr, CString, c_char},
    sync::Mutex,
};
mod gpu_backend;
use gpu_backend::checked;
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_device(ordinal: usize, slots: *mut usize) -> i32 {
    checked(|| {
        let t = Target::new(ordinal);
        let info = t.info()?;
        let values = [
            t.context_handle()? as usize,
            t.stream_handle(Queue::Compute)? as usize,
            t.stream_handle(Queue::Copy)? as usize,
            info.arch[3..].parse()?,
            cuda::device_count()?,
        ];
        unsafe {
            slots.copy_from_nonoverlapping(values.as_ptr(), values.len());
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_compile(
    arch: *const c_char,
    mode: u32,
    src: *const c_char,
    out: *mut *mut c_char,
) -> i32 {
    checked(|| {
        let src = unsafe { CStr::from_ptr(src) }.to_str()?;
        let renderer = match mode {
            0 => Renderer::Nvrtc,
            1 => Renderer::Nvcc,
            2 => Renderer::Ptx,
            _ => return Err("unknown compiler".into()),
        };
        let arch = unsafe { CStr::from_ptr(arch) }.to_str()?;
        let ptx = renderer.compile(arch, src)?;
        unsafe {
            out.write(CString::new(ptx)?.into_raw());
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_disassemble(
    arch: *const c_char,
    ptx: *const c_char,
    out: *mut *mut c_char,
) -> i32 {
    checked(|| {
        let ptx = unsafe { CStr::from_ptr(ptx) }.to_str()?;
        let arch = unsafe { CStr::from_ptr(arch) }.to_str()?;
        let sass = cuda::disassemble(&cuda::assemble_ptx(arch, ptx)?)?;
        unsafe {
            out.write(CString::new(sass)?.into_raw());
        }
        Ok(())
    })
}

// The host encoder retains linked function addresses for process lifetime.
static MODULES: Mutex<Vec<Kernel>> = Mutex::new(Vec::new());
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_function(
    ordinal: usize,
    ptx: *const c_char,
    entry: *const c_char,
    out: *mut usize,
) -> i32 {
    checked(|| {
        let ptx = unsafe { CStr::from_ptr(ptx) }.to_str()?;
        let entry = unsafe { CStr::from_ptr(entry) }.to_str()?;
        let kernel = Target::new(ordinal).load_ptx(ptx, entry)?;
        unsafe {
            out.write(kernel.handle() as usize);
        }
        MODULES.lock().unwrap().push(kernel);
        Ok(())
    })
}
