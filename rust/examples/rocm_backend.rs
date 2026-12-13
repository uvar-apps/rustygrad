//! C ABI for the optional tinygrad HIP command encoder. Code objects are
//! length-delimited binary blobs and may contain embedded zero bytes.
use rustygrad::rocm::{self, Queue, RocmBuffer as GpuBuffer, Target};
use std::ffi::{CStr, CString, c_char};
mod gpu_backend;
use gpu_backend::checked;

// SAFETY for the following entry points: the Python adapter passes writable
// result slots, valid byte ranges and NUL-terminated names and source strings.
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_device(ordinal: usize, slots: *mut usize) -> i32 {
    checked(|| {
        let t = Target::new(ordinal);
        let info = t.info()?;
        let arch = CString::new(info.arch.split(':').next().unwrap())?;
        let count = rocm::device_count()?;
        let values = [
            t.context_handle()? as usize,
            t.stream_handle(Queue::Compute)? as usize,
            t.stream_handle(Queue::Copy)? as usize,
            arch.into_raw() as usize,
            count,
        ];
        unsafe {
            slots.copy_from_nonoverlapping(values.as_ptr(), values.len());
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_compile(arch: *const c_char, src: *const c_char, slots: *mut usize) -> i32 {
    checked(|| {
        let src = unsafe { CStr::from_ptr(src) }.to_str()?;
        let arch = unsafe { CStr::from_ptr(arch) }.to_str()?;
        let code = rocm::compile_freestanding(arch, src)?.into_boxed_slice();
        let len = code.len();
        unsafe {
            slots.write(Box::into_raw(code) as *mut u8 as usize);
            slots.add(1).write(len);
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_free_code(ptr: *mut u8, len: usize) {
    // SAFETY: unique ownership of the slice returned by rg_compile.
    unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len))) }
}
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_disassemble(code: *const u8, len: usize, out: *mut *mut c_char) -> i32 {
    checked(|| {
        let asm = rocm::disassemble(unsafe { std::slice::from_raw_parts(code, len) })?;
        unsafe {
            out.write(CString::new(asm)?.into_raw());
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_function(
    ordinal: usize,
    code: *const u8,
    len: usize,
    entry: *const c_char,
    out: *mut usize,
) -> i32 {
    checked(|| {
        let name = unsafe { CStr::from_ptr(entry) }.to_str()?;
        let kernel =
            unsafe { Target::new(ordinal).load_code(std::slice::from_raw_parts(code, len), name)? };
        unsafe {
            out.write(kernel.handle() as usize);
        }
        // The host encoder keeps linked addresses for the process lifetime.
        std::mem::forget(kernel);
        Ok(())
    })
}
