//! Optional C ABI for the upstream tinygrad command encoder. The paired
//! ctypes module owns every returned allocation token exactly once.
use rustygrad::{
    Result,
    cuda::{self, CudaBuffer, Kernel, Queue, Renderer, Target},
};
use std::{
    cell::RefCell,
    ffi::{CStr, CString, c_char},
    rc::Rc,
    sync::Mutex,
};
thread_local! {
    static ERROR:RefCell<CString>=RefCell::new(CString::default());
}

fn checked(f: impl FnOnce() -> Result<()>) -> i32 {
    let message = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e.to_string(),
        Err(_) => "panic in CUDA backend".into(),
    };
    ERROR.with_borrow_mut(|slot| *slot = CString::new(message.replace('\0', " ")).unwrap());
    -1
}
#[unsafe(no_mangle)]
extern "C" fn rg_error() -> *const c_char {
    ERROR.with_borrow(|s| s.as_ptr())
}

// SAFETY for all entry points: Python supplies writable output slots of
// the declared sizes, NUL-terminated inputs and unique ownership tokens.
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
extern "C" fn rg_sync(ordinal: usize) -> i32 {
    checked(|| Target::new(ordinal).synchronize())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn rg_allocate(
    ordinal: usize,
    len: usize,
    host: bool,
    register: *mut u8,
    slots: *mut usize,
) -> i32 {
    checked(|| {
        let t = Target::new(ordinal);
        let b = if !register.is_null() {
            // Upstream's Buffer retains its host allocation until _unmap.
            unsafe { CudaBuffer::register_host(t, register, len, Rc::new(()))? }
        } else if host {
            CudaBuffer::pinned(t, len)?
        } else {
            let b = CudaBuffer::zeros(t, len)?;
            // HCQ can submit the first use to either queue.
            t.synchronize_queue(Queue::Compute)?;
            b
        };
        let values = [
            b.device_ptr() as usize,
            b.host_ptr().unwrap_or_default() as usize,
            Box::into_raw(Box::new(b)) as usize,
        ];
        unsafe {
            slots.copy_from_nonoverlapping(values.as_ptr(), values.len());
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn rg_release(token: *mut CudaBuffer) -> i32 {
    checked(|| {
        // Each handle has exactly one owner. No aliases are handed to Rust.
        let b = unsafe { Box::from_raw(token) };
        b.target().synchronize()?;
        drop(b);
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

// HCQ expects a CLOCK_MONOTONIC timestamp in ns, matching perf_counter_ns.
// This callback runs on a driver thread without acquiring Python's GIL.
#[unsafe(no_mangle)]
unsafe extern "C" fn rg_stamp(slot: *mut u64) {
    unsafe {
        let mut ts = std::mem::zeroed::<libc::timespec>();
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        slot.write_unaligned(ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn rg_free_text(s: *mut c_char) {
    unsafe {
        drop(CString::from_raw(s));
    }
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
