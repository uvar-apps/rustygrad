//! Common ownership and submission ABI for Python's GPU command encoder.
use super::{GpuBuffer, Queue, Target};
use rustygrad::Result;
use std::{
    cell::RefCell,
    ffi::{CString, c_char},
    rc::Rc,
};
thread_local! {
    static ERROR:RefCell<CString>=RefCell::new(CString::default());
}

pub(super) fn checked(f: impl FnOnce() -> Result<()>) -> i32 {
    let message = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e.to_string(),
        Err(_) => "panic in GPU backend".into(),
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
            unsafe { GpuBuffer::register_host(t, register, len, Rc::new(()))? }
        } else if host {
            GpuBuffer::pinned(t, len)?
        } else {
            let b = GpuBuffer::zeros(t, len)?;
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
unsafe extern "C" fn rg_release(token: *mut GpuBuffer) -> i32 {
    checked(|| {
        // Each handle has exactly one owner. No aliases are handed to Rust.
        let b = unsafe { Box::from_raw(token) };
        b.target().synchronize()?;
        drop(b);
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
