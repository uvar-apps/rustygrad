//! Port of `tinygrad/device.py`. So far: `BufferSpec`, `BufferStorage` and `HostAllocator`, what the CPU runtime
//! allocates through, with `MMIOInterface` from `runtime/support/memory.py`.
//!
//! Not ported yet: `Buffer`, `Device`, `Compiled` (its timeline and `synchronize`), the `Allocator` base class's LRU
//! cache (which reads `Compiled.timeline`), the profile events and the remote host memory.

use std::rc::Rc;

/// `BufferSpec`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferSpec {
    pub uncached: bool,
    pub cpu_access: bool,
    pub host: bool,
    pub nolru: bool,
    pub external_ptr: Option<u64>,
}

/// An anonymous shared mapping, readable and writable, unmapped when dropped: Python's
/// `mmap.mmap(-1, size, access=mmap.ACCESS_WRITE)`.
#[derive(Debug)]
pub struct Mmap {
    pub addr: u64,
    pub size: usize,
}

impl Mmap {
    pub fn anonymous(size: usize) -> Mmap {
        // SAFETY: a fresh anonymous mapping
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            panic!(
                "OSError: mmap of {size} bytes: {}",
                std::io::Error::last_os_error()
            );
        }
        Mmap {
            addr: p as u64,
            size,
        }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: this mapping is ours, and nothing refers to it once its owner is gone
        unsafe { libc::munmap(self.addr as *mut libc::c_void, self.size) };
    }
}

/// `MMIOInterface(addr, nbytes, fmt='B')`: a byte view of memory at an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MMIOInterface {
    pub addr: u64,
    pub nbytes: usize,
}

impl MMIOInterface {
    /// `view(offset, size)`
    pub fn view(&self, offset: usize, size: Option<usize>) -> MMIOInterface {
        MMIOInterface {
            addr: self.addr + offset as u64,
            nbytes: size.unwrap_or(self.nbytes - offset),
        }
    }
    /// `self[:] = src`: Python's slice assignment requires the same length
    pub fn write(&self, offset: usize, src: &[u8]) {
        assert!(
            offset + src.len() <= self.nbytes,
            "ValueError: memoryview assignment: lvalue and rvalue have different structures"
        );
        // SAFETY: the view covers [addr, addr + nbytes), which its owner keeps mapped
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                (self.addr as *mut u8).add(offset),
                src.len(),
            )
        };
    }
    /// `bytes(self[offset:offset+len])`
    pub fn read(&self, offset: usize, len: usize) -> Vec<u8> {
        assert!(offset + len <= self.nbytes);
        let mut v = vec![0u8; len];
        // SAFETY: as in write
        unsafe {
            std::ptr::copy_nonoverlapping((self.addr as *const u8).add(offset), v.as_mut_ptr(), len)
        };
        v
    }
}

/// `BufferStorage(buf, meta, host)`: the device address, what keeps the memory alive, and a host view if the host
/// can reach it. (`maps`, the storage's mappings on other devices, comes with `Buffer`.)
#[derive(Clone, Debug)]
pub struct BufferStorage {
    pub buf: u64,
    pub meta: Option<Rc<Mmap>>,
    pub host: Option<MMIOInterface>,
}

/// `HostAllocator`: host memory, for the devices whose buffers live there (the CPU).
#[derive(Clone, Copy, Debug, Default)]
pub struct HostAllocator;

impl HostAllocator {
    /// `Allocator.alloc(size, options)`. The LRU cache it checks first is not ported (it waits on
    /// `Compiled.timeline`); a `nolru` buffer, like a program's, never enters it.
    pub fn alloc(&self, size: usize, options: &BufferSpec) -> BufferStorage {
        assert!(size > 0, "alloc size must be positive, getting {size}");
        self._alloc(size, options)
    }

    /// `HostAllocator._alloc`: the external pointer if one is given, else a new anonymous mapping.
    fn _alloc(&self, size: usize, options: &BufferSpec) -> BufferStorage {
        let (view, meta) = match options.external_ptr {
            Some(p) => (self._view(p, size), None),
            None => {
                let m = Rc::new(Mmap::anonymous(size));
                (self._view(m.addr, size), Some(m))
            }
        };
        BufferStorage {
            buf: view.addr,
            meta,
            host: Some(view),
        }
    }

    /// `Allocator.free` for a `nolru` buffer: `do_free`, then `_free`, which has nothing to do for local host
    /// memory. The mapping goes when its last owner drops it.
    pub fn free(&self, storage: BufferStorage, _size: usize, _options: &BufferSpec) {
        drop(storage);
    }

    fn _view(&self, addr: u64, size: usize) -> MMIOInterface {
        MMIOInterface { addr, nbytes: size }
    }

    /// `_copyin(dest, src)`
    pub fn copyin(&self, dest: u64, src: &[u8]) {
        self._view(dest, src.len()).write(0, src);
    }

    /// `_copyout(dest, src)`
    pub fn copyout(&self, dest: &mut [u8], src: u64) {
        dest.copy_from_slice(&self._view(src, dest.len()).read(0, dest.len()));
    }

    /// `_offset(buf, size, offset)`
    pub fn offset(&self, buf: u64, _size: usize, offset: usize) -> u64 {
        buf + offset as u64
    }
}
