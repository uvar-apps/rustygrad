//! Owned HIP memory. All device accesses and releases use the compute queue.
use super::{Target, ffi::Ptr};
use crate::{DType, Result, Tensor, engine::Buffer};
use std::{any::Any, cell::RefCell, ptr::null_mut, rc::Rc};

// Returning short-lived buffers to the HIP allocator on every graph replay
// adds a stream operation per free. Reissue equal-size buffers directly on
// their original stream. A bounded per-thread cache retains no tensor aliases.
struct Pool {
    items: Vec<(Target, usize, Ptr)>,
    bytes: usize,
    limit: usize,
}
thread_local! {
    static POOL:RefCell<Pool>=RefCell::new(Pool{
        items:Vec::new(),bytes:0,limit:crate::gpu::option("ROCM_POOL_MB",128).saturating_mul(1<<20),
    });
}
impl Pool {
    fn take(&mut self, target: Target, bytes: usize) -> Option<Ptr> {
        let i = self
            .items
            .iter()
            .rposition(|&(t, n, _)| t.ordinal == target.ordinal && n == bytes)?;
        self.bytes -= bytes;
        Some(self.items.swap_remove(i).2)
    }
    fn put(&mut self, t: Target, n: usize, p: Ptr) -> bool {
        if n > self.limit - self.bytes || self.items.len() >= 256 {
            return false;
        }
        self.items.push((t, n, p));
        self.bytes += n;
        true
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        for &(t, _, p) in &self.items {
            if let Ok(rt) = t.runtime() {
                // SAFETY: only uniquely released device allocations are cached.
                unsafe {
                    (rt.h.hipFreeAsync)(p, rt.compute);
                }
            }
        }
    }
}

enum Kind {
    Device,
    Pinned(Ptr),
    Registered(Ptr),
    External,
}
struct Storage {
    base: Ptr,
    capacity: usize,
    target: Target,
    kind: Kind,
    _owner: Option<Rc<dyn Any>>,
}
impl Drop for Storage {
    fn drop(&mut self) {
        let Ok(rt) = self.target.runtime() else {
            return;
        };
        let h = rt.h;
        // SAFETY: the last view releases only the allocation base. Device
        // storage is stream ordered, mapped or borrowed storage must wait.
        unsafe {
            if matches!(self.kind, Kind::Device) {
                if !self.base.is_null()
                    && !POOL
                        .try_with(|p| p.borrow_mut().put(self.target, self.capacity, self.base))
                        .unwrap_or(false)
                {
                    (h.hipFreeAsync)(self.base, rt.compute);
                }
                return;
            }
            let _ = self.target.synchronize();
            match self.kind {
                Kind::Pinned(p) => {
                    (h.hipHostFree)(p);
                }
                Kind::Registered(p) => {
                    (h.hipHostUnregister)(p);
                }
                _ => {}
            }
        }
    }
}
#[derive(Clone)]
pub struct RocmBuffer {
    pub(super) ptr: Ptr,
    len: usize,
    storage: Rc<Storage>,
}
impl RocmBuffer {
    fn wrap(target: Target, ptr: Ptr, len: usize, kind: Kind, owner: Option<Rc<dyn Any>>) -> Self {
        Self {
            ptr,
            len,
            storage: Rc::new(Storage {
                base: ptr,
                capacity: len,
                target,
                kind,
                _owner: owner,
            }),
        }
    }
    pub(super) fn uninit(target: Target, len: usize) -> Result<Self> {
        let rt = target.runtime()?;
        let mut p = null_mut();
        if let Some(ptr) = POOL.with_borrow_mut(|p| p.take(target, len)) {
            return Ok(Self::wrap(target, ptr, len, Kind::Device, None));
        }
        if len != 0 {
            // SAFETY: the returned allocation stays private until initialized.
            unsafe {
                rt.h.check((rt.h.hipMallocAsync)(&mut p, len, rt.compute))?;
            }
        }
        Ok(Self::wrap(target, p, len, Kind::Device, None))
    }
    /// Allocate device storage for a kernel or copy that overwrites its output.
    /// Uses the same stream-ordered allocator as `zeros` and skips its memset.
    ///
    /// # Safety
    /// Initialize every byte that is read or transferred from this buffer,
    /// including through a view. Order those writes before dependent operations.
    pub unsafe fn empty(target: Target, len: usize) -> Result<Self> {
        Self::uninit(target, len)
    }

    pub fn zeros(target: Target, len: usize) -> Result<Self> {
        let data = Self::uninit(target, len)?;
        if len != 0 {
            let rt = target.runtime()?;
            // SAFETY: initialize exactly the allocated region in stream order.
            unsafe {
                rt.h.check((rt.h.hipMemsetAsync)(data.ptr, 0, len, rt.compute))?;
            }
        }
        Ok(data)
    }
    pub fn pinned(target: Target, len: usize) -> Result<Self> {
        let h = target.runtime()?.h;
        let mut p = null_mut();
        // SAFETY: request mapped coherent host storage. The returned pointer
        // is CPU accessible and solely owned until the mapping is published.
        unsafe {
            h.check((h.hipHostMalloc)(&mut p, len.max(1), 0x40000002))?;
            p.write_bytes(0, len);
        }
        Self::mapped(target, p, len, Kind::Pinned(p), None)
    }
    fn mapped(
        target: Target,
        p: Ptr,
        len: usize,
        kind: Kind,
        owner: Option<Rc<dyn Any>>,
    ) -> Result<Self> {
        let mut data = Self::wrap(target, null_mut(), len, kind, owner);
        let h = target.activate()?;
        // SAFETY: p was allocated or registered with the mapped flag.
        unsafe {
            h.check((h.hipHostGetDevicePointer)(&mut data.ptr, p, 0))?;
        }
        Rc::get_mut(&mut data.storage).unwrap().base = data.ptr;
        Ok(data)
    }
    /// # Safety
    /// The owner must keep this initialized device range live, writable on
    /// target, and free from unordered external accesses until the last drop.
    pub unsafe fn from_external(
        target: Target,
        ptr: u64,
        len: usize,
        owner: Rc<dyn Any>,
    ) -> Result<Self> {
        if ptr == 0 || len == 0 || ptr.checked_add(len as u64).is_none() {
            return Err("invalid HIP address range".into());
        }
        target.runtime()?;
        Ok(Self::wrap(
            target,
            ptr as Ptr,
            len,
            Kind::External,
            Some(owner),
        ))
    }
    /// # Safety
    /// The owner must retain exclusive use of the initialized, writable,
    /// page-aligned mapping until unregister. It must not already be registered.
    pub unsafe fn register_host(
        target: Target,
        p: *mut u8,
        len: usize,
        owner: Rc<dyn Any>,
    ) -> Result<Self> {
        if p.is_null()
            || len == 0
            || !(p as usize).is_multiple_of(4096)
            || (p as usize).checked_add(len).is_none()
        {
            return Err("invalid host mapping".into());
        }
        let h = target.runtime()?.h;
        // SAFETY: exclusive ownership is the caller's contract.
        unsafe {
            h.check((h.hipHostRegister)(p.cast(), len, 2))?;
        }
        Self::mapped(
            target,
            p.cast(),
            len,
            Kind::Registered(p.cast()),
            Some(owner),
        )
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn target(&self) -> Target {
        self.storage.target
    }
    pub fn device_ptr(&self) -> u64 {
        self.ptr as u64
    }
    pub fn host_ptr(&self) -> Option<*mut u8> {
        match self.storage.kind {
            Kind::Pinned(p) | Kind::Registered(p) => Some(
                p.cast::<u8>()
                    .wrapping_add(self.ptr as usize - self.storage.base as usize),
            ),
            _ => None,
        }
    }
    pub fn view(&self, offset: usize, len: usize) -> Result<Self> {
        if offset > self.len || len > self.len - offset {
            return Err("ROCm view exceeds allocation".into());
        }
        Ok(Self {
            ptr: self.ptr.wrapping_byte_add(offset),
            len,
            storage: self.storage.clone(),
        })
    }
    pub(super) fn reusable(&self, target: Target, len: usize) -> bool {
        self.target() == target
            && self.len == len
            && self.ptr == self.storage.base
            && matches!(self.storage.kind, Kind::Device)
            && Rc::strong_count(&self.storage) == 1
    }
    pub fn upload(target: Target, src: &[u8]) -> Result<Self> {
        let b = Self::uninit(target, src.len())?;
        b.write(src)?;
        Ok(b)
    }
    pub fn write(&self, src: &[u8]) -> Result<()> {
        if self.len != src.len() {
            return Err("ROCm upload size mismatch".into());
        }
        if self.is_empty() {
            return Ok(());
        }
        let rt = self.target().runtime()?;
        // SAFETY: both ranges cover len, and src stays borrowed through sync.
        unsafe {
            rt.h.check((rt.h.hipMemcpyAsync)(
                self.ptr,
                src.as_ptr().cast_mut().cast(),
                self.len,
                1,
                rt.compute,
            ))?;
        }
        rt.sync(rt.compute)
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        let mut out = vec![0; self.len];
        if self.is_empty() {
            return Ok(out);
        }
        let rt = self.target().runtime()?;
        // SAFETY: out stays alive and exclusively held through sync.
        unsafe {
            rt.h.check((rt.h.hipMemcpyAsync)(
                out.as_mut_ptr().cast(),
                self.ptr,
                self.len,
                2,
                rt.compute,
            ))?;
        }
        rt.sync(rt.compute)?;
        Ok(out)
    }
    pub fn copy_to(&self, target: Target) -> Result<Self> {
        let dst = Self::uninit(target, self.len)?;
        dst.copy_from(self)?;
        Ok(dst)
    }
    pub fn copy_from(&self, src: &Self) -> Result<()> {
        if self.len != src.len {
            return Err("ROCm copy size mismatch".into());
        }
        if self.is_empty() {
            return Ok(());
        }
        let target = self.target();
        let from = src.target();
        if target.ordinal != from.ordinal {
            from.synchronize()?;
            target.synchronize()?;
            let h = target.activate()?;
            // SAFETY: both ranges are idle and retained for this blocking copy.
            return unsafe {
                h.check((h.hipMemcpyPeer)(
                    self.ptr,
                    target.ordinal.try_into()?,
                    src.ptr,
                    from.ordinal.try_into()?,
                    self.len,
                ))
            };
        }
        if self.ptr == src.ptr {
            return Ok(());
        }
        if (self.ptr as usize).abs_diff(src.ptr as usize) < self.len {
            return Err("overlapping ROCm copy".into());
        }
        let rt = target.runtime()?;
        // SAFETY: disjoint ranges of equal length with stream ordered release.
        unsafe {
            rt.h.check((rt.h.hipMemcpyAsync)(
                self.ptr, src.ptr, self.len, 3, rt.compute,
            ))
        }
    }
}

impl Tensor {
    pub fn from_rocm_buffer(
        buffer: RocmBuffer,
        shape: impl AsRef<[usize]>,
        dtype: DType,
    ) -> Result<Self> {
        let shape = shape.as_ref();
        let bytes = shape
            .iter()
            .rev()
            .try_fold(dtype.itemsize(), |a, &b| a.checked_mul(b));
        if bytes != Some(buffer.len) || !buffer.device_ptr().is_multiple_of(dtype.itemsize() as u64)
        {
            return Err("ROCm buffer size or alignment does not match tensor".into());
        }
        let device = buffer.target().device();
        Ok(Self::from_buffer(
            Rc::new(Buffer::Rocm(buffer)),
            shape.to_vec(),
            device,
            dtype,
        ))
    }
    pub fn rocm_buffer(&self) -> Result<RocmBuffer> {
        let data = self.buffer()?;
        let Buffer::Rocm(b) = &*data else {
            return Err("tensor is not on ROCm".into());
        };
        Ok(b.clone())
    }
}
