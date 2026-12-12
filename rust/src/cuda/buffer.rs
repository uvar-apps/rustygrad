//! Shared CUDA allocations. Views retain the owning storage. All device
//! work is ordered on compute, with explicit joins around the copy queue.
use super::{Target, runtime::Runtime};
use crate::{DType, Result, Tensor, engine::Buffer};
use cudarc::driver::{result, sys};
use std::{any::Any, ffi::c_void, rc::Rc};

enum Kind {
    Device,
    Pinned(*mut c_void),
    Registered(*mut c_void, bool),
    External,
}

struct Storage {
    rt: &'static Runtime,
    base: u64,
    kind: Kind,
    _owner: Option<Rc<dyn Any>>,
}

impl Drop for Storage {
    fn drop(&mut self) {
        let stream = &self.rt.compute;
        let ctx = stream.context();
        if self.base == 0 {
            return;
        }
        ctx.record_err(ctx.bind_to_thread());
        // SAFETY: all copies rejoin compute before returning. The last
        // reference owns exactly one release, always using the base pointer.
        unsafe {
            if matches!(self.kind, Kind::Device) && ctx.has_async_alloc() {
                ctx.record_err(result::free_async(self.base, stream.cu_stream()));
                return;
            }
            ctx.record_err(stream.synchronize());
            match self.kind {
                Kind::Device => ctx.record_err(result::free_sync(self.base)),
                Kind::Pinned(p) => ctx.record_err(result::free_host(p)),
                Kind::Registered(p, true) => ctx.record_err(sys::cuMemHostUnregister(p).result()),
                Kind::Registered(_, false) | Kind::External => {}
            }
        }
    }
}

#[derive(Clone)]
pub struct CudaBuffer {
    storage: Rc<Storage>,
    target: Target,
    pub(super) ptr: u64,
    len: usize,
}

impl CudaBuffer {
    fn wrap(
        rt: &'static Runtime,
        target: Target,
        ptr: u64,
        len: usize,
        kind: Kind,
        owner: Option<Rc<dyn Any>>,
    ) -> Self {
        Self {
            storage: Rc::new(Storage {
                rt,
                base: ptr,
                kind,
                _owner: owner,
            }),
            target,
            ptr,
            len,
        }
    }

    // Callers must populate all bytes before returning a buffer to users.
    pub(super) fn uninit(target: Target, len: usize) -> Result<Self> {
        let rt = target.runtime()?;
        let stream = &rt.compute;
        // SAFETY: the stream lives for the lifetime of the process.
        let ptr = unsafe {
            if len == 0 {
                0
            } else if stream.context().has_async_alloc() {
                result::malloc_async(stream.cu_stream(), len)?
            } else {
                result::malloc_sync(len)?
            }
        };
        Ok(Self::wrap(rt, target, ptr, len, Kind::Device, None))
    }

    pub fn zeros(target: Target, len: usize) -> Result<Self> {
        let buffer = Self::uninit(target, len)?;
        if len > 0 {
            // SAFETY: the allocation covers exactly len bytes.
            unsafe {
                result::memset_d8_async(buffer.ptr, 0, len, buffer.storage.rt.compute.cu_stream())?;
            }
        }
        Ok(buffer)
    }

    /// Allocate zeroed page-locked, device-mapped host memory.
    pub fn pinned(target: Target, len: usize) -> Result<Self> {
        if len == 0 {
            return Self::zeros(target, 0);
        }
        let rt = target.runtime()?;
        // SAFETY: only the new region is written, before sharing it.
        unsafe {
            let p = result::malloc_host(len, sys::CU_MEMHOSTALLOC_DEVICEMAP)?;
            let mut ptr = 0;
            if let Err(e) = sys::cuMemHostGetDevicePointer_v2(&mut ptr, p, 0).result() {
                result::free_host(p)?;
                return Err(e.into());
            }
            p.write_bytes(0, len);
            Ok(Self::wrap(rt, target, ptr, len, Kind::Pinned(p), None))
        }
    }

    /// Import an initialized CUDA allocation without taking over its deallocator.
    /// # Safety
    /// The address must be accessible for len bytes in this device's primary
    /// context. The owner must keep it valid and prevent concurrent accesses
    /// until the last view is dropped. Synchronize external streams first.
    pub unsafe fn from_external(
        target: Target,
        ptr: u64,
        len: usize,
        owner: Rc<dyn Any>,
    ) -> Result<Self> {
        if ptr == 0 || len == 0 || ptr.checked_add(len as u64).is_none() {
            return Err("invalid CUDA address range".into());
        }
        Ok(Self::wrap(
            target.runtime()?,
            target,
            ptr,
            len,
            Kind::External,
            Some(owner),
        ))
    }

    /// Register an existing page-aligned host allocation. Pre-existing
    /// registrations stay with the original owner.
    /// # Safety
    /// The owner must keep the initialized region and any prior registration
    /// alive and prevent conflicting access for the lifetime of every view.
    pub unsafe fn register_host(
        target: Target,
        p: *mut u8,
        len: usize,
        owner: Rc<dyn Any>,
    ) -> Result<Self> {
        if p.is_null()
            || !(p as usize).is_multiple_of(4096)
            || len == 0
            || (p as usize).checked_add(len).is_none()
        {
            return Err("expected nonempty page-aligned host memory".into());
        }
        let rt = target.runtime()?;
        let p = p.cast();
        // SAFETY: caller provides the exclusive memory and its lifetime.
        unsafe {
            let status = sys::cuMemHostRegister_v2(p, len, sys::CU_MEMHOSTREGISTER_DEVICEMAP);
            let registered = status != sys::CUresult::CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;
            if registered {
                status.result()?;
            }
            let mut ptr = 0;
            if let Err(e) = sys::cuMemHostGetDevicePointer_v2(&mut ptr, p, 0).result() {
                if registered {
                    sys::cuMemHostUnregister(p).result()?;
                }
                return Err(e.into());
            }
            Ok(Self::wrap(
                rt,
                target,
                ptr,
                len,
                Kind::Registered(p, registered),
                Some(owner),
            ))
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn target(&self) -> Target {
        self.target
    }
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }
    pub fn host_ptr(&self) -> Option<*mut u8> {
        match self.storage.kind {
            Kind::Pinned(p) | Kind::Registered(p, _) => Some(
                p.cast::<u8>()
                    .wrapping_add((self.ptr - self.storage.base) as usize),
            ),
            _ => None,
        }
    }
    pub fn view(&self, offset: usize, len: usize) -> Result<Self> {
        if offset > self.len || len > self.len - offset {
            return Err("CUDA view exceeds allocation".into());
        }
        Ok(Self {
            ptr: self.ptr + offset as u64,
            len,
            ..self.clone()
        })
    }

    pub(super) fn reusable(&self, target: Target, len: usize) -> bool {
        self.target == target
            && self.len == len
            && self.ptr == self.storage.base
            && matches!(self.storage.kind, Kind::Device)
            && Rc::strong_count(&self.storage) == 1
    }

    pub fn upload(target: Target, src: &[u8]) -> Result<Self> {
        let dst = Self::uninit(target, src.len())?;
        dst.write(src)?;
        Ok(dst)
    }
    pub fn write(&self, src: &[u8]) -> Result<()> {
        if src.len() != self.len {
            return Err("CUDA write length mismatch".into());
        }
        if self.is_empty() {
            return Ok(());
        }
        let rt = self.target.runtime()?;
        rt.copy.join(&rt.compute)?;
        // SAFETY: the copy finishes before the borrowed host slice expires.
        unsafe {
            result::memcpy_htod_async(self.ptr, src, rt.copy.cu_stream())?;
        }
        rt.copy.synchronize()?;
        Ok(())
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        if self.is_empty() {
            return Ok(vec![]);
        }
        let mut out = vec![0u8; self.len];
        let rt = self.target.runtime()?;
        rt.copy.join(&rt.compute)?;
        // SAFETY: the target stays live until the stream synchronizes.
        unsafe {
            result::memcpy_dtoh_async(&mut out, self.ptr, rt.copy.cu_stream())?;
        }
        rt.copy.synchronize()?;
        Ok(out)
    }
    pub fn copy_to(&self, target: Target) -> Result<Self> {
        let dst = Self::uninit(target, self.len)?;
        dst.copy_from(self)?;
        Ok(dst)
    }
    pub fn copy_from(&self, src: &Self) -> Result<()> {
        if self.len != src.len {
            return Err("CUDA copy length mismatch".into());
        }
        if self.is_empty() {
            return Ok(());
        }
        let same = self.target.ordinal == src.target.ordinal;
        if same && self.ptr == src.ptr {
            return Ok(());
        }
        if same && self.ptr.abs_diff(src.ptr) < self.len as u64 {
            return Err("overlapping CUDA copy".into());
        }
        let from = src.target.runtime()?;
        let to = self.target.runtime()?;
        to.copy.join(&to.compute)?;
        if !same {
            to.copy.join(&from.compute)?;
        }
        // SAFETY: both buffers cover the transfer. Both compute queues
        // wait for the copy, so neither allocation can be recycled early.
        unsafe {
            if same {
                result::memcpy_dtod_async(self.ptr, src.ptr, self.len, to.copy.cu_stream())?;
            } else {
                result::memcpy_peer_async(
                    to.compute.context().cu_ctx(),
                    self.ptr,
                    from.compute.context().cu_ctx(),
                    src.ptr,
                    self.len,
                    to.copy.cu_stream(),
                )?;
            }
        }
        let done = (|| -> Result<()> {
            to.compute.join(&to.copy)?;
            if !same {
                from.compute.join(&to.copy)?;
            }
            Ok(())
        })();
        if done.is_err() {
            to.copy.synchronize()?;
        }
        done
    }
}

impl Tensor {
    pub fn from_cuda_buffer(
        buffer: CudaBuffer,
        shape: impl AsRef<[usize]>,
        dtype: DType,
    ) -> Result<Self> {
        let shape = shape.as_ref();
        let bytes = shape
            .iter()
            .rev()
            .try_fold(dtype.itemsize(), |a, &b| a.checked_mul(b));
        if bytes != Some(buffer.len) || !buffer.ptr.is_multiple_of(dtype.itemsize() as u64) {
            return Err("CUDA buffer size or alignment does not match tensor".into());
        }
        let device = buffer.target.device();
        Ok(Self::from_buffer(
            Rc::new(Buffer::Cuda(buffer)),
            shape.to_vec(),
            device,
            dtype,
        ))
    }
    pub fn cuda_buffer(&self) -> Result<CudaBuffer> {
        let data = self.buffer()?;
        let Buffer::Cuda(b) = &*data else {
            return Err("tensor is not on CUDA".into());
        };
        Ok(b.clone())
    }
}
