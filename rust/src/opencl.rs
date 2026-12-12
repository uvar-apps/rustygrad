//! In-order OpenCL GPU queue. Kernels and argument lists are local to a
//! thread, matching the ownership model of tensor graphs.
use crate::{
    Result, Tensor,
    cstyle::{OPENCL, THREADS, render},
    engine::{Buffer, Kernel},
};
use opencl3::{
    command_queue::CommandQueue,
    context::Context,
    device::{CL_DEVICE_TYPE_GPU, Device, get_all_devices},
    kernel::Kernel as ClKernel,
    memory::{Buffer as ClBuffer, CL_MEM_READ_WRITE, ClMem},
    program::Program as ClProgram,
    types::CL_BLOCKING,
};
use std::{
    cell::{OnceCell, RefCell},
    collections::HashMap,
    ptr,
    rc::Rc,
};

struct Runtime {
    context: Context,
    queue: CommandQueue,
    cache: RefCell<HashMap<String, Rc<ClKernel>>>,
}

fn runtime() -> Result<Rc<Runtime>> {
    thread_local! {static CL:OnceCell<Rc<Runtime>> = const {OnceCell::new()};}
    CL.with(|cell| {
        if let Some(rt) = cell.get() {
            return Ok(rt.clone());
        }
        let id = *get_all_devices(CL_DEVICE_TYPE_GPU)?
            .first()
            .ok_or("no OpenCL GPU")?;
        let context = Context::from_device(&Device::new(id))?;
        let queue = CommandQueue::create_default(&context, 0)?;
        Ok(cell
            .get_or_init(|| {
                Rc::new(Runtime {
                    context,
                    queue,
                    cache: RefCell::default(),
                })
            })
            .clone())
    })
}
pub(crate) struct Allocation {
    mem: ClBuffer<u8>,
    len: usize,
}
impl Allocation {
    fn empty(len: usize) -> Result<Self> {
        // SAFETY: device-only allocation, with one spare byte for empty tensors.
        let mem = unsafe {
            ClBuffer::create(
                &runtime()?.context,
                CL_MEM_READ_WRITE,
                len.max(1),
                ptr::null_mut(),
            )?
        };
        Ok(Self { mem, len })
    }
    pub fn upload(data: &[u8]) -> Result<Self> {
        let mut buffer = Self::empty(data.len())?;
        if !data.is_empty() {
            // SAFETY: the write fits this allocation and completes before data expires.
            unsafe {
                runtime()?.queue.enqueue_write_buffer(
                    &mut buffer.mem,
                    CL_BLOCKING,
                    0,
                    data,
                    &[],
                )?;
            }
        }
        Ok(buffer)
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        let mut data = vec![0; self.len];
        if self.len > 0 {
            // SAFETY: the slice covers this buffer, with a blocking transfer.
            unsafe {
                runtime()?
                    .queue
                    .enqueue_read_buffer(&self.mem, CL_BLOCKING, 0, &mut data, &[])?;
            }
        }
        Ok(data)
    }
}

pub(crate) struct Program {
    kernel: Option<Rc<ClKernel>>,
    pub(crate) bytes: usize,
    global: usize,
    local: usize,
}
impl Program {
    pub fn new(k: &Kernel, inputs: &[Tensor]) -> Result<Self> {
        if k.size == 0 {
            return Self::compile(String::new(), 0, 1, 0);
        }
        let parallel = k.count >= 128 && k.size <= 4096;
        let local = THREADS as usize;
        let n = if parallel {
            k.size.checked_mul(local).ok_or("launch too large")?
        } else {
            k.size
        };
        let bytes = k
            .size
            .checked_mul(k.dtype.itemsize())
            .ok_or("output too large")?;
        Self::compile(render(k, parallel, inputs, OPENCL, false), n, local, bytes)
    }

    pub fn compile(src: String, threads: usize, local: usize, bytes: usize) -> Result<Self> {
        let rt = runtime()?;
        let mut cache = rt.cache.borrow_mut();
        let kernel = if bytes == 0 {
            None
        } else if let Some(k) = cache.get(&src) {
            Some(k.clone())
        } else {
            if std::env::var("DEBUG")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0)
                >= 4
            {
                eprintln!("{src}");
            }
            let program =
                ClProgram::create_and_build_from_source(&rt.context, &src, "-cl-std=CL1.2")?;
            let k = Rc::new(ClKernel::create(&program, "run")?);
            if cache.len() >= 256 {
                cache.clear();
            }
            cache.insert(src, k.clone());
            Some(k)
        };
        if bytes > 0 && threads == 0 {
            return Err("empty launch".into());
        }
        let global = threads
            .checked_next_multiple_of(local)
            .ok_or("launch overflow")?;
        Ok(Self {
            kernel,
            bytes,
            global,
            local,
        })
    }

    pub fn run(&self, inputs: &[Rc<Buffer>], reuse: Option<Buffer>) -> Result<Allocation> {
        let out = match reuse {
            Some(Buffer::Cl(data)) if data.len == self.bytes => data,
            _ => Allocation::empty(self.bytes)?,
        };
        let Some(kernel) = &self.kernel else {
            return Ok(out);
        };
        let rt = runtime()?;
        // SAFETY: the renderer and CustomKernel contract specify output first
        // and then the ordered input buffers. Launch sizes match the kernel,
        // and OpenCL retains memory objects until completion on this queue.
        unsafe {
            kernel.set_arg(0, &out.mem.get())?;
            for (idx, arg) in inputs.iter().enumerate() {
                let Buffer::Cl(buffer) = arg.as_ref() else {
                    return Err("expected OpenCL buffer".into());
                };
                kernel.set_arg((idx + 1).try_into()?, &buffer.mem.get())?;
            }
            rt.queue.enqueue_nd_range_kernel(
                kernel.get(),
                1,
                ptr::null(),
                &self.global,
                &self.local,
                &[],
            )?;
        }
        Ok(out)
    }
}

pub(crate) fn synchronize() -> Result<()> {
    Ok(runtime()?.queue.finish()?)
}
