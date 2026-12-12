#![cfg(feature = "cuda")]
use rustygrad::{
    DType, Device, Result, Tensor, TinyJit,
    cuda::{self, CudaBuffer, Target},
};
use std::rc::Rc;

#[test]
fn device_selection_and_transfers() -> Result<()> {
    let count = cuda::device_count()?;
    assert!(count > 0);
    assert_eq!("CUDA:0".parse::<Target>()?.device(), Device::Cuda);
    assert!("CUDA:invalid".parse::<Target>().is_err());
    assert!(Target::new(count).info().is_err());
    assert!(Tensor::ones([4]).to(Device::cuda(count)).realize().is_err());
    let x = Tensor::from([1., 2., 3., 4.])
        .to(Device::Cuda)
        .materialize()?;
    for ordinal in 0..count {
        let target = Target::new(ordinal);
        let info = target.info()?;
        assert_eq!(info.ordinal, ordinal);
        assert!(info.arch.starts_with("sm_") && info.total_bytes >= info.free_bytes);
        let y = Tensor::from_cuda_buffer(x.cuda_buffer()?.copy_to(target)?, [4], DType::F32)?;
        assert_eq!(y.device(), target.device());
        assert_eq!(y.square().to(Device::Cuda).to_vec()?, [1., 4., 9., 16.]);
        target.synchronize()?;
    }
    Ok(())
}

#[test]
fn mapped_pinned_host_and_subbuffers() -> Result<()> {
    let target = Target::default();
    let buffer = CudaBuffer::pinned(target, 32)?;
    assert!(buffer.host_ptr().is_some());
    assert!(buffer.view(31, 2).is_err());
    assert!(buffer.view(usize::MAX, 1).is_err());
    assert!(buffer.view(0, 4)?.copy_from(&buffer.view(2, 4)?).is_err());
    assert!(Tensor::from_cuda_buffer(buffer.view(1, 8)?, [2], DType::F32).is_err());
    let view = buffer.view(4, 16)?.view(4, 8)?;
    assert_eq!(view.device_ptr(), buffer.device_ptr() + 8);
    assert_eq!(
        view.host_ptr(),
        buffer.host_ptr().map(|p| p.wrapping_add(8))
    );
    drop(buffer);
    view.write(&Tensor::from([2., -3.]).to_bytes()?)?;
    let x = Tensor::from_cuda_buffer(view.clone(), [2], DType::F32)?;
    let jit = TinyJit::capture([&x], |[x]| Ok([x.square()]))?;
    let [y] = jit.run([&x])?;
    view.copy_from(&y.cuda_buffer()?)?;
    target.synchronize()?;
    // SAFETY: the mapped host allocation is alive and all GPU writes finished.
    let values = unsafe { std::slice::from_raw_parts(view.host_ptr().unwrap().cast::<f32>(), 2) };
    assert_eq!(values, [4., 9.]);
    assert_eq!(jit.run([&x])?[0].to_vec()?, [16., 81.]);
    assert!(CudaBuffer::zeros(target, 0)?.read()?.is_empty());
    Ok(())
}

#[test]
fn external_memory_interoperability() -> Result<()> {
    use cudarc::driver::{CudaContext, DevicePtr};
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let data = Rc::new(stream.clone_htod(&[2f32, 4., 6.])?);
    let addr = data.device_ptr(&stream).0;
    stream.synchronize()?;
    let weak = Rc::downgrade(&data);
    // SAFETY: the cudarc owner retains this initialized 12-byte allocation
    // and is only read through its own stream after the CUDA sync below.
    let buffer = unsafe { CudaBuffer::from_external(Target::default(), addr, 12, data.clone())? };
    let x = Tensor::from_cuda_buffer(buffer.clone(), [3], DType::F32)?;
    buffer.copy_from(&(&x + 1.).cuda_buffer()?)?;
    Device::Cuda.synchronize()?;
    assert_eq!(stream.clone_dtoh(data.as_ref())?, [3., 5., 7.]);
    drop(data);
    drop(buffer);
    assert!(weak.upgrade().is_some());
    assert_eq!(x.to_vec()?, [3., 5., 7.]);
    drop(x);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn register_host_and_release() -> Result<()> {
    #[repr(align(4096))]
    struct Page([u8; 4096]);
    let target = Target::default();
    let page = Rc::new(std::cell::UnsafeCell::new(Page([5; 4096])));
    let p = page.get().cast::<u8>();
    // SAFETY: the aligned page is initialized, retained and only accessed
    // through CUDA until both registrations have been released.
    let buf = unsafe { CudaBuffer::register_host(target, p, 4096, page.clone())? };
    let second = unsafe { CudaBuffer::register_host(target, p, 4096, Rc::new(buf.clone()))? };
    drop(second);
    let x = Tensor::from_cuda_buffer(buf.view(0, 4)?, [4], DType::U8)?;
    assert_eq!(x.float().to_vec()?, [5.; 4]);
    buf.view(0, 4)?.write(&[6, 7, 8, 9])?;
    drop(x);
    drop(buf);
    assert_eq!(
        &Rc::try_unwrap(page).ok().unwrap().into_inner().0[..4],
        &[6, 7, 8, 9]
    );
    Ok(())
}

#[test]
fn native_stream_signals_and_timestamps() -> Result<()> {
    use cuda::{
        Queue::{Compute, Copy},
        Signal,
    };
    use std::time::Duration;
    let t = Target::default();
    assert_ne!(t.stream_handle(Compute)?, t.stream_handle(Copy)?);
    let signal = Signal::new(t, u32::MAX - 1)?;
    assert!(signal.wait_host(2, Duration::ZERO).is_err());
    let start = t.timestamp(Compute)?;
    signal.store(Compute, u32::MAX)?;
    signal.wait(Copy, u32::MAX)?;
    signal.store(Copy, 1)?;
    signal.wait(Compute, 0)?;
    let end = t.timestamp(Compute)?;
    signal.wait_host(1, Duration::from_secs(5))?;
    assert!(end.get()? >= start.get()?);
    assert_eq!(signal.load(), 1);
    signal.store_host(4);
    signal.wait(Compute, 4)?;
    t.join(Copy, Compute)?;
    t.synchronize_queue(Copy)?;
    Ok(())
}
