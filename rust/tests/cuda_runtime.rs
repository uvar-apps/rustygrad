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
    let mut imported = x.clone();
    imported.assign(&(&x + 1.)).realize()?;
    drop(imported);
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
    check_host_registration(false)
}

fn check_host_registration(twice: bool) -> Result<()> {
    #[repr(align(4096))]
    struct Page([u8; 4096]);
    let target = Target::default();
    let page = Rc::new(std::cell::UnsafeCell::new(Page([5; 4096])));
    let p = page.get().cast::<u8>();
    // SAFETY: the aligned page is initialized, retained and only accessed
    // through CUDA until both registrations have been released.
    let buf = unsafe { CudaBuffer::register_host(target, p, 4096, page.clone())? };
    if twice {
        let second = unsafe { CudaBuffer::register_host(target, p, 4096, Rc::new(buf.clone()))? };
        drop(second);
    }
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

#[test]
fn cuda_compilers_and_native_3d_launch() -> Result<()> {
    use cuda::{Arg, LaunchConfig, Renderer};
    let src = r#"
    extern "C" __global__ void emit(float *out, unsigned n, float factor) {
        extern __shared__ float scratch[];
        unsigned t=(threadIdx.z*blockDim.y+threadIdx.y)*blockDim.x+threadIdx.x;
        unsigned i=((blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x)*8+t;
        scratch[t]=factor*i;
        __syncthreads();
        if(i<n) out[i]=scratch[t];
    }"#;
    let config = LaunchConfig {
        grid_dim: (2, 3, 2),
        block_dim: (2, 2, 2),
        shared_mem_bytes: 32,
    };
    for renderer in [Renderer::Nvrtc, Renderer::Nvcc] {
        let t = Target {
            ordinal: 0,
            renderer,
        };
        let ptx = t.compile_cuda(src)?;
        let code = t.assemble(&ptx)?;
        assert!(cuda::disassemble(&code)?.contains("emit"));
        let f = t.load_ptx(&ptx, "emit")?;
        // SAFETY: the image was produced by the local CUDA assembler.
        let g = unsafe { t.load_cubin(&code, "emit")? };
        for kernel in [f, g] {
            let buf = CudaBuffer::zeros(t, 96 * 4)?;
            // SAFETY: 96 lanes, one initialized float per lane and 32 bytes per block.
            unsafe {
                kernel.launch(config, &[Arg::Buffer(&buf), Arg::U32(96), Arg::F32(1.5)])?;
            }
            let x = Tensor::from_cuda_buffer(buf, [96], DType::F32)?;
            assert_eq!(
                x.to_vec()?,
                (0..96).map(|i| i as f32 * 1.5).collect::<Vec<_>>()
            );
        }
        let x = Tensor::from([1., -2., 3.]).to(t.device());
        assert_eq!(x.square().sum().item()?, 14.);
    }
    Ok(())
}

#[test]
fn ptx_specialization_preserves_entry_names() -> Result<()> {
    let src = ".version VERSION\n.target TARGET\n.visible .entry VERSION_TARGET() { ret; }";
    let ptx = cuda::Renderer::Ptx.compile("sm_75", src)?;
    assert!(ptx.starts_with(".version 7.5\n.target sm_75\n"));
    assert!(ptx.contains(".entry VERSION_TARGET()"));
    Ok(())
}

#[test]
fn compiler_controls_and_launch_search() -> Result<()> {
    use std::{env, process::Command};
    let Ok(mode) = env::var("RUSTYGRAD_TEST_SEARCH") else {
        // Avoid changing process-wide environment variables in the parallel runner.
        for mode in ["baseline", "search", "no_split", "small_threshold"] {
            let result = Command::new(env::current_exe()?)
                .args([
                    "--exact",
                    "compiler_controls_and_launch_search",
                    "--nocapture",
                ])
                .env("RUSTYGRAD_TEST_SEARCH", mode)
                .env("NOOPT", if mode == "baseline" { "1" } else { "0" })
                .env("SPLIT_REDUCEOP", if mode == "no_split" { "0" } else { "1" })
                .env(
                    "REDUCEOP_SPLIT_THRESHOLD",
                    if mode == "small_threshold" {
                        "4096"
                    } else {
                        "32768"
                    },
                )
                .env("REDUCEOP_SPLIT_SIZE", "22")
                .env(
                    "BEAM",
                    if mode == "search" || mode == "baseline" {
                        "2"
                    } else {
                        "0"
                    },
                )
                .env("DEBUG", "2")
                .output()?;
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success(), "{mode}: {stderr}");
            // Two kernels per renderer and one flat FP32 expression are
            // tuned on the first replay. Verify both vector widths were tried.
            if mode == "search" {
                assert!(stderr.contains("CUDA tested 6 schedules"), "{stderr}");
            }
            assert_eq!(
                stderr.matches("CUDA tested ").count(),
                if mode == "search" { 5 } else { 0 },
                "{mode}: {stderr}"
            );
        }
        return Ok(());
    };
    // A one-element offset requires an aligned staging copy for float4.
    let src = Tensor::from_slice(&(0..4101).map(|i| i as f32).collect::<Vec<_>>(), [4101])
        .to(Device::Cuda)
        .materialize()?;
    let a = src.shrink(&[(1, 4101)]).materialize()?;
    let jit = TinyJit::capture([&a], |[x]| Ok([&x * 2. + 1.]))?;
    for _ in 0..2 {
        assert_eq!(
            jit.run([&a])?[0].to_vec()?,
            (1..4101).map(|i| (2 * i + 1) as f32).collect::<Vec<_>>()
        );
    }
    for dev in [Device::Cuda, "CUDA:PTX".parse::<Target>()?.device()] {
        let x = Tensor::from_slice(&[1f32; 11 * 257], [11, 257])
            .to(dev)
            .materialize()?;
        let jit = TinyJit::capture([&x], |[a]| Ok([a.square().sum_axis(-1, false), &a + 1.]))?;
        for val in [1., 2.] {
            let arg = Tensor::from_slice(&[val; 11 * 257], [11, 257])
                .to(dev)
                .materialize()?;
            let [sum, inc] = jit.run([&arg])?;
            assert_eq!(sum.to_vec()?, [val * val * 257.; 11]);
            assert_eq!(inc.to_vec()?, vec![val + 1.; 11 * 257]);
        }
        for n in [8192, 65536] {
            let reduced = Tensor::from_slice(&vec![1f32; n], [n])
                .to(dev)
                .materialize()?
                .sum();
            let split = mode == "small_threshold" || (mode == "search" && n == 65536);
            assert_eq!(
                Tensor::schedule_linear(&[&reduced])?.kernel_count(),
                if split { 2 } else { 1 }
            );
        }
    }
    Ok(())
}

// Keep expected driver errors separate so memcheck can report unexpected
// API failures in the rest of the suite with its default settings.
#[test]
fn intentional_cuda_api_errors() -> Result<()> {
    check_host_registration(true)?;
    for renderer in [cuda::Renderer::Nvrtc, cuda::Renderer::Nvcc] {
        let t = Target {
            ordinal: 0,
            renderer,
        };
        let ptx = t.compile_cuda(r#"extern "C" __global__ void exists() {}"#)?;
        assert!(t.load_ptx(&ptx, "other").is_err());
        assert!(t.compile_cuda("broken program").is_err());
    }
    Ok(())
}

#[test]
fn compiler_cache_reuses_ptx_across_processes() -> Result<()> {
    use std::{env, process::Command};
    if env::var_os("RUSTYGRAD_TEST_CACHE").is_some() {
        for renderer in [
            cuda::Renderer::Nvrtc,
            cuda::Renderer::Nvcc,
            cuda::Renderer::Ptx,
        ] {
            let t = Target {
                ordinal: 0,
                renderer,
            };
            let x = Tensor::from([1., 2., 3.]).to(t.device());
            assert_eq!(x.square().to_vec()?, [1., 4., 9.]);
            if env::var("ASSERT_COMPILE").as_deref() == Ok("1") {
                assert!(x.sin().realize().is_err());
            }
        }
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    for require_hit in ["0", "1"] {
        let output = Command::new(env::current_exe()?)
            .args([
                "--exact",
                "compiler_cache_reuses_ptx_across_processes",
                "--nocapture",
            ])
            .env("RUSTYGRAD_TEST_CACHE", "1")
            .env("XDG_CACHE_HOME", dir.path())
            .env("CCACHE", "1")
            .env("CACHELEVEL", "2")
            .env("BEAM", "0")
            .env("ASSERT_COMPILE", require_hit)
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

const GPU: Device = Device::Cuda;
const PYTHON_GPU: &str = "CUDA";
fn buffer(t: &Tensor) -> Result<CudaBuffer> {
    t.cuda_buffer()
}
fn edge_device() -> Result<Device> {
    Ok("CUDA:PTX".parse::<Target>()?.device())
}
fn devices() -> Result<[Device; 2]> {
    Ok([GPU, edge_device()?])
}
include!("gpu/runtime.rs");
