//! Compare the interpreter's lane mapping with host arithmetic and GPU execution.
use rustygrad::{DType, Device, PythonTarget, Result, Tensor, TinyJit, profile};
#[test]
fn warp_fragments() -> Result<()> {
    let matrix = |shape: &[usize]| {
        let values: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|x| ((x * 5 + x / 7) % 19) as f32 * 0.125 - 1.)
            .collect();
        Tensor::from_slice(&values, shape).half()
    };
    let a = matrix(&[2, 32, 24]);
    for b in [matrix(&[16, 24]).t(), matrix(&[2, 24, 16])] {
        let reference = a.float().matmul(&b.float()).to_bytes()?;
        for device in [
            Device::Python(PythonTarget::Sm75),
            #[cfg(feature = "cuda")]
            Device::Cuda,
            #[cfg(feature = "rocm")]
            Device::Rocm,
        ] {
            let (x, y) = (a.to(device), b.to(device));
            let x = x.materialize()?;
            let y = y.materialize()?;
            let t = y.t().materialize()?;
            let jit = TinyJit::capture([&x, &y, &t], |[u, v, w]| {
                Ok([
                    u.matmul_dtype(&v, DType::F32),
                    u.matmul_dtype(&w.t(), DType::F32),
                ])
            })?;
            let (outputs, p) = profile::capture(|| jit.run([&x, &y, &t]))?;
            for output in outputs {
                assert_eq!(output.to_bytes()?, reference);
            }
            if std::env::var("TC").as_deref() != Ok("0") {
                let label = match device {
                    #[cfg(feature = "rocm")]
                    Device::Rocm => "rocblas_gemm",
                    _ => "mma_m16n8k8",
                };
                assert_eq!(p.events.iter().filter(|e| e.name == label).count(), 2);
            }
        }
    }
    Ok(())
}

#[test]
fn partial_warp_masks() -> Result<()> {
    let f = |device| {
        Tensor::arange(70)
            .float()
            .to(device)
            .reshape([2, 35])
            .flip(&[-1])
            .pad(&[(1, 0), (0, 3)])
            .sum_axis(0, false)
    };
    assert_eq!(
        f(Device::Cpu).to_vec()?,
        f(Device::Python(PythonTarget::Generic)).to_vec()?
    );
    Ok(())
}
