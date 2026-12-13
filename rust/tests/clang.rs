#![cfg(feature = "clang")]
use rustygrad::{Conv2dOptions, DType, Device, Result, Tensor, TinyJit, profile};

// Keep the reference independent of the Clang backend. NPY always interprets
// operations on host arrays, even if RUSTYGRAD_CPU=clang is set.
fn matrix(shape: &[usize], seed: usize) -> Tensor {
    let data: Vec<_> = (0..shape.iter().product())
        .map(|i| ((i * seed + i / 7) % 23) as f32 * 0.125 - 1.25)
        .collect();
    Tensor::from_slice(&data, shape)
}

fn optimized() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::env::var("RUSTYGRAD_CPU").as_deref() == Ok("clang")
        && std::env::var("NOOPT").as_deref() != Ok("1")
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[test]
fn panel_tails_batch_boundaries_and_rebinding() -> Result<()> {
    // 19-row batches cross 8-row task boundaries, and the last K panel
    // contains one element. Exercise both halves of a masked 32-wide store.
    for (n, half, shared, transposed) in [
        (47, true, true, false),
        (51, true, false, true),
        (32, false, false, false),
        (16, false, true, true),
    ] {
        let a = matrix(&[3, 19, 129], 5);
        let b = if shared {
            matrix(&[129, n], 11)
        } else {
            matrix(&[3, 129, n], 11)
        };
        let expected = a.to(Device::Npy).matmul(&b.to(Device::Npy)).to_vec()?;
        let b = if transposed { b.t() } else { b };
        let prepare = |t: Tensor| if half { t.half() } else { t }.materialize();
        let (a, b) = (prepare(a)?, prepare(b)?);
        let jit = TinyJit::capture([&a, &b], |[x, w]| {
            let w = if transposed { w.t() } else { w };
            Ok([x.matmul_dtype(&w, DType::F32)])
        })?;
        let ([result], trace) = profile::capture(|| jit.run([&a, &b]))?;
        assert_eq!(
            trace.events.iter().any(|e| e.name == "cpu_avx512_gemm"),
            optimized() && (!half || std::env::var("TC").as_deref() != Ok("0"))
        );
        assert_eq!(result.to_vec()?, expected);
        let zeros = b.zeros_like();
        assert!(jit.run([&a, &zeros])?[0].to_vec()?.iter().all(|&v| v == 0.));
    }
    Ok(())
}

#[test]
fn half_matrix_accumulation_precision() -> Result<()> {
    // The square of the next binary16 number above one has a low bit
    // that survives only if both operands are widened before multiplying.
    let v = 1.0f32 + 1.0 / 1024.;
    let a = Tensor::from_slice(&[v; 64], [8, 8]).half().materialize()?;
    let actual = a.matmul_dtype(&a, DType::F32).to_vec()?;
    let product = if optimized() && std::env::var("TC").as_deref() != Ok("0") {
        v * v
    } else {
        1.0 + 2.0 / 1024.
    };
    assert_eq!(actual, [product * 8.0; 64]);
    Ok(())
}

#[test]
fn partial_batch_broadcast_uses_general_kernel() -> Result<()> {
    let a = matrix(&[2, 1, 9, 13], 3);
    let b = matrix(&[1, 3, 13, 12], 5);
    let expected = a.to(Device::Npy).matmul(&b.to(Device::Npy)).to_vec()?;
    let (result, trace) = profile::capture(|| a.matmul(&b).to_vec())?;
    assert!(trace.events.iter().all(|e| e.name != "cpu_avx512_gemm"));
    assert_eq!(result, expected);
    Ok(())
}

#[test]
fn reordered_matrix_gradients() -> Result<()> {
    let a = matrix(&[35, 51], 7);
    let b = matrix(&[51, 43], 11);
    let g = matrix(&[35, 43], 3);
    let jit = TinyJit::capture([&a, &b, &g], |[a, b, g]| {
        Ok((a.matmul(&b) * g).sum().gradient([&a, &b]))
    })?;
    let ([da, db], trace) = profile::capture(|| jit.run([&a, &b, &g]))?;
    assert_eq!(
        trace
            .events
            .iter()
            .filter(|e| e.name == "cpu_avx512_gemm")
            .count(),
        if optimized() { 2 } else { 0 }
    );
    let (a, b, g) = (a.to(Device::Npy), b.to(Device::Npy), g.to(Device::Npy));
    assert_eq!(da.to_vec()?, g.matmul(&b.t()).to_vec()?);
    assert_eq!(db.to_vec()?, a.t().matmul(&g).to_vec()?);
    Ok(())
}

#[test]
fn grouped_conv_tails_and_stride_fallback() -> Result<()> {
    let x = matrix(&[2, 4, 11, 28], 5);
    for (channels, stride) in [(3, 1), (4, 1), (8, 1), (8, 2)] {
        let w = matrix(&[channels * 2, 2, 2, 3], 7);
        let opts = Conv2dOptions {
            stride: [2, stride],
            padding: [1, 2],
            dilation: [2, 3],
            groups: 2,
        };
        let reference = x
            .to(Device::Npy)
            .conv2d(&w.to(Device::Npy), None, opts)
            .to_vec()?;
        let jit = TinyJit::capture([&x, &w], |[x, w]| Ok([x.conv2d(&w, None, opts)]))?;
        let ([result], trace) = profile::capture(|| jit.run([&x, &w]))?;
        assert_eq!(
            trace.events.iter().any(|e| e.name == "cpu_avx512_conv2d"),
            optimized() && stride == 1
        );
        assert_eq!(result.to_vec()?, reference);
    }
    Ok(())
}
