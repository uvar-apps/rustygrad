#![cfg(any(feature = "cuda", feature = "rocm"))]
use rustygrad::{Device, Result, Tensor, TinyJit};

fn matrix(shape: &[usize], seed: usize) -> Tensor {
    let values: Vec<_> = (0..shape.iter().product::<usize>())
        .map(|i| ((i * seed + i / 11) % 23) as f32 * 0.125 - 1.25)
        .collect();
    Tensor::from_slice(&values, shape).half()
}

#[test]
fn tensor_core_batch_and_transpose() -> Result<()> {
    for (batches, m, n, k) in [(1, 16, 8, 8), (3, 32, 24, 40), (2, 15, 16, 8)] {
        let a = matrix(&[batches, m, k], 7);
        let x = a.to(GPU).materialize()?;
        for batched in [false, true] {
            let b = if batched {
                matrix(&[batches, k, n], 5)
            } else {
                matrix(&[k, n], 5)
            };
            let y = b.to(GPU).materialize()?;
            let expect = a.float().matmul(&b.float()).half().to_bytes()?;
            assert_eq!(x.matmul(&y).to_bytes()?, expect);
            let bt = b.t().to(GPU).materialize()?;
            let jit = TinyJit::capture([&x, &bt], |[v, w]| Ok([v.matmul(&w.t())]))?;
            assert_eq!(jit.run([&x, &bt])?[0].to_bytes()?, expect);
            let z = x.zeros_like();
            assert!(jit.run([&z, &bt])?[0].to_vec()?.iter().all(|&v| v == 0.));
        }
    }
    Ok(())
}

#[test]
fn tensor_core_gradient() -> Result<()> {
    let a = matrix(&[32, 24], 3);
    let b = matrix(&[24, 16], 7);
    let g = matrix(&[32, 16], 9);
    let (x, y) = (a.to(GPU), b.to(GPU));
    let [dx, dy] = (x.matmul(&y) * g.to(GPU)).sum().gradient([&x, &y]);
    assert_eq!(dx.to_bytes()?, g.matmul(&b.t()).to_bytes()?);
    assert_eq!(dy.to_bytes()?, a.t().matmul(&g).to_bytes()?);
    Ok(())
}

#[test]
fn tensor_core_float_accumulator() -> Result<()> {
    use rustygrad::DType::F32;
    let x = Tensor::full([16, 8], 100.).half().to(GPU);
    let y = Tensor::full([8, 8], 100.).half().to(GPU);
    let z = x.matmul_dtype(&y, F32);
    assert_eq!(z.dtype(), F32);
    assert_eq!(z.to_vec()?, [80000.; 128]);
    assert!(x.matmul(&y).to_vec()?.iter().all(|v| v.is_infinite()));
    Ok(())
}

#[test]
fn tiled_products_with_shared_and_batched_weights() -> Result<()> {
    use rustygrad::{DType, profile};
    for (m, n, k, half) in [
        (64, 128, 64, true),
        (128, 128, 64, true),
        (65, 93, 19, false),
    ] {
        let input = |dims: &[usize], seed| {
            let x = matrix(dims, seed);
            if half { x } else { x.float() }
        };
        let a = input(&[2, m, k], 7);
        let x = a.to(GPU).materialize()?;
        for batched in [true, false] {
            let b = if batched {
                input(&[2, k, n], 5)
            } else {
                input(&[k, n], 5)
            };
            let expected = a.float().matmul(&b.float()).to_bytes()?;
            let w = b.to(GPU).materialize()?;
            let wt = b.t().to(GPU).materialize()?;
            let jit = TinyJit::capture([&x, &w, &wt], |[u, v, t]| {
                Ok([
                    u.matmul_dtype(&v, DType::F32),
                    u.matmul_dtype(&t.t(), DType::F32),
                ])
            })?;
            let (outputs, trace) = profile::capture(|| jit.run([&x, &w, &wt]))?;
            for (index, output) in outputs.iter().enumerate() {
                if trace
                    .events
                    .get(index)
                    .is_some_and(|e| e.name == "wmma_f32_16x16x16")
                {
                    // The RDNA3 instruction rounds partial sums within a fragment.
                    for (v, bytes) in output.to_vec()?.iter().zip(expected.as_chunks::<4>().0) {
                        let reference = f32::from_ne_bytes(*bytes);
                        assert!((v - reference).abs() <= 2e-6, "{v} vs {reference}");
                    }
                } else {
                    assert_eq!(output.to_bytes()?, expected);
                }
            }
            if !half || std::env::var("TC").as_deref() != Ok("0") {
                let label = if !half {
                    "matmul_f32"
                } else if cfg!(feature = "cuda") {
                    "mma_m16n8k8"
                } else {
                    "rocblas_gemm"
                };
                let expected = [label, label];
                #[cfg(all(feature = "rocm", not(feature = "cuda")))]
                let expected = {
                    let mut expected = expected;
                    if half
                        && rustygrad::rocm::Target::default()
                            .info()?
                            .arch
                            .starts_with("gfx11")
                        && std::env::var("ROCM_WMMA").as_deref() != Ok("0")
                    {
                        if m % 64 == 0 && n % 128 == 0 {
                            expected[0] = "wmma_f32_16x16x16";
                        }
                        if m % 128 == 0 && n % 64 == 0 {
                            expected[1] = "wmma_f32_16x16x16";
                        }
                    }
                    expected
                };
                assert_eq!(
                    trace.events.iter().map(|e| e.name).collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }
    Ok(())
}

#[test]
fn long_reductions_split_with_neutral_tail() -> Result<()> {
    use rustygrad::profile;
    for n in [65536, 65539] {
        let values: Vec<f32> = (0..3 * n).map(|i| -(i as f32 % 7.) - 1.).collect();
        let x = Tensor::from_slice(&values, [3, n]).to(GPU).materialize()?;
        let jit = TinyJit::capture([&x], |[a]| {
            Ok([
                a.sum_axis(-1, false),
                a.max_axis(-1, false),
                a.square().sum(),
            ])
        })?;
        let ([s, m, q], p) = profile::capture(|| jit.run([&x]))?;
        assert_eq!(
            p.events.iter().filter(|e| e.name == "reduce_sum").count(),
            4
        );
        assert_eq!(
            p.events.iter().filter(|e| e.name == "reduce_max").count(),
            if n % 32 == 0 { 2 } else { 1 }
        );
        assert_eq!(
            s.to_vec()?,
            values
                .chunks(n)
                .map(|x| x.iter().sum::<f32>())
                .collect::<Vec<_>>()
        );
        assert_eq!(m.to_vec()?, [-1.; 3]);
        assert_eq!(q.item()?, values.iter().map(|x| x * x).sum::<f32>());
    }
    Ok(())
}

#[test]
fn scheduled_grouped_convolutions() -> Result<()> {
    use rustygrad::{Conv2dOptions, profile};
    let a = matrix(&[2, 4, 11, 12], 5).float();
    let x = a.to(GPU).materialize()?;
    for co in [3, 4, 8] {
        let w = matrix(&[2 * co, 2, 2, 3], 7).float();
        let weight = w.to(GPU).materialize()?;
        let options = Conv2dOptions {
            stride: [2, 1],
            padding: [1, 2],
            dilation: [2, 3],
            groups: 2,
        };
        let expected = a.conv2d(&w, None, options).to_bytes()?;
        let jit = TinyJit::capture([&x, &weight], |[x, w]| Ok([x.conv2d(&w, None, options)]))?;
        let ([result], trace) = profile::capture(|| jit.run([&x, &weight]))?;
        assert!(trace.events.iter().any(|e| e.name == "conv2d"));
        assert_eq!(result.to_bytes()?, expected);
    }
    Ok(())
}

#[test]
fn matrix_gradients_match_reordered_contractions() -> Result<()> {
    use rustygrad::profile;
    let (m, n, k) = (35, 43, 51);
    let a = matrix(&[m, k], 11).float();
    let b = matrix(&[k, n], 7).float();
    let g = matrix(&[m, n], 5).float();
    let (x, w, dy) = (
        a.to(GPU).materialize()?,
        b.to(GPU).materialize()?,
        g.to(GPU).materialize()?,
    );
    let jit = TinyJit::capture([&x, &w, &dy], |[x, w, g]| {
        Ok((x.matmul(&w) * g).sum().gradient([&x, &w]))
    })?;
    let ([dx, dw], trace) = profile::capture(|| jit.run([&x, &w, &dy]))?;
    assert_eq!(
        trace
            .events
            .iter()
            .filter(|e| e.name == "matmul_f32")
            .count(),
        2
    );
    assert_eq!(dx.to_bytes()?, g.matmul(&b.t()).to_bytes()?);
    assert_eq!(dw.to_bytes()?, a.t().matmul(&g).to_bytes()?);
    Ok(())
}

#[test]
fn softmax_fusion_checks_axes_and_denominator() -> Result<()> {
    use rustygrad::profile;
    for width in [128, 259, 4096] {
        let a = matrix(&[2, 3, width], 11).float() * 10.;
        let b = matrix(&[2, 3, width], 7).float() * 10.;
        let x = a.to(GPU).materialize()?;
        let y = b.to(GPU).materialize()?;
        let jit = TinyJit::capture([&x], |[x]| Ok([x.softmax(-1)]))?;
        let ([s], p) = profile::capture(|| jit.run([&x]))?;
        assert_eq!(p.events.len(), 1);
        assert_eq!(p.events[0].name, "softmax");
        for (v, w) in s.to_vec()?.into_iter().zip(a.softmax(-1).to_vec()?) {
            assert!((v - w).abs() < 2e-6);
        }
        let numer = |x: &Tensor| (x - x.max_axis(-1, true).detach()).exp();
        let wrong = numer(&x) / numer(&y).sum_axis(-1, true);
        let (_, p) = profile::capture(|| wrong.to_vec())?;
        assert!(p.events.iter().all(|e| e.name != "softmax"));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
const GPU: Device = Device::Cuda;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
const GPU: Device = Device::Rocm;
