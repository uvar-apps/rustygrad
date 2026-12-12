#![cfg(feature = "cuda")]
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
        let x = a.to(Device::Cuda).materialize()?;
        for batched in [false, true] {
            let b = if batched {
                matrix(&[batches, k, n], 5)
            } else {
                matrix(&[k, n], 5)
            };
            let y = b.to(Device::Cuda).materialize()?;
            let expect = a.float().matmul(&b.float()).half().to_bytes()?;
            assert_eq!(x.matmul(&y).to_bytes()?, expect);
            let bt = b.t().to(Device::Cuda).materialize()?;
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
    let (x, y) = (a.to(Device::Cuda), b.to(Device::Cuda));
    let [dx, dy] = (x.matmul(&y) * g.to(Device::Cuda)).sum().gradient([&x, &y]);
    assert_eq!(dx.to_bytes()?, g.matmul(&b.t()).to_bytes()?);
    assert_eq!(dy.to_bytes()?, a.t().matmul(&g).to_bytes()?);
    Ok(())
}

#[test]
fn tensor_core_float_accumulator() -> Result<()> {
    use rustygrad::DType::F32;
    let x = Tensor::full([16, 8], 100.).half().to(Device::Cuda);
    let y = Tensor::full([8, 8], 100.).half().to(Device::Cuda);
    let z = x.matmul_dtype(&y, F32);
    assert_eq!(z.dtype(), F32);
    assert_eq!(z.to_vec()?, [80000.; 128]);
    assert!(x.matmul(&y).to_vec()?.iter().all(|v| v.is_infinite()));
    Ok(())
}
