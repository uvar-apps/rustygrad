#![cfg(feature = "webgpu")]
use rustygrad::{DType, Device, Result, Tensor, webgpu};

#[test]
fn webgpu_storage() -> Result<()> {
    let d = Device::WebGpu;
    println!("WebGPU adapter {}", webgpu::adapter_name()?);
    let values = Tensor::from([-3.25, -1., 0., 1., 2.5, 7., 258.]);
    for dt in [
        DType::Bool,
        DType::U8,
        DType::I8,
        DType::U16,
        DType::I16,
        DType::I32,
        DType::U32,
        DType::F16,
        DType::BF16,
        DType::F32,
    ] {
        let t = if dt.is_unsigned() {
            values.abs()
        } else {
            values.clone()
        };
        let on_cpu = t.cast(dt);
        let on_gpu = t.to(d).cast(dt).materialize()?;
        assert_eq!(on_gpu.to_bytes()?, on_cpu.to_bytes()?, "{dt:?}");
        assert_eq!(on_gpu.to_vec()?, on_cpu.to_vec()?, "{dt:?}");
        assert_eq!(
            (&on_gpu + &on_gpu).to_bytes()?,
            (&on_cpu + &on_cpu).to_bytes()?,
            "{dt:?}"
        );
    }
    let bytes = Tensor::from_slice(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9], [3, 3]).to(d);
    let ids = Tensor::from_slice(&[2i32, -1, 0], [3]).to(d);
    assert_eq!(
        bytes.lookup(&ids).to_vec_as::<u8>()?,
        [7, 8, 9, 0, 0, 0, 1, 2, 3]
    );
    assert_eq!(values.to(d).double().to_vec()?, values.to_vec()?);
    Ok(())
}

#[test]
fn special_floats_and_wide_counts() -> Result<()> {
    let d = Device::WebGpu;
    for value in [f32::INFINITY, f32::NEG_INFINITY, 0., -2., f32::NAN] {
        let result = Tensor::ones([1]).to(d).full_like(value).item()?;
        assert!(
            value == result || (value.is_nan() && result.is_nan()),
            "{value} vs {result}"
        );
    }
    let values = Tensor::from([0.6414, 1.0564, 65504., 65520., 1e-5, 5e-8, 1e-8, 1.0004883]);
    assert_eq!(values.to(d).half().to_bytes()?, values.half().to_bytes()?);
    let counts = Tensor::from_slice(&[i64::MAX, -2, 0x100000004], [3]).to(d);
    let delta = Tensor::from_slice(&[1i64], []).to(d);
    assert_eq!(
        (counts + delta).to_vec_as::<i64>()?,
        [i64::MIN, -1, 0x100000005]
    );
    Ok(())
}

#[test]
fn masked_softmax() -> Result<()> {
    let x = Tensor::from([[1., 2., 3., 4.]]).to(Device::WebGpu);
    let mask = Tensor::from_slice(&[true, false, false, false], [1, 4]).to(Device::WebGpu);
    let score = mask.where_cond(&x, &x.full_like(f32::NEG_INFINITY));
    let y = score.softmax(-1);
    let result = y.to_vec()?;
    assert_eq!(
        score.to_vec()?,
        [1., f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]
    );
    assert_eq!(result, [1., 0., 0., 0.]);
    Ok(())
}

#[test]
fn concurrent_readback() -> Result<()> {
    use std::{sync::Barrier, thread};
    let start = Barrier::new(8);
    thread::scope(|scope| {
        let mut workers = vec![];
        for worker in 0..8 {
            let start = &start;
            workers.push(scope.spawn(move || -> Result<()> {
                start.wait();
                for i in 0..16 {
                    let offset = (worker * 16 + i) as f32;
                    let x = Tensor::arange(65).to(Device::WebGpu);
                    let expected: Vec<_> = (0..65).map(|j| j as f32 + offset).collect();
                    assert_eq!((x + offset).to_vec()?, expected);
                }
                Ok(())
            }));
        }
        for worker in workers {
            worker.join().unwrap()?;
        }
        Ok(())
    })
}
