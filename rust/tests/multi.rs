use rustygrad::{Device, Result, Tensor, TinyJit};

fn groups() -> Vec<[Device; 2]> {
    vec![
        [Device::Cpu, Device::Cpu],
        #[cfg(feature = "cuda")]
        [Device::Cpu, Device::Cuda],
        #[cfg(feature = "rocm")]
        [Device::Cpu, Device::Rocm],
        #[cfg(feature = "cuda")]
        [Device::Cuda, Device::Cpu],
        #[cfg(feature = "rocm")]
        [Device::Rocm, Device::Cpu],
    ]
}

#[test]
fn partitioned_and_replicated() -> Result<()> {
    for devices in groups() {
        let x = Tensor::arange(24).float().reshape([4, 6]);
        let a = x.shard(&devices, Some(0));
        assert_eq!(a.devices(), devices);
        assert_eq!(a.shard_axis(), Some(0));
        let parts = a.shards().unwrap();
        assert_eq!(parts[0].shape(), [2, 6]);
        assert_eq!(parts[1].device(), devices[1]);
        assert_eq!(parts[1].to_vec()?, x.narrow(0, 2, 2).to_vec()?);
        let w = Tensor::from([1., -1., 0., -2., 1., 2.]).shard(&devices, None);
        let z = &a * &w;
        assert_eq!(z.shard_axis(), Some(0));
        let target = &x * w.to(Device::Cpu);
        assert_eq!(z.flip(&[0]).to_vec()?, target.flip(&[0]).to_vec()?);
        assert_eq!(z.t().shard_axis(), Some(1));
        let y = z.sum_axis(1, false);
        assert_eq!(y.shard_axis(), Some(0));
        assert_eq!(y.to_vec()?, target.sum_axis(1, false).to_vec()?);
        let sum = z.sum_axis(0, false);
        assert_eq!(sum.devices(), devices);
        for replica in sum.shards().unwrap() {
            assert_eq!(replica.to_vec()?, target.sum_axis(0, false).to_vec()?);
        }
        let [da, dw, dx] = z.sum().gradient([&a, &w, &x]);
        assert_eq!(da.to_vec()?, w.to(Device::Cpu).expand([4, 6]).to_vec()?);
        assert_eq!(dx.to_vec()?, da.to_vec()?);
        assert_eq!(dw.to_vec()?, x.sum_axis(0, false).to_vec()?);
        let b = x.shard_like(&a);
        assert_eq!(b.shard_axis(), Some(0));
        assert_eq!(b.to_vec()?, x.to_vec()?);
        let mut t = x.clone();
        t.shard_(&devices, Some(-1));
        assert_eq!(t.shard_axis(), Some(1));
        assert_eq!(t.max().item()?, 23.);
    }
    Ok(())
}

#[test]
fn partitioned_matmul_and_replay() -> Result<()> {
    for devices in groups() {
        let a = Tensor::arange(24).float().reshape([4, 6]);
        let b = Tensor::arange(12).float().reshape([6, 2]);
        for (aa, bb) in [(Some(0), None), (Some(1), Some(0)), (None, Some(1))] {
            let jit = TinyJit::capture([&a, &b], |[a, b]| {
                let x = a.shard(&devices, aa);
                let w = b.shard(&devices, bb);
                let result = x.matmul(&w);
                let [dx] = result.square().sum().gradient([&x]);
                Ok([result, dx])
            })?;
            let [result, dx] = jit.run([&a, &b])?;
            let reference = a.matmul(&b);
            let [grad] = reference.square().sum().gradient([&a]);
            assert_eq!(result.to_vec()?, reference.to_vec()?);
            assert_eq!(dx.to_vec()?, grad.to_vec()?);
        }
    }
    Ok(())
}

#[test]
fn sharded_optimizer_keeps_partitions_and_skips_buffers() -> Result<()> {
    for devices in groups() {
        let mut p = Tensor::from([1., 2., 3., 4.]).shard(&devices, Some(0));
        let mut buffer = Tensor::from(10.).is_param_(false).to(devices[0]);
        let mut opt = rustygrad::nn::Sgd::new(0.25);
        for _ in 0..2 {
            let grads = p.square().sum().backward();
            opt.step([&mut p, &mut buffer], &grads)?;
            assert_eq!(p.shard_axis(), Some(0));
            assert_eq!(p.devices(), devices);
        }
        assert_eq!(p.to_vec()?, [0.25, 0.5, 0.75, 1.]);
        assert_eq!(buffer.item()?, 10.);
    }
    Ok(())
}

#[test]
fn sharded_bitcast_alignment() -> Result<()> {
    use rustygrad::DType;
    let input = Tensor::from_slice(&[1u8, 2, 3, 4, 5, 6, 7, 8], [2, 4]);
    let parts = input.shard(&[Device::Cpu; 2], Some(1));
    let pairs = parts.bitcast(DType::U16);
    assert_eq!(pairs.shard_axis(), Some(1));
    assert_eq!(pairs.shards().unwrap()[0].to_vec_as::<u16>()?, [513, 1541]);
    assert_eq!(pairs.bitcast(DType::U8).to_bytes()?, input.to_bytes()?);
    let words = parts.bitcast(DType::U32);
    assert_eq!(words.shard_axis(), None);
    assert_eq!(words.to_bytes()?, input.to_bytes()?);
    Ok(())
}
