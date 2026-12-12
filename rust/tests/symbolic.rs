use rustygrad::{Bindings, DType, Device, Dim, InputSpec, Result, SymbolicJit, Tensor, Variable};

#[test]
fn checked_intervals_and_inference() -> Result<()> {
    let n = Variable::new("n", 1, 11);
    let b = Bindings::new([n.bind(7)?])?;
    let remaining = Dim::from(12) - n.dim();
    assert_eq!(remaining.minimum()?, 1);
    assert_eq!(remaining.maximum()?, 11);
    assert_eq!(remaining.resolve(&b)?, 5);
    assert_eq!((n.dim() % 4).maximum()?, 3);
    assert_eq!((n.dim() % 4).resolve(&b)?, 3);
    assert_eq!(n.dim().ceil_div(3).resolve(&b)?, 3);
    assert_eq!(n.dim().max(8).min(9).resolve(&b)?, 8);
    assert!((n.dim() - 8).resolve(&b).is_err());
    assert!((n.dim() / 0).resolve(&b).is_err());
    assert!((n.dim() + usize::MAX).maximum().is_err());
    assert!(Bindings::new([n.bind(1)?, n.bind(2)?]).is_err());
    assert!(Tensor::ones([6]).reshape_symbolic(&[n.dim()], &b).is_err());

    let m = Variable::new("m", 0, 9);
    let spec = InputSpec::new(
        [m.dim() + n.dim(), n.dim() * 2 + 1],
        DType::F32,
        Device::Cpu,
    );
    let mut jit = SymbolicJit::new([spec], |[x], b| {
        assert_eq!((b.get(&n)?, b.get(&m)?), (7, 4));
        Ok([x])
    });
    jit.run([&Tensor::ones([11, 15])])?;
    assert!(jit.run([&Tensor::ones([11, 14])]).is_err());
    assert!(
        jit.run_with([&Tensor::ones([11, 15])], &Bindings::new([m.bind(2)?])?)
            .is_err()
    );
    let spec = InputSpec::new([n.dim() / 2], DType::F32, Device::Cpu);
    let mut jit = SymbolicJit::new([spec], |x, _| Ok(x));
    assert!(jit.run([&Tensor::ones([3])]).is_err());
    jit.run_with([&Tensor::ones([3])], &b)?;
    Ok(())
}

fn offsets(dev: Device) -> Result<()> {
    let start = Variable::new("start", 0, 6);
    let spec = InputSpec::new([9.into()], DType::F32, dev);
    let mut jit = SymbolicJit::new([spec], |[x], b| {
        let i = b.get(&start)?;
        Ok([x.shrink(&[(i, i + 3)]) + i as f32])
    });
    let x = Tensor::arange(9).float().to(dev);
    for i in [1, 3, 6, 2, 3] {
        let [y] = jit.run_with([&x], &Bindings::new([start.bind(i)?])?)?;
        let a = (2 * i) as f32;
        assert_eq!(y.to_vec()?, [a, a + 1., a + 2.]);
    }
    assert_eq!(jit.specializations(), 4);
    #[cfg(feature = "cuda")]
    if dev == Device::Cuda {
        assert_eq!(jit.cuda_function_count(), 1);
    }
    Ok(())
}

#[test]
fn explicit_scalar_bindings() -> Result<()> {
    offsets(Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_polymorphic_launches() -> Result<()> {
    offsets(Device::Cuda)?;
    let n = Variable::new("width", 1, 512);
    let spec = InputSpec::new([3.into(), n.dim()], DType::F32, Device::Cuda);
    let mut jit = SymbolicJit::new([spec.clone(), spec], |[x, y], b| {
        let z = &x + &y;
        Ok([
            z.pad(&[(0, 0), (1, 512 - b.get(&n)?)]),
            z.mean_axes(&[1], false),
            z.flip(&[1]).sum_axis(1, false),
        ])
    });
    for width in [2, 3, 5, 31, 32, 129, 511, 3] {
        let x = Tensor::arange(width * 3).float().reshape([3, width]);
        let y = Tensor::ones([3, width]);
        let [p, m, s] = jit.run([&x.to(Device::Cuda), &y.to(Device::Cuda)])?;
        let z = x + y;
        assert_eq!(p.to_vec()?, z.pad(&[(0, 0), (1, 512 - width)]).to_vec()?);
        assert_eq!(m.to_vec()?, z.mean_axes(&[1], false).to_vec()?);
        assert_eq!(s.to_vec()?, z.sum_axis(1, false).to_vec()?);
        assert_eq!(jit.cuda_function_count(), 3, "width {width}");
    }
    assert_eq!(jit.specializations(), 7);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_reduction_epilogues() -> Result<()> {
    for width in [0, 7, 257] {
        let x = Tensor::arange(6 * width)
            .float()
            .reshape([2, 3, width])
            .to(Device::Cuda)
            .materialize()?;
        let bias = Tensor::from([1., 2., 3.]).to(Device::Cuda).materialize()?;
        let s = x.sum_axis(-1, false);
        let y = (&bias + &s).sqrt();
        let (plan, inputs) = Tensor::linear_with_externs(&[&y])?;
        let optimized = std::env::var("NOOPT").as_deref() != Ok("1");
        assert_eq!(plan.kernel_count(), if optimized { 1 } else { 2 });
        let result = Tensor::run(&plan.compile()?, &inputs.iter().collect::<Vec<_>>())?;
        assert_eq!(Tensor::schedule_linear(&[&s, &y])?.kernel_count(), 2);
        assert_eq!(Tensor::schedule_linear(&[&s.t().sqrt()])?.kernel_count(), 2);
        assert_eq!(result[0].to_vec()?, y.to_vec()?);
    }
    Ok(())
}
