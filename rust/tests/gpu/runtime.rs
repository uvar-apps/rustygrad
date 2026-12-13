#[test]
fn writeback_through_views_and_replay() -> Result<()> {
    let x = Tensor::arange(12)
        .float()
        .reshape([3, 4])
        .to(GPU)
        .materialize()?;
    let sub = x.narrow(0, 1, 2).narrow(0, 1, 1);
    assert_eq!(
        buffer(&sub)?.device_ptr(),
        buffer(&x)?.device_ptr() + 32
    );
    let mut v = x.t().narrow(0, 1, 2).flip(&[1]);
    let values = Tensor::from([[11., 12., 13.], [21., 22., 23.]]).to(GPU);
    v.try_assign(&values)?.realize()?;
    assert_eq!(
        x.to_vec()?,
        [0., 13., 23., 3., 4., 12., 22., 7., 8., 11., 21., 11.]
    );
    let mut expanded = x.expand([2, 3, 4]);
    assert!(expanded.try_assign(&x).is_err());
    let jit = TinyJit::capture([&x], |[x]| {
        let mut part = x.narrow(0, 1, 1);
        let rhs = &part + 10.;
        part.try_assign(&rhs)?;
        Ok([part])
    })?;
    assert_eq!(jit.run([&x])?[0].to_vec()?, [14., 22., 32., 17.]);
    assert_eq!(jit.run([&x])?[0].to_vec()?, [24., 32., 42., 27.]);
    let y = x.zeros_like().materialize()?;
    assert_eq!(jit.run([&y])?[0].to_vec()?, [10.; 4]);
    assert_eq!(
        y.to_vec()?,
        [0., 0., 0., 0., 10., 10., 10., 10., 0., 0., 0., 0.]
    );
    assert_eq!(
        x.to_vec()?,
        [0., 13., 23., 3., 24., 32., 42., 27., 8., 11., 21., 11.]
    );
    Ok(())
}

#[test]
fn window_assignment_preserves_gaps_and_rejects_aliases() -> Result<()> {
    let x = Tensor::arange(12).float().to(GPU).materialize()?;
    let mut v = x.unfold(0, 2, 4, 2);
    assert!(v.try_assign(&Tensor::ones([5]).to(GPU)).is_err());
    let values = Tensor::from([[-0., 3.], [4., 6.], [7., 9.]]).to(GPU);
    v.try_assign(&values)?.realize()?;
    assert_eq!(
        x.to_bytes()?,
        Tensor::from([-0., 1., 3., 3., 4., 5., 6., 7., 7., 9., 9., 11.]).to_bytes()?
    );
    let mut overlapping = x.unfold(0, 3, 2, 2);
    assert!(
        overlapping
            .try_assign(&Tensor::ones([]).to(GPU))
            .is_err()
    );
    Ok(())
}

#[test]
fn jit_replays_writes_even_with_no_return_values() -> Result<()> {
    let x = Tensor::arange(8).float().to(GPU).materialize()?;
    let jit = TinyJit::capture([&x], |[a]| {
        let mut v = a.narrow(0, 1, 3);
        v.try_assign(&(&v + 10.))?;
        let mut w = a.narrow(0, 3, 2);
        w.try_assign(&(&w * 2.))?;
        Ok([])
    })?;
    assert_eq!(x.to_vec()?, [0., 1., 2., 3., 4., 5., 6., 7.]);
    jit.run([&x])?;
    jit.run([&x])?;
    assert_eq!(x.to_vec()?, [0., 21., 22., 72., 16., 5., 6., 7.]);
    let y = x.zeros_like().materialize()?;
    jit.run([&y])?;
    assert_eq!(y.to_vec()?, [0., 10., 10., 20., 0., 0., 0., 0.]);
    Ok(())
}

#[test]
fn compact_rounding_and_saturation() -> Result<()> {
    use DType::*;
    let mut values = vec![
        0f32,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        -f32::MAX,
    ];
    for exponent in -140..=127 {
        for i in 0..33 {
            let v = 2f32.powi(exponent) * (1. + i as f32 / 32.);
            values.extend([v, v.next_up(), v.next_down(), -v]);
        }
    }
    let x = Tensor::from_slice(&values, [values.len()]);
    let dev = edge_device()?;
    for dt in [BF16, Fp8E4M3, Fp8E5M2, Fp8E4M3Fnuz, Fp8E5M2Fnuz] {
        let expected = x.cast(dt).to_bytes()?;
        let actual = x.to(dev).cast(dt).to_bytes()?;
        if let Some(i) = expected.iter().zip(&actual).position(|(a, b)| a != b) {
            panic!(
                "{dt:?} at {} got {} expected {}",
                values[i / dt.itemsize()],
                actual[i],
                expected[i]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "runs all 289 scalar cast pairs against this checkout of tinygrad on the GPU"]
fn live_cuda_cast_matrix() -> Result<()> {
    let output = std::process::Command::new("python")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .args(["-m", "rust.tests.cuda_casts"])
        .args(DType::ALL.map(|dt| format!("{dt:?}").to_lowercase()))
        .env("DEV", PYTHON_GPU)
        .env("DEBUG", "0")
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let values = Tensor::from([
        0., 0.125, 0.25, 0.4, 0.75, 1., 2., 3., 5., 7., 11., 14., 25., 31., 57., 100.,
    ]);
    for dev in devices()? {
        let mut expected = output.stdout.as_slice();
        let input = values.to(dev).materialize()?;
        for source in DType::ALL {
            let data = input.cast(source).materialize()?;
            for destination in DType::ALL {
                let result = data.cast(destination).to_bytes()?;
                let (reference, rest) = expected.split_at(values.numel() * destination.itemsize());
                assert_eq!(result, reference, "{dev:?}: {source:?} to {destination:?}");
                expected = rest;
            }
        }
        assert!(expected.is_empty());
    }
    Ok(())
}

#[test]
fn integer_edges() -> Result<()> {
    use DType::*;
    let dev = edge_device()?;
    let values = Tensor::from([
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -257.99,
        -3.,
        -0.,
        1.125,
        255.,
        256.,
        65535.,
    ]);
    for d in [I8, U8, I16, U16, I32, U32, I64, U64] {
        for f in [F32, F64] {
            let x = values.cast(f);
            assert_eq!(
                x.cast(d).to_bytes()?,
                x.to(dev).cast(d).to_bytes()?,
                "{f:?} to {d:?}"
            );
        }
        let x = Tensor::from_slice(&[-2i32, -1, -1, 0, 1, 5, 2, -3], [8]).cast(d);
        let y = Tensor::from_slice(&[-2i32, -2, -3, 0, -1, 3, 63, 6], [8]).cast(d);
        let calc = |x: &Tensor, y: &Tensor| x.pow(y) + y.pow(x);
        assert_eq!(
            calc(&x, &y).to_bytes()?,
            calc(&x.to(dev), &y.to(dev)).to_bytes()?,
            "{d:?}"
        );
    }
    Ok(())
}

#[test]
fn large_angle_math_and_gradients() -> Result<()> {
    let angles = [0f32, 10., 100., 157., 1000., 1e4, 1e5, 1e6, -1e6, 1e16];
    for dev in devices()? {
        let x = Tensor::from_slice(&angles, [angles.len()]).to(dev);
        let [ds] = x.sin().sum().gradient([&x]);
        let [dc] = x.cos().sum().gradient([&x]);
        let [dt] = x.tan().sum().gradient([&x]);
        for (tensor, expected) in [
            (x.sin(), angles.map(f32::sin)),
            (x.cos(), angles.map(f32::cos)),
            (x.tan(), angles.map(f32::tan)),
            (ds, angles.map(f32::cos)),
            (dc, angles.map(|a| -a.sin())),
            (dt, angles.map(|a| 1. / a.cos().powi(2))),
        ] {
            for (value, reference) in tensor.to_vec()?.into_iter().zip(expected) {
                assert!(
                    (value - reference).abs() < 2e-6 * (1. + reference.abs()),
                    "{dev:?} {value} vs {reference}"
                );
            }
        }
        let x = Tensor::from_slice(&[0.125f64, 2., 1024., 1e-55], [4]).to(dev);
        for (y, reference) in x
            .log2()
            .exp2()
            .to_vec_as::<f64>()?
            .iter()
            .zip(x.to_vec_as::<f64>()?)
        {
            assert!((y - reference).abs() <= 2e-14 * reference.abs());
        }
    }
    Ok(())
}
