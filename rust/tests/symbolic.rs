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
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    if dev == GPU {
        assert_eq!(jit.gpu_function_count(), 1);
    }
    Ok(())
}

#[test]
fn explicit_scalar_bindings() -> Result<()> {
    offsets(Device::Cpu)
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "requires a GPU"]
fn cuda_polymorphic_launches() -> Result<()> {
    offsets(GPU)?;
    let n = Variable::new("width", 1, 512);
    let spec = InputSpec::new([3.into(), n.dim()], DType::F32, GPU);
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
        let [p, m, s] = jit.run([&x.to(GPU), &y.to(GPU)])?;
        let z = x + y;
        assert_eq!(p.to_vec()?, z.pad(&[(0, 0), (1, 512 - width)]).to_vec()?);
        assert_eq!(m.to_vec()?, z.mean_axes(&[1], false).to_vec()?);
        assert_eq!(s.to_vec()?, z.sum_axis(1, false).to_vec()?);
        let fused = std::env::var("NOOPT").as_deref() != Ok("1");
        assert_eq!(
            jit.gpu_function_count(),
            if fused { 3 } else { 4 },
            "width {width}"
        );
    }
    assert_eq!(jit.specializations(), 7);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "requires a GPU"]
fn cuda_reduction_epilogues() -> Result<()> {
    for width in [0, 7, 257] {
        let x = Tensor::arange(6 * width)
            .float()
            .reshape([2, 3, width])
            .to(GPU)
            .materialize()?;
        let bias = Tensor::from([1., 2., 3.]).to(GPU).materialize()?;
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

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod capture {
    use super::*;
    use rustygrad::{Binary, DynamicJit, Scalar, SymbolicTensor as S};
    fn spec(shape: impl Into<Vec<Dim>>) -> InputSpec {
        InputSpec::new(shape, DType::F32, GPU)
    }
    fn compare(a: &Tensor, b: &Tensor) -> Result<()> {
        assert_eq!(a.shape(), b.shape());
        for (i, (x, y)) in a.to_vec()?.into_iter().zip(b.to_vec()?).enumerate() {
            assert!(
                (x - y).abs() <= 1e-5 * y.abs().max(1.) || x.is_nan() && y.is_nan(),
                "{i}: {x} vs {y}"
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires a GPU"]
    fn single_capture_masks_reductions_and_empty_inputs() -> Result<()> {
        let n = Variable::new("n", 0, 512);
        let mut calls = 0;
        let jit = DynamicJit::capture([spec([3.into(), n.dim()])], |[x]| {
            calls += 1;
            let z = x.binary(&S::constant(Scalar::Int(1), DType::F32), Binary::Add);
            let p = z
                .flip(&[1])
                .pad(&[(0.into(), 0.into()), (0.into(), Dim::from(512) - n.dim())]);
            [
                z.sum(&[1], false),
                z.mean(&[1], false),
                p,
                z.max(&[1], true),
                z.prod(&[1], false),
            ]
        })?;
        assert_eq!(calls, 1);
        for width in [0, 1, 2, 31, 32, 255, 256, 257, 512, 0] {
            let x = Tensor::arange(3 * width).float().reshape([3, width]) * 0.00001;
            let [sum, avg, p, max, prod] = jit.run([&x.to(GPU)])?;
            let z = x + 1.;
            compare(&sum, &z.sum_axis(1, false))?;
            compare(&avg, &z.mean_axes(&[1], false))?;
            compare(&p, &z.flip(&[1]).pad(&[(0, 0), (0, 512 - width)]))?;
            assert_eq!(max.to_vec()?, z.max_axis(1, true).to_vec()?);
            compare(&prod, &z.prod_axis(1, false))?;
        }
        assert!(jit.run([&Tensor::ones([3, 513]).to(GPU)]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn variable_slices_cat_matmul_and_binding_guards() -> Result<()> {
        let m = Variable::new("m", 0, 12);
        let k = Variable::new("k", 0, 32);
        let n = Variable::new("n", 0, 16);
        let gemm = DynamicJit::capture(
            [spec([m.dim(), k.dim()]), spec([k.dim(), n.dim()])],
            |[x, y]| [x.matmul(&y)],
        )?;
        assert_eq!(gemm.kernel_count(), 1);
        for (a, b, c) in [(1, 1, 1), (0, 3, 2), (2, 0, 3), (11, 5, 10), (12, 32, 16)] {
            let x = Tensor::arange(a * b).float().reshape([a, b]);
            let y = Tensor::arange(b * c).float().reshape([b, c]);
            compare(&gemm.run([&x.to(GPU), &y.to(GPU)])?[0], &x.matmul(&y))?;
        }
        assert!(
            gemm.run([&Tensor::ones([2, 3]).to(GPU), &Tensor::ones([2, 2]).to(GPU)])
                .is_err()
        );
        let join = DynamicJit::capture(
            [spec([2.into(), m.dim()]), spec([2.into(), n.dim()])],
            |[a, b]| [a.cat(&b, 1)],
        )?;
        assert_eq!(join.kernel_count(), 1);
        for (a, b) in [(0, 0), (0, 1), (2, 0), (3, 4), (12, 16)] {
            let x = Tensor::arange(2 * a).float().reshape([2, a]);
            let y = Tensor::arange(2 * b).float().reshape([2, b]);
            compare(
                &join.run([&x.to(GPU), &y.to(GPU)])?[0],
                &Tensor::cat(&[&x, &y], 1),
            )?;
        }
        let slice = DynamicJit::capture([spec([12.into()])], |[x]| {
            let y = x
                .shrink(&[(m.dim(), m.dim() + n.dim())])
                .reshape([n.dim(), 1.into()]);
            let index = S::arange(n.dim())
                .cast(DType::F32)
                .reshape([n.dim(), 1.into()]);
            [y.binary(&index, Binary::Add)]
        })?;
        assert_eq!(slice.kernel_count(), 1);
        let x = Tensor::arange(12).float().to(GPU);
        for (a, b) in [(0, 0), (1, 5), (3, 9), (5, 2), (12, 1)] {
            let y = slice.run_with([&x], &Bindings::new([m.bind(a)?, n.bind(b)?])?);
            if a + b > 12 {
                assert!(y.is_err());
            } else {
                assert_eq!(
                    y?[0].to_vec()?,
                    (0..b).map(|i| (a + i * 2) as f32).collect::<Vec<_>>()
                );
            }
        }
        Ok(())
    }
    fn data(shape: &[usize]) -> Tensor {
        let v = (0..shape.iter().product::<usize>())
            .map(|i| ((i * 7 % 23) as f32 - 11.) / 16.)
            .collect::<Vec<_>>();
        Tensor::from_slice(&v, shape).to(GPU)
    }

    #[test]
    #[ignore = "compares native GPU kernels against Python tinygrad on the same GPU"]
    fn live_python_symbolic_reference() -> Result<()> {
        let reference = std::process::Command::new("python")
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args(["-m", "rust.tests.symbolic_reference"])
            .env(
                "DEV",
                if cfg!(feature = "cuda") {
                    "CUDA"
                } else {
                    "KFD+AMD"
                },
            )
            .env("DEBUG", "0")
            .output()?;
        assert!(
            reference.status.success(),
            "{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        let mut expect = reference
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes);
        let mut check = |x: &Tensor| -> Result<()> {
            for (i, val) in x.float().to_vec()?.into_iter().enumerate() {
                let target = expect.next().unwrap();
                assert!(
                    (val - target).abs() <= 1e-5 * target.abs().max(1.),
                    "shape {:?} element {i}: {val} vs {target}",
                    x.shape()
                );
            }
            Ok(())
        };
        let n = Variable::new("length", 1, 9);
        let jit = DynamicJit::capture([spec([2.into(), 2.into(), n.dim(), 4.into()])], |[x]| {
            [
                x.scaled_dot_product_attention(&x, &x),
                x.mean(&[2], false),
                x.var(&[2], false, 0),
                x.argmax(Some(2), false),
            ]
        })?;
        let x = data(&[2, 2, 9, 4]);
        for width in [1, 3, 9] {
            let input = x
                .shrink(&[(0, 2), (0, 2), (0, width), (0, 4)])
                .materialize()?;
            for y in jit.run([&input])? {
                check(&y)?;
            }
        }
        let w = Variable::new("width", 11, 100);
        let conv = DynamicJit::capture(
            [
                spec([1.into(), 2.into(), w.dim()]),
                spec([3.into(), 2.into(), 12.into()]),
            ],
            |[x, w]| {
                [x.conv(
                    &w,
                    rustygrad::Conv1dOptions {
                        stride: [6],
                        padding: [3],
                        ..Default::default()
                    },
                )]
            },
        )?;
        assert_eq!(conv.kernel_count(), 1);
        let x = data(&[1, 2, 100]);
        let weights = data(&[3, 2, 12]);
        for width in [11, 79, 100] {
            let [y] = conv.run([&x.shrink(&[(0, 1), (0, 2), (0, width)]), &weights])?;
            assert_eq!(y.shape(), [1, 3, (width - 6) / 6 + 1]);
            check(&y)?;
        }
        assert_eq!(expect.next(), None);
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn bitcasts_views_and_foreign_input_guards() -> Result<()> {
        let n = Variable::new("n", 1, 8);
        let s = spec([2.into(), n.dim()]);
        let mut foreign = None;
        let jit = DynamicJit::capture([s.clone()], |[x]| {
            foreign = Some(x.clone());
            [
                x.bitcast(DType::U64),
                x.bitcast(DType::U8),
                x.flip(&[1]).bitcast(DType::U8).cast(DType::U32),
            ]
        })?;
        assert!(DynamicJit::capture([s], |_| [foreign.unwrap()]).is_err());
        for width in [2, 4, 7, 8] {
            let x = data(&[2, width]);
            let out = jit.run([&x]);
            if width == 7 {
                assert!(out.is_err());
                continue;
            }
            let [up, down, cast] = out?;
            assert_eq!(up.to_bytes()?, x.to_bytes()?);
            assert_eq!(up.shape(), [2, width / 2]);
            assert_eq!(down.shape(), [2, width * 4]);
            assert_eq!(down.to_bytes()?, x.to_bytes()?);
            assert_eq!(
                cast.to_bytes()?,
                x.flip(&[1])
                    .bitcast(DType::U8)
                    .cast(DType::U32)
                    .to_bytes()?
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn symbolic_backward_and_overlapping_windows() -> Result<()> {
        let n = Variable::new("width", 3, 12);
        let jit = DynamicJit::capture(
            [spec([2.into(), n.dim()]), spec([n.dim(), 3.into()])],
            |[x, y]| {
                let p = x.matmul(&y);
                let loss = p.binary(&p, Binary::Mul).mean(&[0, 1], false);
                let [dx, dy] = loss.gradient([&x, &y]);
                let w = x
                    .flip(&[1])
                    .pad(&[(0.into(), 0.into()), (1.into(), 2.into())])
                    .unfold(1, 3, 2, 2);
                let [dw] = w
                    .binary(&w, Binary::Mul)
                    .sum(&[0, 1, 2], false)
                    .gradient([&x]);
                [loss, dx, dy, dw]
            },
        )?;
        for width in [3, 4, 7, 12] {
            let x = data(&[2, width]).to(Device::Cpu);
            let y = data(&[width, 3]).to(Device::Cpu);
            let [loss, dx, dy, dw] = jit.run([&x.to(GPU), &y.to(GPU)])?;
            let reference = x.matmul(&y).square().mean();
            let [a, b] = reference.gradient([&x, &y]);
            let [c] = x
                .flip(&[1])
                .pad(&[(0, 0), (1, 2)])
                .unfold(1, 3, 2, 2)
                .square()
                .sum()
                .gradient([&x]);
            for (actual, expected) in [(loss, reference), (dx, a), (dy, b), (dw, c)] {
                compare(&actual, &expected)?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn dynamic_storage_and_prebound_replay() -> Result<()> {
        let n = Variable::new("n", 1, 64);
        let jit = DynamicJit::capture([spec([n.dim()])], |[x]| {
            let one = S::constant(Scalar::Int(1), DType::F32);
            let y = (0..4).fold(x.clone(), |y, _| y.binary(&one, Binary::Add).contiguous());
            [x, y]
        })?;
        for width in [1, 15, 64] {
            let x = data(&[width]);
            let compiled = jit.bind([&x], &Bindings::default())?;
            let disabled = std::env::var("NO_MEMORY_PLANNER").as_deref() == Ok("1");
            assert_eq!(compiled.planned_reuses(), if disabled { 0 } else { 2 });
            let first = Tensor::run(&compiled, &[&x])?;
            let second = Tensor::run(&compiled, &[&first[1]])?;
            compare(&second[1], &(&x + 8.))?;
            compare(&first[0], &x)?;
            assert!(Tensor::run(&compiled, &[&data(&[width + 1])]).is_err());
        }
        Ok(())
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "requires a GPU"]
fn symbolic_writeback_rebinds_offsets_and_storage() -> Result<()> {
    let offset = Variable::new("offset", 0, 8);
    let n = Variable::new("n", 2, 10);
    let spec = InputSpec::new([n.dim()], DType::F32, GPU);
    let mut jit = SymbolicJit::new([spec], |[x], b| {
        let mut part = x.shrink_symbolic(&[(offset.dim(), offset.dim() + 2)], b)?;
        part.try_assign(&(&part + 1.))?;
        Ok([])
    });
    let a = Tensor::zeros([8]).to(GPU).materialize()?;
    for i in [1, 5, 1] {
        jit.run_with([&a], &Bindings::new([offset.bind(i)?])?)?;
    }
    assert_eq!(a.to_vec()?, [0., 2., 2., 0., 0., 1., 1., 0.]);
    let b = Tensor::ones([8]).to(GPU).materialize()?;
    jit.run_with([&b], &Bindings::new([offset.bind(1)?])?)?;
    assert_eq!(b.to_vec()?, [1., 2., 2., 1., 1., 1., 1., 1.]);
    assert!(
        jit.run_with([&b], &Bindings::new([offset.bind(7)?])?)
            .is_err()
    );
    assert_eq!(jit.specializations(), 2);
    Ok(())
}

#[cfg(feature = "cuda")]
const GPU: Device = Device::Cuda;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
const GPU: Device = Device::Rocm;
