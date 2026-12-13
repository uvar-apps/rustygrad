use rustygrad::{Device, Result, Tensor};

fn check_graph(device: Device) -> Result<()> {
    let x = Tensor::eye(3).to(device);
    let y = Tensor::from([[2., 0., -2.]]).to(device);
    let dot = y.matmul(&x);
    let z = dot.sum();
    let [dx, dy] = z.gradient([&x, &y]);
    assert!(!dot.is_realized());
    assert!(!z.is_realized());
    assert_eq!(z.item()?, 0.);
    assert!(z.is_realized());
    assert_eq!(dx.to_vec()?, [2., 2., 2., 0., 0., 0., -2., -2., -2.]);
    assert_eq!(dy.to_vec()?, [1., 1., 1.]);
    Ok(())
}

#[test]
fn readme_cpu() -> Result<()> {
    check_graph(Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn readme_cuda() -> Result<()> {
    check_graph(Device::Cuda)
}

fn check_conv(device: Device) -> Result<()> {
    let x = Tensor::arange(9).float().reshape([1, 1, 3, 3]).to(device);
    let w = Tensor::ones([1, 1, 2, 2]).to(device);
    let y = x.conv2d(&w, None, Default::default());
    let [dx, dw] = y.sum().gradient([&x, &w]);
    assert_eq!(y.to_vec()?, [8., 12., 20., 24.]);
    assert_eq!(dx.to_vec()?, [1., 2., 1., 2., 4., 2., 1., 2., 1.]);
    assert_eq!(dw.to_vec()?, [8., 12., 20., 24.]);
    let pooled = x.max_pool2d([2, 2], [1, 1]);
    assert_eq!(pooled.to_vec()?, [4., 5., 7., 8.]);
    assert_eq!(
        pooled.sum().gradient([&x])[0].to_vec()?,
        [0., 0., 0., 0., 1., 1., 0., 1., 1.]
    );
    Ok(())
}

#[test]
fn convolution_cpu() -> Result<()> {
    check_conv(Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn convolution_cuda() -> Result<()> {
    check_conv(Device::Cuda)
}

fn devices() -> impl Iterator<Item = Device> {
    [
        Device::Cpu,
        Device::Python(rustygrad::PythonTarget::Generic),
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(feature = "rocm")]
        Device::Rocm,
        #[cfg(feature = "cuda")]
        "CUDA:PTX"
            .parse::<rustygrad::cuda::Target>()
            .unwrap()
            .device(),
        #[cfg(feature = "opencl")]
        Device::Cl,
        #[cfg(feature = "webgpu")]
        Device::WebGpu,
    ]
    .into_iter()
}

fn close(t: &Tensor, expected: &[f32]) -> Result<()> {
    let data = t.to_vec()?;
    assert_eq!(data.len(), expected.len());
    for (x, y) in data.iter().zip(expected) {
        assert!((x - y).abs() <= 2e-5 * (1. + y.abs()), "{x} != {y}");
    }
    Ok(())
}

#[test]
fn reductions_and_ties() -> Result<()> {
    for device in devices() {
        let t = Tensor::from([[0., 2., 2.], [0., 0., 3.], [-1., 2., -1.]]).to(device);
        let prod = t.prod_axis(1, false);
        assert_eq!(prod.to_vec()?, [0., 0., 2.]);
        assert_eq!(
            prod.sum().gradient([&t])[0].to_vec()?,
            [4., 0., 0., 0., 0., 0., -2., 1., -2.]
        );
        let max = t.max_axis(-1, true);
        assert_eq!(max.shape(), [3, 1]);
        assert_eq!(
            max.sum().gradient([&t])[0].to_vec()?,
            [0., 0.5, 0.5, 0., 0., 1., 0., 1., 0.]
        );
        let dx = t.relu().sum().gradient([&t]);
        assert_eq!(dx[0].to_vec()?, [0., 1., 1., 0., 0., 1., 0., 1., 0.]);
        let tie = t.maximum(&t.detach()).sum().gradient([&t]);
        assert_eq!(tie[0].to_vec()?, [0.5; 9]);
    }
    Ok(())
}

#[test]
fn empty_axes_and_padding() -> Result<()> {
    for device in devices() {
        let scalar = Tensor::from(3.).to(device);
        assert!(scalar.sum_axis(0, true).shape().is_empty());
        assert_eq!(scalar.max_axis(-1, false).item()?, 3.);
        let x = Tensor::from_vec(vec![], [2, 0]).to(device);
        assert!(x.to_vec()?.is_empty());
        assert_eq!(x.sum().item()?, 0.);
        assert!(x.mean().item()?.is_nan());
        assert_eq!(x.prod().item()?, 1.);
        assert_eq!(x.max().item()?, f32::NEG_INFINITY);
        assert_eq!(x.pad(&[(0, 0), (1, 1)]).to_vec()?, [0.; 4]);
        let y = x.matmul(&x.t());
        assert_eq!(y.shape(), [2, 2]);
        assert_eq!(y.to_vec()?, [0.; 4]);
        let z = x + Tensor::ones([2, 1]).to(device);
        assert_eq!(z.shape(), [2, 0]);
        assert!(z.to_vec()?.is_empty());
    }
    Ok(())
}

#[test]
fn vector_products_and_fusion() -> Result<()> {
    for device in devices() {
        let x = Tensor::from([2., 3.]).to(device);
        let w = Tensor::arange(12).reshape([2, 2, 3]).to(device);
        assert_eq!(x.matmul(&x).item()?, 13.);
        assert_eq!(x.matmul(&w).to_vec()?, [9., 14., 19., 39., 44., 49.]);
        assert_eq!(
            w.transpose(-2, -1).matmul(&x).to_vec()?,
            [9., 14., 19., 39., 44., 49.]
        );
        let lhs = x.reshape([2, 1]);
        let rhs = x.reshape([1, 2]);
        let product = lhs * rhs;
        let total = product.sum();
        assert_eq!(total.item()?, 25.);
        assert!(!product.is_realized());
        assert_eq!(total.gradient([&x])[0].to_vec()?, [10., 10.]);
    }
    Ok(())
}

#[test]
fn parallel_reductions_preserve_tail() -> Result<()> {
    for device in devices() {
        let a = Tensor::arange(3 * 513).float().reshape([3, 513]).to(device);
        assert_eq!(
            a.sum_axis(1, false).to_vec()?,
            [256. * 513., 769. * 513., 1282. * 513.]
        );
        assert_eq!(a.max_axis(-1, false).to_vec()?, [512., 1025., 1538.]);
        assert_eq!(
            a.max_axis(-1, false).sum().gradient([&a])[0].sum().item()?,
            3.
        );
    }
    Ok(())
}

#[test]
fn gradients_through_views_copies_and_masks() -> Result<()> {
    for device in devices() {
        let source = Tensor::from([[1., 2., 3.], [4., 5., 6.]]);
        let x = source.to(device);
        let y = x.t().shrink(&[(1, 3), (0, 2)]).log().pad(&[(2, 1), (1, 0)]);
        assert_eq!(y.shape(), [5, 3]);
        close(
            &y,
            &[
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                2f32.ln(),
                5f32.ln(),
                0.,
                3f32.ln(),
                6f32.ln(),
                0.,
                0.,
                0.,
            ],
        )?;
        let [dx] = y.sum().gradient([&source]);
        assert_eq!(dx.device(), Device::Cpu);
        close(&dx, &[0., 0.5, 1. / 3., 0., 0.2, 1. / 6.])?;
        let logits = Tensor::from([10000., 10000., -10000.]).to(device);
        close(&logits.softmax(-1), &[0.5, 0.5, 0.])?;
    }
    Ok(())
}

#[test]
fn shared_nodes_seed_and_higher_derivatives() -> Result<()> {
    for device in devices() {
        let x = Tensor::from([1., 2., 3.]).to(device);
        let unused = Tensor::ones([2]).to(device);
        let t = x.square();
        let y = &t * &x + &t + x.detach();
        let seed = Tensor::from([1., 2., -1.]).to(device);
        let grads = y.backward_with(&seed);
        assert_eq!(grads.get(&x).unwrap().to_vec()?, [5., 32., -33.]);
        let [dx, zero] = y.sum().gradient([&x, &unused]);
        assert_eq!(zero.to_vec()?, [0., 0.]);
        assert_eq!(dx.sum().gradient([&x])[0].to_vec()?, [8., 14., 20.]);
        let leaf = y.materialize()?;
        assert_eq!(leaf.sum().gradient([&x])[0].to_vec()?, [0.; 3]);
    }
    Ok(())
}

#[test]
fn analytic_gradients_match_finite_differences() -> Result<()> {
    fn f(x: &Tensor) -> Tensor {
        (x.log() + x.sin() * x.sqrt() + x.exp().reciprocal()).mean()
    }
    let point = [0.4, 0.7, 1.1, 2.3];
    let expected = (0..4)
        .map(|i| {
            let (mut a, mut b) = (point, point);
            a[i] += 0.01;
            b[i] -= 0.01;
            Ok((f(&Tensor::from(a)).item()? - f(&Tensor::from(b)).item()?) / 0.02)
        })
        .collect::<Result<Vec<_>>>()?;
    for device in devices() {
        let x = Tensor::from(point).to(device);
        let grad = f(&x).gradient([&x])[0].to_vec()?;
        for (a, b) in grad.iter().zip(&expected) {
            assert!((a - b).abs() < 2e-4, "{a} != {b}");
        }
    }
    Ok(())
}

#[test]
fn sgd_replaces_parameters_and_rejects_stale_gradients() -> Result<()> {
    use rustygrad::nn::Sgd;
    for device in devices() {
        let mut w = Tensor::from([1., 2.]).to(device);
        let mut b = Tensor::from(0.).to(device);
        let grads = (&w + &b).square().sum().backward();
        let mut opt = Sgd::new(0.25);
        opt.step([&mut w, &mut b], &grads)?;
        assert_eq!(w.to_vec()?, [0.5, 1.]);
        assert_eq!(b.item()?, -1.5);
        assert!(opt.step([&mut w, &mut b], &grads).is_err());
    }
    Ok(())
}

#[test]
#[should_panic(expected = "cannot broadcast")]
fn incompatible_shapes() {
    let _ = Tensor::ones([2, 2]) + Tensor::ones([3]);
}

#[test]
#[should_panic(expected = "invalid permutation")]
fn repeated_dimension() {
    let _ = Tensor::ones([2, 2]).permute([0, 0]);
}

#[test]
#[should_panic(expected = "non-scalar output")]
fn non_scalar_requires_seed() {
    Tensor::ones([1]).backward();
}

#[test]
#[should_panic(expected = "shape overflow")]
fn overflow() {
    let _ = Tensor::ones([usize::MAX, 2]);
}

#[test]
fn jit_replays_with_replaced_buffers_and_fixed_weights() -> Result<()> {
    use rustygrad::TinyJit;
    for device in devices() {
        let example = Tensor::zeros([2, 2]).to(device);
        let w = Tensor::from([1., 2.]).to(device);
        let jit = TinyJit::capture([&example], |[x]| {
            let y = x.matmul(&w);
            let [dx] = y.square().sum().gradient([&x]);
            Ok([y, dx, x.reshape([4]).to(Device::Cpu)])
        })?;
        let [first, _, _] = jit.run([&example])?;
        let [y, dx, flat] = jit.run([&Tensor::from([[1., 2.], [3., 4.]]).to(device)])?;
        assert_eq!(y.to_vec()?, [5., 11.]);
        assert_eq!(dx.to_vec()?, [10., 20., 22., 44.]);
        assert_eq!(flat.to_vec()?, [1., 2., 3., 4.]);
        assert_eq!(first.to_vec()?, [0., 0.]);
        assert!(jit.run([&Tensor::ones([1, 4]).to(device)]).is_err());
        assert!(TinyJit::capture([&example], |[x]| Ok([x.materialize()?])).is_err());
    }
    Ok(())
}

#[test]
fn grouped_conv1d_transpose_is_adjoint() -> Result<()> {
    use rustygrad::{
        Conv1dOptions, Generator,
        nn::{Conv1d, ConvTranspose1d},
    };
    for device in devices() {
        let opts = Conv1dOptions {
            groups: 2,
            stride: [2],
            dilation: [2],
            padding: [1],
        };
        let mut rng = Generator::new(13);
        let conv = Conv1d::new(4, 6, [3], opts, false, device, &mut rng);
        let mut trans = ConvTranspose1d::new(6, 4, [3], opts, false, device, &mut rng);
        trans.weight = conv.weight.clone();
        trans.output_padding = [1];
        let x = rng.rand([2, 4, 10]).to(device);
        let y = rng.rand([2, 6, 4]).to(device);
        let [dx] = (conv.forward(&x) * &y).sum().gradient([&x]);
        let transpose = trans.forward(&y);
        assert_eq!(transpose.shape(), x.shape());
        for (u, v) in dx.to_vec()?.iter().zip(transpose.to_vec()?) {
            assert!((u - v).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn grouped_and_fused_optimizers() -> Result<()> {
    use rustygrad::nn::{AdamW, OptimizerGroup, Sgd};
    for device in devices() {
        let mut w = Tensor::from([[1., 2.], [3., 4.]]).to(device);
        let mut b = Tensor::from([1., 2.]).to(device);
        let mut scale = Tensor::from(2.).to(device);
        let (mut x, mut y) = (w.clone(), b.clone());
        let mut group = OptimizerGroup::default();
        let mut grouped = AdamW::new(0.01);
        grouped.fused = true;
        group.push(2, grouped);
        group.push(1, Sgd::new(0.5));
        let mut ordinary = AdamW::new(0.01);
        for i in 1..=3 {
            let grads = ((&w + &b).square().sum() + &scale).backward();
            group.step([&mut w, &mut b, &mut scale], &grads)?;
            let plain = (&x + &y).square().sum().backward();
            ordinary.step([&mut x, &mut y], &plain)?;
            assert_eq!(w.to_vec()?, x.to_vec()?);
            assert_eq!(b.to_vec()?, y.to_vec()?);
            assert_eq!(scale.item()?, 2. - 0.5 * i as f32);
        }
    }
    Ok(())
}

#[test]
fn exported_externs_and_parameter_calls() -> Result<()> {
    for device in devices() {
        let a = Tensor::from([1., 2., 3.]).to(device).materialize()?;
        let b = Tensor::from([3., 4., 5.]).to(device).materialize()?;
        let f = a.as_param(1).square() + b.as_param(0);
        let y = f.call(&[&a, &b])?;
        let loss = y.sum();
        let [db] = loss.gradient([&b]);
        assert_eq!(db.to_vec()?, [6., 8., 10.]);
        assert!(f.call(&[&a]).is_err());
        let (plan, externs) = Tensor::linear_with_externs(&[&loss, &y, &y.reshape([1, 3])])?;
        assert_eq!(externs.len(), 2);
        assert_eq!(plan.kernel_count(), 2);
        assert_eq!(plan.inputs()[0].shape, [3]);
        let compiled = plan.compile()?;
        let linked = Tensor::link(&compiled, &[&b, &a])?;
        for _ in 0..2 {
            let result = linked.run()?;
            assert_eq!(result[0].item()?, 56.);
            assert_eq!(result[1].to_vec()?, [10., 18., 28.]);
            assert_eq!(result[2].shape(), [1, 3]);
        }
        let result = Tensor::run(&compiled, &[&a, &b])?;
        assert_eq!(result[1].to_vec()?, [4., 8., 14.]);
        assert!(Tensor::link(&compiled, &[&a, &b.int()]).is_err());
        let (fn_graph, inputs) = Tensor::export(&[&a.square().sum()])?;
        assert_eq!(inputs.len(), 1);
        let compiled = Tensor::compile(fn_graph)?;
        assert_eq!(Tensor::run(&compiled, &[&b])?[0].item()?, 50.);
    }
    Ok(())
}

#[test]
fn large_parallel_outputs_have_disjoint_ranges() -> Result<()> {
    for device in devices() {
        let t = Tensor::arange(257 * 1025).to(device);
        let result = (&t + &t).reshape([257, 1025]).sum_axis(1, false);
        let expect: Vec<i32> = (0..257).map(|i| 2 * 1025 * (1025 * i + 512)).collect();
        assert_eq!(result.to_vec_as::<i32>()?, expect);
        let flat = (&t + &t).to_vec_as::<i32>()?;
        assert!(flat.iter().enumerate().all(|(i, &v)| v == 2 * i as i32));
    }
    Ok(())
}

#[test]
fn bounded_replay_unifies_dimensions() -> Result<()> {
    use rustygrad::{DType, InputSpec, SymbolicJit, Variable};
    for dev in devices() {
        let n = Variable::new("rows", 1, 8);
        let xspec = InputSpec::new([n.dim(), 2.into()], DType::F32, dev);
        let yspec = InputSpec::new([n.dim() * 2], DType::F32, dev);
        let mut jit = SymbolicJit::new([xspec, yspec], |[x, y], bindings| {
            assert_eq!(x.max_shape(), [8, 2]);
            let yr = y.reshape_symbolic(&[n.dim(), 2.into()], bindings)?;
            assert_eq!(yr.max_numel(), 16);
            let loss = (&x * &yr).sum();
            let [dy] = loss.gradient([&y]);
            Ok([loss, dy])
        });
        for rows in [2, 3, 2, 8, 3] {
            let x = Tensor::ones([rows, 2]).to(dev);
            let y = Tensor::arange(rows * 2).float().to(dev);
            let [value, grad] = jit.run([&x, &y])?;
            assert_eq!(value.item()?, (rows * (rows * 2 - 1)) as f32);
            assert_eq!(grad.to_vec()?, vec![1.; rows * 2]);
        }
        assert_eq!(jit.specializations(), 3);
        assert!(
            jit.run([&Tensor::ones([1, 2]).to(dev), &Tensor::ones([4]).to(dev)])
                .is_err()
        );
        assert!(
            jit.run([&Tensor::ones([9, 2]).to(dev), &Tensor::ones([18]).to(dev)])
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn compiled_training_steps_match_eager_updates() -> Result<()> {
    use rustygrad::nn::{AdamW, Linear};
    for dev in devices() {
        for fused in [false, true] {
            let mut opt = AdamW::new(0.03);
            opt.fused = fused;
            let mut layer = Linear::new(3, 2, true, dev, &mut rustygrad::Generator::new(7));
            let x = Tensor::from([[0.1, 1., 2.], [-1., -0.2, 4.]]).to(dev);
            for _ in 0..2 {
                let grads = layer.forward(&x).square().mean().backward();
                opt.step(layer.parameters(), &grads)?;
            }
            let mut train = opt.capture(
                [&x],
                &[&layer.weight, layer.bias.as_ref().unwrap()],
                |[input], p| Ok(input.linear(&p[0].t(), Some(&p[1])).square().mean()),
            )?;
            assert!(train.step([&x.t()]).is_err());
            for i in 1..=4 {
                let input = &x + i as f32 * 0.2;
                let loss = layer.forward(&input).square().mean();
                let actual = train.step([&input])?;
                assert!((loss.item()? - actual.item()?).abs() < 1e-5);
                opt.step(layer.parameters(), &loss.backward())?;
                for (a, b) in layer.parameters().zip(train.parameters()) {
                    for (x, y) in a.to_vec()?.iter().zip(b.to_vec()?) {
                        assert!((x - y).abs() < 1e-5);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn jit_memory_plan() -> Result<()> {
    let disabled = std::env::var("NO_MEMORY_PLANNER").as_deref() == Ok("1");
    for device in devices() {
        let x = Tensor::from([1., 2., 3.]).to(device).materialize()?;
        let a = (&x + 1.).contiguous();
        let b = (&a + &a).contiguous();
        let c = (&b + 2.).contiguous();
        let d = (&c * 3.).contiguous();
        let (graph, inputs) = Tensor::export(&[&d, &x, &d])?;
        assert_eq!(inputs.len(), 1);
        let compiled = Tensor::compile(graph)?;
        assert_eq!(compiled.planned_reuses(), if disabled { 0 } else { 2 });
        let first = Tensor::run(&compiled, &[&x])?;
        let second = Tensor::run(&compiled, &[&first[0]])?;
        assert_eq!(first[0].to_vec()?, [18., 24., 30.]);
        assert_eq!(first[1].to_vec()?, [1., 2., 3.]);
        assert_eq!(first[2].to_vec()?, [18., 24., 30.]);
        assert_eq!(second[0].to_vec()?, [120., 156., 192.]);
        assert_eq!(second[1].to_vec()?, [18., 24., 30.]);
        assert_eq!(x.to_vec()?, [1., 2., 3.]);
    }
    Ok(())
}

#[test]
fn jit_memory_plan_protects_shared_host_storage() -> Result<()> {
    let x = Tensor::from([1., 2., 3.]);
    let a = (&x + 1.).contiguous();
    let copy = a.to(Device::Npy);
    let b = (&a * 2.).contiguous();
    let c = (&b + 1.).contiguous();
    let (graph, _) = Tensor::export(&[&copy, &c])?;
    let out = Tensor::run(&Tensor::compile(graph)?, &[&x])?;
    assert_eq!(out[0].to_vec()?, [2., 3., 4.]);
    assert_eq!(out[1].to_vec()?, [5., 7., 9.]);
    Ok(())
}

#[test]
fn strided_window_values_and_overlapping_gradients() -> Result<()> {
    for device in devices() {
        for (length, size, step, dilation) in
            [(11usize, 3, 2, 2), (8, 1, 3, 1), (7, 4, 1, 1), (7, 3, 4, 3)]
        {
            let count = (length - (size - 1) * dilation).div_ceil(step);
            let x = Tensor::arange(2 * length * 3)
                .float()
                .reshape([2, length, 3])
                .to(device);
            let y = x.unfold(1, size, step, dilation);
            let mut dx = vec![0.; x.numel()];
            let mut expected = Vec::new();
            for b in 0..2 {
                for i in 0..count {
                    for j in 0..3 {
                        for k in 0..size {
                            let idx = (b * length + i * step + k * dilation) * 3 + j;
                            expected.push(idx as f32);
                            dx[idx] += idx as f32 * 2.;
                        }
                    }
                }
            }
            let [grad] = y.square().sum().gradient([&x]);
            assert_eq!(y.to_vec()?, expected);
            assert_eq!(grad.to_vec()?, dx);
        }
    }
    Ok(())
}

#[test]
fn schedule_shares_pure_reductions_across_outputs() -> Result<()> {
    use rustygrad::TinyJit;
    for device in devices() {
        let x = Tensor::from([[1., 2.], [3., 4.]])
            .to(device)
            .materialize()?;
        let first = (&x + 1.).square().sum_axis(0, false);
        let second = (x.t().t().flatten(0).reshape([2, 2]) + 1.)
            .square()
            .sum_axis(0, false);
        let (plan, _) = Tensor::linear_with_externs(&[&first, &second])?;
        assert_eq!(plan.kernel_count(), 1);
        let result = Tensor::run(&plan.compile()?, &[&x])?;
        assert_eq!(result[0].to_vec()?, [20., 34.]);
        assert_eq!(result[1].to_vec()?, [20., 34.]);
        let jit = TinyJit::capture([&x], |[x]| {
            Ok([(&x * 0.).reciprocal(), (&x * (-0.)).reciprocal()])
        })?;
        let [pos, neg] = jit.run([&x])?;
        assert_eq!(pos.to_vec()?, [f32::INFINITY; 4]);
        assert_eq!(neg.to_vec()?, [f32::NEG_INFINITY; 4], "{device:?}");
    }
    Ok(())
}

#[test]
fn compiled_view_composition_and_integer_identities() -> Result<()> {
    for dev in devices() {
        let x = Tensor::arange(12).reshape([3, 4]).to(dev).materialize()?;
        let view = x
            .flip(&[0, 1])
            .flip(&[1, 0])
            .pad(&[(1, 2), (0, 1)])
            .pad(&[(2, 1), (1, 1)])
            .shrink(&[(3, 6), (1, 5)]);
        let simplified = &view + view.const_like(0.);
        let (plan, inputs) = Tensor::linear_with_externs(&[&simplified])?;
        assert_eq!(plan.kernel_count(), 0);
        let result = Tensor::run(&plan.compile()?, &inputs.iter().collect::<Vec<_>>())?;
        assert_eq!(result[0].to_bytes()?, x.to_bytes()?);
        let sub = x.shrink(&[(0, 2), (1, 4)]).shrink(&[(1, 2), (0, 2)]);
        let y = sub.pad(&[(0, 1), (1, 0)]).shrink(&[(0, 1), (0, 3)]);
        let (plan, inputs) = Tensor::linear_with_externs(&[&y])?;
        let out = Tensor::run(&plan.compile()?, &inputs.iter().collect::<Vec<_>>())?;
        assert_eq!(out[0].to_vec()?, [0., 5., 6.]);
    }
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn readme_rocm() -> Result<()> {
    check_graph(Device::Rocm)
}
#[cfg(feature = "rocm")]
#[test]
fn convolution_rocm() -> Result<()> {
    check_conv(Device::Rocm)
}
