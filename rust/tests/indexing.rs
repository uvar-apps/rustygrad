use rustygrad::{Device, Result, ScatterReduce, Tensor};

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

#[test]
fn movement_and_gradients() -> Result<()> {
    for d in devices() {
        let x = Tensor::arange(6).float().reshape([2, 3]).to(d);
        assert_eq!(x.flip(&[0, -1]).to_vec()?, [5., 4., 3., 2., 1., 0.]);
        assert_eq!(x.flip(&[1]).to_vec()?, [2., 1., 0., 5., 4., 3.]);
        assert_eq!(x.roll(-1, -1).to_vec()?, [1., 2., 0., 4., 5., 3.]);
        assert_eq!(
            x.repeat(&[1, 2]).to_vec()?,
            [0., 1., 2., 0., 1., 2., 3., 4., 5., 3., 4., 5.]
        );
        let y = x.repeat_interleave(2, -1);
        assert_eq!(
            y.to_vec()?,
            [0., 0., 1., 1., 2., 2., 3., 3., 4., 4., 5., 5.]
        );
        assert_eq!(y.sum().gradient([&x])[0].to_vec()?, [2.; 6]);
        let stacked = Tensor::stack(&[&x, &x.flip(&[0])], -1);
        assert_eq!(stacked.shape(), [2, 3, 2]);
        assert_eq!(
            stacked.view(&[3, -1]).to_vec()?,
            [0., 3., 1., 4., 2., 5., 3., 0., 4., 1., 5., 2.]
        );
        let y = stacked.select(-1, -1).square().sum();
        assert_eq!(y.gradient([&x])[0].to_vec()?, [0., 2., 4., 6., 8., 10.]);
        assert_eq!(x.chunk(2, 1)[1].to_vec()?, [2., 5.]);
        assert_eq!(x.unsqueeze(0).squeeze(None).shape(), [2, 3]);
        let grid = Tensor::meshgrid(&[&x.select(0, 0), &x.select(1, 0)], true);
        assert_eq!(grid[1].to_vec()?, [0., 0., 0., 3., 3., 3.]);
    }
    Ok(())
}

#[test]
fn index_gather_scatter() -> Result<()> {
    for d in devices() {
        let x = Tensor::arange(6).float().reshape([2, 3]).to(d);
        let idx = Tensor::from_slice(&[2i32, 0, 2, 2, 1, 0], [2, 3]).to(d);
        let y = x.gather(-1, &idx);
        assert_eq!(y.to_vec()?, [2., 0., 2., 5., 4., 3.]);
        assert_eq!(
            y.sum().gradient([&x])[0].to_vec()?,
            [1., 0., 2., 1., 1., 1.]
        );
        let src = &x + 2.;
        assert_eq!(x.scatter(1, &idx, &src).to_vec()?, [3., 1., 4., 7., 6., 5.]);
        for (op, row) in [
            (ScatterReduce::Sum, [3., 1., 8.]),
            (ScatterReduce::Prod, [0., 1., 16.]),
            (ScatterReduce::Mean, [1.5, 1., 8. / 3.]),
            (ScatterReduce::Max, [3., 1., 4.]),
            (ScatterReduce::Min, [0., 1., 2.]),
        ] {
            let data = x.scatter_reduce(1, &idx, &src, op, true).to_vec()?;
            assert_eq!(&data[..3], &row);
        }
        let ids = Tensor::from_slice(&[1i32, 0], [1, 2]).to(d);
        assert_eq!(x.scatter(0, &ids, &src).to_vec()?, [0., 3., 2., 2., 4., 5.]);
        assert_eq!(x.gather(0, &ids).to_vec()?, [3., 1.]);
        let m = idx.equal(&idx.ones_like());
        assert_eq!(x.masked_select(&m, None, -1.)?.to_vec()?, [4.]);
        assert_eq!(x.masked_select(&m, Some(3), -1.)?.to_vec()?, [4., -1., -1.]);
        assert_eq!(idx.nonzero()?.to_vec_as::<i32>()?, [0, 0, 0, 2, 1, 0, 1, 1]);
    }
    Ok(())
}

#[test]
fn order_and_cumulative() -> Result<()> {
    for d in devices() {
        let t = Tensor::from([[3., 1., 3., 2.], [4., 2., -1., 1.]]).to(d);
        let (vals, idx) = t.sort(-1, false);
        assert_eq!(idx.to_vec_as::<i32>()?, [1, 3, 0, 2, 2, 3, 1, 0]);
        assert_eq!(vals.to_vec()?, [1., 2., 3., 3., -1., 1., 2., 4.]);
        assert_eq!(t.topk(2, -1, true).0.to_vec()?, [3., 3., 4., 2.]);
        assert_eq!(t.argmax(Some(1), false).to_vec_as::<i32>()?, [0, 0]);
        assert_eq!(t.argmin(None, false).item_as::<i32>()?, 6);
        assert_eq!(t.cumsum(-1).to_vec()?, [3., 4., 7., 9., 4., 6., 5., 6.]);
        assert_eq!(t.cumprod(0).to_vec()?, [3., 1., 3., 2., 12., 2., -3., 2.]);
        let (v, i) = t.cummax(-1);
        assert_eq!(v.to_vec()?, [3., 3., 3., 3., 4., 4., 4., 4.]);
        assert_eq!(i.to_vec_as::<i32>()?, [0, 0, 2, 2, 0, 0, 0, 0]);
        assert_eq!(t.diagonal(1, 0, 1).to_vec()?, [1., -1.]);
        assert_eq!(t.diag(-1).to_vec()?, [4.]);
        assert_eq!(t.tril(0).to_vec()?, [3., 0., 0., 0., 4., 2., 0., 0.]);
        assert_eq!(t.triu(1).to_vec()?, [0., 1., 3., 2., 0., 0., -1., 1.]);
        assert_eq!(
            t.select(1, 0).diag(-1).to_vec()?,
            [0., 0., 0., 3., 0., 0., 0., 4., 0.]
        );
    }
    Ok(())
}
