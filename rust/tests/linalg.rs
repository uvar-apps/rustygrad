use rustygrad::{Device, Result, Tensor};

fn devices() -> Vec<Device> {
    vec![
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
}

#[test]
fn named_axes_and_contractions() -> Result<()> {
    for dev in devices() {
        let x = Tensor::arange(48).float().reshape([2, 3, 8]).to(dev);
        let y = x.rearrange("... (h w) -> 1 w (... h)", &[("w", 4)]);
        assert_eq!(y.shape(), [1, 4, 12]);
        let z = y.rearrange("1 w (a b h) -> a b (h w)", &[("a", 2), ("b", 3)]);
        assert_eq!(x.to_vec()?, z.to_vec()?);
        let b = Tensor::arange(32).float().reshape([8, 4]).to(dev);
        let matmul = Tensor::einsum("...ij,jk", &[&x, &b]);
        assert_eq!(matmul.to_vec()?, x.matmul(&b).to_vec()?);
        let [db] = matmul.sum().gradient([&b]);
        assert_eq!(
            db.to_vec()?,
            x.sum_axes(&[0, 1], false)
                .unsqueeze(-1)
                .expand([8, 4])
                .to_vec()?
        );
        let c = Tensor::arange(27).float().reshape([3, 3, 3]).to(dev);
        assert_eq!(Tensor::einsum("iii -> i", &[&c]).to_vec()?, [0., 13., 26.]);
        assert_eq!(Tensor::einsum("ijj ->", &[&c]).item()?, 117.);
    }
    Ok(())
}

#[test]
fn assign_and_contiguous() -> Result<()> {
    for dev in devices() {
        let x = Tensor::from([1., -2., 3.]).to(dev);
        let mut y = x.empty_like();
        y.assign(&x.contiguous_backward().square().contiguous());
        let [dx] = y.sum().gradient([&x]);
        assert_eq!(dx.to_vec()?, [2., -4., 6.]);
        y.assign(&Tensor::from(3.).to(dev));
        assert_eq!(y.to_vec()?, [3.; 3]);
        let sign = Tensor::from([-0., 1., -1.]).to(dev);
        assert_eq!(x.copysign(&sign).to_vec()?, [-1., 2., -3.]);
    }
    Ok(())
}

fn near(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in a.to_vec()?.into_iter().zip(b.to_vec()?) {
        assert!(
            (x - y).abs() < 0.0001 * (1. + y.abs()),
            "{x} differs from {y}"
        );
    }
    Ok(())
}

#[test]
fn decomposition() -> Result<()> {
    for dev in devices() {
        let mut rng = rustygrad::Generator::new(23);
        for shape in [[2, 4, 3], [2, 2, 4], [2, 2, 1]] {
            let a = rng.rand(shape).to(dev);
            let (q, r) = a.qr();
            near(&q.matmul(&r), &a)?;
            let eye = Tensor::eye(shape[1]).to(dev).expand(q.shape());
            near(&q.matmul(&q.transpose(-2, -1)), &eye)?;
            let k = shape[1].min(shape[2]);
            for full in [false, true] {
                let (u, s, vt) = a.svd(full);
                assert_eq!(s.shape(), [2, k]);
                assert_eq!(u.shape(), [2, shape[1], if full { shape[1] } else { k }]);
                assert_eq!(vt.shape(), [2, if full { shape[2] } else { k }, shape[2]]);
                let reconstructed =
                    (u.narrow(-1, 0, k) * s.unsqueeze(-2)).matmul(&vt.narrow(-2, 0, k));
                near(&reconstructed, &a)?;
                for row in s.to_vec()?.chunks(k) {
                    assert!(row.windows(2).all(|w| w[0] >= w[1]));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn packed_image_products_and_gradients() -> Result<()> {
    for device in devices() {
        let mut rng = rustygrad::Generator::new(42);
        let x = rng.rand([2, 6, 4, 3]).to(device);
        let w = rng.rand([10, 3, 3, 2]).to(device);
        let b = rng.rand([10]).to(device);
        let opts = rustygrad::Conv2dOptions {
            groups: 2,
            stride: [1, 2],
            padding: [1, 1],
            ..Default::default()
        };
        let packed = x.image_conv2d(&w, Some(&b), opts);
        let ordinary = x.conv2d(&w, Some(&b), opts);
        near(&packed, &ordinary)?;
        let [dx, dw] = packed.sum().gradient([&x, &w]);
        let [rx, rw] = ordinary.sum().gradient([&x, &w]);
        near(&dx, &rx)?;
        near(&dw, &rw)?;
        let a = rng.rand([2, 1, 3, 5]).to(device);
        let b = rng.rand([1, 3, 5, 7]).to(device);
        near(&a.image_dot(&b), &a.matmul(&b))?;
        let v = rng.rand([5]).to(device);
        near(&v.image_dot(&v), &v.matmul(&v))?;
        near(&a.image_dot(&v), &a.matmul(&v))?;
    }
    Ok(())
}
