//! Optional live comparison with the Python implementation in this checkout.
use std::process::Command;

use rustygrad::{
    Conv2dOptions, Device, Generator, Result, Tensor,
    nn::{Adam, BatchNorm, Linear},
};

fn compare(device: Device) -> Result<()> {
    let reference = Command::new("python")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .args(["-m", "rust.tests.reference"])
        .env(
            "DEV",
            match device {
                Device::Cpu => "CPU",
                Device::Python(_) => "PYTHON",
                #[cfg(feature = "webgpu")]
                Device::WebGpu => "CPU",
                #[cfg(feature = "opencl")]
                Device::Cl => "CL",
                #[cfg(feature = "rocm")]
                Device::Rocm | Device::RocmOn(_) => "KFD+AMD",
                _ => "CUDA",
            },
        )
        .env("DEBUG", "0")
        .output()?;
    assert!(
        reference.status.success(),
        "{}",
        String::from_utf8_lossy(&reference.stderr)
    );
    let stdout = String::from_utf8(reference.stdout)?;
    let mut lines = stdout.lines();
    let mut check = |name: &str, tensor: &Tensor| -> Result<()> {
        let mut fields = lines
            .next()
            .expect("missing reference output")
            .split_whitespace();
        assert_eq!(fields.next(), Some(name));
        let shape = fields.next().unwrap();
        let expected_shape = if shape == "-" {
            vec![]
        } else {
            shape
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect::<Vec<usize>>()
        };
        assert_eq!(tensor.shape(), expected_shape, "{name}");
        assert_eq!(tensor.device(), device);
        let data = tensor.to_vec()?;
        assert_eq!(data.len(), fields.clone().count(), "{name}");
        for (i, (actual, value)) in data.iter().zip(fields).enumerate() {
            let expected: f32 = value.parse()?;
            let tolerance = if name.starts_with("random") {
                0.
            } else {
                2e-5 * (1. + expected.abs())
            };
            assert!(
                (actual - expected).abs() <= tolerance,
                "{name}[{i}] Rust {actual}, Python {expected}"
            );
        }
        Ok(())
    };

    let bounds = Tensor::from([-3., -2.5, 0., 1.5, 2.]).to(device);
    check("lower_only", &bounds.clip(-2.5, None))?;
    check("upper_only", &bounds.clip(None, 1.5))?;
    check(
        "clip_gradient",
        &bounds.clip(-2.5, 1.5).sum().gradient([&bounds])[0],
    )?;

    let mut rng = Generator::new(42);
    check("random_even", &rng.rand([2, 3]).to(device))?;
    check("random_odd", &rng.rand([5]).to(device))?;
    let a = rng.rand([2, 1, 3, 4]).to(device);
    let b = rng.rand([1, 5, 4, 2]).to(device);
    let y = a.matmul(&b);
    check("batched_product", &y)?;
    let [da, db] = y.sin().mean().gradient([&a, &b]);
    check("da", &da)?;
    check("db", &db)?;

    let x = rng.rand([2, 4, 5, 7]).to(device);
    let w = rng.rand([4, 2, 2, 3]).to(device);
    let bias = rng.rand([4]).to(device);
    let conv = x.conv2d(
        &w,
        Some(&bias),
        Conv2dOptions {
            groups: 2,
            stride: [2, 1],
            dilation: [1, 2],
            padding: [1, 2],
        },
    );
    check("conv", &conv)?;
    let mut bn = BatchNorm::new(4, device);
    let z = bn.forward(&conv, true)?;
    check("normalized", &z)?;
    check("inference", &bn.forward(&conv, false)?)?;
    let pool = z.relu().max_pool2d([2, 3], [1, 2]);
    check("pool", &pool)?;
    check("avg", &z.avg_pool2d([2, 3], [1, 2]))?;
    let grads = pool
        .square()
        .mean()
        .gradient([&x, &w, &bias, &bn.weight, &bn.bias]);
    for (name, grad) in ["dx", "dw", "dbias", "dscale", "dshift"]
        .into_iter()
        .zip(grads)
    {
        check(name, &grad)?;
    }

    let mut rng = Generator::new(42);
    let mut hidden = Linear::new(2, 8, true, device, &mut rng);
    let mut output = Linear::new(8, 2, true, device, &mut rng);
    let mut opt = Adam::new(0.05);
    let x = Tensor::from([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]).to(device);
    for i in 0..4 {
        let logits = output.forward(&hidden.forward(&x).tanh());
        let loss = logits.sparse_categorical_crossentropy(&[0, 1, 1, 0]);
        check(&format!("loss{i}"), &loss)?;
        let grads = loss.backward();
        check(&format!("grad{i}"), grads.get(&hidden.weight).unwrap())?;
        opt.step(hidden.parameters().chain(output.parameters()), &grads)?;
        check(&format!("weight{i}"), &hidden.weight)?;
    }
    use rustygrad::{
        Attention, Reduction,
        nn::{Embedding, GroupNorm, InstanceNorm, LSTMCell, LayerNorm, LayerNorm2d, RMSNorm},
    };
    let mut rng = Generator::new(11);
    let t = rng.randn([2, 4, 3, 2]).to(device);
    check("normal", &t)?;
    check("group", &GroupNorm::new(2, 4, true, device).forward(&t))?;
    check("instance", &InstanceNorm::new(4, true, device).forward(&t))?;
    check("layer", &LayerNorm::new([3, 2], true, device).forward(&t))?;
    check("layer2d", &LayerNorm2d::new(4, true, device).forward(&t))?;
    check("rms", &RMSNorm::new(2, true, device).forward(&t))?;
    check("var", &t.var(&[0, 2], true, 1))?;
    check("logsumexp", &t.logsumexp(-1, false))?;
    check("gelu", &t.gelu())?;
    check("softplus", &t.softplus(1.))?;
    check("mish", &t.mish())?;
    check("erf", &t.erf())?;
    check("silu", &t.silu())?;
    check("normalize", &t.normalize(2., 1, 1e-12))?;
    check("selu", &t.selu())?;
    check("logcumsumexp", &t.logcumsumexp(-1))?;
    check("cumsum", &t.cumsum(1))?;
    check("topk", &t.topk(2, 1, true).0)?;
    check("flip", &t.flip(&[1, 2]))?;

    rng.manual_seed(21);
    let emb = Embedding::new(7, 5, device, &mut rng);
    let inp = emb.forward(&Tensor::from_slice(&[2i32, 3, 2, 0, 4, 2], [2, 3]).to(device));
    check("embedding", &inp)?;
    check(
        "embedding_grad",
        &inp.square().sum().gradient([&emb.weight])[0],
    )?;
    let cell = LSTMCell::new(5, 4, true, device, &mut rng);
    let (h, c) = cell.forward(&inp.select(1, 0), None);
    let (h, c) = cell.forward(&inp.select(1, 1), Some((&h, &c)));
    check("hidden", &h)?;
    check("cell", &c)?;
    check("lstm_grad", &h.sum().gradient([&cell.weight_ih])[0])?;

    rng.manual_seed(22);
    let q = rng.rand([2, 4, 3, 5]).to(device);
    let k = rng.rand([2, 2, 3, 5]).to(device);
    let v = rng.rand([2, 2, 3, 4]).to(device);
    let a = q.scaled_dot_product_attention(
        &k,
        &v,
        Attention {
            causal: true,
            enable_gqa: true,
            ..Default::default()
        },
    );
    check("attention", &a)?;
    check("dquery", &a.square().sum().gradient([&q])[0])?;
    let logits = rng.rand([3, 4]).to(device);
    let labels = Tensor::from_slice(&[0i32, 3, 1], [3]).to(device);
    check(
        "sparse",
        &logits.sparse_cross_entropy(&labels, 1, 0.1, Reduction::Mean),
    )?;
    check(
        "nll",
        &logits
            .log_softmax(-1)
            .nll_loss(&labels, None, None, Reduction::Mean),
    )?;
    check(
        "bce",
        &logits.binary_crossentropy_logits(&logits, None, Reduction::Mean),
    )?;
    rng.manual_seed(19);
    let x = rng.rand([2, 4, 3, 5]).to(device);
    let w = rng.rand([4, 3, 2, 3]).to(device);
    let deconv = x.conv_transpose2d(
        &w,
        None,
        Conv2dOptions {
            groups: 2,
            stride: [2, 2],
            padding: [1, 2],
            dilation: [1, 2],
        },
        [1, 0],
    );
    check("deconv", &deconv)?;
    check("deconv_grad", &deconv.sum().gradient([&x])[0])?;
    check(
        "interpolate",
        &x.interpolate(&[5, 3], rustygrad::Interpolation::Linear, false),
    )?;
    check(
        "nearest_exact",
        &x.interpolate(&[4, 7], rustygrad::Interpolation::NearestExact, false),
    )?;
    let (pool, ids) = x.max_pool2d_with_indices([2, 2], [1, 2]);
    check("pool_ids", &ids)?;
    check("unpool", &pool.max_unpool2d(&ids, [3, 5]))?;
    use rustygrad::nn::{AdamW, LAMB, LARS, Muon, Optimizer, Sgd};
    let mut sgd = Sgd::new(0.03);
    sgd.rule.momentum = 0.6;
    sgd.rule.nesterov = true;
    sgd.rule.weight_decay = 0.04;
    let optimizers: [(&str, Box<dyn Optimizer>); 5] = [
        ("momentum", Box::new(sgd)),
        ("lars", Box::new(LARS::new(0.03))),
        ("muon", Box::new(Muon::new(0.03))),
        ("adamw", Box::new(AdamW::new(0.03))),
        ("lamb", Box::new(LAMB::new(0.03))),
    ];
    for (name, mut opt) in optimizers {
        let mut p = Tensor::from([[0.7, -0.5], [0., 0.2], [1., 1.1]]).to(device);
        for _ in 0..3 {
            let grads = (p.sin() * &p).sum().backward();
            opt.update(&mut [&mut p], &grads)?;
            check(name, &p)?;
        }
    }
    assert!(lines.next().is_none());
    Ok(())
}

#[test]
#[ignore = "runs Python tinygrad from the checkout"]
fn python_cpu() -> Result<()> {
    compare(Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "runs Python tinygrad and Rust on CUDA"]
fn python_cuda() -> Result<()> {
    compare(Device::Cuda)
}

#[cfg(feature = "opencl")]
#[test]
#[ignore = "runs Python tinygrad and Rust on OpenCL"]
fn python_opencl() -> Result<()> {
    compare(Device::Cl)
}

#[cfg(feature = "webgpu")]
#[test]
#[ignore = "compares Rust WebGPU against Python tinygrad CPU"]
fn python_webgpu() -> Result<()> {
    compare(Device::WebGpu)
}

#[test]
#[ignore = "compares the native warp interpreter with tinygrad's PYTHON backend"]
fn python_interpreter() -> Result<()> {
    compare(Device::Python(rustygrad::PythonTarget::Generic))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires Python tinygrad and CUDA"]
fn python_cuda_ptx() -> Result<()> {
    compare("CUDA:PTX".parse::<rustygrad::cuda::Target>()?.device())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires Python tinygrad, CUDA and nvcc"]
fn python_cuda_nvcc() -> Result<()> {
    compare("CUDA:NVCC".parse::<rustygrad::cuda::Target>()?.device())
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "runs Python tinygrad KFD+AMD and Rust on ROCm"]
fn python_rocm() -> Result<()> {
    compare(Device::Rocm)
}
