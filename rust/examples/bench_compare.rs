//! Rust half of the paired CUDA replay benchmark. Run via python -m rust.bench.
use rustygrad::{DType, Device, Result, Tensor, TinyJit};
use std::{path::Path, time::Instant};

fn measure<const N: usize>(
    args: [&Tensor; N],
    f: impl FnOnce([Tensor; N]) -> Tensor,
    samples: usize,
    repeats: usize,
    dest: &Path,
) -> Result<()> {
    let jit = TinyJit::capture(args, |inputs| Ok([f(inputs)]))?;
    let mut out = jit.run(args)?;
    for _ in 1..10 {
        out = jit.run(args)?;
    }
    Device::Cuda.synchronize()?;
    let mut times = Vec::new();
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..repeats {
            out = jit.run(args)?;
        }
        Device::Cuda.synchronize()?;
        times.push(start.elapsed().as_secs_f64() * 1e6 / repeats as f64);
    }
    out[0].write_npy::<f32>(dest)?;
    println!("{}", serde_json::to_string(&times)?);
    Ok(())
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let [_, name, dir, samples, repeats] = args.as_slice() else {
        return Err("run python -m rust.bench from the repository root".into());
    };
    let (samples, repeats) = (samples.parse()?, repeats.parse()?);
    let dir = Path::new(dir);
    let dest = dir.join("result.npy");
    let load = |i| -> Result<Tensor> {
        let x = Tensor::read_npy::<f32>(dir.join(format!("{i}.npy")))?.to(Device::Cuda);
        if name.starts_with("half") {
            x.half()
        } else {
            x
        }
        .materialize()
    };
    let a = load(0)?;
    if !dir.join("1.npy").exists() {
        return measure(
            [&a],
            |[x]| match name.as_str() {
                "sum" => x.sum(),
                "rows" => x.sum_axis(-1, false),
                "softmax" => x.softmax(-1),
                _ => panic!("unknown unary benchmark"),
            },
            samples,
            repeats,
            &dest,
        );
    }
    let b = load(1)?;
    if name == "classifier" {
        let (c, d) = (load(2)?, load(3)?);
        return measure(
            [&a, &b, &c, &d],
            |[x, w, v, h]| {
                let layer = |input: Tensor, weight: Tensor| {
                    input
                        .conv2d(&weight, None, Default::default())
                        .relu()
                        .max_pool2d([2, 2], [2, 2])
                };
                layer(layer(x, w), v).flatten(1).matmul(&h).softmax(-1)
            },
            samples,
            repeats,
            &dest,
        );
    }
    measure(
        [&a, &b],
        |[x, y]| match name.as_str() {
            "affine" => (x * 1.5 + y).relu(),
            "half" | "float" => x.matmul_dtype(&y, DType::F32),
            "half_t" => x.matmul_dtype(&y.t(), DType::F32),
            "weight_grad" => x.matmul(&y).relu().square().mean().gradient([&y])[0].clone(),
            "conv" => x.conv2d(&y, None, Default::default()).relu(),
            _ => panic!("unknown binary benchmark"),
        },
        samples,
        repeats,
        &dest,
    )
}
