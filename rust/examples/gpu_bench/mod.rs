//! Rust half of the paired replay benchmark. Run via python -m rust.bench.
use super::DEVICE;
use rustygrad::{DType, Result, Tensor, TinyJit};
use std::{path::Path, time::Instant};

fn measure<const N: usize>(
    args: [&Tensor; N],
    f: impl FnOnce([Tensor; N]) -> Tensor,
    samples: usize,
    repeats: usize,
    dest: &Path,
) -> Result<()> {
    let jit = TinyJit::capture(args, |inputs| Ok([f(inputs)]))?;
    replay(|_| jit.run(args), samples, repeats, 1, dest)
}

fn replay(
    mut run: impl FnMut(usize) -> Result<[Tensor; 1]>,
    samples: usize,
    repeats: usize,
    variants: usize,
    dest: &Path,
) -> Result<()> {
    let mut out = run(0)?;
    for i in 1..10 {
        out = run(i)?;
    }
    DEVICE.synchronize()?;
    if std::env::var_os("BENCH_PROFILE").is_some() {
        let (_, profile) = rustygrad::profile::capture(|| run(0))?;
        for event in profile.events {
            eprintln!(
                "{} {} bytes {:.2} us",
                event.name,
                event.output_bytes,
                event.duration.as_secs_f64() * 1e6
            );
        }
    }
    let mut times = Vec::new();
    for sample in 0..samples {
        let start = Instant::now();
        for i in 0..repeats {
            out = run(10 + sample * repeats + i)?;
        }
        DEVICE.synchronize()?;
        times.push(start.elapsed().as_secs_f64() * 1e6 / repeats as f64);
    }
    if variants == 1 {
        out[0].write_npy::<f32>(dest)?;
    } else {
        let results = (0..variants)
            .map(|i| run(i).map(|[t]| t))
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&results.iter().collect::<Vec<_>>(), 0).write_npy::<f32>(dest)?;
    }
    println!("{}", serde_json::to_string(&times)?);
    Ok(())
}

pub fn run() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let [_, name, dir, samples, repeats] = args.as_slice() else {
        return Err("run python -m rust.bench from the repository root".into());
    };
    let (samples, repeats) = (samples.parse()?, repeats.parse()?);
    let dir = Path::new(dir);
    let dest = dir.join("result.npy");
    let load = |i| -> Result<Tensor> {
        let x = Tensor::read_npy::<f32>(dir.join(format!("{i}.npy")))?.to(DEVICE);
        if name.starts_with("half") {
            x.half()
        } else {
            x
        }
        .materialize()
    };
    let a = load(0)?;
    if name == "symbolic" {
        use rustygrad::{Bindings, Device, InputSpec, SymbolicJit, Variable};
        let width = Variable::new("width", 1, 4096);
        let spec = InputSpec::new([64.into(), 4096.into()], DType::F32, DEVICE);
        let bindings = [17, 257, 1024, 4096]
            .into_iter()
            .map(|n| Bindings::new([width.bind(n)?]))
            .collect::<Result<Vec<_>>>()?;
        if DEVICE == Device::Cpu {
            let mut jit = SymbolicJit::new([spec], |[x], b| {
                Ok([(x.narrow(1, 0, b.get(&width)?) + 1.).sum_axis(1, false)])
            });
            return replay(
                |i| jit.run_with([&a], &bindings[i % bindings.len()]),
                samples,
                repeats,
                bindings.len(),
                &dest,
            );
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            use rustygrad::{Binary, DynamicJit, Scalar, SymbolicTensor};
            let jit = DynamicJit::capture([spec], |[x]| {
                let slice = x.shrink(&[(0.into(), 64.into()), (0.into(), width.dim())]);
                let one = SymbolicTensor::constant(Scalar::Int(1), DType::F32);
                [slice.binary(&one, Binary::Add).sum(&[1], false)]
            })?;
            return replay(
                |i| jit.run_with([&a], &bindings[i % bindings.len()]),
                samples,
                repeats,
                bindings.len(),
                &dest,
            );
        }
    }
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
