//! Time a compiled square half-precision product with float32 accumulation.
use rustygrad::{DType, Device, Generator, Result, TinyJit, profile};
fn main() -> Result<()> {
    let device = Device::from_env()?;
    let mut args = std::env::args().skip(1);
    let n = args
        .next()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(64usize);
    let reps = args
        .next()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(5usize);
    if n == 0 || reps == 0 {
        return Err("use positive matrix dimensions and repetitions".into());
    }
    let mut rng = Generator::new(42);
    let x = rng
        .uniform([n, n], -1., 1.)
        .half()
        .to(device)
        .materialize()?;
    let y = rng
        .uniform([n, n], -1., 1.)
        .half()
        .to(device)
        .materialize()?;
    let jit = TinyJit::capture([&x, &y], |[a, b]| Ok([a.matmul_dtype(&b, DType::F32)]))?;
    let [warmup] = jit.run([&x, &y])?;
    let first = warmup.narrow(0, 0, 1).narrow(1, 0, 1).item()?;
    let a = x.narrow(0, 0, 1).to_vec()?;
    let b = y.narrow(1, 0, 1).to_vec()?;
    let reference = a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    assert!((first - reference).abs() < 0.002 * (n as f32).sqrt());
    let (_, p) = profile::capture(|| {
        for i in 0..reps {
            profile::marker(format!("matmul {i}"));
            jit.run([&x, &y])?;
        }
        Ok(())
    })?;
    let mut times = p
        .events
        .iter()
        .map(|e| e.duration.as_secs_f64())
        .collect::<Vec<_>>();
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    println!(
        "{device:?} {} {n}x{n}, {reps} runs, median {:.2} us, {:.2} GFLOPS",
        p.events[0].name,
        median * 1e6,
        2. * (n as f64).powi(3) / median * 1e-9
    );
    if let Some(path) = args.next() {
        std::fs::write(format!("{path}.json"), serde_json::to_vec(&p.trace_json())?)?;
        std::fs::write(format!("{path}.bin"), p.tinygrad_timeline()?)?;
    }
    Ok(())
}
