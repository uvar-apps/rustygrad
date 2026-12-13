use rustygrad::{Device, Result, Tensor, TinyJit, profile};
use std::process::Command;

#[test]
fn profile_eager_and_compiled() -> Result<()> {
    for d in [
        Device::Cpu,
        Device::Python(rustygrad::PythonTarget::Generic),
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(feature = "rocm")]
        Device::Rocm,
        #[cfg(feature = "opencl")]
        Device::Cl,
        #[cfg(feature = "webgpu")]
        Device::WebGpu,
    ] {
        let x = Tensor::from([1., 2., 3., 4.]).to(d).materialize()?;
        let jit = TinyJit::capture([&x], |[x]| Ok([x.square().sum()]))?;
        let (out, p) = profile::capture(|| {
            profile::marker("start");
            assert!(profile::capture(|| Ok(())).is_err());
            let [y] = jit.run([&x])?;
            let out = (&y + 1.).item()?;
            profile::marker("done");
            Ok(out)
        })?;
        assert_eq!(out, 31.);
        assert_eq!(p.events.len(), 2);
        assert_eq!(p.events[0].name, "reduce_sum");
        assert_eq!(p.events[1].name, "elementwise");
        assert!(
            p.events
                .iter()
                .all(|e| e.device == d && e.output_bytes == 4)
        );
        assert_eq!(p.markers.len(), 2);
        assert_eq!(p.trace_json()["traceEvents"].as_array().unwrap().len(), 4);
        d.synchronize()?;
    }
    assert!(profile::capture::<()>(|| Err("failed".into())).is_err());
    assert!(profile::capture(|| Ok(()))?.1.events.is_empty());
    Ok(())
}

#[test]
#[ignore = "round trip through the Python visualization CLI"]
fn python_profile_decoder() -> Result<()> {
    let (_, p) = profile::capture(|| {
        profile::marker("begin");
        Tensor::ones([7]).sum().item()?;
        profile::marker("end");
        Ok(())
    })?;
    let file = tempfile::NamedTempFile::new()?;
    std::fs::write(file.path(), p.tinygrad_timeline()?)?;
    let output = Command::new("python")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .args([
            "-c",
            r#"
from tinygrad.viz.cli import decode_profile
import sys
p=decode_profile(open(sys.argv[1],"rb").read())
assert [m["name"] for m in p["markers"]]==["begin","end"]
e,=p["layout"]["CPU"]["events"]
assert e["name"]=="reduce_sum" and e["fmt"]["B"]==4
assert p["markers"][0]["ts"]<=e["st"]<=p["markers"][1]["ts"]<=p["dur"]
"#,
        ])
        .arg(file.path())
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}
