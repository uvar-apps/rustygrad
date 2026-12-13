use rustygrad::{
    Device, Result, Tensor,
    nn::{
        onnx::OnnxRunner,
        state::{StateDict, safe_load},
    },
};
use std::process::Command;

#[test]
fn invalid_model() -> Result<()> {
    for bytes in [&[][..], &[0xff, 7], &[58, 5, 0]] {
        assert!(OnnxRunner::from_bytes(bytes, Device::Cpu).is_err());
    }
    assert!(OnnxRunner::from_tensor(&Tensor::ones([1]), Device::Cpu).is_err());
    Ok(())
}

#[test]
#[ignore = "uses Python onnx and tinygrad reference evaluators"]
fn python_onnx() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let result = Command::new("python")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .args(["-m", "rust.tests.onnx_reference"])
        .arg(dir.path())
        .env("DEV", "CPU")
        .env("DEBUG", "0")
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    for name in [
        "vision",
        "layout",
        "control",
        "quantized",
        "index",
        "attention",
        "grid",
        "channel",
        "loss",
        "rotary",
        "batch_training",
        "dropout",
    ] {
        let path = dir.path().join(format!("{name}.onnx"));
        let mut state = safe_load(dir.path().join(format!("{name}.safetensors")))?;
        let inputs = StateDict::from([("x".into(), state.remove("x").unwrap().to(Device::Cpu))]);
        assert!(OnnxRunner::from_bytes(&std::fs::read(&path)?, Device::Cpu).is_err());
        for device in [
            Device::Cpu,
            #[cfg(feature = "cuda")]
            Device::Cuda,
            #[cfg(feature = "rocm")]
            Device::Rocm,
            #[cfg(feature = "opencl")]
            Device::Cl,
            #[cfg(feature = "webgpu")]
            Device::WebGpu,
        ] {
            let model = OnnxRunner::new(&path, device)?;
            assert!(matches!(model.opset, 18 | 20 | 23));
            assert_eq!(model.input_names().collect::<Vec<_>>(), ["x"]);
            assert!(model.run(&StateDict::new()).is_err());
            assert!(
                model
                    .run(&StateDict::from([("x".into(), Tensor::zeros([2, 4, 1]))]))
                    .is_err()
            );
            let output = model.run(&inputs)?;
            assert_eq!(output.len(), state.len());
            for (k, reference) in &state {
                let y = &output[k];
                assert_eq!(reference.shape(), y.shape(), "{name} {k}");
                assert_eq!(reference.dtype(), y.dtype(), "{name} {k}");
                for (i, (a, b)) in reference.to_vec()?.into_iter().zip(y.to_vec()?).enumerate() {
                    assert!(
                        (a - b).abs() <= 3e-5 * (1. + a.abs()),
                        "{device:?} {name} {k}[{i}]: {a} vs {b}"
                    );
                }
            }
            if name == "vision" {
                let one = StateDict::from([("x".into(), inputs["x"].narrow(0, 0, 1))]);
                let rerun = model.run(&one)?;
                assert_eq!(rerun["probabilities"].shape(), [1, 5]);
                assert_eq!(
                    rerun["choice"].to_bytes()?,
                    output["choice"].narrow(0, 0, 1).to_bytes()?
                );
            }
        }
    }
    Ok(())
}
