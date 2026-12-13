#![cfg(feature = "hevc")]
use rustygrad::{
    Device, Result, Tensor, TinyJit,
    hevc::{HevcDecoder, access_units},
};
use std::process::Command;

#[test]
#[ignore = "uses FFmpeg with x265 and optionally NVIDIA HEVC decoding"]
fn decode_reordered_frames() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("reordered.hevc");
    let status = Command::new("ffmpeg")
        .args([
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=5",
            "-frames:v",
            "5",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error:pools=1:frame-threads=1:bframes=2",
        ])
        .arg(&path)
        .status()?;
    assert!(status.success());
    let decoded = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-i"])
        .arg(&path)
        .args(["-pix_fmt", "nv12", "-f", "rawvideo", "-"])
        .output()?;
    assert!(decoded.status.success());
    let bytes = std::fs::read(path)?;
    let units = access_units(&bytes);
    assert_eq!(units.len(), 5);
    let devices = [
        Device::Cpu,
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(feature = "rocm")]
        Device::Rocm,
    ];
    for device in devices {
        let mut decoder = HevcDecoder::new(device)?;
        let mut frames = vec![];
        for &unit in &units {
            frames.extend(decoder.push(&Tensor::from_slice(unit, [unit.len()]))?);
        }
        frames.extend(decoder.finish()?);
        assert_eq!(frames.len(), 5);
        let len = 320 * 360;
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(frame.device(), device);
            assert!(
                frame.to_bytes()? == decoded.stdout[i * len..(i + 1) * len],
                "incorrect frame {i} on {device:?}"
            );
        }
        let data = Tensor::from_slice(&bytes, [bytes.len()]).to(device);
        let jit = TinyJit::capture([&data], |[data]| {
            Ok([data.decode_hevc_frame(3, [360, 384])])
        })?;
        let [frame] = jit.run([&data])?;
        assert!(frame.narrow(1, 0, 320).to_bytes()? == decoded.stdout[3 * len..4 * len]);
    }
    Ok(())
}
