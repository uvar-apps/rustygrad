use rustygrad::{Device, Result, Tensor, llm::ggml_data_to_tensor};
use std::process::Command;

#[test]
#[ignore = "compares all quantized GGML block formats with Python tinygrad"]
fn quantized_blocks() -> Result<()> {
    let reference=Command::new("python").current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
    .env("DEV","CPU").env("DEBUG","0").args(["-c",r#"
from tinygrad.llm.gguf import ggml_data_to_tensor, _GGML_QUANT
from tinygrad import Tensor
for ty,(n,width) in _GGML_QUANT.items():
  buf = bytearray((j*151+ty*19+77)%256 for j in range(2*width))
  for i in [0,width]:
    for off in {10:[80,82],11:[108],14:[208],39:[],40:[],29:[]}.get(ty,[0,2] if ty in (3,7,12,13) else [0]):
      buf[i+off:i+off+2] = bytes([0,56])
    if ty==29:
      for k,v in enumerate([0,0,8,3]): buf[i+49+k*2] = (buf[i+49+k*2]&15) | (v<<4)
    if ty==39: buf[i]=129
  values = ggml_data_to_tensor(Tensor(bytes(buf)),n*2,ty)
  print(ty,n,buf.hex(),*values.float().reshape(-1).tolist())
"#]).output()?;
    assert!(
        reference.status.success(),
        "{}",
        String::from_utf8_lossy(&reference.stderr)
    );
    let mut count = 0;
    let devices = [
        Device::Cpu,
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(feature = "rocm")]
        Device::Rocm,
        #[cfg(feature = "opencl")]
        Device::Cl,
        #[cfg(feature = "webgpu")]
        Device::WebGpu,
    ];
    for line in String::from_utf8(reference.stdout)?.lines() {
        let mut parts = line.split_whitespace();
        let ty: u32 = parts.next().unwrap().parse()?;
        let n = parts.next().unwrap().parse::<usize>()? * 2;
        let hex = parts.next().unwrap();
        let data: Vec<_> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let expected: Vec<f32> = parts.map(|x| x.parse().unwrap()).collect();
        assert_eq!(expected.len(), n);
        for dev in devices {
            let t = Tensor::from_slice(&data, [data.len()]).to(dev);
            let y = ggml_data_to_tensor(&t, n, ty)?;
            assert_eq!(y.shape(), [n]);
            for (i, (x, &r)) in y.to_vec()?.iter().zip(&expected).enumerate() {
                assert!(
                    *x == r || (x - r).abs() <= 1e-6 * r.abs(),
                    "{dev:?} GGML {ty} at {i}: {x} vs {r}"
                );
            }
        }
        count += 1;
    }
    assert_eq!(count, 22);
    Ok(())
}

fn split(name: &str, part: u16, ty: u32, payload: &[u8]) -> Vec<u8> {
    fn string(data: &mut Vec<u8>, s: &str) {
        data.extend((s.len() as u64).to_le_bytes());
        data.extend(s.as_bytes());
    }
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(1u64.to_le_bytes());
    data.extend(3u64.to_le_bytes());
    for (key, val) in [("split.no", part), ("split.count", 2)] {
        string(&mut data, key);
        data.extend(2u32.to_le_bytes());
        data.extend(val.to_le_bytes());
    }
    string(&mut data, "tokenizer.ggml.tokens");
    data.extend(9u32.to_le_bytes());
    data.extend(8u32.to_le_bytes());
    data.extend(2u64.to_le_bytes());
    string(&mut data, "hey");
    string(&mut data, " there");
    string(&mut data, name);
    data.extend(2u32.to_le_bytes());
    data.extend(64u64.to_le_bytes());
    data.extend(2u64.to_le_bytes());
    data.extend(ty.to_le_bytes());
    data.extend(32u64.to_le_bytes());
    data.resize(data.len().next_multiple_of(32) + 32, 0);
    data.extend(payload);
    data
}

#[test]
fn split_files_and_sharded_weights() -> Result<()> {
    use rustygrad::llm::gguf::{gguf_load, gguf_parse, gguf_shard};
    use std::collections::BTreeMap;
    let dir = tempfile::tempdir()?;
    let a = dir.path().join("net-00001-of-00002.gguf");
    let b = dir.path().join("net-00002-of-00002.gguf");
    let x = Tensor::arange(128).float().reshape([2, 64]);
    let mut raw = vec![];
    for i in 0..4 {
        raw.extend([0, 60]);
        raw.extend([i + 1; 32]);
    }
    std::fs::write(&a, split("w", 0, 0, &x.to_bytes()?))?;
    std::fs::write(&b, split("q", 1, 8, &raw))?;
    assert!(gguf_parse(&b).is_err());
    let (meta, entries) = gguf_parse(&a)?;
    assert_eq!(meta["tokenizer.ggml.tokens"][1], " there");
    assert_eq!(entries["w"].data.device(), Device::Disk);
    assert_eq!(entries["q"].data.numel(), 136);
    let (_, state) = gguf_load(&a, Device::Cpu)?;
    assert_eq!(state["w"].to_bytes()?, x.to_bytes()?);
    let q: Vec<f32> = (0..128).map(|i| (1 + i / 32) as f32).collect();
    assert_eq!(state["q"].to_vec()?, q);
    let group = [
        Device::Cpu,
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(all(feature = "rocm", not(feature = "cuda")))]
        Device::Rocm,
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        Device::Cpu,
    ];
    for axis in [0, 1] {
        let axes = BTreeMap::from([("w".to_owned(), axis), ("q".to_owned(), axis)]);
        let tensors = gguf_shard(&entries, &group, &axes, &BTreeMap::new())?;
        assert_eq!(tensors["q"].shard_axis(), Some(axis));
        assert_eq!(tensors["q"].to_vec()?, q);
        assert_eq!(tensors["w"].to_bytes()?, x.to_bytes()?);
    }
    std::fs::write(&b, split("q", 1, 8, &raw[..134]))?;
    assert!(gguf_parse(&a).is_err());
    Ok(())
}
