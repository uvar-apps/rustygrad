use rustygrad::{
    DType, Device, Generator, Result, Tensor,
    nn::{BatchNorm, Linear, state::*},
};
use serde_json::json;

struct Model {
    linear: Linear,
    bn: BatchNorm,
}
rustygrad::impl_state!(Model, linear, bn);

#[test]
fn model_state() -> Result<()> {
    let devices = [
        Device::Cpu,
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(feature = "rocm")]
        Device::Rocm,
        #[cfg(feature = "opencl")]
        Device::Cl,
    ];
    for device in devices {
        let mut rng = Generator::new(11);
        let mut model = Model {
            linear: Linear::new(3, 2, true, device, &mut rng),
            bn: BatchNorm::new(2, device),
        };
        let x = rng.rand([3, 3]).to(device);
        let y = model.linear.forward(&x);
        model.bn.forward(&y, true)?;
        let mut state = get_state_dict(&mut model);
        assert_eq!(state.len(), 7);
        assert_eq!(state["bn.num_batches_tracked"].to_vec_as::<i64>()?, [1]);
        let path = tempfile::tempdir()?;
        let file = path.path().join("model.safetensors");
        safe_save(&state, &file, Some(&json!({"format":"rust"})))?;
        let (_, start, metadata) = safe_load_metadata(&file)?;
        assert_eq!(start % 8, 0);
        assert_eq!(metadata["__metadata__"]["format"], "rust");
        let restored = safe_load(&file)?;
        state.insert("linear.bias".into(), Tensor::zeros([2]));
        state.insert("linear.weight".into(), Tensor::zeros([3, 2]));
        assert!(load_state_dict(&mut model, &state, true).is_err());
        assert_eq!(model.linear.forward(&x).to_vec()?, y.to_vec()?);
        state.remove("linear.weight");
        assert!(load_state_dict(&mut model, &state, true).is_err());
        assert_eq!(load_state_dict(&mut model, &state, false)?, 6);
        assert_eq!(model.linear.bias.as_ref().unwrap().to_vec()?, [0., 0.]);
        assert_eq!(load_state_dict(&mut model, &restored, true)?, 7);
        assert_eq!(model.linear.weight.device(), device);
        assert_eq!(model.linear.forward(&x).to_vec()?, y.to_vec()?);
    }
    Ok(())
}

#[test]
fn invalid_offsets() {
    let payload = |header: &str| {
        let data = [
            &(header.len() as u64).to_le_bytes()[..],
            header.as_bytes(),
            &[4, 3],
        ]
        .concat();
        Tensor::from_slice(&data, [data.len()])
    };
    for header in [
        r#"{"a":{"data_offsets":[0,3],"shape":[3],"dtype":"U8"}}"#,
        r#"{"a":{"data_offsets":[1,2],"shape":[1],"dtype":"U8"}}"#,
        r#"{"a":{"data_offsets":[0,2],"shape":[2],"dtype":"F32"}}"#,
        r#"{"a":{"data_offsets":[0,2],"shape":[2],"dtype":"U8"},"b":{"data_offsets":[0,1],"shape":[1],"dtype":"U8"}}"#,
        r#"{"a":{"data_offsets":[0,2],"shape":[2,18446744073709551615],"dtype":"U8"}}"#,
        r#"{"a":{"data_offsets":[0,2],"shape":[2],"dtype":"bug"}}"#,
    ] {
        assert!(safe_load(&payload(header)).is_err());
    }
    assert!(safe_load(&Tensor::from_slice(&[255u8; 8], [8])).is_err());
}

#[test]
#[ignore = "uses the Python tinygrad checkout"]
fn exchange_checkpoints() -> Result<()> {
    use std::process::Command;
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("rust.safetensors");
    let copy = dir.path().join("python.safetensors");
    let mut state = StateDict::new();
    for dtype in DType::ALL {
        if matches!(dtype, DType::Fp8E4M3Fnuz | DType::Fp8E5M2Fnuz) {
            continue;
        }
        state.insert(
            format!("{dtype:?}"),
            Tensor::from([1., 2., 3., 4.]).reshape([2, 2]).cast(dtype),
        );
    }
    state.insert("empty".to_owned(), Tensor::zeros([2, 0]));
    state.insert("scalar".to_owned(), Tensor::from_slice(&[i64::MAX], []));
    safe_save(&state, &file, Some(&json!({"source":"rust"})))?;
    let status = Command::new("python").env("DEV","CPU").current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
        .args(["-c",r#"
import sys, zipfile, tarfile
from tinygrad.nn.state import safe_load, safe_save, safe_load_metadata
file, copy = sys.argv[1:]
assert safe_load_metadata(file)[2]["__metadata__"]["source"] == "rust"
t = safe_load(file)
assert t["F32"].tolist() == [[1.,2.],[3.,4.]]
assert t["scalar"].item() == 2**63 - 1
safe_save(t,copy,{"origin":"python"})
with zipfile.ZipFile(file+".zip","w",compression=zipfile.ZIP_DEFLATED) as z: z.write(file,"bundle/model")
with tarfile.open(file+".tar","w") as tar: tar.add(file,"bundle/model")
"#]).arg(&file).arg(&copy).status()?;
    assert!(status.success());
    let archives = [
        zip_extract(file.with_extension("safetensors.zip"))?,
        tar_extract(file.with_extension("safetensors.tar"))?,
    ];
    for archive in archives {
        assert_eq!(archive["bundle/model"].to_bytes()?, std::fs::read(&file)?);
    }
    let restored = safe_load(&copy)?;
    assert_eq!(
        safe_load_metadata(&copy)?.2["__metadata__"]["origin"],
        "python"
    );
    for (name, t) in state {
        assert_eq!(t.shape(), restored[&name].shape());
        assert_eq!(t.dtype(), restored[&name].dtype());
        assert_eq!(t.to_bytes()?, restored[&name].to_bytes()?);
    }
    Ok(())
}

#[test]
fn cifar_records() -> Result<()> {
    use rustygrad::nn::datasets::cifar_batches;
    let mut files = StateDict::new();
    for i in 1..=6 {
        let name = if i == 6 {
            "test_batch".to_owned()
        } else {
            format!("data_batch_{i}")
        };
        let mut data = vec![100u8 + i; 3073];
        data[0] = i;
        files.insert(
            format!("cifar-10-batches-bin/{name}.bin"),
            Tensor::from_slice(&data, [3073]),
        );
    }
    let (x, y, test, labels) = cifar_batches(&files, Device::Cpu)?;
    assert_eq!(x.shape(), [5, 3, 32, 32]);
    assert_eq!(y.to_bytes()?, [1, 2, 3, 4, 5]);
    assert_eq!(labels.to_bytes()?, [6]);
    assert_eq!(test.to_bytes()?, vec![106; 3072]);
    Ok(())
}

#[test]
#[ignore = "requires PyTorch in the active Python environment"]
fn torch_state_dicts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let status = std::process::Command::new("python")
        .args(["-c",r#"
import torch, sys, pathlib
dst = pathlib.Path(sys.argv[1])
w = torch.arange(30).reshape(5,6)
model = torch.nn.Linear(3,2)
model.weight.data.copy_(torch.arange(6).reshape(2,3))
state = model.state_dict()
state.update(long=w[1::2,::2], transpose=w.T, broadcast=w[0,1].expand(2,3), empty=w[:0], half=w.half(),
             scalar=torch.tensor(17), bfloat=w.bfloat16(), mask=w<10)
torch.save(state,dst/"zip.pt")
torch.save(state,dst/"zip5.pt",pickle_protocol=5)
torch.save(state,dst/"legacy.pt",_use_new_zipfile_serialization=False)
"#]).arg(dir.path()).status()?;
    assert!(status.success());
    for name in ["zip.pt", "zip5.pt", "legacy.pt"] {
        let state = torch_load(dir.path().join(name))?;
        assert_eq!(state["weight"].to_vec()?, [0., 1., 2., 3., 4., 5.]);
        assert_eq!(state["long"].to_vec_as::<i64>()?, [6, 8, 10, 18, 20, 22]);
        assert_eq!(state["transpose"].shape(), [6, 5]);
        assert_eq!(
            &state["transpose"].to_vec_as::<i64>()?[..5],
            &[0, 6, 12, 18, 24]
        );
        assert_eq!(state["broadcast"].to_vec_as::<i64>()?, [1; 6]);
        assert_eq!(state["empty"].shape(), [0, 6]);
        assert_eq!(state["half"].dtype(), DType::F16);
        assert_eq!(state["bfloat"].dtype(), DType::BF16);
        assert_eq!(state["mask"].dtype(), DType::Bool);
        assert_eq!(state["scalar"].to_vec_as::<i64>()?, [17]);
    }
    Ok(())
}

#[test]
fn storage_devices_and_disk_range_replay() -> Result<()> {
    use rustygrad::TinyJit;
    let dir = tempfile::tempdir()?;
    let x = Tensor::from_slice(&[i64::MIN, 1, 2, 3, 4, 5], [3, 2]);
    let file = x.to_file(dir.path().join("tensor"))?;
    assert_eq!(file.device(), Device::Disk);
    let slice = file.narrow(0, 1, 2);
    assert_eq!(slice.to_vec_as::<i64>()?, [2, 3, 4, 5]);
    let jit = TinyJit::capture([&file], |[file]| {
        Ok([file.narrow(0, 1, 2).to(Device::Cpu).sum()])
    })?;
    assert_eq!(jit.run([&file])?[0].item_as::<i64>()?, 14);
    assert_eq!(jit.run([&x.to(Device::Disk)])?[0].item_as::<i64>()?, 14);
    #[cfg(feature = "cuda")]
    assert_eq!(slice.to(Device::Cuda).sum().item_as::<i64>()?, 14);
    #[cfg(feature = "rocm")]
    assert_eq!(slice.to(Device::Rocm).sum().item_as::<i64>()?, 14);
    assert!(file.narrow(1, 1, 1).to_bytes().is_err());
    let path = dir.path().join("tensor.npy");
    x.write_npy::<i64>(&path)?;
    let t = Tensor::read_npy::<i64>(&path)?;
    assert_eq!(t.device(), Device::Npy);
    assert_eq!(t.to_bytes()?, x.to_bytes()?);
    assert_eq!(t.numpy::<i64>()?[[0, 0]], i64::MIN);
    let null = Tensor::ones([4, 4]).to(Device::Null).square().sum();
    null.realize()?;
    assert!(null.to_vec().is_err());
    Ok(())
}

#[test]
#[cfg(unix)]
fn positioned_reads_of_nested_disk_views() -> Result<()> {
    use std::{
        io::{Seek, SeekFrom, Write},
        os::unix::fs::FileExt,
    };

    let mut source = tempfile::NamedTempFile::new()?;
    source.write_all(b"0123456789")?;
    let parent = Tensor::from_file(source.path())?.narrow(0, 2, 6);
    let view = parent.narrow(0, 1, 3);
    let (mut file, offset, len) = view.file_range()?;
    assert_eq!((offset, len), (3, 3));
    let mut data = [0; 3];
    file.read_exact_at(&mut data, offset)?;
    assert_eq!(data, *b"345");
    file.seek(SeekFrom::End(0))?;
    assert_eq!(parent.to_bytes()?, b"234567");
    assert_eq!(file.stream_position()?, 10);
    assert!(Tensor::from([0.0]).file_range().is_err());
    Ok(())
}
