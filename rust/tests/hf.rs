use rustygrad::{
    DType, Device, Result, Tensor,
    llm::hf::{WeightSource::*, hf_load},
    nn::state::safe_save,
};
use serde_json::json;
use std::{collections::BTreeMap, fs};

#[test]
fn indexed_experts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let mut index = json!({"weight_map":{"extra":"unused.safetensors"}});
    for (id, part) in ["a", "b"].iter().enumerate() {
        let name = format!("{part}.safetensors");
        let state = BTreeMap::from([
            (
                format!("expert.{part}"),
                Tensor::from_bytes(vec![0x80, 0x38, 0xb8, id as u8], [2, 2], DType::Fp8E4M3),
            ),
            (
                format!("expert.{part}_scale_inv"),
                Tensor::from_slice(&[1. + id as f32, 2.], [1, 2]),
            ),
            (
                format!("layer.{part}"),
                Tensor::from_slice(&[3i64, 4, 5, i64::MAX], [2, 2]),
            ),
        ]);
        for k in state.keys() {
            index["weight_map"][k] = json!(name);
        }
        safe_save(&state, dir.join(name), None)?;
    }
    fs::write(dir.join("model.safetensors.index.json"), index.to_string())?;
    let names = BTreeMap::from([
        (
            "experts".into(),
            Stack(vec!["expert.b".into(), "expert.a".into()]),
        ),
        ("layer".into(), One("layer.a".into())),
        ("replica".into(), One("layer.b".into())),
        ("optional".into(), One("missing".into())),
    ]);
    for device in [
        Device::Cpu,
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(feature = "opencl")]
        Device::Cl,
    ] {
        for axis in [0, 2] {
            let state = hf_load(
                dir,
                &[Device::Cpu, device],
                &names,
                &BTreeMap::from([("experts".into(), axis), ("layer".into(), 1)]),
            )?;
            assert_eq!(state.len(), 4);
            let experts = &state["experts"];
            assert_eq!(experts.shape(), [2, 2, 2]);
            assert_eq!(experts.dtype(), DType::Fp8E4M3Fnuz);
            assert_eq!(experts.shard_axis(), Some(axis));
            assert_eq!(experts.to_bytes()?, [0, 0x38, 0xb8, 1, 0, 0x38, 0xb8, 0]);
            assert_eq!(state["experts_scale_inv"].to_vec()?, [4., 4., 2., 4.]);
            assert_eq!(
                state["layer"].shards().unwrap()[1].to_vec_as::<i64>()?,
                [4, i64::MAX]
            );
            assert_eq!(
                state["replica"].shards().unwrap()[1].to_vec_as::<i64>()?,
                [3, 4, 5, i64::MAX]
            );
        }
    }
    Ok(())
}

#[test]
fn monolithic_and_errors() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let names = BTreeMap::from([("layer".into(), One("small".into()))]);
    safe_save(
        &BTreeMap::from([
            ("small".into(), Tensor::ones([3])),
            ("large".into(), Tensor::ones([4])),
        ]),
        dir.join("model.safetensors"),
        None,
    )?;
    let cpu = [Device::Cpu];
    let split = BTreeMap::from([("layer".into(), 0)]);
    assert_eq!(
        hf_load(dir, &cpu, &names, &split)?["layer"].to_vec()?,
        [1.; 3]
    );
    assert!(hf_load(dir, &[Device::Cpu; 2], &names, &split).is_err());
    for missing in ["large", "absent"] {
        let invalid =
            BTreeMap::from([("layer".into(), Stack(vec!["small".into(), missing.into()]))]);
        assert!(hf_load(dir, &cpu, &invalid, &split).is_err());
    }
    fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"small":"../file.safetensors"}}"#,
    )?;
    assert!(hf_load(dir, &cpu, &names, &split).is_err());
    Ok(())
}
