//! Load and rename a subset of Hugging Face safetensors, including stacked experts.
use crate::{
    DType, Device, Result, Tensor,
    nn::state::{StateDict, safe_load},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[derive(Debug, Clone)]
pub enum WeightSource {
    One(String),
    Stack(Vec<String>),
}
impl WeightSource {
    fn keys(&self) -> &[String] {
        match self {
            Self::One(key) => std::slice::from_ref(key),
            Self::Stack(keys) => keys,
        }
    }
}

pub fn e4m3fn_to_fnuz(weight: &Tensor, scale: &Tensor) -> (Tensor, Tensor) {
    let bits = weight.bitcast(DType::U8);
    let converted = bits
        .equal(&bits.scalar(128.))
        .where_cond(&bits.scalar(0.), &bits);
    (
        converted.contiguous().bitcast(DType::Fp8E4M3Fnuz),
        scale * 2.,
    )
}

fn files(dir: &Path, names: &BTreeMap<String, WeightSource>) -> Result<StateDict> {
    let index = dir.join("model.safetensors.index.json");
    if !index.try_exists()? {
        return safe_load(dir.join("model.safetensors"));
    }
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(index)?)?;
    let map: BTreeMap<String, String> = serde_json::from_value(json["weight_map"].take())?;
    let mut needed = BTreeSet::new();
    for name in names.values().flat_map(WeightSource::keys) {
        for key in [name.to_owned(), format!("{name}_scale_inv")] {
            if let Some(file) = map.get(&key) {
                needed.insert(file);
            }
        }
    }
    let mut weights = StateDict::new();
    for file in needed {
        if Path::new(file).file_name().and_then(|x| x.to_str()) != Some(file) {
            return Err("expected a safetensors filename in the index".into());
        }
        for (key, weight) in safe_load(dir.join(file))? {
            if map.get(&key) == Some(file) {
                weights.insert(key, weight);
            }
        }
    }
    for source in names.values().flat_map(WeightSource::keys) {
        for key in [source.clone(), format!("{source}_scale_inv")] {
            if map.contains_key(&key) && !weights.contains_key(&key) {
                return Err(format!("indexed tensor {key} missing from file").into());
            }
        }
    }
    Ok(weights)
}

fn load_parts(
    tensors: &[&Tensor],
    stack: bool,
    devices: &[Device],
    axis: Option<usize>,
) -> Result<Tensor> {
    let first = tensors[0];
    if tensors
        .iter()
        .any(|t| t.dtype() != first.dtype() || t.shape() != first.shape())
    {
        return Err("mismatched stacked weights".into());
    }
    let mut shape = first.shape().to_vec();
    if stack {
        shape.insert(0, tensors.len());
    }
    let mut outer = 1;
    if let Some(a) = axis {
        if a >= shape.len() || !shape[a].is_multiple_of(devices.len()) {
            return Err(format!("cannot split {shape:?} on axis {a}").into());
        }
        shape[a] /= devices.len();
        outer = shape[..a].iter().product();
    }
    // Copy raw bytes to preserve FP8 NaNs and integer payloads. For an expert
    // split only the files for the local experts need to be read at a time.
    let mut parts = Vec::new();
    let local = if stack && axis == Some(0) {
        shape[0]
    } else {
        tensors.len()
    };
    let mut bytes = Vec::new();
    for (i, &device) in devices.iter().enumerate() {
        let start = if stack && axis == Some(0) {
            i * local
        } else {
            0
        };
        if i == 0 || start != 0 {
            bytes.clear();
            bytes.try_reserve_exact(first.nbytes().checked_mul(local).ok_or("size overflow")?)?;
            for tensor in &tensors[start..start + local] {
                bytes.extend(tensor.to_bytes()?);
            }
        }
        let data =
            if axis.is_some() && local == tensors.len() && devices.len() > 1 && !bytes.is_empty() {
                let row = bytes.len() / outer;
                let width = row / devices.len();
                let mut slice = Vec::with_capacity(bytes.len() / devices.len());
                for chunk in bytes.chunks_exact(row) {
                    slice.extend_from_slice(&chunk[i * width..(i + 1) * width]);
                }
                slice
            } else if i + 1 == devices.len() || local != tensors.len() {
                std::mem::take(&mut bytes)
            } else {
                bytes.clone()
            };
        parts.push(
            Tensor::from_bytes(data, &shape, first.dtype())
                .to(device)
                .materialize()?,
        );
    }
    Ok(Tensor::from_shards(parts, axis))
}

/// Map logical model names to columns in a single checkpoint or an indexed set.
/// An absent first key denotes an optional weight. A partial stack is an error.
pub fn hf_load(
    path: impl AsRef<Path>,
    devices: &[Device],
    names: &BTreeMap<String, WeightSource>,
    shard_map: &BTreeMap<String, usize>,
) -> Result<StateDict> {
    if devices.is_empty() || devices.contains(&Device::Disk) {
        return Err("invalid device group".into());
    }
    let weights = files(path.as_ref(), names)?;
    let mut out = StateDict::new();
    for (name, source) in names {
        let keys = source.keys();
        let first = keys.first().ok_or("empty weight stack")?;
        if !weights.contains_key(first) {
            continue;
        }
        let read = |suffix: &str| -> Result<Tensor> {
            let tensors: Vec<_> = keys
                .iter()
                .map(|k| {
                    weights
                        .get(&format!("{k}{suffix}"))
                        .ok_or_else(|| format!("missing {k}{suffix}"))
                })
                .collect::<std::result::Result<_, _>>()?;
            load_parts(
                &tensors,
                matches!(source, WeightSource::Stack(_)),
                devices,
                shard_map.get(name).copied(),
            )
        };
        let mut weight = read("")?;
        if weights.contains_key(&format!("{first}_scale_inv")) {
            if weight.dtype() != DType::Fp8E4M3 {
                return Err("expected E4M3 weights for inverse scales".into());
            }
            let (converted, scale) = e4m3fn_to_fnuz(&weight, &read("_scale_inv")?);
            weight = converted;
            out.insert(format!("{name}_scale_inv"), scale);
        }
        out.insert(name.clone(), weight);
    }
    Ok(out)
}
