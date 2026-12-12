//! Named model state, archive readers and the safetensors interchange format.
use crate::{DType, Result, Tensor};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{Cursor, Read, Write},
    path::{Path, PathBuf},
};

pub type StateDict = BTreeMap<String, Tensor>;
pub type TensorIO = Cursor<Vec<u8>>;

pub trait Source: Sized {
    fn path(&self) -> Option<&Path> {
        None
    }
    fn tensor(self) -> Result<Tensor>;
    fn reader(self) -> Result<TensorIO> {
        Ok(Cursor::new(self.tensor()?.to_bytes()?))
    }
}
impl Source for &Tensor {
    fn tensor(self) -> Result<Tensor> {
        if self.ndim() != 1 || self.dtype() != DType::U8 {
            return Err("expected one-dimensional byte tensor".into());
        }
        Ok(self.clone())
    }
}
macro_rules! files {
    ($($ty:ty),*) => {$(
        impl Source for $ty {
            fn path(&self)->Option<&Path>{Some(Path::new(self))}
            fn tensor(self) -> Result<Tensor> { Tensor::from_file(self) }
        }
    )*};
}
files!(&str, &Path, PathBuf, &PathBuf, String, &String);

pub fn accept_filename(source: impl Source) -> Result<TensorIO> {
    source.reader()
}

pub(super) fn bytes(data: Vec<u8>) -> Tensor {
    let len = data.len();
    Tensor::from_bytes(data, [len], DType::U8)
}

pub fn zip_extract(source: impl Source) -> Result<StateDict> {
    let mut archive = zip::ZipArchive::new(source.reader()?)?;
    let mut result = StateDict::new();
    for idx in 0..archive.len() {
        let mut file = archive.by_index(idx)?;
        if file.is_dir() {
            continue;
        }
        let mut data = vec![];
        file.read_to_end(&mut data)?;
        result.insert(file.name()?.into_owned(), bytes(data));
    }
    Ok(result)
}

pub fn tar_extract(source: impl Source) -> Result<StateDict> {
    let mut archive = tar::Archive::new(source.reader()?);
    let mut result = StateDict::new();
    for entry in archive.entries()? {
        let mut file = entry?;
        if !file.header().entry_type().is_file() {
            continue;
        }
        let mut data = vec![];
        file.read_to_end(&mut data)?;
        result.insert(
            file.path()?
                .to_str()
                .ok_or("non-UTF8 archive path")?
                .to_owned(),
            bytes(data),
        );
    }
    Ok(result)
}

const DTYPES: &[(&str, DType)] = {
    use DType::*;
    &[
        ("BOOL", Bool),
        ("I8", I8),
        ("U8", U8),
        ("I16", I16),
        ("U16", U16),
        ("I32", I32),
        ("U32", U32),
        ("I64", I64),
        ("U64", U64),
        ("F8_E4M3", Fp8E4M3),
        ("F8_E5M2", Fp8E5M2),
        ("F16", F16),
        ("BF16", BF16),
        ("F32", F32),
        ("F64", F64),
    ]
};

pub fn safe_load_metadata(source: impl Source) -> Result<(Tensor, usize, Value)> {
    let file = source.tensor()?;
    if file.numel() < 8 {
        return Err("truncated file".into());
    }
    let length: [u8; 8] = file.narrow(0, 0, 8).to_bytes()?.as_slice().try_into()?;
    let len = usize::try_from(u64::from_le_bytes(length))?;
    let start = len.checked_add(8).ok_or("invalid header size")?;
    if len > 100_000_000 {
        return Err("oversized header".into());
    }
    if start > file.numel() {
        return Err("truncated header".into());
    }
    let header: Value = serde_json::from_slice(&file.narrow(0, 8, len).to_bytes()?)?;
    if !header.is_object() {
        return Err("invalid safetensors header".into());
    }
    Ok((file, start, header))
}

pub fn safe_load(source: impl Source) -> Result<StateDict> {
    let (file, start, header) = safe_load_metadata(source)?;
    let data = file.narrow(0, start, file.numel() - start);
    let mut out = StateDict::new();
    let mut ranges = Vec::new();
    for (name, entry) in header.as_object().unwrap() {
        if name == "__metadata__" {
            continue;
        }
        let dtype = DTYPES
            .iter()
            .find(|(n, _)| entry["dtype"] == *n)
            .ok_or("unknown tensor dtype")?
            .1;
        let shape: Vec<usize> = serde_json::from_value(entry["shape"].clone())?;
        let [lo, hi]: [usize; 2] = serde_json::from_value(entry["data_offsets"].clone())?;
        let len = shape
            .iter()
            .rev()
            .try_fold(1usize, |n, &s| n.checked_mul(s))
            .and_then(|n| n.checked_mul(dtype.itemsize()))
            .ok_or("shape overflow")?;
        if hi.checked_sub(lo) != Some(len) || hi > data.numel() {
            return Err(format!("bad tensor offsets for {name}").into());
        }
        ranges.push((lo, hi, name, shape, dtype));
    }
    ranges.sort_unstable_by_key(|r| (r.0, r.1));
    let mut end = 0;
    for (lo, hi, name, shape, dtype) in ranges {
        if lo != end {
            return Err("overlapping or incomplete tensor data".into());
        }
        end = hi;
        out.insert(
            name.clone(),
            data.narrow(0, lo, hi - lo).bitcast(dtype).reshape(shape),
        );
    }
    if end != data.numel() {
        return Err("trailing tensor data".into());
    }
    Ok(out)
}

pub fn safe_save(
    tensors: &StateDict,
    path: impl AsRef<Path>,
    metadata: Option<&Value>,
) -> Result<()> {
    let mut header = json!({});
    if let Some(meta) = metadata {
        if !meta.is_object() {
            return Err("metadata must be an object".into());
        }
        header["__metadata__"] = meta.clone();
    }
    let mut offset = 0usize;
    for (name, t) in tensors {
        if name == "__metadata__" {
            return Err("reserved tensor name".into());
        }
        let dtype = DTYPES
            .iter()
            .find(|(_, d)| *d == t.dtype())
            .ok_or("unsupported safetensors dtype")?
            .0;
        let end = offset.checked_add(t.nbytes()).ok_or("file size overflow")?;
        header[name] = json!({"dtype":dtype,"shape":t.shape(),"data_offsets":[offset,end]});
        offset = end;
    }
    let mut raw = serde_json::to_vec(&header)?;
    raw.resize(raw.len().next_multiple_of(8), b' ');
    let path = path.as_ref();
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    file.write_all(&(raw.len() as u64).to_le_bytes())?;
    file.write_all(&raw)?;
    for t in tensors.values() {
        file.write_all(&t.to_bytes()?)?;
    }
    file.persist(path)?;
    Ok(())
}

/// Implement this trait on a network to describe its named child layers.
/// Child names are joined with dots, including numeric indices for vectors.
pub trait State {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>);
}
impl State for Tensor {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>) {
        dest.insert(prefix.trim_end_matches('.').to_owned(), self);
    }
}
impl<S: State> State for Option<S> {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>) {
        if let Some(s) = self {
            s.visit(prefix, dest);
        }
    }
}
impl<S: State> State for Vec<S> {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>) {
        for (i, s) in self.iter_mut().enumerate() {
            s.visit(&format!("{prefix}{i}."), dest);
        }
    }
}
impl<S: State> State for BTreeMap<String, S> {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>) {
        for (k, s) in self {
            s.visit(&format!("{prefix}{k}."), dest);
        }
    }
}

#[macro_export]
macro_rules! impl_state {
    ($ty:ty, $($field:ident),+ $(,)?) => {
        impl $crate::nn::state::State for $ty {
            fn visit<'a>(&'a mut self,prefix:&str,dest:&mut std::collections::BTreeMap<String,&'a mut $crate::Tensor>) {
                $($crate::nn::state::State::visit(&mut self.$field,&format!("{}{}.",prefix,stringify!($field)),dest);)+
            }
        }
    };
}
impl_state!(super::Linear, weight, bias);
impl_state!(super::LayerNorm, weight, bias);
impl_state!(super::GroupNorm, weight, bias);
impl_state!(super::RMSNorm, weight);
impl_state!(super::Embedding, weight);
impl_state!(super::LSTMCell, weight_ih, weight_hh, bias_ih, bias_hh);
impl<const D: usize, const T: bool> State for super::Convolution<D, T> {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>) {
        self.weight.visit(&format!("{prefix}weight"), dest);
        self.bias.visit(&format!("{prefix}bias"), dest);
    }
}
impl State for super::BatchNorm {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>) {
        if self.affine {
            self.weight.visit(&format!("{prefix}weight"), dest);
            self.bias.visit(&format!("{prefix}bias"), dest);
        }
        self.num_batches_tracked
            .visit(&format!("{prefix}num_batches_tracked"), dest);
        if self.track_running_stats {
            self.running_mean
                .visit(&format!("{prefix}running_mean"), dest);
            self.running_var
                .visit(&format!("{prefix}running_var"), dest);
        }
    }
}
impl State for super::InstanceNorm {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>) {
        self.0.visit(prefix, dest);
    }
}
impl State for super::LayerNorm2d {
    fn visit<'a>(&'a mut self, prefix: &str, dest: &mut BTreeMap<String, &'a mut Tensor>) {
        self.0.visit(prefix, dest);
    }
}
fn named(model: &mut impl State) -> BTreeMap<String, &mut Tensor> {
    let mut out = BTreeMap::new();
    model.visit("", &mut out);
    out
}
pub fn get_state_dict(model: &mut impl State) -> StateDict {
    named(model)
        .into_iter()
        .map(|(name, t)| (name, t.clone()))
        .collect()
}
pub fn get_parameters(model: &mut impl State) -> Vec<&mut Tensor> {
    named(model).into_values().collect()
}
/// Validate all required names and shapes before replacing parameters.
pub fn load_state_dict(model: &mut impl State, state: &StateDict, strict: bool) -> Result<usize> {
    let mut updates = Vec::new();
    for (name, p) in named(model) {
        let Some(value) = state.get(&name) else {
            if strict {
                return Err(format!("missing tensor {name}").into());
            }
            continue;
        };
        if p.shape() != value.shape()
            && !matches!((p.shape(), value.shape()), ([], [1]) | ([1], []))
        {
            return Err(format!("shape mismatch for {name}").into());
        }
        let replacement = value
            .reshape(p.shape())
            .shard_like(p)
            .materialize()?
            .is_param_(p.is_param());
        updates.push((p, replacement));
    }
    let count = updates.len();
    for (p, value) in updates {
        *p = value;
    }
    Ok(count)
}

mod torch;
pub use torch::torch_load;
