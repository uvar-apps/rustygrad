//! Parse metadata separately from loading weights. File-backed tensors retain
//! just a file descriptor and an offset until a particular weight is needed.
pub use super::ggml_data_to_tensor;
use super::quant::{byte_count, layout};
use crate::{
    Device, Result, Tensor,
    nn::state::{Source, StateDict},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{BufReader, Read},
    path::PathBuf,
};

pub type Metadata = BTreeMap<String, Value>;
pub type Entries = BTreeMap<String, Entry>;
pub struct Entry {
    pub data: Tensor,
    pub shape: Vec<usize>,
    pub ggml_type: u32,
}

struct Bytes<'a> {
    tensor: &'a Tensor,
    offset: usize,
}
impl Read for Bytes<'_> {
    fn read(&mut self, dest: &mut [u8]) -> std::io::Result<usize> {
        let len = dest.len().min(self.tensor.numel() - self.offset);
        if len > 0 {
            let bytes = self
                .tensor
                .narrow(0, self.offset, len)
                .to_bytes()
                .map_err(std::io::Error::other)?;
            dest[..len].copy_from_slice(&bytes);
            self.offset += len;
        }
        Ok(len)
    }
}

struct Reader<'a> {
    inner: BufReader<Bytes<'a>>,
    size: usize,
    pos: usize,
}
impl Reader<'_> {
    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.inner.read_exact(&mut bytes)?;
        self.pos += N;
        Ok(bytes)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }
    fn len(&mut self) -> Result<usize> {
        Ok(usize::try_from(u64::from_le_bytes(self.read()?))?)
    }
    fn string(&mut self) -> Result<String> {
        let len = self.len()?;
        if len > self.size - self.pos {
            return Err("truncated GGUF string".into());
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)?;
        buf.resize(len, 0);
        self.inner.read_exact(&mut buf)?;
        self.pos += len;
        Ok(String::from_utf8(buf)?)
    }
    fn metadata(&mut self, tag: u32, depth: usize) -> Result<Value> {
        if depth > 32 {
            return Err("excessive GGUF nesting".into());
        }
        Ok(match tag {
            0 => json!(self.read::<1>()?[0]),
            1 => json!(i8::from_le_bytes(self.read()?)),
            2 => json!(u16::from_le_bytes(self.read()?)),
            3 => json!(i16::from_le_bytes(self.read()?)),
            4 => json!(self.u32()?),
            5 => json!(i32::from_le_bytes(self.read()?)),
            6 => json!(f32::from_le_bytes(self.read()?)),
            7 => json!(self.read::<1>()?[0] != 0),
            8 => Value::String(self.string()?),
            9 => {
                let subtype = self.u32()?;
                let n = self.len()?;
                if n > self.size - self.pos {
                    return Err("truncated GGUF array".into());
                }
                let mut items = Vec::new();
                for _ in 0..n {
                    items.push(self.metadata(subtype, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => json!(u64::from_le_bytes(self.read()?)),
            11 => json!(i64::from_le_bytes(self.read()?)),
            12 => json!(f64::from_le_bytes(self.read()?)),
            _ => return Err(format!("unsupported GGUF metadata tag {tag}").into()),
        })
    }
}
fn count(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .rev()
        .try_fold(1usize, |n, &s| n.checked_mul(s))
        .ok_or_else(|| "invalid GGUF shape".into())
}
fn parse(file: &Tensor, entries: &mut Entries) -> Result<Metadata> {
    let mut reader = Reader {
        inner: BufReader::with_capacity(
            65536,
            Bytes {
                tensor: file,
                offset: 0,
            },
        ),
        size: file.numel(),
        pos: 0,
    };
    if reader.read::<4>()? != *b"GGUF" || !matches!(reader.u32()?, 2 | 3) {
        return Err("invalid GGUF header".into());
    }
    let (tensors, keys) = (reader.len()?, reader.len()?);
    let mut kv = Metadata::new();
    for _ in 0..keys {
        let name = reader.string()?;
        let tag = reader.u32()?;
        kv.insert(name, reader.metadata(tag, 0)?);
    }
    let mut info = Vec::new();
    for _ in 0..tensors {
        let name = reader.string()?;
        let rank = reader.u32()?;
        if rank > 128 {
            return Err("invalid GGUF rank".into());
        }
        let mut shape = (0..rank)
            .map(|_| reader.len())
            .collect::<Result<Vec<_>>>()?;
        shape.reverse();
        info.push((name, shape, reader.u32()?, reader.len()?));
    }
    let align = usize::try_from(
        kv.get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(32),
    )?;
    let start = reader
        .pos
        .checked_next_multiple_of(align)
        .ok_or("bad GGUF alignment")?;
    for (name, shape, ty, off) in info {
        let from = start.checked_add(off).ok_or("GGUF offset overflow")?;
        let bytes = byte_count(count(&shape)?, ty)?;
        if from.checked_add(bytes).is_none_or(|end| end > file.numel()) {
            return Err(format!("truncated tensor {name}").into());
        }
        let entry = Entry {
            data: file.narrow(0, from, bytes),
            shape,
            ggml_type: ty,
        };
        if entries.insert(name, entry).is_some() {
            return Err("duplicate GGUF tensor".into());
        }
    }
    Ok(kv)
}

/// Load version 2 or 3 metadata. A path to the first split resolves siblings
/// in the same directory using the standard 00001-of-000NN convention.
pub fn gguf_parse(source: impl Source) -> Result<(Metadata, Entries)> {
    let path = source.path().map(PathBuf::from);
    let mut entries = Entries::new();
    let kv = parse(&source.tensor()?, &mut entries)?;
    let split =
        |kv: &Metadata, key: &str, default| kv.get(key).and_then(Value::as_u64).unwrap_or(default);
    let total = split(&kv, "split.count", 1);
    if total > 1 {
        let path = path.ok_or("GGUF splits require a filesystem path")?;
        if total > 99999 || split(&kv, "split.no", 0) != 0 {
            return Err("expected the first GGUF split".into());
        }
        let prefix = path
            .to_str()
            .and_then(|p| p.strip_suffix(&format!("-00001-of-{total:05}.gguf")))
            .ok_or("invalid first split name")?;
        for i in 2..=total {
            let file = Tensor::from_file(format!("{prefix}-{i:05}-of-{total:05}.gguf"))?;
            let meta = parse(&file, &mut entries)?;
            if split(&meta, "split.no", i - 1) != i - 1
                || split(&meta, "split.count", total) != total
            {
                return Err("inconsistent GGUF split".into());
            }
        }
    }
    Ok((kv, entries))
}

pub fn gguf_load(source: impl Source, device: Device) -> Result<(Metadata, StateDict)> {
    let (kv, entries) = gguf_parse(source)?;
    let weights = gguf_shard(&entries, &[device], &BTreeMap::new(), &BTreeMap::new())?;
    Ok((kv, weights))
}

/// Split the packed byte ranges before dequantization so each device
/// decodes only its local rows. Unlisted entries are replicated.
pub fn gguf_shard(
    entries: &Entries,
    devices: &[Device],
    axes: &BTreeMap<String, usize>,
    repeats: &BTreeMap<String, usize>,
) -> Result<StateDict> {
    let n = devices.len();
    if n == 0 {
        return Err("no GGUF devices".into());
    }
    let mut weights = StateDict::new();
    for (key, entry) in entries {
        let (mut data, mut shape, ty) = (entry.data.clone(), entry.shape.clone(), entry.ggml_type);
        if let Some(&r) = repeats.get(key) {
            if r == 0
                || !n.is_multiple_of(r)
                || shape.is_empty()
                || !shape[0].is_multiple_of(n / r)
                || !data.numel().is_multiple_of(n / r)
            {
                return Err(format!("invalid repeat count for {key}").into());
            }
            let groups = n / r;
            shape[0] = shape[0].checked_mul(r).ok_or("repeat overflow")?;
            data = data
                .to(Device::Cpu)
                .reshape([groups, data.numel() / groups])
                .repeat_interleave(r, 0)
                .flatten(0);
        }
        let axis = axes.get(key).copied();
        let mut prefix = 1;
        if let Some(a) = axis {
            if a >= shape.len() || !shape[a].is_multiple_of(n) {
                return Err(format!("uneven split of {key}").into());
            }
            shape[a] /= n;
            if !count(&shape[a..])?.is_multiple_of(layout(ty)?.0) {
                return Err(format!("split crosses a GGML block for {key}").into());
            }
            prefix = count(&shape[..a])?;
        }
        let len = count(&shape)?;
        let bytes = byte_count(len, ty)?;
        let mut parts = vec![];
        for (i, &d) in devices.iter().enumerate() {
            let raw = match axis {
                None => data.clone(),
                Some(_) if prefix <= 1 => data.narrow(0, i * bytes, bytes),
                Some(_) => data
                    .to(Device::Cpu)
                    .reshape([prefix, n, bytes / prefix])
                    .select(1, i as isize)
                    .reshape([bytes]),
            };
            parts.push(ggml_data_to_tensor(&raw.to(d), len, ty)?.reshape(&shape));
        }
        weights.insert(key.clone(), Tensor::from_shards(parts, axis));
    }
    Ok(weights)
}
