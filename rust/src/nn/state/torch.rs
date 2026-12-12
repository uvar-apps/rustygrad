//! Data-only reader for torch.save's zip and legacy storage formats.
//! Decode the small set of pickle records used by state dictionaries. Never
//! import modules, invoke functions, or construct Python objects.
use super::{Source, StateDict};
use crate::{DType, Result, Tensor};
use std::{collections::BTreeMap, io::Read, rc::Rc};

#[derive(Clone, Debug)]
struct View {
    id: String,
    dtype: DType,
    count: usize,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

impl View {
    fn from_args(args: &[Value]) -> Result<Self> {
        let [storage, offset, shape, stride, ..] = args else {
            return Err("bad tensor arguments".into());
        };
        let [tag, ty, id, _, count, ..] = storage.list()? else {
            return Err("bad storage record".into());
        };
        if tag.text()? != "storage" {
            return Err("invalid storage tag".into());
        }
        use DType::*;
        let dtype = match ty.text()? {
            "torch.FloatStorage" => F32,
            "torch.HalfStorage" => F16,
            "torch.BFloat16Storage" => BF16,
            "torch.DoubleStorage" => F64,
            "torch.ByteStorage" => U8,
            "torch.CharStorage" => I8,
            "torch.BoolStorage" => Bool,
            "torch.LongStorage" => I64,
            "torch.IntStorage" => I32,
            "torch.ShortStorage" => I16,
            _ => return Err("unsupported torch storage type".into()),
        };
        let sizes = |v: &Value| {
            v.list()?
                .iter()
                .map(Value::number)
                .collect::<Result<Vec<_>>>()
        };
        let (shape, stride) = (sizes(shape)?, sizes(stride)?);
        if shape.len() != stride.len() || shape.len() > 128 {
            return Err("bad tensor rank".into());
        }
        Ok(Self {
            id: id.text()?.to_owned(),
            dtype,
            count: count.number()?,
            offset: offset.number()?,
            shape,
            stride,
        })
    }

    fn read(&self, data: &[u8], big_endian: bool) -> Result<Tensor> {
        let width = self.dtype.itemsize();
        if self.count.checked_mul(width) != Some(data.len()) {
            return Err("bad torch storage length".into());
        }
        let n = self
            .shape
            .iter()
            .rev()
            .try_fold(1usize, |n, &s| n.checked_mul(s))
            .ok_or("tensor size overflow")?;
        let len = n.checked_mul(width).ok_or("storage size overflow")?;
        let mut out = Vec::new();
        if n != 0 {
            // A zero stride can legitimately expand one stored value many times.
            let last = self
                .shape
                .iter()
                .zip(&self.stride)
                .try_fold(self.offset, |off, (&s, &st)| {
                    off.checked_add((s - 1).checked_mul(st)?)
                });
            if last.is_none_or(|last| last >= self.count) {
                return Err("out-of-bounds torch view".into());
            }
            let mut step = 1;
            let contiguous = self.shape.iter().zip(&self.stride).rev().all(|(&s, &st)| {
                let ok = s == 1 || st == step;
                step *= s;
                ok
            });
            out.try_reserve_exact(len)?;
            if contiguous {
                let start = self.offset * width;
                out.extend_from_slice(&data[start..start + len]);
            } else {
                for mut index in 0..n {
                    let mut pos = self.offset;
                    for (&s, &st) in self.shape.iter().zip(&self.stride).rev() {
                        pos += (index % s) * st;
                        index /= s;
                    }
                    out.extend_from_slice(&data[pos * width..(pos + 1) * width]);
                }
            }
            if big_endian {
                for item in out.chunks_exact_mut(width) {
                    item.reverse();
                }
            }
        }
        Ok(Tensor::from_bytes(out, &self.shape, self.dtype))
    }
}

#[derive(Clone, Debug)]
enum Value {
    Mark,
    Null,
    Int(u128),
    Text(Rc<str>),
    List(Rc<Vec<Value>>),
    Map(Rc<BTreeMap<String, Value>>),
    Tensor(Rc<View>),
}
impl Value {
    fn list(&self) -> Result<&[Value]> {
        match self {
            Self::List(v) => Ok(v),
            _ => Err("expected torch sequence".into()),
        }
    }
    fn text(&self) -> Result<&str> {
        match self {
            Self::Text(s) => Ok(s),
            _ => Err("expected torch identifier".into()),
        }
    }
    fn number(&self) -> Result<usize> {
        match self {
            Self::Int(x) => Ok(usize::try_from(*x)?),
            _ => Err("expected torch integer".into()),
        }
    }
}

fn take<'a>(bytes: &mut &'a [u8], len: usize) -> Result<&'a [u8]> {
    let (v, rest) = bytes
        .split_at_checked(len)
        .ok_or("truncated torch checkpoint")?;
    *bytes = rest;
    Ok(v)
}
fn line<'a>(bytes: &mut &'a [u8]) -> Result<&'a str> {
    let n = bytes
        .iter()
        .position(|&b| b == b'\n')
        .ok_or("missing line break")?;
    Ok(std::str::from_utf8(&take(bytes, n + 1)?[..n])?)
}
fn integer(bytes: &mut &[u8], n: usize) -> Result<u128> {
    let mut raw = [0u8; 16];
    raw.get_mut(..n)
        .ok_or("oversized integer")?
        .copy_from_slice(take(bytes, n)?);
    Ok(u128::from_le_bytes(raw))
}
fn pop(stack: &mut Vec<Value>) -> Result<Value> {
    stack.pop().ok_or_else(|| "missing pickle operand".into())
}
fn args(stack: &mut Vec<Value>, count: Option<usize>) -> Result<Vec<Value>> {
    if let Some(count) = count {
        return Ok(stack.split_off(stack.len().checked_sub(count).ok_or("invalid tuple size")?));
    }
    let mark = stack
        .iter()
        .rposition(|v| matches!(v, Value::Mark))
        .ok_or("missing pickle mark")?;
    let values = stack.split_off(mark + 1);
    stack.pop();
    Ok(values)
}

fn decode(bytes: &mut &[u8]) -> Result<Value> {
    use Value::*;
    let mut stack = Vec::<Value>::new();
    let mut memo = BTreeMap::<u128, Value>::new();
    loop {
        let op = take(bytes, 1)?[0];
        let value = match op {
            b'.' => return pop(&mut stack),
            0x80 => {
                take(bytes, 1)?;
                continue;
            }
            0x95 => {
                take(bytes, 8)?;
                continue;
            }
            b'(' => Mark,
            b'N' | 0x88 | 0x89 => Null,
            b'}' => Map(Rc::default()),
            b')' | b']' => List(Rc::default()),
            b'K' => Int(integer(bytes, 1)?),
            b'M' => Int(integer(bytes, 2)?),
            b'J' => Int(integer(bytes, 4)?),
            0x8a => {
                let n = integer(bytes, 1)? as usize;
                Int(integer(bytes, n)?)
            }
            b'X' | 0x8c | 0x8d => {
                let n = usize::try_from(integer(
                    bytes,
                    match op {
                        b'X' => 4,
                        0x8c => 1,
                        _ => 8,
                    },
                )?)?;
                Text(std::str::from_utf8(take(bytes, n)?)?.into())
            }
            b'c' => Text(format!("{}.{}", line(bytes)?, line(bytes)?).into()),
            0x93 => {
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                Text(format!("{}.{}", module.text()?, name.text()?).into())
            }
            b'q' | b'r' | 0x94 => {
                let key = if op == 0x94 {
                    memo.len() as u128
                } else {
                    integer(bytes, if op == b'q' { 1 } else { 4 })?
                };
                memo.insert(key, stack.last().ok_or("empty pickle stack")?.clone());
                continue;
            }
            b'h' | b'j' => memo
                .get(&integer(bytes, if op == b'h' { 1 } else { 4 })?)
                .ok_or("bad pickle memo index")?
                .clone(),
            b't' => List(Rc::new(args(&mut stack, None)?)),
            0x85..=0x87 => List(Rc::new(args(&mut stack, Some((op - 0x84) as usize))?)),
            b'a' | b'e' => {
                let added = args(&mut stack, (op == b'a').then_some(1))?;
                let Some(List(v)) = stack.last_mut() else {
                    return Err("bad list target".into());
                };
                Rc::make_mut(v).extend(added);
                continue;
            }
            b's' | b'u' => {
                let items = args(&mut stack, (op == b's').then_some(2))?;
                let Some(Map(map)) = stack.last_mut() else {
                    return Err("bad dict target".into());
                };
                if !items.len().is_multiple_of(2) {
                    return Err("incomplete dict".into());
                }
                for [k, v] in items.as_chunks::<2>().0 {
                    Rc::make_mut(map).insert(k.text()?.to_owned(), v.clone());
                }
                continue;
            }
            b'Q' => continue, // storage persistent IDs are already tuples
            b'b' => {
                pop(&mut stack)?;
                continue;
            } // ignore OrderedDict metadata
            b'R' => {
                let params = pop(&mut stack)?;
                let target = pop(&mut stack)?;
                match target.text()? {
                    "collections.OrderedDict" => Map(Rc::default()),
                    "torch._utils._rebuild_tensor" | "torch._utils._rebuild_tensor_v2" => {
                        Tensor(Rc::new(View::from_args(params.list()?)?))
                    }
                    "torch._utils._rebuild_parameter"
                    | "torch._utils._rebuild_parameter_with_state" => {
                        params.list()?.first().ok_or("empty parameter")?.clone()
                    }
                    other => return Err(format!("unsupported torch constructor {other}").into()),
                }
            }
            _ => return Err(format!("unsupported pickle opcode {op:#x}").into()),
        };
        stack.push(value);
    }
}

fn weights(value: Value) -> Result<BTreeMap<String, Rc<View>>> {
    let Value::Map(map) = value else {
        return Err("expected torch state dictionary".into());
    };
    if let Some(inner @ Value::Map(_)) = map.get("state_dict") {
        return weights(inner.clone());
    }
    map.iter()
        .map(|(k, v)| {
            let Value::Tensor(view) = v else {
                return Err(format!("unsupported non-tensor entry {k}").into());
            };
            Ok((k.clone(), view.clone()))
        })
        .collect()
}

/// Read a tensor state dictionary, including shared storage and strided views.
/// Supports modern torch.save archives and legacy files with inline storages.
/// Unknown constructors and non-tensor values are rejected.
pub fn torch_load(source: impl Source) -> Result<StateDict> {
    let file = source.reader()?;
    let mut data = file.get_ref().as_slice();
    let mut state = StateDict::new();
    if data.starts_with(b"PK\x03\x04") {
        let mut zip = zip::ZipArchive::new(file)?;
        let mut meta = Vec::new();
        let mut prefix = None;
        for i in 0..zip.len() {
            let mut item = zip.by_index(i)?;
            if let Some(base) = item.name()?.strip_suffix("/data.pkl") {
                prefix = Some(base.to_owned());
                item.read_to_end(&mut meta)?;
                break;
            }
        }
        let prefix = prefix.ok_or("missing torch archive metadata")?;
        let mut order = String::new();
        if let Ok(mut f) = zip.by_name(&format!("{prefix}/byteorder")) {
            f.read_to_string(&mut order)?;
        }
        if !matches!(order.as_str(), "" | "little" | "big") {
            return Err("invalid archive byte order".into());
        }
        for (name, view) in weights(decode(&mut meta.as_slice())?)? {
            let mut raw = Vec::new();
            let mut f = zip.by_name(&format!("{prefix}/data/{}", view.id))?;
            f.read_to_end(&mut raw)?;
            state.insert(name, view.read(&raw, order == "big")?);
        }
    } else {
        if !matches!(decode(&mut data)?, Value::Int(119547037146038801333356))
            || !matches!(decode(&mut data)?, Value::Int(1001))
        {
            return Err("bad legacy torch header".into());
        }
        decode(&mut data)?;
        let tensors = weights(decode(&mut data)?)?;
        let ids = decode(&mut data)?;
        let mut storage = BTreeMap::new();
        for id in ids.list()? {
            let key = id.text()?;
            let view = tensors
                .values()
                .find(|v| v.id == key)
                .ok_or("unknown storage ID")?;
            let count = usize::try_from(integer(&mut data, 8)?)?;
            let len = count
                .checked_mul(view.dtype.itemsize())
                .ok_or("storage size overflow")?;
            storage.insert(key, take(&mut data, len)?);
        }
        for (name, view) in tensors {
            state.insert(
                name,
                view.read(
                    storage.get(view.id.as_str()).ok_or("missing storage")?,
                    false,
                )?,
            );
        }
    }
    Ok(state)
}
