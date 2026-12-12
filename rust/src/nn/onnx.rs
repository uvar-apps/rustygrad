//! ONNX inference via the ordinary lazy tensor engine. No ONNX runtime needed.
mod attention;
mod index;
mod layout;
mod ops;
mod proto;
mod quant;
mod spatial;
mod training;
use super::state::StateDict;
use crate::{DType, Device, Result, Tensor};
use prost::Message;
use proto::{Attribute, Graph, Model, Node, ProtoTensor, ValueInfo};
use std::{collections::HashMap, fs, path::Path};

fn dtype(code: i32) -> Result<DType> {
    use DType::*;
    Ok(match code {
        1 => F32,
        2 => U8,
        3 => I8,
        4 => U16,
        5 => I16,
        6 => I32,
        7 => I64,
        9 => Bool,
        10 => F16,
        11 => F64,
        12 => U32,
        13 => U64,
        16 => BF16,
        17 => Fp8E4M3,
        18 => Fp8E4M3Fnuz,
        19 => Fp8E5M2,
        20 => Fp8E5M2Fnuz,
        _ => return Err(format!("unsupported ONNX dtype {code}").into()),
    })
}

fn dims(values: &[i64]) -> Result<Vec<usize>> {
    values.iter().map(|&d| Ok(usize::try_from(d)?)).collect()
}

impl ProtoTensor {
    fn load(self, base: Option<&Path>, device: Device) -> Result<Tensor> {
        let ty = dtype(self.dtype)?;
        let shape = dims(&self.dims)?;
        let size = shape
            .iter()
            .rev()
            .try_fold(ty.itemsize(), |a, &b| a.checked_mul(b))
            .ok_or("ONNX size overflow")?;
        if self.location == 1 {
            let base = base
                .ok_or("external weights need a model path")?
                .canonicalize()?;
            let field = |name: &str| {
                self.external
                    .iter()
                    .find(|e| e.key == name)
                    .map(|e| e.value.as_str())
            };
            let file = base
                .join(field("location").ok_or("missing external location")?)
                .canonicalize()?;
            if !file.starts_with(base) || !file.is_file() {
                return Err("invalid external weight path".into());
            }
            let offset = field("offset").unwrap_or("0").parse::<usize>()?;
            let length = field("length")
                .map(str::parse::<usize>)
                .transpose()?
                .unwrap_or(size);
            let data = Tensor::from_file(file)?;
            if length != size
                || offset
                    .checked_add(length)
                    .is_none_or(|end| end > data.numel())
            {
                return Err("bad ONNX external range".into());
            }
            return Ok(data
                .narrow(0, offset, length)
                .bitcast(ty)
                .reshape(shape)
                .to(device));
        }
        let data = if let Some(bytes) = self.raw {
            bytes
        } else {
            match ty {
                DType::F32 => self.floats.into_iter().flat_map(f32::to_le_bytes).collect(),
                DType::F64 => self
                    .doubles
                    .into_iter()
                    .flat_map(f64::to_le_bytes)
                    .collect(),
                DType::I64 => self.i64s.into_iter().flat_map(i64::to_le_bytes).collect(),
                DType::U64 => self.u64s.into_iter().flat_map(u64::to_le_bytes).collect(),
                DType::U32 => self
                    .u64s
                    .into_iter()
                    .flat_map(|v| (v as u32).to_le_bytes())
                    .collect(),
                _ => self
                    .i32s
                    .into_iter()
                    .flat_map(|v| v.to_le_bytes().into_iter().take(ty.itemsize()))
                    .collect(),
            }
        };
        if data.len() != size {
            return Err(format!("invalid ONNX tensor size for {}", self.name).into());
        }
        Ok(Tensor::from_bytes(data, shape, ty).to(device))
    }
}

impl Node {
    fn attr(&self, name: &str) -> Option<&Attribute> {
        self.attributes.iter().find(|a| a.name == name)
    }
    fn int(&self, name: &str, default: i64) -> i64 {
        self.attr(name).map_or(default, |a| a.int)
    }
    fn float(&self, name: &str, default: f32) -> f32 {
        self.attr(name).map_or(default, |a| a.float)
    }
    fn text<'a>(&'a self, name: &str, default: &'a str) -> Result<&'a str> {
        Ok(self
            .attr(name)
            .map(|a| std::str::from_utf8(&a.string))
            .transpose()?
            .unwrap_or(default))
    }
    fn ints(&self, name: &str) -> &[i64] {
        self.attr(name).map_or(&[], |a| a.ints.as_slice())
    }
}

struct Step {
    node: Node,
    constants: HashMap<String, Tensor>,
    branches: HashMap<String, OnnxRunner>,
}

/// Graph inputs and outputs are keyed by their ONNX names. Initializers remain
/// available between calls. Symbolic extents are bound separately on each run.
pub struct OnnxRunner {
    pub graph_name: String,
    pub opset: i64,
    device: Device,
    inputs: Vec<ValueInfo>,
    outputs: Vec<String>,
    weights: StateDict,
    steps: Vec<Step>,
}
impl OnnxRunner {
    pub fn new(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let path = path.as_ref().canonicalize()?;
        Self::parse(&fs::read(&path)?, path.parent(), device)
    }
    pub fn from_bytes(bytes: &[u8], device: Device) -> Result<Self> {
        Self::parse(bytes, None, device)
    }
    pub fn from_tensor(tensor: &Tensor, device: Device) -> Result<Self> {
        if tensor.ndim() != 1 || tensor.dtype() != DType::U8 {
            return Err("expected an ONNX byte tensor".into());
        }
        Self::from_bytes(&tensor.to_bytes()?, device)
    }
    fn parse(bytes: &[u8], base: Option<&Path>, device: Device) -> Result<Self> {
        let model = Model::decode(bytes)?;
        let version = model
            .opsets
            .iter()
            .find(|o| matches!(o.domain.as_str(), "" | "ai.onnx"))
            .map_or(1, |o| o.version);
        Self::build(
            model.graph.ok_or("missing ONNX graph")?,
            base,
            device,
            version,
        )
    }
    fn build(graph: Graph, base: Option<&Path>, device: Device, opset: i64) -> Result<Self> {
        let mut weights = StateDict::new();
        for t in graph.initializers {
            if weights
                .insert(t.name.clone(), t.load(base, device)?)
                .is_some()
            {
                return Err("duplicate initializer".into());
            }
        }
        let inputs = graph
            .inputs
            .into_iter()
            .filter(|v| !weights.contains_key(&v.name))
            .collect();
        let outputs = graph.outputs.into_iter().map(|v| v.name).collect();
        let mut steps = vec![];
        for mut node in graph.nodes {
            if !matches!(
                node.domain.as_str(),
                "" | "ai.onnx"
                    | "ai.onnx.ml"
                    | "org.tinygrad"
                    | "ai.onnx.training"
                    | "ai.onnx.preview.training"
                    | "com.microsoft"
            ) {
                return Err(format!("unsupported ONNX domain {}", node.domain).into());
            }
            let mut constants = HashMap::new();
            let mut branches = HashMap::new();
            for a in &mut node.attributes {
                if let Some(t) = a.tensor.take() {
                    constants.insert(a.name.clone(), t.load(base, device)?);
                }
                if let Some(g) = a.graph.take() {
                    branches.insert(a.name.clone(), Self::build(g, base, device, opset)?);
                }
            }
            steps.push(Step {
                node,
                constants,
                branches,
            });
        }
        Ok(Self {
            graph_name: graph.name,
            opset,
            device,
            inputs,
            outputs,
            weights,
            steps,
        })
    }
    pub fn input_names(&self) -> impl Iterator<Item = &str> {
        self.inputs.iter().map(|v| v.name.as_str())
    }
    pub fn output_names(&self) -> &[String] {
        &self.outputs
    }
    pub fn initializers(&self) -> &StateDict {
        &self.weights
    }
    pub fn run(&self, inputs: &StateDict) -> Result<StateDict> {
        let outputs = self.execute(inputs, &StateDict::new())?;
        Ok(self.outputs.iter().cloned().zip(outputs).collect())
    }

    fn execute(&self, inputs: &StateDict, scope: &StateDict) -> Result<Vec<Tensor>> {
        let mut symbols = HashMap::new();
        let mut absent = std::collections::HashSet::new();
        let mut values = scope.clone();
        values.extend(self.weights.clone());
        for info in &self.inputs {
            let mut spec = info.r#type.as_ref();
            let x = inputs.get(&info.name).or_else(|| scope.get(&info.name));
            if let Some(wrapper) = spec.and_then(|ty| ty.optional.as_deref()) {
                if x.is_none() {
                    absent.insert(&info.name);
                    continue;
                }
                spec = wrapper.element.as_ref();
            }
            let x = x.ok_or_else(|| format!("missing ONNX input {}", info.name))?;
            if let Some(spec) = spec {
                let spec = spec.tensor.as_ref().ok_or("expected a tensor input")?;
                if spec.dtype != 0 && dtype(spec.dtype)? != x.dtype() {
                    return Err(format!("wrong dtype for {}", info.name).into());
                }
                if let Some(shape) = &spec.shape {
                    if x.ndim() != shape.dims.len() {
                        return Err(format!("wrong rank for {}", info.name).into());
                    }
                    for (&d, dim) in x.shape().iter().zip(&shape.dims) {
                        if dim.size.is_some_and(|v| usize::try_from(v) != Ok(d))
                            || (!dim.symbol.is_empty()
                                && symbols.insert(&dim.symbol, d).is_some_and(|v| v != d))
                        {
                            return Err(format!("dimension mismatch for {}", info.name).into());
                        }
                    }
                }
            }
            values.insert(info.name.clone(), x.to(self.device));
        }
        for step in &self.steps {
            let node = &step.node;
            let args = node
                .inputs
                .iter()
                .map(|k| {
                    if k.is_empty() || absent.contains(k) {
                        Ok(None)
                    } else {
                        values
                            .get(k)
                            .map(Some)
                            .ok_or_else(|| format!("missing ONNX value {k}"))
                    }
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let ys = step
                .run(&args, &values, self.device, self.opset)
                .map_err(|e| format!("ONNX {} ({}): {e}", node.op, node.name))?;
            for (i, name) in node.outputs.iter().enumerate() {
                if name.is_empty() {
                    continue;
                }
                let y = ys
                    .get(i)
                    .ok_or_else(|| format!("missing output {i} for {}", node.op))?;
                values.insert(name.clone(), y.clone());
            }
        }
        self.outputs
            .iter()
            .map(|k| {
                values
                    .get(k)
                    .cloned()
                    .ok_or_else(|| format!("missing graph output {k}").into())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::proto::*;
    use super::*;
    fn value(name: &str) -> ValueInfo {
        ValueInfo {
            name: name.into(),
            ..Default::default()
        }
    }
    #[test]
    fn inline_model_and_optional_input() -> Result<()> {
        let input_type = Type {
            tensor: Some(TensorType {
                dtype: 1,
                shape: None,
            }),
            optional: None,
        };
        let opt = Type {
            optional: Some(Box::new(Wrapper {
                element: Some(input_type.clone()),
            })),
            tensor: None,
        };
        let model = Model {
            graph: Some(Graph {
                inputs: vec![
                    ValueInfo {
                        r#type: Some(input_type),
                        ..value("x")
                    },
                    ValueInfo {
                        r#type: Some(opt),
                        ..value("maybe")
                    },
                ],
                nodes: vec![
                    Node {
                        op: "Add".into(),
                        inputs: vec!["x".into(), "b".into()],
                        outputs: vec!["y".into()],
                        ..Default::default()
                    },
                    Node {
                        op: "OptionalHasElement".into(),
                        inputs: vec!["maybe".into()],
                        outputs: vec!["seen".into()],
                        ..Default::default()
                    },
                ],
                initializers: vec![ProtoTensor {
                    name: "b".into(),
                    dims: vec![2],
                    dtype: 1,
                    floats: vec![1., -2.],
                    ..Default::default()
                }],
                outputs: vec![value("y"), value("seen")],
                ..Default::default()
            }),
            opsets: vec![Opset {
                domain: String::new(),
                version: 18,
            }],
        };
        let bytes = model.encode_to_vec();
        let runner =
            OnnxRunner::from_tensor(&Tensor::from_slice(&bytes, [bytes.len()]), Device::Cpu)?;
        let mut inputs = StateDict::from([("x".into(), Tensor::from([1., 1.]))]);
        let first = runner.run(&inputs)?;
        assert_eq!(first["y"].to_vec()?, [2., -1.]);
        assert!(!first["seen"].item_as::<bool>()?);
        inputs.insert("maybe".into(), Tensor::ones([2]));
        assert!(runner.run(&inputs)?["seen"].item_as::<bool>()?);
        Ok(())
    }
    #[test]
    fn external_data_checks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let sub = dir.path().join("sub");
        fs::create_dir(&sub)?;
        fs::write(dir.path().join("w"), [7])?;
        fs::write(sub.join("w"), [2])?;
        let external = |name: &str, offset: &str| {
            ProtoTensor {
                name: "weight".into(),
                dtype: 2,
                dims: vec![1],
                location: 1,
                external: vec![
                    Entry {
                        key: "location".into(),
                        value: name.into(),
                    },
                    Entry {
                        key: "offset".into(),
                        value: offset.into(),
                    },
                ],
                ..Default::default()
            }
            .load(Some(&sub), Device::Cpu)
        };
        assert!(external("../w", "0").is_err());
        assert!(external("w", "1").is_err());
        assert_eq!(external("w", "0")?.to_bytes()?, [2]);
        Ok(())
    }
}
