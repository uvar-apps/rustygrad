use super::{Node, Step, dims, dtype};
use crate::{DType, Device, Result, Scalar, ScatterReduce, Tensor, nn::state::StateDict};

pub(super) struct Inputs<'a>(pub &'a [Option<&'a Tensor>]);
impl<'a> Inputs<'a> {
    pub fn opt(&self, i: usize) -> Option<&'a Tensor> {
        self.0.get(i).copied().flatten()
    }
    pub fn get(&self, i: usize) -> Result<&'a Tensor> {
        self.opt(i)
            .ok_or_else(|| format!("missing input {i}").into())
    }
    pub fn list(&self) -> Result<Vec<&'a Tensor>> {
        (0..self.0.len()).map(|i| self.get(i)).collect()
    }
    pub fn ints(&self, i: usize, default: &[i64]) -> Result<Vec<i64>> {
        match self.opt(i) {
            Some(t) => t.to_vec_as(),
            None => Ok(default.to_vec()),
        }
    }
}

pub(super) fn axis(a: i64, n: usize) -> Result<usize> {
    let i = if a < 0 { a + n as i64 } else { a };
    if i < 0 || i as usize >= n {
        return Err(format!("axis {a} out of range for rank {n}").into());
    }
    Ok(i as usize)
}

pub(super) fn normalized(ids: &Tensor, count: usize) -> Tensor {
    ids.less(&ids.scalar(0.))
        .where_cond(&(ids + ids.constant(Scalar::Int(count as i128))), ids)
}

pub(super) fn gather(x: &Tensor, ids: &Tensor, a: usize) -> Tensor {
    // Move the indexed axis to the front for lookup, then restore the prefix.
    let ids = normalized(ids, x.shape()[a]);
    if a == 0 {
        return x.lookup(&ids);
    }
    let order: Vec<_> = std::iter::once(a)
        .chain(0..a)
        .chain(a + 1..x.ndim())
        .collect();
    let out = x.permute(order).lookup(&ids);
    let b = ids.ndim();
    out.permute(
        (b..b + a)
            .chain(0..b)
            .chain(b + a..out.ndim())
            .collect::<Vec<_>>(),
    )
}

impl Step {
    fn constant(&self, device: Device) -> Result<Tensor> {
        let n = &self.node;
        if let Some(t) = self.constants.get("value") {
            return Ok(t.clone());
        }
        let value = if let Some(a) = n.attr("value_float") {
            Tensor::from_slice(&[a.float], [])
        } else if let Some(a) = n.attr("value_int") {
            Tensor::from_slice(&[a.int], [])
        } else if let Some(a) = n.attr("value_floats") {
            Tensor::from_slice(&a.floats, [a.floats.len()])
        } else if let Some(a) = n.attr("value_ints") {
            Tensor::from_slice(&a.ints, [a.ints.len()])
        } else {
            return Err("unsupported Constant value".into());
        };
        Ok(value.to(device))
    }
    fn control(&self, args: &Inputs, scope: &StateDict, device: Device) -> Result<Vec<Tensor>> {
        let branch = |name: &str| {
            self.branches
                .get(name)
                .ok_or_else(|| format!("missing {name}"))
        };
        if self.node.op == "If" {
            let cond = args.get(0)?.item_as::<bool>()?;
            return branch(if cond { "then_branch" } else { "else_branch" })?
                .execute(&StateDict::new(), scope);
        }
        let body = branch("body")?;
        let trips = args
            .opt(0)
            .map(Tensor::item_as::<i64>)
            .transpose()?
            .unwrap_or(i64::MAX);
        let mut cond = args
            .opt(1)
            .map(Tensor::item_as::<bool>)
            .transpose()?
            .unwrap_or(true);
        if args.0.len() < 2
            || body.inputs.len() != args.0.len()
            || body.outputs.len() + 1 < args.0.len()
        {
            return Err("invalid loop body".into());
        }
        let mut carried = (2..args.0.len())
            .map(|i| Ok(args.get(i)?.clone()))
            .collect::<Result<Vec<_>>>()?;
        let mut scans = vec![vec![]; body.outputs.len() - 1 - carried.len()];
        for i in 0..trips {
            if !cond {
                break;
            }
            let vars = [
                Tensor::from_slice(&[i], []).to(device),
                Tensor::from_slice(&[cond], []).to(device),
            ];
            let inputs = body
                .input_names()
                .map(str::to_owned)
                .zip(vars.into_iter().chain(carried))
                .collect();
            let outputs = body.execute(&inputs, scope)?;
            cond = outputs[0].item_as()?;
            let end = args.0.len() - 1;
            carried = outputs[1..end].to_vec();
            for (values, t) in scans.iter_mut().zip(&outputs[end..]) {
                values.push(t.clone());
            }
        }
        for values in scans {
            if values.is_empty() {
                return Err("cannot infer empty loop scan shape".into());
            }
            carried.push(Tensor::stack(&values.iter().collect::<Vec<_>>(), 0));
        }
        Ok(carried)
    }
    pub(super) fn run(
        &self,
        args: &[Option<&Tensor>],
        scope: &StateDict,
        device: Device,
        opset: i64,
    ) -> Result<Vec<Tensor>> {
        let n = &self.node;
        let op = n.op.as_str();
        let args = Inputs(args);
        if op == "Constant" {
            return Ok(vec![self.constant(device)?]);
        }
        if matches!(op, "If" | "Loop") {
            return self.control(&args, scope, device);
        }
        match op {
            "OptionalHasElement" => {
                return Ok(vec![
                    Tensor::from_slice(&[args.opt(0).is_some_and(|t| t.numel() > 0)], [])
                        .to(device),
                ]);
            }
            "OptionalGetElement" => {
                return Ok(vec![
                    args.opt(0)
                        .cloned()
                        .unwrap_or_else(|| Tensor::zeros([0]).to(device)),
                ]);
            }
            "QuantizeLinear"
            | "DynamicQuantizeLinear"
            | "DequantizeLinear"
            | "ConvInteger"
            | "QLinearMatMul"
            | "QLinearAdd"
            | "QLinearMul"
            | "QLinearConv"
            | "QLinearGlobalAveragePool" => return n.quantized(&args),
            "Gradient"
            | "Adagrad"
            | "Adam"
            | "Momentum"
            | "NegativeLogLikelihoodLoss"
            | "SoftmaxCrossEntropyLoss" => return n.training(&args, scope),
            _ => {}
        }
        let x = args.get(0)?;
        let y = || args.get(1);
        let z = || args.get(2);
        let a = n.int("axis", 0) as isize;
        let keep = n.int("keepdims", 1) != 0;
        let eps = n.float("epsilon", 1e-5);
        let out = match op {
            "Identity" => x.clone(),
            "Contiguous" => x.contiguous(),
            "Attention" | "RotaryEmbedding" => return n.attention(&args),
            "SkipLayerNormalization" | "EmbedLayerNormalization" => return n.fused_norm(&args),
            "ArrayFeatureExtractor"
            | "Compress"
            | "CenterCropPad"
            | "TensorScatter"
            | "GatherND"
            | "ScatterND" => n.indexed(x, &args)?,
            "ImageDecoder" => {
                let img = image::load_from_memory(&x.to_bytes()?)?;
                let (h, w) = (img.height() as usize, img.width() as usize);
                let mode = n.text("pixel_format", "RGB")?;
                let image = match mode {
                    "RGB" | "BGR" => {
                        Tensor::from_bytes(img.into_rgb8().into_raw(), [h, w, 3], DType::U8)
                    }
                    "Grayscale" => {
                        Tensor::from_bytes(img.into_luma8().into_raw(), [h, w, 1], DType::U8)
                    }
                    _ => return Err("unknown image format".into()),
                }
                .to(device);
                if mode == "BGR" {
                    image.flip(&[-1])
                } else {
                    image
                }
            }
            "EyeLike" => {
                let &[rows, cols] = x.shape() else {
                    return Err("expected rank two".into());
                };
                let col = Tensor::indices(cols, device).long();
                let row = Tensor::indices(rows, device).long().unsqueeze(1);
                let ty = if let Some(t) = n.attr("dtype") {
                    dtype(t.int.try_into()?)?
                } else {
                    x.dtype()
                };
                col.equal(&(&row + row.constant(Scalar::Int(n.int("k", 0) as i128))))
                    .cast(ty)
            }
            "Binarizer" => x.greater(&x.scalar(n.float("threshold", 0.))).float(),
            "Celu" => x.celu(n.float("alpha", 1.)),
            "Shrink" => {
                let bias = n.float("bias", 0.);
                let limit = n.float("lambd", 0.5);
                x.less(&x.scalar(-limit))
                    .where_cond(
                        &(x + bias),
                        &x.greater(&x.scalar(limit))
                            .where_cond(&(x - bias), &x.scalar(0.)),
                    )
                    .cast(x.dtype())
            }
            "BiasGelu" | "FastGelu" => {
                let h = if let Some(bias) = args.opt(1) {
                    x + bias
                } else {
                    x.clone()
                };
                if op == "FastGelu" || n.text("approximate", "none")? == "tanh" {
                    h.gelu()
                } else {
                    h.gelu_erf()
                }
            }
            "GroupNormalization" => {
                let groups = usize::try_from(n.int("num_groups", 0))?;
                if groups == 0 || !x.size(1).is_multiple_of(groups) {
                    return Err("invalid groups".into());
                }
                let data = x.unflatten(1, &[groups, x.size(1) / groups]);
                let axes: Vec<_> = (2..data.ndim() as isize).collect();
                let norm = data
                    .float()
                    .layernorm(&axes, eps)
                    .cast(x.dtype())
                    .reshape(x.shape());
                let param = |p: &Tensor| {
                    let mut shape = vec![1; x.ndim()];
                    shape[1] = x.size(1);
                    let p = if p.numel() == groups {
                        p.repeat_interleave(x.size(1) / groups, 0)
                    } else {
                        p.clone()
                    };
                    p.reshape(shape)
                };
                norm * param(y()?) + param(z()?)
            }
            "MeanVarianceNormalization" => {
                let axes = if n.attr("axes").is_none() {
                    vec![0, 2, 3]
                } else {
                    n.ints("axes").iter().map(|&a| a as isize).collect()
                };
                (x - x.mean_axes(&axes, true)) / (x.std(&axes, true, 0) + 1e-9)
            }
            "LRN" => {
                let size = usize::try_from(n.int("size", 0))?;
                if size == 0 || x.ndim() < 2 {
                    return Err("invalid LRN window".into());
                }
                let mut pad = vec![(0, 0); x.ndim()];
                pad[1] = ((size - 1) / 2, size / 2);
                let mean = x
                    .square()
                    .pad(&pad)
                    .unfold(1, size, 1, 1)
                    .mean_axes(&[-1], false);
                x / (mean * n.float("alpha", 1e-4) + n.float("bias", 1.))
                    .powf(n.float("beta", 0.75))
            }
            "BlackmanWindow" | "HammingWindow" | "HannWindow" => {
                let len = usize::try_from(x.item_as::<i64>()?)?;
                let period = if n.int("periodic", 1) != 0 {
                    len
                } else {
                    len.saturating_sub(1)
                };
                let phase = Tensor::indices(len, device).float()
                    * (std::f32::consts::TAU / period.max(1) as f32);
                let (a, b, c) = match op {
                    "BlackmanWindow" => (0.42, 0.5, 0.08),
                    "HammingWindow" => (25. / 46., 21. / 46., 0.),
                    _ => (0.5, 0.5, 0.),
                };
                (a - b * phase.cos() + c * (phase * 2.).cos())
                    .cast(dtype(n.int("output_datatype", 1).try_into()?)?)
            }
            "MaxUnpool" => n.unpool(x, &args)?,
            "AffineGrid" => n.affine(x, y()?)?,
            "Upsample" => return n.spatial(x, &args),
            "ConstantOfShape" => {
                let shape = dims(&x.to_vec_as()?)?;
                if let Some(c) = self.constants.get("value") {
                    c.reshape([]).expand(shape)
                } else {
                    Tensor::zeros(shape).to(device)
                }
            }
            "Cast" => x.cast(dtype(n.int("to", 0).try_into()?)?),
            "CastLike" => x.cast(y()?.dtype()),
            "Abs" => x.abs(),
            "Acos" => x.acos(),
            "Acosh" => x.acosh(),
            "Asin" => x.asin(),
            "Asinh" => x.asinh(),
            "Atan" => x.atan(),
            "Atanh" => x.atanh(),
            "Ceil" => x.ceil(),
            "Cos" => x.cos(),
            "Cosh" => x.cosh(),
            "Erf" => x.erf(),
            "Exp" => x.exp(),
            "Floor" => x.floor(),
            "IsNaN" => x.isnan(),
            "Log" => x.log(),
            "Mish" => x.mish(),
            "Relu" => x.relu(),
            "Round" => x.round(),
            "Sign" => x.sign(),
            "Sigmoid" => x.sigmoid(),
            "Sin" => x.sin(),
            "Sinh" => x.sinh(),
            "Softsign" => x.softsign(),
            "Sqrt" => x.sqrt(),
            "Tan" => x.tan(),
            "Tanh" => x.tanh(),
            "Not" => x.logical_not(),
            "BitwiseNot" => x.bitwise_not(),
            "HardSwish" => x.hardswish(),
            "Reciprocal" => x.reciprocal(),
            "Neg" => -x,
            "Add" => x + y()?,
            "Sub" => x - y()?,
            "Mul" => x * y()?,
            "Div" => {
                if x.dtype().is_int() {
                    x.trunc_div(y()?)
                } else {
                    x / y()?
                }
            }
            "Mod" => {
                if n.int("fmod", 0) == 1 {
                    x.fmod(y()?)
                } else {
                    x.modulo(y()?)
                }
            }
            "Pow" => x.pow(y()?).cast(x.dtype()),
            "BitShift" => {
                if n.text("direction", "")? == "LEFT" {
                    x.lshift(y()?)
                } else {
                    x.rshift(y()?)
                }
            }
            "And" | "BitwiseAnd" => x.bitwise_and(y()?),
            "Or" | "BitwiseOr" => x.bitwise_or(y()?),
            "Xor" | "BitwiseXor" => x.bitwise_xor(y()?),
            "Where" => x.where_cond(y()?, z()?),
            "Equal" => x.equal(y()?),
            "Less" => x.less(y()?),
            "LessOrEqual" => x.less_equal(y()?),
            "Greater" => x.greater(y()?),
            "GreaterOrEqual" => x.greater_equal(y()?),
            "MatMul" => x.matmul(y()?),
            "MatMulInteger" => {
                let offset =
                    |t: &Tensor, i| args.opt(i).map_or_else(|| t.int(), |p| t.int() - p.int());
                offset(x, 2).matmul(&offset(y()?, 3))
            }
            "Gemm" => {
                let left = if n.int("transA", 0) == 1 {
                    x.t()
                } else {
                    x.clone()
                };
                let right = if n.int("transB", 0) == 1 {
                    y()?.t()
                } else {
                    y()?.clone()
                };
                let v = left.matmul(&right) * n.float("alpha", 1.);
                if let Some(c) = args.opt(2) {
                    v + c * n.float("beta", 1.)
                } else {
                    v
                }
            }
            "Einsum" => Tensor::einsum(n.text("equation", "")?, &args.list()?),
            "Sum" | "Mean" | "Min" | "Max" => {
                let mut result = x.clone();
                for other in &args.list()?[1..] {
                    result = match op {
                        "Min" => result.minimum(other),
                        "Max" => result.maximum(other),
                        _ => result + *other,
                    };
                }
                if op == "Mean" {
                    result / args.0.len() as f32
                } else {
                    result
                }
            }
            "Clip" => {
                let mut v = x.clone();
                for (i, key) in [(1, "min"), (2, "max")] {
                    if let Some(bound) = args
                        .opt(i)
                        .cloned()
                        .or_else(|| n.attr(key).map(|a| x.scalar(a.float)))
                    {
                        v = if i == 1 {
                            v.maximum(&bound)
                        } else {
                            v.minimum(&bound)
                        };
                    }
                }
                v
            }
            "LeakyRelu" => x.leaky_relu(n.float("alpha", 0.01)),
            "Elu" => x.elu(n.float("alpha", 1.)),
            "Selu" => x.elu(n.float("alpha", 1.6732632)) * n.float("gamma", 1.050701),
            "PRelu" => x.less(&x.scalar(0.)).where_cond(&(x * y()?), x),
            "HardSigmoid" => x.hardsigmoid(n.float("alpha", 0.2), n.float("beta", 0.5)),
            "ThresholdedRelu" => x
                .greater(&x.scalar(n.float("alpha", 1.)))
                .where_cond(x, &x.scalar(0.)),
            "Softplus" => x.softplus(1.),
            "Gelu" => {
                if n.text("approximate", "none")? == "tanh" {
                    x.gelu()
                } else {
                    x.gelu_erf()
                }
            }
            "Swish" => x * (x * n.float("alpha", 1.)).sigmoid(),
            "IsInf" => {
                let inf = x.isinf();
                match (n.int("detect_positive", 1), n.int("detect_negative", 1)) {
                    (0, 0) => inf.zeros_like(),
                    (0, _) => inf.bitwise_and(&x.less(&x.scalar(0.))),
                    (_, 0) => inf.bitwise_and(&x.greater(&x.scalar(0.))),
                    _ => inf,
                }
            }
            "Softmax" | "LogSoftmax" | "Hardmax" => {
                let dim_arg = n.int("axis", if opset < 13 { 1 } else { -1 }) as isize;
                let (data, dim) = if opset < 13 {
                    (x.flatten(dim_arg), -1)
                } else {
                    (x.clone(), dim_arg)
                };
                match op {
                    "LogSoftmax" => data.log_softmax(dim),
                    "Hardmax" => data
                        .argmax(Some(dim), true)
                        .equal(&Tensor::indices(data.size(dim), device).reshape({
                            let mut shape = vec![1; data.ndim()];
                            shape[axis(dim as i64, data.ndim())?] = data.size(dim);
                            shape
                        }))
                        .cast(data.dtype()),
                    _ => data.softmax(dim),
                }
                .reshape(x.shape())
            }
            "ArgMax" | "ArgMin" => {
                let last = n.int("select_last_index", 0) != 0;
                let data = if last { x.flip(&[a]) } else { x.clone() };
                let id = if op == "ArgMax" {
                    data.argmax(Some(a), keep)
                } else {
                    data.argmin(Some(a), keep)
                }
                .long();
                if last {
                    id.constant(Scalar::Int(x.size(a) as i128 - 1)) - id
                } else {
                    id
                }
            }
            "TopK" => {
                let k = if let Some(t) = args.opt(1) {
                    t.item_as::<i64>()?
                } else {
                    n.int("k", 0)
                };
                let (v, i) = x.topk(
                    usize::try_from(k)?,
                    n.int("axis", -1) as isize,
                    n.int("largest", 1) != 0,
                );
                return Ok(vec![v, i.long()]);
            }
            "CumSum" => {
                let a = y()?.item_as::<i64>()? as isize;
                let reverse = |t: &Tensor| {
                    if n.int("reverse", 0) != 0 {
                        t.flip(&[a])
                    } else {
                        t.clone()
                    }
                };
                let v = reverse(x);
                let sum = v.cumsum(a);
                reverse(&if n.int("exclusive", 0) != 0 {
                    sum - v
                } else {
                    sum
                })
            }
            "NonZero" => x.nonzero()?.t().long(),
            "Trilu" => {
                let offset = args
                    .opt(1)
                    .map(Tensor::item_as::<i32>)
                    .transpose()?
                    .unwrap_or(0);
                if n.int("upper", 1) != 0 {
                    x.triu(offset)
                } else {
                    x.tril(offset)
                }
            }
            "Gather" => gather(x, y()?, axis(a as i64, x.ndim())?),
            "GatherElements" => x.gather(a, &normalized(y()?, x.size(a))),
            "ScatterElements" | "Scatter" => {
                let index = normalized(y()?, x.size(a));
                let kind = match n.text("reduction", "none")? {
                    "none" => ScatterReduce::Replace,
                    "add" => ScatterReduce::Sum,
                    "mul" => ScatterReduce::Prod,
                    "min" => ScatterReduce::Min,
                    "max" => ScatterReduce::Max,
                    _ => return Err("unsupported scatter reduction".into()),
                };
                x.scatter_reduce(a, &index, z()?, kind, true)
            }
            "OneHot" => {
                let depth = usize::try_from(y()?.item_as::<i64>()?)?;
                let pos = axis(n.int("axis", -1), x.ndim() + 1)?;
                let mask = normalized(x, depth).one_hot(depth).bool().permute(
                    (0..pos)
                        .chain([x.ndim()])
                        .chain(pos..x.ndim())
                        .collect::<Vec<_>>(),
                );
                mask.where_cond(&z()?.select(0, 1), &z()?.select(0, 0))
            }
            "Dropout" => {
                if args
                    .opt(2)
                    .map(Tensor::item_as::<bool>)
                    .transpose()?
                    .unwrap_or(false)
                {
                    return Err("training Dropout is unsupported".into());
                }
                return Ok(vec![x.clone(), x.ones_like().bool()]);
            }
            "BatchNormalization" => {
                if n.int("training_mode", 0) != 0 {
                    return Err("training BatchNormalization is unsupported".into());
                }
                x.batchnorm(
                    Some(y()?),
                    Some(z()?),
                    args.get(3)?,
                    &(args.get(4)? + eps).rsqrt(),
                    1,
                )
            }
            "InstanceNormalization" => {
                let axes: Vec<_> = (2..x.ndim() as isize).collect();
                let mut shape = vec![1; x.ndim()];
                shape[1] = x.size(1);
                x.layernorm(&axes, eps) * y()?.reshape(&shape) + z()?.reshape(&shape)
            }
            "LayerNormalization" | "RMSNormalization" => {
                let axes: Vec<_> =
                    (axis(n.int("axis", -1), x.ndim())? as isize..x.ndim() as isize).collect();
                let t = x.cast(x.dtype().promote(DType::F32));
                let mean = if op == "LayerNormalization" {
                    t.mean_axes(&axes, true)
                } else {
                    t.scalar(0.)
                };
                let centered = &t - &mean;
                let inv = (centered.square().mean_axes(&axes, true) + eps).rsqrt();
                let mut out = (centered * &inv).cast(x.dtype()) * y()?;
                if let Some(bias) = args.opt(2) {
                    out = out + bias;
                }
                return Ok(vec![out, mean, inv]);
            }
            "LpNormalization" => {
                x.normalize(n.int("p", 2) as f32, n.int("axis", -1) as isize, 1e-12)
            }
            name if name.starts_with("Reduce") => n.reduce(x, &args)?,
            "Conv" | "ConvTranspose" | "MaxPool" | "AveragePool" | "GlobalAveragePool"
            | "GlobalMaxPool" | "DepthToSpace" | "SpaceToDepth" | "Resize" => {
                return n.spatial(x, &args);
            }
            _ => return n.movement(x, &args),
        };
        Ok(vec![out])
    }
}

impl Node {
    fn reduce(&self, x: &Tensor, args: &Inputs) -> Result<Tensor> {
        let op = self.op.as_str();
        let selected = args.ints(1, self.ints("axes"))?;
        let keep = self.int("keepdims", 1) != 0;
        if selected.is_empty() && self.int("noop_with_empty_axes", 0) == 1 {
            return Ok(x.clone());
        }
        let mut axes = selected
            .iter()
            .map(|&a| axis(a, x.ndim()))
            .collect::<Result<Vec<_>>>()?;
        if axes.is_empty() {
            axes.extend(0..x.ndim());
        }
        axes.sort_unstable();
        let mut out = match op {
            "ReduceL1" => x.abs(),
            "ReduceL2" | "ReduceSumSquare" => x.square(),
            _ => x.clone(),
        };
        for a in axes.into_iter().rev() {
            let a = a as isize;
            out = match op {
                "ReduceLogSumExp" => out.logsumexp(a, keep),
                "ReduceMean" => out.mean_axes(&[a], keep),
                "ReduceMin" => out.min_axis(a, keep),
                "ReduceMax" => out.max_axis(a, keep),
                "ReduceProd" => out.prod_axis(a, keep),
                "ReduceSum" | "ReduceSumSquare" | "ReduceLogSum" | "ReduceL1" | "ReduceL2" => {
                    out.sum_axis(a, keep)
                }
                _ => return Err(format!("unsupported reduction {op}").into()),
            };
        }
        Ok(match op {
            "ReduceL2" => out.sqrt(),
            "ReduceLogSum" => out.log(),
            _ => out,
        }
        .cast(x.dtype()))
    }
}
