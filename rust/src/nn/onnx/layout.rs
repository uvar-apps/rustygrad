use super::{
    Node, dims,
    ops::{Inputs, axis, gather},
};
use crate::{Result, Scalar, Tensor, tensor::broadcast};

fn bound(i: i64, n: i64, reverse: bool) -> i64 {
    let lo = if reverse { -1 } else { 0 };
    let hi = if reverse { n - 1 } else { n };
    if i < 0 {
        (i + n).clamp(lo, hi)
    } else {
        i.clamp(lo, hi)
    }
}

impl Node {
    fn slice(&self, x: &Tensor, args: &Inputs) -> Result<Tensor> {
        let starts = args.ints(1, self.ints("starts"))?;
        let ends = args.ints(2, self.ints("ends"))?;
        let mut axes = args.ints(3, self.ints("axes"))?;
        let mut steps = args.ints(4, self.ints("steps"))?;
        if axes.is_empty() {
            axes.extend(0..starts.len() as i64);
        }
        if steps.is_empty() {
            steps.resize(starts.len(), 1);
        }
        if [ends.len(), axes.len(), steps.len()]
            .iter()
            .any(|&n| n != starts.len())
        {
            return Err("slice length mismatch".into());
        }
        let mut data = x.clone();
        for (i, &a) in axes.iter().enumerate() {
            let a = axis(a, x.ndim())?;
            let step = steps[i];
            if step == 0 {
                return Err("zero slice step".into());
            }
            let n = data.shape()[a] as i64;
            let start = bound(starts[i], n, step < 0);
            let end = bound(ends[i], n, step < 0);
            let span = if step > 0 { end - start } else { start - end };
            let count = (span.max(0) as usize).div_ceil(step.unsigned_abs() as usize);
            data = if step == 1 {
                data.narrow(a as isize, start as usize, count)
            } else {
                let ids = Tensor::indices(count, x.device()).long();
                let index = &ids * ids.constant(Scalar::Int(step as i128))
                    + ids.constant(Scalar::Int(start as i128));
                gather(&data, &index, a)
            };
        }
        Ok(data)
    }
    fn pad(&self, x: &Tensor, args: &Inputs) -> Result<Tensor> {
        let mut axes = args.ints(3, &[])?;
        if axes.is_empty() {
            axes.extend(0..x.ndim() as i64);
        }
        let pads = args.ints(1, self.ints("pads"))?;
        if pads.len() != axes.len() * 2 {
            return Err("bad padding rank".into());
        }
        let mode = self.text("mode", "constant")?;
        let mut pad = vec![(0, 0); x.ndim()];
        let mut out = x.clone();
        for (i, &a) in axes.iter().enumerate() {
            let a = axis(a, x.ndim())?;
            let (before, after) = (pads[i], pads[i + axes.len()]);
            let crop = before.min(0).unsigned_abs() as usize;
            let size = out.shape()[a]
                .checked_sub(crop)
                .and_then(|v| v.checked_sub(after.min(0).unsigned_abs() as usize))
                .ok_or("excessive crop")?;
            if size != out.shape()[a] {
                out = out.narrow(a as isize, crop, size);
            }
            let (left, right) = (before.max(0), after.max(0));
            if left == 0 && right == 0 {
                continue;
            }
            if mode == "constant" {
                pad[a] = (left as usize, right as usize);
                continue;
            }
            let n = size as i64;
            if n == 0 || (n == 1 && mode == "reflect") {
                return Err("invalid padding extent".into());
            }
            let count = size
                .checked_add(left as usize)
                .and_then(|v| v.checked_add(right as usize))
                .ok_or("padding overflow")?;
            let ids = Tensor::indices(count, x.device()).long();
            let shift = &ids - ids.constant(Scalar::Int(left as i128));
            let limit = ids.constant(Scalar::Int(n as i128 - 1));
            let ids = match mode {
                "edge" => shift.maximum(&ids.scalar(0.)).minimum(&limit),
                "wrap" => shift.modulo(&(&limit + limit.scalar(1.))),
                "reflect" => &limit - (shift.modulo(&(&limit * limit.scalar(2.))) - &limit).abs(),
                _ => return Err("unknown padding mode".into()),
            };
            out = gather(&out, &ids, a);
        }
        if mode != "constant" {
            return Ok(out);
        }
        if let Some(value) = args.opt(2) {
            Ok(out
                .ones_like()
                .bool()
                .pad(&pad)
                .where_cond(&out.pad(&pad), &value.reshape([])))
        } else {
            Ok(out.pad_value(&pad, self.float("value", 0.)))
        }
    }

    pub(super) fn movement(&self, x: &Tensor, args: &Inputs) -> Result<Vec<Tensor>> {
        let rank = x.ndim();
        let a = self.int("axis", 0);
        let y = match self.op.as_str() {
            "Shape" => {
                let start = bound(self.int("start", 0), rank as i64, false) as usize;
                let end = bound(self.int("end", rank as i64), rank as i64, false) as usize;
                let dims: Vec<_> = x.shape()[start.min(end)..end]
                    .iter()
                    .map(|&v| v as i64)
                    .collect();
                Tensor::from_slice(&dims, [dims.len()]).to(x.device())
            }
            "Size" => Tensor::from_slice(&[x.numel() as i64], []).to(x.device()),
            "Reshape" => {
                let mut dims = args.ints(1, self.ints("shape"))?;
                let mut size = 1usize;
                let mut infer = None;
                for (i, d) in dims.iter_mut().enumerate() {
                    if self.int("allowzero", 0) == 0 && *d == 0 {
                        *d = *x.shape().get(i).ok_or("missing shape dimension")? as i64;
                    }
                    if *d == -1 {
                        if infer.replace(i).is_some() {
                            return Err("multiple inferred dimensions".into());
                        }
                    } else {
                        size = size
                            .checked_mul((*d).try_into()?)
                            .ok_or("reshape overflow")?;
                    }
                }
                if let Some(i) = infer {
                    if size == 0 || !x.numel().is_multiple_of(size) {
                        return Err("invalid inferred shape".into());
                    }
                    dims[i] = (x.numel() / size) as i64;
                } else if x.numel() != size {
                    return Err("reshape changes size".into());
                }
                x.reshape(super::dims(&dims)?)
            }
            "Flatten" => {
                let axis = self.int("axis", 1);
                let at = if axis == rank as i64 {
                    rank
                } else {
                    super::ops::axis(axis, rank)?
                };
                x.reshape([
                    x.shape()[..at].iter().product(),
                    x.shape()[at..].iter().product(),
                ])
            }
            "Expand" => x.expand(broadcast(x.shape(), &dims(&args.ints(1, &[])?)?)),
            "Tile" => x.repeat(&dims(&args.ints(1, &[])?)?),
            "Transpose" => {
                let mut perm = dims(self.ints("perm"))?;
                if perm.is_empty() {
                    perm.extend((0..rank).rev());
                }
                x.permute(perm)
            }
            "Unsqueeze" | "Squeeze" => {
                let unsqueeze = self.op == "Unsqueeze";
                let axes = args.ints(1, self.ints("axes"))?;
                let ndim = if unsqueeze { rank + axes.len() } else { rank };
                let mut axes = axes
                    .into_iter()
                    .map(|a| axis(a, ndim))
                    .collect::<Result<Vec<_>>>()?;
                axes.sort_unstable();
                if axes.windows(2).any(|w| w[0] == w[1]) {
                    return Err("duplicate axes".into());
                }
                let mut out = x.clone();
                if unsqueeze {
                    for a in axes {
                        out = out.unsqueeze(a as isize);
                    }
                } else if axes.is_empty() {
                    out = out.squeeze(None);
                } else {
                    for a in axes.into_iter().rev() {
                        if out.shape()[a] != 1 {
                            return Err("cannot squeeze non-singleton".into());
                        }
                        out = out.squeeze(Some(a as isize));
                    }
                }
                out
            }
            "Concat" => Tensor::cat(&args.list()?, a as isize),
            "Split" => {
                let mut sizes = dims(&args.ints(1, self.ints("split"))?)?;
                let len = x.shape()[axis(a, rank)?];
                let count = self.outputs.len();
                if sizes.is_empty() {
                    if count == 0 {
                        return Err("empty split".into());
                    }
                    let width = len.div_ceil(count);
                    sizes = vec![width; count];
                    sizes[count - 1] =
                        len.checked_sub((count - 1) * width).ok_or("uneven split")?;
                }
                if sizes.len() != count
                    || sizes.iter().try_fold(0usize, |v, &s| v.checked_add(s)) != Some(len)
                {
                    return Err("invalid split sizes".into());
                }
                let mut offset = 0;
                return Ok(sizes
                    .into_iter()
                    .map(|s| {
                        let start = offset;
                        offset += s;
                        x.narrow(a as isize, start, s)
                    })
                    .collect());
            }
            "Slice" => self.slice(x, args)?,
            "Pad" => self.pad(x, args)?,
            "Range" => {
                let (limit, delta) = (args.get(1)?, args.get(2)?);
                let len = if x.is_floating_point() {
                    let n = ((limit.item_as::<f64>()? - x.item_as::<f64>()?)
                        / delta.item_as::<f64>()?)
                    .ceil();
                    if !n.is_finite() || n > isize::MAX as f64 {
                        return Err("invalid range".into());
                    }
                    n.max(0.) as usize
                } else {
                    let diff = limit.item_as::<i64>()? as i128 - x.item_as::<i64>()? as i128;
                    let d = delta.item_as::<i64>()? as i128;
                    if d == 0 {
                        return Err("zero range step".into());
                    }
                    if diff.signum() != d.signum() {
                        0
                    } else {
                        usize::try_from(diff.unsigned_abs().div_ceil(d.unsigned_abs()))?
                    }
                };
                Tensor::indices(len, x.device()).cast(x.dtype()) * delta + x
            }
            op => return Err(format!("unsupported operator {op}").into()),
        };
        Ok(vec![y])
    }
}
