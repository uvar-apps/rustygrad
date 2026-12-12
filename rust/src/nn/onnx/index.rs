use super::{
    Node, dims,
    ops::{Inputs, axis, gather, normalized},
};
use crate::{Result, Scalar, ScatterReduce, Tensor};

impl Node {
    // Flatten the indexed prefix to a single row ID. Trailing dimensions
    // stay together during both indexed reads and scatter reductions.
    pub(super) fn indexed(&self, x: &Tensor, args: &Inputs) -> Result<Tensor> {
        let ids = args.get(1)?;
        match self.op.as_str() {
            "ArrayFeatureExtractor" => return Ok(gather(x, ids, x.ndim() - 1)),
            "Compress" => {
                let (data, a) = if let Some(attr) = self.attr("axis") {
                    (x.clone(), axis(attr.int, x.ndim())?)
                } else {
                    (x.reshape([x.numel()]), 0)
                };
                let n = data.shape()[a].min(ids.numel());
                let rows =
                    Tensor::indices(n, x.device()).masked_select(&ids.narrow(0, 0, n), None, 0.)?;
                return Ok(gather(&data, &rows, a));
            }
            "CenterCropPad" => {
                let target = dims(&ids.to_vec_as()?)?;
                let axes = if self.attr("axes").is_none() {
                    (0..x.ndim() as i64).collect::<Vec<_>>()
                } else {
                    self.ints("axes").to_vec()
                };
                if axes.len() != target.len() {
                    return Err("crop shape length mismatch".into());
                }
                let mut out = x.clone();
                let mut pads = vec![(0, 0); x.ndim()];
                for (&a, s) in axes.iter().zip(target) {
                    let a = axis(a, x.ndim())?;
                    let n = out.shape()[a];
                    if s < n {
                        out = out.narrow(a as isize, (n - s) / 2, s);
                    } else {
                        pads[a] = ((s - n) / 2, (s - n).div_ceil(2));
                    }
                }
                return Ok(out.pad(&pads));
            }
            "TensorScatter" => {
                let updates = ids;
                let pos = args.get(2)?.long();
                if x.ndim() < 3 || updates.ndim() != x.ndim() {
                    return Err("expected batched updates".into());
                }
                let mut shape = vec![1; x.ndim()];
                shape[0] = x.size(0);
                let offsets = pos.reshape(&shape);
                let mut rows = offsets
                    + Tensor::indices(updates.size(-2), x.device())
                        .long()
                        .unsqueeze(-1);
                if self.text("mode", "default")? == "circular" {
                    rows = rows.modulo(&rows.constant(Scalar::Int(x.size(-2) as i128)));
                }
                return Ok(x.scatter(-2, &rows.expand(updates.shape()), updates));
            }
            _ => {}
        }
        let batch = usize::try_from(self.int("batch_dims", 0))?;
        if ids.ndim() <= batch || batch > x.ndim() || ids.shape()[..batch] != x.shape()[..batch] {
            return Err("incompatible batch dims".into());
        }
        let depth = ids.size(-1);
        if depth == 0 || depth > x.ndim() - batch {
            return Err("bad index depth".into());
        }
        let shape = &ids.shape()[..ids.ndim() - 1];
        let mut prefix = vec![1; shape.len()];
        prefix[..batch].copy_from_slice(&shape[..batch]);
        let mut rows = prefix.iter().product();
        let mut index = Tensor::indices(rows, x.device())
            .long()
            .reshape(prefix)
            .expand(shape);
        for j in 0..depth {
            let d = x.shape()[batch + j];
            let next = normalized(&ids.select(-1, j as isize).long(), d);
            index = &index * index.constant(Scalar::Int(d as i128)) + next;
            rows *= d;
        }
        let tail = &x.shape()[batch + depth..];
        let data = x.reshape([&[rows], tail].concat());
        if self.op == "GatherND" {
            return Ok(data.lookup(&index));
        }
        let updates = args.get(2)?;
        if updates.shape() != [shape, tail].concat() {
            return Err("scatter update shape mismatch".into());
        }
        let width = tail.iter().product();
        let n = index.numel();
        let mode = match self.text("reduction", "none")? {
            "none" => ScatterReduce::Replace,
            "add" => ScatterReduce::Sum,
            "mul" => ScatterReduce::Prod,
            "max" => ScatterReduce::Max,
            "min" => ScatterReduce::Min,
            _ => return Err("invalid scatter reduction".into()),
        };
        Ok(data
            .reshape([rows, width])
            .scatter_reduce(
                0,
                &index.reshape([n, 1]).expand([n, width]),
                &updates.reshape([n, width]),
                mode,
                true,
            )
            .reshape(x.shape()))
    }
}
