use super::{Node, dims, ops::Inputs};
use crate::{Conv2dOptions, Interpolation, Result, Tensor};

impl Node {
    fn pair(&self, key: &str, default: [usize; 2]) -> Result<[usize; 2]> {
        if self.attr(key).is_none() {
            return Ok(default);
        }
        dims(self.ints(key))?
            .try_into()
            .map_err(|_| format!("expected two {key}").into())
    }
    fn rearrange_channels(&self, x: &Tensor) -> Result<Tensor> {
        let &[n, c, h, w] = x.shape() else {
            return Err("expected NCHW".into());
        };
        let b = usize::try_from(self.int("blocksize", 0))?;
        if b == 0 {
            return Err("missing blocksize".into());
        }
        if self.op == "SpaceToDepth" {
            if !h.is_multiple_of(b) || !w.is_multiple_of(b) {
                return Err("invalid space-to-depth block".into());
            }
            return Ok(x
                .reshape([n, c, h / b, b, w / b, b])
                .permute([0, 3, 5, 1, 2, 4])
                .reshape([n, c * b * b, h / b, w / b]));
        }
        if !c.is_multiple_of(b) || !(c / b).is_multiple_of(b) {
            return Err("invalid depth-to-space block".into());
        }
        let d = c / b / b;
        let out = match self.text("mode", "DCR")? {
            "CRD" => x.reshape([n, d, b, b, h, w]).permute([0, 1, 4, 2, 5, 3]),
            "DCR" => x.reshape([n, b, b, d, h, w]).permute([0, 3, 4, 1, 5, 2]),
            _ => return Err("invalid depth-to-space mode".into()),
        };
        Ok(out.reshape([n, d, h * b, w * b]))
    }

    fn resize(&self, x: &Tensor, args: &Inputs) -> Result<Tensor> {
        if self.attr("axes").is_some() || self.int("antialias", 0) != 0 {
            return Err("unsupported Resize options".into());
        }
        let size = if let Some(t) = args.opt(3) {
            dims(&t.to_vec_as()?)?
        } else {
            let scales = args.get(if args.0.len() == 2 { 1 } else { 2 })?.to_vec()?;
            x.shape()
                .iter()
                .zip(scales)
                .map(|(&d, r)| (d as f32 * r).floor() as usize)
                .collect()
        };
        if size.len() != x.ndim() || size.contains(&0) {
            return Err("invalid resize shape".into());
        }
        let first = size
            .iter()
            .zip(x.shape())
            .take_while(|(a, b)| a == b)
            .count();
        if first == size.len() {
            return Ok(x.clone());
        }
        let transform = self.text(
            "coordinate_transformation_mode",
            if args.0.len() == 2 {
                "asymmetric"
            } else {
                "half_pixel"
            },
        )?;
        let mode = match (
            self.text("mode", "nearest")?,
            transform,
            self.text(
                "nearest_mode",
                if args.0.len() == 2 {
                    "floor"
                } else {
                    "round_prefer_floor"
                },
            )?,
        ) {
            ("linear", "half_pixel" | "align_corners", _) => Interpolation::Linear,
            ("nearest", "asymmetric", "floor") => Interpolation::Nearest,
            ("nearest", "half_pixel", "round_prefer_ceil") => Interpolation::NearestExact,
            ("nearest", "half_pixel", "round_prefer_floor") => {
                let mut data = x.clone();
                for (a, &len) in size.iter().enumerate().skip(first) {
                    if len == x.shape()[a] {
                        continue;
                    }
                    let ids = Tensor::indices(len, x.device()).float();
                    let index = ((ids + 0.5) * (x.shape()[a] as f32 / len as f32) - 1.)
                        .ceil()
                        .int();
                    data = super::ops::gather(&data, &index, a);
                }
                return Ok(data);
            }
            _ => return Err("unsupported resize mode".into()),
        };
        Ok(x.interpolate(&size[first..], mode, transform == "align_corners"))
    }

    pub(super) fn spatial(&self, x: &Tensor, args: &Inputs) -> Result<Vec<Tensor>> {
        let op = self.op.as_str();
        let axes: Vec<_> = (2..x.ndim() as isize).collect();
        match op {
            "GlobalAveragePool" => return Ok(vec![x.mean_axes(&axes, true)]),
            "GlobalMaxPool" => {
                return Ok(vec![
                    axes.iter().fold(x.clone(), |t, &a| t.max_axis(a, true)),
                ]);
            }
            "DepthToSpace" | "SpaceToDepth" => return Ok(vec![self.rearrange_channels(x)?]),
            "Resize" | "Upsample" => return Ok(vec![self.resize(x, args)?]),
            _ => {}
        }
        if !matches!(x.ndim(), 3 | 4) {
            return Err("expected a 1D or 2D spatial operator".into());
        }
        let conv = matches!(op, "Conv" | "ConvTranspose");
        let one = x.ndim() == 3;
        let pair = |key: &str, default: usize| -> Result<[usize; 2]> {
            if one && self.attr(key).is_some() {
                let [v] = self.ints(key) else {
                    return Err("expected a 1D parameter".into());
                };
                Ok([default, usize::try_from(*v)?])
            } else {
                self.pair(key, [default; 2])
            }
        };
        let expand = |t: &Tensor| if one { t.unsqueeze(-2) } else { t.clone() };
        let x = expand(x);
        let weight = if conv {
            Some(expand(args.get(1)?))
        } else {
            None
        };
        let kernel = if let Some(w) = &weight {
            if w.ndim() != 4 {
                return Err("expected a matching weight rank".into());
            }
            [w.size(-2), w.size(-1)]
        } else {
            pair("kernel_shape", 1)?
        };
        let stride = pair("strides", 1)?;
        let dilation = pair("dilations", 1)?;
        if kernel.contains(&0) || stride.contains(&0) || dilation.contains(&0) {
            return Err("invalid window".into());
        }
        let mut pads = match dims(self.ints("pads"))?.as_slice() {
            [] => [(0, 0); 2],
            &[l, r] if one => [(0, 0), (l, r)],
            &[t, l, b, r] if !one => [(t, b), (l, r)],
            _ => return Err("invalid spatial pads".into()),
        };
        let auto = self.text("auto_pad", "NOTSET")?;
        if !matches!(auto, "NOTSET" | "VALID" | "SAME_LOWER" | "SAME_UPPER") {
            return Err("unknown auto_pad".into());
        }
        let extra = pair("output_padding", 0)?;
        let mut ceil_extra = [0; 2];
        for i in 0..2 {
            let dim = x.shape()[i + 2];
            let effective = (kernel[i] - 1) * dilation[i] + 1;
            if auto.starts_with("SAME_") {
                let total = if op == "ConvTranspose" {
                    (effective + extra[i]).saturating_sub(stride[i])
                } else {
                    (dim.div_ceil(stride[i]).saturating_sub(1) * stride[i] + effective)
                        .saturating_sub(dim)
                };
                let low = if auto == "SAME_UPPER" {
                    total / 2
                } else {
                    total.div_ceil(2)
                };
                pads[i] = (low, total - low);
            }
            if !conv && self.int("ceil_mode", 0) != 0 {
                let (l, r) = pads[i];
                let span = (dim + l + r)
                    .checked_sub(effective)
                    .ok_or("kernel exceeds input")?;
                let last = span.div_ceil(stride[i]) * stride[i];
                if last < dim + l {
                    ceil_extra[i] = last - span;
                }
            }
        }
        let padding = [(0, 0), (0, 0), pads[0], pads[1]];
        let mut outs = if let Some(w) = weight {
            let groups = usize::try_from(self.int("group", 1))?;
            if groups == 0 {
                return Err("empty convolution group".into());
            }
            let opts = Conv2dOptions {
                stride,
                dilation,
                padding: [0, 0],
                groups,
            };
            if op == "ConvTranspose" {
                if self.attr("output_shape").is_some() {
                    return Err("ConvTranspose output_shape is unsupported".into());
                }
                let y = x.conv_transpose2d(&w, args.opt(2), opts, extra);
                let mut bounds = Vec::new();
                for (&d, (lo, hi)) in y.shape().iter().zip(padding) {
                    if lo + hi > d {
                        return Err("excessive padding".into());
                    }
                    bounds.push((lo, d - hi));
                }
                vec![y.shrink(&bounds)]
            } else {
                vec![x.pad(&padding).conv2d(&w, args.opt(2), opts)]
            }
        } else {
            let mut full = padding;
            for i in 0..2 {
                full[i + 2].1 += ceil_extra[i];
            }
            let windows = |v: &Tensor| {
                v.unfold(-2, kernel[0], stride[0], dilation[0]).unfold(
                    -2,
                    kernel[1],
                    stride[1],
                    dilation[1],
                )
            };
            if op == "AveragePool" {
                let sum = windows(&x.pad(&full)).sum_axes(&[-1, -2], false);
                let mask = if self.int("count_include_pad", 0) != 0 {
                    x.pad(&padding).ones_like().pad(&[
                        (0, 0),
                        (0, 0),
                        (0, ceil_extra[0]),
                        (0, ceil_extra[1]),
                    ])
                } else {
                    x.ones_like().pad(&full)
                };
                vec![sum / windows(&mask).sum_axes(&[-1, -2], false)]
            } else if self.outputs.len() > 1 && !self.outputs[1].is_empty() {
                if self.int("storage_order", 0) != 0 {
                    return Err("column-major pooling indices are unsupported".into());
                }
                let w = windows(&x.pad_value(&full, f32::NEG_INFINITY)).flatten(-2);
                let id = Tensor::indices(x.numel(), x.device())
                    .long()
                    .reshape(x.shape());
                let idx = windows(&id.pad(&full))
                    .flatten(-2)
                    .gather(-1, &w.argmax(Some(-1), true))
                    .squeeze(Some(-1));
                vec![w.max_axis(-1, false), idx]
            } else {
                vec![
                    windows(&x.pad_value(&full, f32::NEG_INFINITY))
                        .flatten(-2)
                        .max_axis(-1, false),
                ]
            }
        };
        if one {
            for t in &mut outs {
                *t = t.squeeze(Some(-2));
            }
        }
        Ok(outs)
    }
}

impl Node {
    pub(super) fn affine(&self, theta: &Tensor, shape: &Tensor) -> Result<Tensor> {
        let size = dims(&shape.to_vec_as()?)?;
        if !matches!(size.len(), 4 | 5) || size.contains(&0) {
            return Err("expected 2D or 3D grid dimensions".into());
        }
        let spatial = &size[2..];
        let axes: Vec<_> = spatial
            .iter()
            .map(|&n| {
                let edge = if n == 1 {
                    0.
                } else if self.int("align_corners", 0) != 0 {
                    1.
                } else {
                    1. - 1. / n as f32
                };
                Tensor::linspace(-edge, edge, n)
                    .to(theta.device())
                    .cast(theta.dtype())
            })
            .collect();
        let mut mesh = Tensor::meshgrid(&axes.iter().collect::<Vec<_>>(), false);
        mesh.reverse();
        mesh.push(mesh[0].ones_like());
        let grid = Tensor::stack(&mesh.iter().collect::<Vec<_>>(), -1).reshape([
            1,
            spatial.iter().product(),
            mesh.len(),
        ]);
        Ok(grid
            .matmul(&theta.t())
            .reshape([&size[..1], spatial, &[spatial.len()]].concat()))
    }
    pub(super) fn unpool(&self, x: &Tensor, args: &Inputs) -> Result<Tensor> {
        let shape = if let Some(t) = args.opt(2) {
            dims(&t.to_vec_as()?)?
        } else {
            let mut shape = x.shape().to_vec();
            let kernel = dims(self.ints("kernel_shape"))?;
            let strides = dims(self.ints("strides"))?;
            let pads = dims(self.ints("pads"))?;
            let k = kernel.len();
            if k + 2 != shape.len() {
                return Err("invalid unpool kernel".into());
            }
            for i in 0..k {
                let pad = pads.get(i).unwrap_or(&0) + pads.get(i + k).unwrap_or(&0);
                shape[i + 2] = ((shape[i + 2] - 1) * strides.get(i).unwrap_or(&1) + kernel[i])
                    .checked_sub(pad)
                    .ok_or("invalid unpool padding")?;
            }
            shape
        };
        let out = x.scalar(0.).expand([shape.iter().product()]);
        Ok(out
            .scatter(0, &args.get(1)?.flatten(0), &x.flatten(0))
            .reshape(shape))
    }
}
