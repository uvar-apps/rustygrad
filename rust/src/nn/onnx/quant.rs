//! Integer accumulation and conversion between scales for ONNX quantized ops.
use super::{
    Node, dtype,
    ops::{Inputs, axis},
};
use crate::{DType, Result, Tensor};

fn align(param: &Tensor, x: &Tensor, a: i64, block: usize) -> Result<Tensor> {
    if param.numel() == 1 {
        return Ok(param.reshape([]));
    }
    let pos = axis(a, x.ndim())?;
    if block != 0 {
        if param.ndim() != x.ndim() || param.shape()[pos] != x.shape()[pos].div_ceil(block) {
            return Err("invalid block scale".into());
        }
        return Ok(param.repeat_interleave(block, pos as isize).narrow(
            pos as isize,
            0,
            x.shape()[pos],
        ));
    }
    if param.ndim() != 1 {
        return Ok(param.clone());
    }
    if param.numel() != x.shape()[pos] {
        return Err("invalid channel scale".into());
    }
    let mut shape = vec![1; x.ndim()];
    shape[pos] = param.numel();
    Ok(param.reshape(shape))
}

fn saturate(x: Tensor, ty: DType) -> Result<Tensor> {
    let (lo, hi) = match ty {
        DType::I8 => (-128., 127.),
        DType::U8 => (0., 255.),
        DType::I16 => (-32768., 32767.),
        DType::U16 => (0., 65535.),
        DType::I32 => (i32::MIN as f32, i32::MAX as f32),
        _ => return Err("unsupported quantized dtype".into()),
    };
    Ok(x.clamp(lo, hi).cast(ty))
}

impl Node {
    pub(super) fn quantized(&self, args: &Inputs) -> Result<Vec<Tensor>> {
        let x = args.get(0)?;
        let op = self.op.as_str();
        if op == "DynamicQuantizeLinear" {
            let zero = x.scalar(0.);
            let lo = x.min().minimum(&zero);
            let scale = (x.max().maximum(&zero) - &lo) / 255.;
            let scale = scale.equal(&zero).where_cond(&x.scalar(1.), &scale);
            let zp = saturate((-lo / &scale).round(), DType::U8)?;
            let y = saturate((x / &scale).round() + &zp, DType::U8)?;
            return Ok(vec![y, scale, zp]);
        }
        if matches!(op, "QuantizeLinear" | "DequantizeLinear") {
            let axis = self.int("axis", 1);
            let block = usize::try_from(self.int("block_size", 0))?;
            let scale = align(args.get(1)?, x, axis, block)?;
            let zp = args.opt(2).map(|p| align(p, x, axis, block)).transpose()?;
            let out = if op == "QuantizeLinear" {
                let ty = match &zp {
                    Some(t) => t.dtype(),
                    None => dtype(self.int("output_dtype", 2).try_into()?)?,
                };
                let scaled = (x / &scale).round();
                saturate(if let Some(z) = zp { scaled + z } else { scaled }, ty)?.contiguous()
            } else {
                let delta = if let Some(z) = zp {
                    x.int() - z.int()
                } else {
                    x.int()
                };
                (delta * &scale).cast(scale.dtype())
            };
            return Ok(vec![out]);
        }
        let offset = |v: &Tensor, id, axis| -> Result<Tensor> {
            Ok(if let Some(z) = args.opt(id) {
                v.int() - align(z, v, axis, 0)?.int()
            } else {
                v.int()
            })
        };
        let conv = |a: &Tensor, b: &Tensor, bias: Option<&Tensor>| -> Result<Tensor> {
            let mut node = self.clone();
            node.op = "Conv".into();
            Ok(node
                .spatial(a, &Inputs(&[Some(a), Some(b), bias]))?
                .remove(0))
        };
        if op == "ConvInteger" {
            return Ok(vec![conv(
                &offset(x, 2, 1)?,
                &offset(args.get(1)?, 3, 0)?,
                None,
            )?]);
        }
        let first = offset(x, 2, 1)?;
        let sx = args.get(1)?;
        let (v, out) = if op == "QLinearGlobalAveragePool" {
            let axes: Vec<_> = if self.int("channels_last", 0) != 0 {
                (1..x.ndim() as isize - 1).collect()
            } else {
                (2..x.ndim() as isize).collect()
            };
            ((first.float() * sx).mean_axes(&axes, true), 3)
        } else {
            let w = args.get(3)?;
            let sw = args.get(4)?;
            let second = offset(w, 5, if op == "QLinearConv" { 0 } else { -1 })?;
            let r = match op {
                "QLinearConv" => {
                    let acc = conv(&first, &second, args.opt(8))?;
                    let weight_scale = align(sw, &acc, 1, 0)?;
                    acc * (sx * weight_scale)
                }
                "QLinearMatMul" => first.matmul(&second) * (sx * sw),
                "QLinearAdd" => first * sx + second * sw,
                "QLinearMul" => (first * sx) * (second * sw),
                _ => return Err("unsupported quantized op".into()),
            };
            (r, 6)
        };
        let scale = args.get(out)?;
        let zp = args.get(out + 1)?;
        Ok(vec![saturate((v / scale).round() + zp, zp.dtype())?])
    }
}
