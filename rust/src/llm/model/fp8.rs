//! Per-block E4M3 products and projected checkpoint weights.
use super::{Result, StateDict, Tensor, take};
use crate::DType;

pub(super) const BLOCK: [usize; 2] = [128, 128];

/// Multiply [..., T, K] activations by [..., N, K] weights with one scale
/// per [block_n, block_k] weight tile. Round activations to the weight's
/// FP8 format separately for each token and contraction block.
pub fn fp8_matmul(
    x: &Tensor,
    weight: &Tensor,
    scale: &Tensor,
    [block_n, block_k]: [usize; 2],
) -> Tensor {
    assert!(x.ndim() >= 2 && weight.ndim() >= 2 && scale.ndim() >= 2 && x.is_floating_point());
    let n = weight.size(-2);
    let k = weight.size(-1);
    assert!(n > 0 && k > 0 && block_n > 0 && block_k > 0 && x.size(-1) == k);
    let groups = k.div_ceil(block_k);
    assert!(scale.shape().ends_with(&[n.div_ceil(block_n), groups]));
    let limit = match weight.dtype() {
        DType::Fp8E4M3 => 448.,
        DType::Fp8E4M3Fnuz => 224.,
        _ => panic!("expected FP8 E4M3 weights"),
    };
    let split = |t: &Tensor| {
        let mut padding = vec![(0, 0); t.ndim()];
        padding[t.ndim() - 1].1 = k.next_multiple_of(block_k) - k;
        t.pad(&padding)
            .unflatten(-1, &[groups, block_k])
            .transpose(-3, -2)
    };
    let xb = split(&x.float());
    let wb = split(weight).t();
    let x_scale = xb.abs().max_axis(-1, true).maximum(&xb.scalar(1e-10)) / limit;
    let activations = (&xb / &x_scale)
        .clamp(-limit, limit)
        .cast(weight.dtype())
        .contiguous()
        .float();
    let partial = activations.matmul(&wb.float()).contiguous();
    let scales = scale
        .t()
        .repeat_interleave(block_n, -1)
        .narrow(-1, 0, n)
        .unsqueeze(-2);
    (partial * x_scale * scales)
        .sum_axis(-3, false)
        .cast(x.dtype())
}

pub(super) struct Projection {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub inverse: Option<Tensor>,
}
impl Projection {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        if let Some(scale) = &self.inverse {
            let y = fp8_matmul(x, &self.weight, scale, BLOCK);
            if let Some(b) = &self.bias { y + b } else { y }
        } else {
            x.linear(&self.weight.t(), self.bias.as_ref())
        }
    }
}

pub(super) fn load_scale(sd: &mut StateDict, key: &str, w: &Tensor) -> Result<Option<Tensor>> {
    let name = format!("{key}.weight_scale_inv");
    if !sd.contains_key(&name) {
        return Ok(None);
    }
    if !matches!(w.dtype(), DType::Fp8E4M3 | DType::Fp8E4M3Fnuz) {
        return Err(format!("unexpected inverse scale {name} for {:?}", w.dtype()).into());
    }
    let mut shape = w.shape()[..w.ndim() - 2].to_vec();
    shape.extend([w.size(-2).div_ceil(BLOCK[0]), w.size(-1).div_ceil(BLOCK[1])]);
    Ok(Some(take(sd, name, &shape)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::model::projection;

    #[test]
    fn checkpoint_scales_and_bias() -> Result<()> {
        let weight = Tensor::ones([2, 4]).cast(DType::Fp8E4M3Fnuz);
        let mut weights = StateDict::from([
            ("proj.weight".into(), weight),
            ("proj.bias".into(), Tensor::from([1., 2.])),
            ("proj.weight_scale_inv".into(), Tensor::full([1, 1], 2.)),
        ]);
        let layer = projection(&mut weights, "proj", 4, 2)?;
        assert!(weights.is_empty());
        let out = layer.forward(&Tensor::ones([1, 4]));
        assert_eq!(out.to_vec()?, [9., 10.]);
        Ok(())
    }
}
