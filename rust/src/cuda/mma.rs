//! Recognize a broadcast multiply followed by a contraction. The graph and
//! gradient rules stay the same, only the CUDA execution plan changes.
use super::Program;
use crate::{
    Binary, DType, Result, Tensor,
    tensor::{Op, Reduce},
};

pub(crate) struct Mma {
    pub inputs: [Tensor; 2],
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
    shared_rhs: bool,
    transposed: bool,
}

impl Mma {
    pub fn recognize(out: &Tensor) -> Option<Self> {
        if !matches!(out.0.op, Op::Reduce(Reduce::Sum, 1)) || out.dtype() != DType::F32 {
            return None;
        }
        // sum(-1) moves the contracted dimension to the front, after
        // widening the product to f32. Only accept that exact permutation.
        let perm = &out.0.src[0];
        let Op::Permute(axes) = &perm.0.op else {
            return None;
        };
        if !axes
            .iter()
            .copied()
            .eq([out.ndim()].into_iter().chain(0..out.ndim()))
        {
            return None;
        }
        let cast = &perm.0.src[0];
        if !matches!(cast.0.op, Op::Cast) {
            return None;
        }
        let product = &cast.0.src[0];
        if !matches!(product.0.op, Op::Binary(Binary::Mul)) || product.dtype() != DType::F16 {
            return None;
        }
        let &[ref leading @ .., m, n, k] = product.shape() else {
            return None;
        };
        if product.numel() == 0
            || m % 16 != 0
            || n % 8 != 0
            || k % 8 != 0
            || std::env::var("TC").as_deref() == Ok("0")
        {
            return None;
        }
        let [a, b] = product.0.src.as_slice() else {
            return None;
        };
        if !matches!(a.0.op, Op::Expand)
            || !matches!(b.0.op, Op::Expand)
            || [perm, cast, product, a, b]
                .iter()
                .any(|t| t.is_realized() || t.0.shards.is_some())
        {
            return None;
        }
        let a = &a.0.src[0];
        let b = &b.0.src[0];
        let batch = leading.iter().product::<usize>();
        // Exact lengths rule out partially broadcast batch dimensions.
        if !a.shape().ends_with(&[m, 1, k])
            || a.numel() != batch * m * k
            || !b.shape().ends_with(&[n, k])
            || (b.ndim() > 2 && b.size(-3) != 1)
            || (b.numel() != n * k && b.numel() != batch * n * k)
            || a.0.shards.is_some()
            || b.0.shards.is_some()
        {
            return None;
        }
        let shared_rhs = b.numel() == n * k;
        // Fold a final transpose into B's fragment loads. A materialized
        // [N,K] weight can be read in contiguous pairs as-is.
        let (b, transposed) = match &b.0.op {
            Op::Permute(order)
                if !b.is_realized()
                    && order[..order.len() - 2]
                        .iter()
                        .copied()
                        .eq(0..order.len() - 2)
                    && order.ends_with(&[order.len() - 1, order.len() - 2]) =>
            {
                let mut base = &b.0.src[0];
                while matches!(base.0.op, Op::Reshape) && !base.is_realized() {
                    base = &base.0.src[0];
                }
                if base.shape() == [k, n]
                    && matches!(&base.0.op,Op::Permute(p) if p==&[1,0])
                    && !base.is_realized()
                {
                    (&base.0.src[0], true)
                } else {
                    (base, false)
                }
            }
            _ => (b, true),
        };
        Some(Self {
            inputs: [a.clone(), b.clone()],
            m,
            n,
            k,
            batch,
            shared_rhs,
            transposed,
        })
    }

    pub fn compile(self) -> Result<Program> {
        let Self {
            m,
            n,
            k,
            batch,
            shared_rhs,
            transposed,
            ..
        } = self;
        let tiles = batch * (m / 16) * (n / 8);
        let bytes = (batch * m * n)
            .checked_mul(4)
            .ok_or("CUDA MMA output too large")?;
        let src = format!(
            "#define M {m}ull\n#define N {n}ull\n#define K {k}ull\n#define TILES {tiles}ull\n#define SHARED_RHS {}\n#define TRANSPOSED {}\n{}",
            shared_rhs as u8,
            transposed as u8,
            include_str!("mma.cu")
        );
        Program::custom(src, tiles * 32, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn recognize_only_matrix_contractions() {
        let h = |dims: &[usize]| Tensor::ones(dims).half().to(Device::Cuda);
        let result = h(&[2, 32, 16]).matmul(&h(&[16, 24]));
        let reduction = &result.0.src[0];
        let expected = std::env::var("TC").as_deref() != Ok("0");
        assert_eq!(Mma::recognize(reduction).is_some(), expected);
        // Different dimensions happen to have equal lengths. B is
        // broadcast over batches, and varies by row within each batch.
        let y = (h(&[16, 16, 1, 8]) * h(&[16, 8, 8])).sum_axis(-1, false);
        assert!(Mma::recognize(&y.0.src[0]).is_none());
        for [m, n, k] in [[15, 8, 8], [16, 7, 8], [16, 8, 7], [16, 8, 0]] {
            let y = h(&[m, k]).matmul(&h(&[k, n]));
            assert!(Mma::recognize(&y.0.src[0]).is_none());
        }
    }
}
