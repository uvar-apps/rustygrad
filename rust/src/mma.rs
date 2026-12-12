//! Recognize a broadcast multiply followed by a contraction. The graph and
//! gradient rules stay the same, only the execution plan changes.
use crate::engine::Buffer;
use crate::{
    Binary, DType, Result, Tensor,
    tensor::{Op, Reduce},
};
use std::rc::Rc;

pub(crate) struct Mma {
    pub inputs: [Tensor; 2],
    pub layout: Layout,
}
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
    shared_rhs: bool,
    transposed: bool,
}

fn transpose_source(t: &Tensor) -> Option<&Tensor> {
    let Op::Permute(p) = &t.0.op else {
        return None;
    };
    let prefix = p.len().checked_sub(2)?;
    (!t.is_realized()
        && p[..prefix].iter().copied().eq(0..prefix)
        && p.ends_with(&[prefix + 1, prefix]))
    .then(|| &t.0.src[0])
}

impl Mma {
    pub fn recognize(out: &Tensor) -> Option<Self> {
        if !matches!(out.0.op, Op::Reduce(Reduce::Sum, 1)) || out.dtype() != DType::F32 {
            return None;
        }
        // sum(-1) moves the contracted dimension to the front. The
        // product is either f32, or f16 widened to an f32 accumulator.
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
        let product = match cast.0.op {
            Op::Cast if cast.0.src[0].dtype() == DType::F16 => &cast.0.src[0],
            #[cfg(feature = "cuda")]
            Op::Binary(Binary::Mul) if out.device() == crate::Device::Cuda => cast,
            _ => return None,
        };
        let &[ref leading @ .., m, n, k] = product.shape() else {
            return None;
        };
        if !matches!(product.0.op, Op::Binary(Binary::Mul)) || product.numel() == 0 {
            return None;
        }
        if product.dtype() == DType::F16 {
            if m % 16 != 0 || n % 8 != 0 || k % 8 != 0 || std::env::var("TC").as_deref() == Ok("0")
            {
                return None;
            }
        } else if m < 32 || n < 32 || k < 8 || !fits_u32(leading.iter().product(), m, n, k) {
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
        let (b, transposed) = if let Some(mut base) = transpose_source(b) {
            while matches!(base.0.op, Op::Reshape) && !base.is_realized() {
                base = &base.0.src[0];
            }
            if base.shape().ends_with(&[k, n])
                && let Some(weight) = transpose_source(base)
            {
                (weight, true)
            } else {
                (base, false)
            }
        } else {
            (b, true)
        };
        Some(Self {
            inputs: [a.clone(), b.clone()],
            layout: Layout {
                m,
                n,
                k,
                batch,
                shared_rhs,
                transposed,
            },
        })
    }
}

// Vectorized kernels use 32-bit element offsets. Each matrix and
// the grid must fit independently, even for a broadcast batch.
fn fits_u32(batch: usize, m: usize, n: usize, k: usize) -> bool {
    [batch * m * k, batch * n * k, batch * m * n]
        .into_iter()
        .all(|x| u32::try_from(x).is_ok())
}

impl Layout {
    pub fn bytes(&self) -> Result<usize> {
        (self.batch * self.m * self.n)
            .checked_mul(4)
            .ok_or_else(|| "MMA output too large".into())
    }

    #[cfg(feature = "cuda")]
    pub fn compile(self, dtype: DType) -> Result<crate::cuda::Program> {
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
        let bytes = self.bytes()?;
        let tiled = if dtype == DType::F32 {
            Some(include_str!("cuda/tiled_float.cu"))
        } else if m.is_multiple_of(64)
            && n.is_multiple_of(64)
            && k.is_multiple_of(32)
            && fits_u32(batch, m, n, k)
            && crate::cuda::stream()?.context().compute_capability()? >= (7, 5)
        {
            Some(include_str!("cuda/tiled_mma.cu"))
        } else {
            None
        };
        if let Some(code) = tiled {
            let src = format!(
                "#define M {m}u\n#define N {n}u\n#define K {k}u\n#define SHARED_RHS {}\n#define TRANSPOSED {}\n{code}",
                shared_rhs as u8, transposed as u8
            );
            return crate::cuda::Program::custom(
                src,
                batch * m.div_ceil(64) * n.div_ceil(64) * 128,
                bytes,
            );
        }
        let src = format!(
            "#define M {m}ull\n#define N {n}ull\n#define K {k}ull\n#define TILES {tiles}ull\n#define SHARED_RHS {}\n#define TRANSPOSED {}\n{}",
            shared_rhs as u8,
            transposed as u8,
            include_str!("cuda/mma.cu")
        );
        crate::cuda::Program::custom(src, tiles * 32, bytes)
    }
}

impl Layout {
    // Model a Turing warp's register fragments. Each quartet of lanes
    // supplies eight K values to two rows of A and one column of B.
    pub fn emulate(&self, inputs: &[Rc<Buffer>], out: &mut [u8]) -> Result<()> {
        let (Buffer::Cpu(a), Buffer::Cpu(b)) = (&*inputs[0], &*inputs[1]) else {
            return Err("expected host MMA inputs".into());
        };
        let load = |buf: &[u8], i: usize| DType::F16.decode(&buf[i * 2..]).float() as f32;
        let Self {
            m,
            n,
            k,
            batch,
            shared_rhs,
            transposed,
        } = *self;
        for batch_id in 0..batch {
            let a0 = batch_id * m * k;
            let b0 = if shared_rhs { 0 } else { batch_id * n * k };
            for row in (0..m).step_by(16) {
                for col in (0..n).step_by(8) {
                    let mut c = [[0f32; 4]; 32];
                    for r in (0..k).step_by(8) {
                        let mut fa = [[0f32; 4]; 32];
                        let mut fb = [[0f32; 2]; 32];
                        for lane in 0..32 {
                            let g = lane / 4;
                            for t in 0..2 {
                                let p = r + lane % 4 * 2 + t;
                                fa[lane][t] = load(a, a0 + (row + g) * k + p);
                                fa[lane][t + 2] = load(a, a0 + (row + g + 8) * k + p);
                                fb[lane][t] = load(
                                    b,
                                    b0 + if transposed {
                                        (col + g) * k + p
                                    } else {
                                        p * n + col + g
                                    },
                                );
                            }
                        }
                        for (lane, regs) in c.iter_mut().enumerate() {
                            for (elem, val) in regs.iter_mut().enumerate() {
                                for p in 0..8 {
                                    let x = fa[lane / 4 * 4 + p / 2][elem / 2 * 2 + p % 2];
                                    let y = fb[(lane % 4 * 2 + elem % 2) * 4 + p / 2][p % 2];
                                    *val += x * y;
                                }
                            }
                        }
                    }
                    for (lane, regs) in c.iter().enumerate() {
                        for (elem, val) in regs.iter().enumerate() {
                            let i = row + lane / 4 + elem / 2 * 8;
                            let j = col + lane % 4 * 2 + elem % 2;
                            let index = ((batch_id * m + i) * n + j) * 4;
                            out[index..index + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn recognize_only_matrix_contractions() {
        let h = |dims: &[usize]| {
            Tensor::ones(dims)
                .half()
                .to(Device::Python(crate::PythonTarget::Sm75))
        };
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
