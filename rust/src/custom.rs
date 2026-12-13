//! Pluggable operations for kernels that require their own launch.
use crate::{DType, Result, Tensor};

/// Implement a CPU operation and, optionally, its GPU counterparts.
///
/// # Safety
/// When returning a CUDA, HIP or OpenCL program, validate the supplied input and output
/// shapes and dtypes. The program must expose an extern "C" global function
/// named run (an OpenCL kernel for OpenCL), taking the output pointer followed by each input pointer. For
/// a 1D launch rounded up to whole blocks it must guard excess threads, read
/// only in-bounds input bytes and initialize all output bytes without races.
/// It must never retain pointers or mutate the input buffers.
pub unsafe trait CustomKernel: std::fmt::Debug {
    fn cpu(&self, inputs: &[&[u8]], output: &mut [u8]) -> Result<()>;
    fn cuda(&self, _inputs: &[Tensor], _output: &Tensor) -> Result<(String, usize)> {
        Err("custom kernel has no CUDA implementation".into())
    }
    /// HIP C++ uses the same pointer convention and launch geometry as CUDA.
    fn hip(&self, _inputs: &[Tensor], _output: &Tensor) -> Result<(String, usize)> {
        Err("custom kernel has no HIP implementation".into())
    }
    fn opencl(&self, _inputs: &[Tensor], _output: &Tensor) -> Result<(String, usize)> {
        Err("custom kernel has no OpenCL implementation".into())
    }
    /// WGSL entry point `run` uses 64 lanes, output binding 0 and read-only
    /// inputs at bindings 1..N. Return the source and invocation count.
    fn webgpu(&self, _inputs: &[Tensor], _output: &Tensor) -> Result<(String, usize)> {
        Err("custom kernel has no WebGPU implementation".into())
    }
    fn backward(&self, inputs: &[Tensor], _gradient: &Tensor) -> Vec<Option<Tensor>> {
        vec![None; inputs.len()]
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Keccak {
    Sha3_224,
    Sha3_256,
    Shake128,
    Custom { rate: usize, domain: u8 },
}

#[derive(Debug)]
struct Sponge {
    rows: usize,
    width: usize,
    rate: usize,
    domain: u8,
    digest: usize,
}

// SAFETY: Sponge is private and constructed only by keccak, with the input
// and output byte counts derived from the checked row widths and row count.
unsafe impl CustomKernel for Sponge {
    fn cpu(&self, inputs: &[&[u8]], output: &mut [u8]) -> Result<()> {
        keccak::Keccak::new().with_f1600(|permute| {
            for row in 0..self.rows {
                let data = &inputs[0][row * self.width..(row + 1) * self.width];
                let mut state = [0u64; 25];
                for off in (0..=self.width).step_by(self.rate) {
                    for j in 0..self.rate {
                        let mut b = if off + j == self.width {
                            self.domain
                        } else {
                            data.get(off + j).copied().unwrap_or_default()
                        };
                        if j + 1 == self.rate && off + j >= self.width {
                            b ^= 128;
                        }
                        state[j / 8] ^= (b as u64) << (8 * (j % 8));
                    }
                    permute(&mut state);
                }
                for j in 0..self.digest {
                    output[row * self.digest + j] = (state[j / 8] >> (8 * (j % 8))) as u8;
                }
            }
        });
        Ok(())
    }

    #[cfg(feature = "webgpu")]
    fn webgpu(&self, inputs: &[Tensor], output: &Tensor) -> Result<(String, usize)> {
        if inputs[0].nbytes() > (u32::MAX as usize) - self.rate
            || output.nbytes() > u32::MAX as usize
        {
            return Err("WebGPU hash input or output too large".into());
        }
        let constants = format!(
            "const ROWS={}u;const WIDTH={}u;const DOMAIN={}u;const RATE={}u;const DIGEST={}u;\n",
            self.rows, self.width, self.domain, self.rate, self.digest
        );
        Ok((constants + include_str!("webgpu/keccak.wgsl"), self.rows))
    }

    #[cfg(feature = "cuda")]
    fn cuda(&self, inputs: &[Tensor], output: &Tensor) -> Result<(String, usize)> {
        self.source(crate::cstyle::CUDA, inputs, output)
    }
    #[cfg(feature = "rocm")]
    fn hip(&self, inputs: &[Tensor], output: &Tensor) -> Result<(String, usize)> {
        self.source(crate::cstyle::CUDA, inputs, output)
    }
    #[cfg(feature = "opencl")]
    fn opencl(&self, inputs: &[Tensor], output: &Tensor) -> Result<(String, usize)> {
        self.source(crate::cstyle::OPENCL, inputs, output)
    }
}
#[cfg(any(feature = "cuda", feature = "rocm", feature = "opencl"))]
impl Sponge {
    fn source(&self, header: &str, inputs: &[Tensor], output: &Tensor) -> Result<(String, usize)> {
        assert_eq!(inputs.len(), 1);
        assert_eq!(Some(inputs[0].nbytes()), self.rows.checked_mul(self.width));
        assert_eq!(Some(output.nbytes()), self.rows.checked_mul(self.digest));
        let defs = format!(
            "#define ROWS {}ULL\n#define WIDTH {}ULL\n#define RATE {}\n#define DOMAIN {}\n#define DIGEST {}\n",
            self.rows, self.width, self.rate, self.domain, self.digest
        );
        Ok((
            header.to_owned() + &defs + include_str!("keccak.cuh"),
            self.rows,
        ))
    }
}

impl Tensor {
    pub fn keccak(&self, cfg: Keccak) -> Self {
        let (rate, domain) = match cfg {
            Keccak::Sha3_224 => (144, 6),
            Keccak::Sha3_256 => (136, 6),
            Keccak::Shake128 => (168, 31),
            Keccak::Custom { rate, domain } => (rate, domain),
        };
        assert!((1..=198).contains(&rate));
        let digest = (200 - rate) / 2;
        let mut shape = self.shape().to_vec();
        let len = shape.pop().expect("message axis required");
        let width = len
            .checked_mul(self.element_size())
            .expect("message too long");
        let rows = crate::tensor::numel(&shape);
        shape.push(digest);
        Self::custom_kernel(
            &[self],
            shape,
            DType::U8,
            Sponge {
                rows,
                width,
                rate,
                domain,
                digest,
            },
        )
    }

    /// tinygrad's hierarchical 16-byte tensor hash over the raw storage bits.
    pub fn hash(&self) -> Self {
        const MB: usize = 1 << 20;
        let mut data = self.reshape([self.numel()]).bitcast(DType::U8);
        loop {
            let chunks = data.numel().div_ceil(MB).max(1);
            let padded = data.pad_to(&[chunks.checked_mul(MB).expect("hash size overflow")]);
            data = padded
                .reshape([chunks * 256, 4096])
                .keccak(Keccak::Shake128)
                .reshape([chunks, 4096])
                .keccak(Keccak::Shake128)
                .reshape([chunks * 16]);
            if chunks == 1 {
                return data;
            }
        }
    }
}
