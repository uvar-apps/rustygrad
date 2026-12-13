//! Inference-only projection. Read [expert, output, input] weights directly
//! instead of expanding a copy of each selected matrix for each token.
use crate::{CustomKernel, DType, Result, Tensor};

#[derive(Debug)]
struct Project {
    experts: usize,
    rows: usize,
    width: usize,
    repeat: usize,
    dtype: DType,
}

pub(super) fn project(x: &Tensor, ids: &Tensor, w: &Tensor) -> Tensor {
    let [b, t, k] = *ids.shape() else {
        unreachable!()
    };
    let [experts, rows, width] = *w.shape() else {
        unreachable!()
    };
    assert!(
        k > 0
            && rows > 0
            && width > 0
            && (x.shape() == [b, t, k, width] || x.shape() == [b, t, 1, width])
    );
    assert_eq!(ids.dtype(), DType::I32);
    let w = if w.dtype() == DType::F16 {
        w.clone()
    } else {
        w.float()
    };
    Tensor::custom_kernel(
        &[&x.float(), ids, &w],
        [b, t, k, rows],
        DType::F32,
        Project {
            experts,
            rows,
            width,
            repeat: k / x.size(2),
            dtype: w.dtype(),
        },
    )
}

// SAFETY: project constructs all three inputs with checked dimensions and
// dtypes. One invocation writes a single output float. IDs are range checked
// before indexing weights, and each row uses exactly width input elements.
unsafe impl CustomKernel for Project {
    fn cpu(&self, inputs: &[&[u8]], output: &mut [u8]) -> Result<()> {
        let bytes = self.dtype.itemsize();
        let x = inputs[0].as_chunks::<4>().0;
        let ids = inputs[1].as_chunks::<4>().0;
        for (gid, dst) in output.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let slot = gid / self.rows;
            let expert = u32::from_le_bytes(ids[slot]) as usize;
            let mut sum = 0f32;
            if expert < self.experts {
                let base = (expert * self.rows + gid % self.rows) * self.width;
                let row = slot / self.repeat * self.width;
                for j in 0..self.width {
                    sum += f32::from_le_bytes(x[row + j])
                        * self.dtype.decode(&inputs[2][(base + j) * bytes..]).float() as f32;
                }
            }
            *dst = sum.to_le_bytes();
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    fn cuda(&self, _: &[Tensor], out: &Tensor) -> Result<(String, usize)> {
        Ok(self.source(crate::cstyle::CUDA, out.numel()))
    }
    #[cfg(feature = "rocm")]
    fn hip(&self, _: &[Tensor], out: &Tensor) -> Result<(String, usize)> {
        Ok(self.source(crate::cstyle::CUDA, out.numel()))
    }
    #[cfg(feature = "opencl")]
    fn opencl(&self, _: &[Tensor], out: &Tensor) -> Result<(String, usize)> {
        Ok(self.source(crate::cstyle::OPENCL, out.numel()))
    }
    #[cfg(feature = "webgpu")]
    fn webgpu(&self, inputs: &[Tensor], out: &Tensor) -> Result<(String, usize)> {
        if inputs.iter().any(|t| t.numel() > u32::MAX as usize) || out.numel() > u32::MAX as usize {
            return Err("expert table too large for WGSL".into());
        }
        let Self {
            experts,
            rows,
            width,
            repeat,
            dtype,
        } = *self;
        let read = if dtype == DType::F16 {
            "unpack2x16float(w[p/2u])[p%2u]"
        } else {
            "bitcast<f32>(w[p])"
        };
        let count = out.numel();
        Ok((
            format!(
                r#"
@group(0) @binding(0) var<storage,read_write> dst:array<f32>;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> ids:array<u32>;
@group(0) @binding(3) var<storage,read> w:array<u32>;
@compute @workgroup_size(64) fn run(@builtin(global_invocation_id) tid:vec3u){{
    let i=tid.x+tid.y*4194240u;
    if(i>={count}u){{return;}}
    let slot=i/{rows}u;
    let expert=ids[slot];
    var sum=0.0;
    if(expert<{experts}u){{
        let base=(expert*{rows}u+i%{rows}u)*{width}u;
        let row=slot/{repeat}u*{width}u;
        for(var j=0u;j<{width}u;j++){{
            let p=base+j;
            sum+=x[row+j]*{read};
        }}
    }}
    dst[i]=sum;
}}"#
            ),
            count,
        ))
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "opencl"))]
impl Project {
    fn source(&self, header: &str, count: usize) -> (String, usize) {
        let Self {
            experts,
            rows,
            width,
            repeat,
            dtype,
        } = *self;
        let (ty, compact) = if dtype == DType::F16 {
            ("unsigned short", include_str!("../../compact.cuh"))
        } else {
            ("float", "")
        };
        let read = crate::cstyle::convert(dtype, "unpack", "w[base+j]".into());
        (
            format!(
                r#"{header}
{compact}
KERNEL void run(GLOBAL float *out, GLOBAL const float *x, GLOBAL const unsigned int *ids, GLOBAL const {ty} *w){{
    u64 i=(u64)BLOCK*BLOCK_SIZE+LANE;
    if(i>={count}ULL)return;
    u64 slot=i/{rows}ULL, expert=ids[slot];
    float sum=0.0f;
    if(expert<{experts}ULL){{
        u64 base=(expert*{rows}ULL+i%{rows}ULL)*{width}ULL;
        u64 row=slot/{repeat}ULL*{width}ULL;
        for(u64 j=0;j<{width}ULL;j++) sum+=x[row+j]*{read};
    }}
    out[i]=sum;
}}"#
            ),
            count,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    #[test]
    fn indexed_rows_and_invalid_ids() -> Result<()> {
        for d in [
            Device::Cpu,
            #[cfg(feature = "cuda")]
            Device::Cuda,
            #[cfg(feature = "rocm")]
            Device::Rocm,
            #[cfg(feature = "opencl")]
            Device::Cl,
            #[cfg(feature = "webgpu")]
            Device::WebGpu,
        ] {
            let x = Tensor::from([1., 2., 3., 4., 5., 6.])
                .reshape([1, 2, 1, 3])
                .to(d);
            let ids = Tensor::from_slice(&[1i32, 0, -1, 2], [1, 2, 2]).to(d);
            let w = Tensor::from([1., 2., 3., 4., 5., 6.])
                .reshape([2, 1, 3])
                .to(d);
            for weights in [w.half(), w] {
                assert_eq!(project(&x, &ids, &weights).to_vec()?, [32., 14., 0., 0.]);
                let repeated = x.expand([1, 2, 2, 3]);
                assert_eq!(
                    project(&repeated, &ids, &weights).to_vec()?,
                    [32., 14., 0., 0.]
                );
            }
        }
        Ok(())
    }
}
