use crate::{
    Result, Tensor,
    dtype::Scalar,
    tensor::{Reduce, axis_index},
};

#[derive(Clone, Copy, Debug)]
pub enum ScatterReduce {
    Sum,
    Prod,
    Mean,
    Max,
    Min,
    Replace,
}

impl Tensor {
    pub(crate) fn inverse_order(&self) -> Self {
        if self.is_floating_point() {
            -self
        } else {
            self.bitwise_not()
        }
    }
    pub fn min(&self) -> Self {
        self.inverse_order().max().inverse_order()
    }
    pub fn min_axis(&self, axis: isize, keepdim: bool) -> Self {
        self.inverse_order().max_axis(axis, keepdim).inverse_order()
    }
    pub fn argmax(&self, axis: Option<isize>, keepdim: bool) -> Self {
        let Some(axis) = axis else {
            return self.reshape([self.numel()]).argmax(Some(0), false);
        };
        let i = axis_index(axis, self.ndim());
        let n = self.shape()[i];
        assert!(n > 0, "argmax of empty axis");
        let mut dims = vec![1; self.ndim()];
        dims[i] = n;
        let ids = Self::indices(n, self.device()).reshape(dims);
        let mask = self.equal(&self.max_axis(axis, true));
        mask.where_cond(&ids, &ids.constant(Scalar::Int(n as i128)))
            .min_axis(axis, keepdim)
            .int()
    }
    pub fn argmin(&self, axis: Option<isize>, keepdim: bool) -> Self {
        self.inverse_order().argmax(axis, keepdim)
    }
    pub fn one_hot(&self, classes: usize) -> Self {
        assert!(self.dtype().is_int(), "indices must be integers");
        self.unsqueeze(-1)
            .equal(&Self::indices(classes, self.device()))
            .int()
    }
    pub fn gather(&self, axis: isize, index: &Self) -> Self {
        assert_eq!(self.ndim(), index.ndim());
        let i = axis_index(axis, self.ndim());
        let mut shape = index.shape().to_vec();
        shape[i] = self.shape()[i];
        let x = self
            .shrink_to(&shape)
            .unsqueeze(-1)
            .transpose(i as isize, -1);
        let mask = index.one_hot(shape[i]).bool();
        mask.where_cond(&x, &self.scalar(0.))
            .reduce(Reduce::Sum, &[self.ndim()], false)
    }

    pub fn scatter(&self, axis: isize, index: &Self, src: &Self) -> Self {
        self.scatter_reduce(axis, index, src, ScatterReduce::Replace, false)
    }

    pub fn scatter_reduce(
        &self,
        axis: isize,
        index: &Self,
        src: &Self,
        op: ScatterReduce,
        include_self: bool,
    ) -> Self {
        use ScatterReduce::*;
        assert_eq!(index.ndim(), self.ndim());
        assert_eq!(src.dtype(), self.dtype());
        if index.numel() == 0 {
            return self.clone();
        }
        let n = self.size(axis);
        let base = self.transpose(axis, -1);
        let data = src
            .shrink_to(index.shape())
            .transpose(axis, -1)
            .unsqueeze(-1);
        let mut mask = index.transpose(axis, -1).one_hot(n).bool();
        let mut shape = base.shape().to_vec();
        shape.insert(shape.len() - 1, index.size(axis));
        mask = mask.pad_to(&shape);
        let data = data.pad_to(&[&shape[..shape.len() - 1], &[1]].concat());
        let hit = mask.max_axis(-2, false);
        let zero = self.scalar(0.);
        let result = match op {
            Replace => {
                let ids = Self::indices(index.size(axis), self.device()).unsqueeze(-1);
                let last = mask.where_cond(&ids, &ids.scalar(-1.)).max_axis(-2, true);
                last.equal(&ids)
                    .where_cond(&data, &zero)
                    .sum_axis(-2, false)
            }
            Sum | Mean => {
                let sum = mask.where_cond(&data, &zero).sum_axis(-2, false);
                let sum = if include_self { sum + &base } else { sum };
                if matches!(op, Mean) {
                    let count = mask.sum_axis(-2, false);
                    let count = if include_self {
                        &count + count.scalar(1.)
                    } else {
                        count
                    };
                    sum / count.maximum(&count.scalar(1.))
                } else {
                    sum
                }
            }
            Prod => {
                let product = mask
                    .where_cond(&data, &self.scalar(1.))
                    .prod_axis(-2, false);
                if include_self {
                    product * &base
                } else {
                    product
                }
            }
            Max | Min => {
                let min = matches!(op, Min);
                let data = if min { data.inverse_order() } else { data };
                let reduction = mask
                    .where_cond(&data, &self.constant(self.dtype().min_value()))
                    .max_axis(-2, false);
                let reduction = if min {
                    reduction.inverse_order()
                } else {
                    reduction
                };
                if !include_self {
                    reduction
                } else if min {
                    base.minimum(&reduction)
                } else {
                    base.maximum(&reduction)
                }
            }
        };
        hit.where_cond(&result.cast(self.dtype()), &base)
            .transpose(-1, axis)
    }

    pub fn masked_fill(&self, mask: &Self, value: f32) -> Self {
        mask.where_cond(&self.scalar(value), self)
    }
    pub fn masked_select(&self, mask: &Self, size: Option<usize>, fill: f32) -> Result<Self> {
        let mask = mask.bool().expand(self.shape()).reshape([self.numel()]);
        let n = match size {
            Some(n) => n,
            None => mask.sum().item_as::<u64>()? as usize,
        };
        let counts = mask.cumsum(0);
        let indices = mask.where_cond(&(&counts + counts.scalar(-1.)), &counts.scalar(-1.));
        let init = self.scalar(fill).expand([n]);
        Ok(init.scatter(0, &indices, &self.reshape([self.numel()])))
    }

    pub fn nonzero(&self) -> Result<Self> {
        let mask = self.bool();
        let count = mask.sum().item_as::<u64>()? as usize;
        if self.ndim() == 0 {
            return Ok(Self::indices(0, self.device()).reshape([count, 0]));
        }
        let mut columns = Vec::new();
        for (i, &s) in self.shape().iter().enumerate() {
            let mut shape = vec![1; self.ndim()];
            shape[i] = s;
            columns.push(
                Self::indices(s, self.device())
                    .reshape(shape)
                    .expand(self.shape())
                    .masked_select(&mask, Some(count), 0.)?,
            );
        }
        Ok(Self::stack(&columns.iter().collect::<Vec<_>>(), -1))
    }

    fn triangle(&self, offset: i32, upper: bool) -> Self {
        let rows = Self::indices(self.size(-2), self.device()).unsqueeze(1);
        let cols = Self::indices(self.size(-1), self.device());
        let row = &rows + rows.constant(Scalar::Int(offset as i128));
        if upper {
            row.less_equal(&cols)
        } else {
            cols.less_equal(&row)
        }
    }
    pub fn tril(&self, offset: i32) -> Self {
        self.triangle(offset, false)
            .where_cond(self, &self.scalar(0.))
    }
    pub fn triu(&self, offset: i32) -> Self {
        self.triangle(offset, true)
            .where_cond(self, &self.scalar(0.))
    }

    pub fn diagonal(&self, offset: isize, axis1: isize, axis2: isize) -> Self {
        let (a, b) = (
            axis_index(axis1, self.ndim()),
            axis_index(axis2, self.ndim()),
        );
        assert_ne!(a, b);
        let order: Vec<_> = (0..self.ndim())
            .filter(|&i| i != a && i != b)
            .chain([a, b])
            .collect();
        let x = self.permute(order);
        let row = offset.saturating_neg().max(0) as usize;
        let col = offset.max(0) as usize;
        let d = x
            .size(-2)
            .saturating_sub(row)
            .min(x.size(-1).saturating_sub(col));
        let x = x
            .narrow(-2, row.min(x.size(-2)), d)
            .narrow(-1, col.min(x.size(-1)), d);
        let ids = Self::indices(d, self.device());
        ids.equal(&ids.unsqueeze(-1))
            .where_cond(&x, &x.scalar(0.))
            .sum_axis(-1, false)
            .cast(self.dtype())
    }

    pub fn diag(&self, offset: isize) -> Self {
        if self.ndim() == 2 {
            return self.diagonal(offset, 0, 1);
        }
        assert_eq!(self.ndim(), 1);
        let n = self.numel();
        let ids = Self::indices(n, self.device());
        let (l, r) = (
            offset.saturating_neg().max(0) as usize,
            offset.max(0) as usize,
        );
        ids.equal(&ids.unsqueeze(1))
            .where_cond(self, &self.scalar(0.))
            .pad(&[(l, r), (r, l)])
    }

    fn cumulative(&self, axis: isize, op: Reduce) -> Self {
        if self.ndim() == 0 || self.numel() == 0 {
            return if matches!(op, Reduce::Sum) {
                self.cast(self.sum().dtype())
            } else {
                self.clone()
            };
        }
        let x = self.transpose(axis, -1);
        let n = x.size(-1);
        let ids = Self::indices(n, self.device());
        let keep = ids.less_equal(&ids.unsqueeze(-1));
        let values = keep.where_cond(&x.unsqueeze(-2), &x.constant(op.identity(x.dtype())));
        let output = match op {
            Reduce::Sum => values.sum_axis(-1, false),
            Reduce::Max => values.max_axis(-1, false),
            Reduce::Prod => values.prod_axis(-1, false),
        };
        output.transpose(-1, axis)
    }
    pub fn cumsum(&self, axis: isize) -> Self {
        self.cumulative(axis, Reduce::Sum)
    }
    pub fn cumprod(&self, axis: isize) -> Self {
        self.cumulative(axis, Reduce::Prod)
    }
    pub fn cummax(&self, axis: isize) -> (Self, Self) {
        let values = self.cumulative(axis, Reduce::Max);
        if self.ndim() == 0 {
            return (values, self.zeros_like().int());
        }
        let ids = Self::indices(self.size(axis), self.device());
        let keep = ids.less_equal(&ids.unsqueeze(-1));
        let matches = self
            .transpose(axis, -1)
            .unsqueeze(-2)
            .equal(&values.transpose(axis, -1).unsqueeze(-1));
        let idx = keep
            .bitwise_and(&matches)
            .where_cond(&ids, &ids.scalar(0.))
            .max_axis(-1, false);
        (values, idx.transpose(-1, axis))
    }
    pub fn cummin(&self, axis: isize) -> (Self, Self) {
        let (values, idx) = self.inverse_order().cummax(axis);
        (values.inverse_order(), idx)
    }

    /// Stable ranks from pairwise comparisons, breaking ties by original position.
    pub fn argsort(&self, axis: isize, descending: bool) -> Self {
        let x = self.transpose(axis, -1);
        let ids = Self::indices(x.size(-1), self.device());
        let (a, b) = (x.unsqueeze(-1), x.unsqueeze(-2));
        let before = if descending { a.less(&b) } else { b.less(&a) };
        let tie = a.equal(&b).bitwise_and(&ids.less(&ids.unsqueeze(-1)));
        let ranks = before.bitwise_or(&tie).sum_axis(-1, false);
        let order = ranks
            .unsqueeze(-2)
            .equal(&ids.unsqueeze(-1))
            .where_cond(&ids, &ids.scalar(0.))
            .sum_axis(-1, false);
        order.transpose(-1, axis)
    }
    pub fn sort(&self, axis: isize, descending: bool) -> (Self, Self) {
        let order = self.argsort(axis, descending);
        (self.gather(axis, &order), order)
    }
    pub fn topk(&self, k: usize, axis: isize, largest: bool) -> (Self, Self) {
        let order = self.argsort(axis, largest).narrow(axis, 0, k);
        (self.gather(axis, &order), order)
    }
}

/// Direct row reads avoid materializing an index-by-vocabulary mask during
/// inference. Out-of-range indices select zero, matching tinygrad Embedding.
#[derive(Debug)]
struct Lookup {
    rows: usize,
    width: usize,
}

// SAFETY: byte ranges for selected rows are checked in the generated kernel.
// The input table and output share a row layout and indices are int32.
unsafe impl crate::CustomKernel for Lookup {
    fn cpu(&self, inputs: &[&[u8]], output: &mut [u8]) -> crate::Result<()> {
        if self.width == 0 {
            return Ok(());
        }
        for (bytes, dest) in inputs[1]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(output.chunks_exact_mut(self.width))
        {
            let row = i32::from_le_bytes(*bytes) as usize;
            if row < self.rows {
                dest.copy_from_slice(&inputs[0][row * self.width..(row + 1) * self.width]);
            }
        }
        Ok(())
    }
    #[cfg(feature = "webgpu")]
    fn webgpu(&self, inputs: &[Tensor], output: &Tensor) -> Result<(String, usize)> {
        let width = u32::try_from(self.width.max(1))?;
        let rows = u32::try_from(self.rows)?;
        let bytes = u32::try_from(output.nbytes())?;
        let words = (bytes as usize).div_ceil(4);
        if inputs[0].nbytes() > u32::MAX as usize {
            return Err("WebGPU table too large".into());
        }
        Ok((
            format!(
                r#"
@group(0) @binding(0) var<storage,read_write> dst:array<u32>;
@group(0) @binding(1) var<storage,read> table:array<u32>;
@group(0) @binding(2) var<storage,read> ids:array<u32>;
@compute @workgroup_size(64) fn run(@builtin(global_invocation_id) tid:vec3u){{
    let word=tid.x+tid.y*4194240u;
    if(word>={words}u){{return;}}
    var packed=0u;
    for(var lane=0u;lane<4u;lane++){{
        let i=word*4u+lane;
        if(i<{bytes}u){{
            let row=ids[i/{width}u];
            if(row<{rows}u){{
                let byte=row*{width}u+i%{width}u;
                let v=(table[byte/4u]>>((byte%4u)*8u))&255u;
                packed=packed|(v<<(lane*8u));
            }}
        }}
    }}
    dst[word]=packed;
}}"#
            ),
            words,
        ))
    }
    fn backward(&self, inputs: &[Tensor], g: &Tensor) -> Vec<Option<Tensor>> {
        let n = inputs[1].numel();
        let width = crate::tensor::numel(&inputs[0].shape()[1..]);
        let mask = inputs[1]
            .reshape([n])
            .one_hot(self.rows)
            .t()
            .bool()
            .unsqueeze(-1);
        let grad = mask
            .where_cond(&g.reshape([n, width]), &g.scalar(0.))
            .sum_axis(1, false);
        vec![Some(grad.reshape(inputs[0].shape())), None]
    }
    #[cfg(feature = "cuda")]
    fn cuda(&self, inputs: &[Tensor], out: &Tensor) -> crate::Result<(String, usize)> {
        self.source(crate::cstyle::CUDA, inputs, out)
    }
    #[cfg(feature = "rocm")]
    fn hip(&self, inputs: &[Tensor], out: &Tensor) -> crate::Result<(String, usize)> {
        self.source(crate::cstyle::CUDA, inputs, out)
    }
    #[cfg(feature = "opencl")]
    fn opencl(&self, inputs: &[Tensor], out: &Tensor) -> crate::Result<(String, usize)> {
        self.source(crate::cstyle::OPENCL, inputs, out)
    }
}
#[cfg(any(feature = "cuda", feature = "rocm", feature = "opencl"))]
impl Lookup {
    fn source(
        &self,
        header: &str,
        inputs: &[Tensor],
        out: &Tensor,
    ) -> crate::Result<(String, usize)> {
        assert_eq!(self.rows.checked_mul(self.width), Some(inputs[0].nbytes()));
        assert_eq!(inputs[1].dtype(), crate::DType::I32);
        assert_eq!(
            inputs[1].numel().checked_mul(self.width),
            Some(out.nbytes())
        );
        let bytes = out.nbytes();
        let (width, rows) = (self.width.max(1), self.rows);
        Ok((
            format!(
                "{header}
KERNEL void run(GLOBAL unsigned char *out,GLOBAL const unsigned char *table,GLOBAL const int *ids){{
  u64 gid=(u64)BLOCK*BLOCK_SIZE+LANE;
  if (gid>={bytes}ULL) return;
  u64 row=(u64)ids[gid/{width}ULL];
  out[gid]=row<{rows}ULL ? table[row*{width}ULL+gid%{width}ULL] : 0;
}}"
            ),
            bytes,
        ))
    }
}
impl Tensor {
    pub fn lookup(&self, index: &Self) -> Self {
        assert!(self.ndim() > 0 && index.dtype().is_int());
        let rows = self.shape()[0];
        assert!(rows <= i32::MAX as usize);
        let width = crate::tensor::numel(&self.shape()[1..])
            .checked_mul(self.element_size())
            .expect("row too large");
        let shape = [index.shape(), &self.shape()[1..]].concat();
        let ids = if index.element_size() > 4 {
            let valid = index
                .less(&index.constant(crate::Scalar::Int(rows as i128)))
                .bitwise_and(&index.greater_equal(&index.scalar(0.)));
            valid.where_cond(&index.int(), &index.int().scalar(-1.))
        } else {
            index.int()
        };
        Self::custom_kernel(&[self, &ids], shape, self.dtype(), Lookup { rows, width })
    }
}
