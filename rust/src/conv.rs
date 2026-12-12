//! Sliding windows, pooling and convolution use movement and reduction
//! primitives so they share the same code generation and gradient rules.
use crate::Tensor;
use crate::tensor::{Reduce, axis_index, numel};

#[derive(Clone, Copy, Debug)]
pub struct ConvOptions<const D: usize> {
    pub stride: [usize; D],
    pub dilation: [usize; D],
    /// Symmetric padding on (height, width).
    pub padding: [usize; D],
    pub groups: usize,
}

pub type Conv2dOptions = ConvOptions<2>;
pub type Conv1dOptions = ConvOptions<1>;

impl<const D: usize> Default for ConvOptions<D> {
    fn default() -> Self {
        Self {
            stride: [1; D],
            dilation: [1; D],
            padding: [0; D],
            groups: 1,
        }
    }
}

impl Tensor {
    /// Replace an axis by the number of sliding windows and append window size.
    pub fn unfold(&self, axis: isize, size: usize, step: usize, dilation: usize) -> Self {
        let axis = axis_index(axis, self.ndim());
        let x = self.transpose(axis as isize, -1);
        let (&n, prefix) = x.shape().split_last().unwrap();
        assert!(size > 0 && step > 0 && dilation > 0, "invalid window");
        let span = (size - 1).checked_mul(dilation).expect("window overflow");
        assert!(span < n, "kernel larger than input");
        let count = (n - span).div_ceil(step);
        let outer = numel(prefix);
        // Each successive row of the repeated input starts 'dilation'
        // elements later modulo n. Keep the first lane of each stride.
        let width = numel(&[count, step]);
        let copies = width.saturating_sub(dilation).div_ceil(n).max(1);
        let pitch = numel(&[copies, n])
            .checked_add(dilation)
            .expect("window overflow");
        let total = numel(&[size, pitch]);
        let repeats = total.div_ceil(n);
        let windows = x
            .reshape([outer, 1, n])
            .expand([outer, repeats, n])
            .reshape([outer, numel(&[repeats, n])])
            .shrink(&[(0, outer), (0, total)])
            .reshape([outer, size, pitch])
            .shrink(&[(0, outer), (0, size), (0, width)])
            .reshape([outer, size, count, step])
            .shrink(&[(0, outer), (0, size), (0, count), (0, 1)]);
        let mut shape = prefix.to_vec();
        shape.extend([size, count]);
        windows.reshape(shape).t().transpose(axis as isize, -2)
    }

    fn pool(&self, k: [usize; 2], stride: [usize; 2], d: [usize; 2]) -> Self {
        self.unfold(-2, k[0], stride[0], d[0])
            .unfold(-2, k[1], stride[1], d[1])
    }

    pub fn max_pool2d(&self, kernel: [usize; 2], stride: [usize; 2]) -> Self {
        let x = self.pool(kernel, stride, [1, 1]);
        x.reduce(Reduce::Max, &[x.ndim() - 2, x.ndim() - 1], false)
    }

    pub fn avg_pool2d(&self, kernel: [usize; 2], stride: [usize; 2]) -> Self {
        self.pool(kernel, stride, [1, 1])
            .mean_axes(&[-2, -1], false)
    }

    /// NCHW grouped cross-correlation, with OIHW weights.
    pub fn conv2d(&self, weight: &Self, bias: Option<&Self>, options: Conv2dOptions) -> Self {
        let &[batch, channels, _, _] = self.shape() else {
            panic!("expected NCHW")
        };
        let &[out, cin, kh, kw] = weight.shape() else {
            panic!("expected OIHW")
        };
        let Conv2dOptions {
            stride,
            dilation,
            padding: [ph, pw],
            groups,
        } = options;
        assert!(groups > 0 && out.is_multiple_of(groups), "invalid groups");
        assert_eq!(channels, numel(&[groups, cin]), "input channels mismatch");
        let x = self
            .pad(&[(0, 0), (0, 0), (ph, ph), (pw, pw)])
            .pool([kh, kw], stride, dilation);
        let (oh, ow) = (x.shape()[2], x.shape()[3]);
        let x = x
            .reshape([batch, groups, cin, 1, oh, ow, kh, kw])
            .permute([0, 1, 3, 4, 5, 2, 6, 7]);
        let w = weight.reshape([1, groups, out / groups, 1, 1, cin, kh, kw]);
        let result = (x * w)
            .sum_axes(&[-3, -2, -1], false)
            .reshape([batch, out, oh, ow]);
        match bias {
            None => result,
            Some(b) => result + b.reshape([1, out, 1, 1]),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Linear,
    Nearest,
    NearestExact,
}

impl Tensor {
    pub fn conv_transpose2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        opts: Conv2dOptions,
        output_padding: [usize; 2],
    ) -> Self {
        let &[n, cin, h, w] = self.shape() else {
            panic!("expected NCHW")
        };
        let &[inputs, cout, kh, kw] = weight.shape() else {
            panic!("expected IOHW")
        };
        let Conv2dOptions {
            stride: [sh, sw],
            padding: [ph, pw],
            dilation: [dh, dw],
            groups,
        } = opts;
        let [oh, ow] = output_padding;
        assert!(groups > 0 && cin == inputs && cin.is_multiple_of(groups));
        assert!(
            [h, w, kh, kw, sh, sw, dh, dw].iter().all(|&v| v > 0),
            "zero dimension"
        );
        assert!(oh < sh.max(dh) && ow < sw.max(dw), "invalid output padding");
        let kernel = weight
            .unflatten(0, &[groups, cin / groups])
            .transpose(1, 2)
            .flip(&[-2, -1])
            .reshape([numel(&[groups, cout]), cin / groups, kh, kw]);
        let mut x = self.clone();
        if sh != 1 || sw != 1 {
            let (h2, w2) = (numel(&[h, sh]), numel(&[w, sw]));
            x = x
                .reshape([n, cin, h, 1, w, 1])
                .pad(&[(0, 0), (0, 0), (0, 0), (0, sh - 1), (0, 0), (0, sw - 1)])
                .reshape([n, cin, h2, w2])
                .shrink_to(&[n, cin, h2 - (sh - 1), w2 - (sw - 1)]);
        }
        let (y, xpad) = (numel(&[kh - 1, dh]), numel(&[kw - 1, dw]));
        let x = x.pad(&[
            (0, 0),
            (0, 0),
            (y, y.checked_add(oh).unwrap()),
            (xpad, xpad.checked_add(ow).unwrap()),
        ]);
        let x = x.shrink(&[
            (0, n),
            (0, cin),
            (ph, x.size(2).checked_sub(ph).unwrap()),
            (pw, x.size(3).checked_sub(pw).unwrap()),
        ]);
        x.conv2d(
            &kernel,
            bias,
            Conv2dOptions {
                groups,
                dilation: [dh, dw],
                ..Default::default()
            },
        )
    }

    pub fn max_pool2d_with_indices(&self, kernel: [usize; 2], stride: [usize; 2]) -> (Self, Self) {
        let (h, w) = (self.size(-2), self.size(-1));
        let n = numel(&[h, w]);
        let values = self.max_pool2d(kernel, stride);
        let ids = Self::indices(n, self.device())
            .reshape([h, w])
            .pool(kernel, stride, [1, 1]);
        let matches = self
            .pool(kernel, stride, [1, 1])
            .equal(&values.unsqueeze(-1).unsqueeze(-1));
        let index = matches
            .where_cond(&ids, &ids.constant(crate::dtype::Scalar::Int(n as i128)))
            .min_axis(-1, false)
            .min_axis(-1, false);
        (values, index)
    }

    pub fn max_unpool2d(&self, indices: &Self, output_size: [usize; 2]) -> Self {
        assert_eq!(self.shape(), indices.shape());
        let mut dims = self.shape()[..self.ndim() - 2].to_vec();
        dims.push(numel(&output_size));
        let base = self.scalar(0.).expand(&dims);
        let out = base.scatter_reduce(
            -1,
            &indices.flatten(-2),
            &self.flatten(-2),
            crate::ScatterReduce::Sum,
            true,
        );
        out.unflatten(-1, &output_size)
    }

    pub fn interpolate(&self, size: &[usize], mode: Interpolation, align_corners: bool) -> Self {
        assert!(!size.is_empty() && size.len() <= self.ndim());
        assert!(mode == Interpolation::Linear || !align_corners);
        let mut x = self.clone();
        for (d, &out) in size.iter().rev().enumerate() {
            let axis = self.ndim() - 1 - d;
            let input = self.shape()[axis];
            assert!(input > 0 && out > 0);
            let mut dims = vec![1; self.ndim()];
            dims[axis] = out;
            let mut next = x.shape().to_vec();
            next[axis] = out;
            let ids = Self::indices(out, self.device()).float();
            let expand = |t: &Self| t.reshape(&dims).expand(&next);
            let get = |id: &Self| x.gather(axis as isize, &expand(&id.int()));
            x = match mode {
                Interpolation::Linear => {
                    let pos = if align_corners {
                        ids * ((input - 1) as f32 / (out - 1).max(1) as f32)
                    } else {
                        ((ids + 0.5) * (input as f32 / out as f32) - 0.5)
                            .clamp(0., (input - 1) as f32)
                    };
                    let low = pos.floor();
                    get(&low).lerp(&get(&pos.ceil()), &expand(&(pos - low)))
                }
                _ => {
                    let shift = if mode == Interpolation::NearestExact {
                        0.5
                    } else {
                        0.
                    };
                    get(&((ids + shift) * (input as f32 / out as f32)))
                }
            };
        }
        x.cast(self.dtype())
    }
}

impl Tensor {
    /// Four-channel packed image convolution. Pack input and output channels
    /// per group and discard the alignment lanes after the float32 reduction.
    pub fn image_conv2d(&self, weight: &Self, bias: Option<&Self>, options: Conv2dOptions) -> Self {
        let &[n, c, h, w] = self.shape() else {
            panic!("expected NCHW")
        };
        let &[o, ci, kh, kw] = weight.shape() else {
            panic!("expected OIHW")
        };
        let Conv2dOptions {
            stride,
            dilation,
            padding: [ph, pw],
            groups: g,
        } = options;
        assert!(g > 0 && o.is_multiple_of(g) && c == numel(&[g, ci]));
        let out = o / g;
        let (ic, oc) = (ci.next_multiple_of(4), out.next_multiple_of(4));
        let x = self
            .reshape([n, g, ci, h, w])
            .pad_to(&[n, g, ic, h, w])
            .permute([0, 3, 4, 1, 2])
            .contiguous()
            .permute([0, 3, 4, 1, 2])
            .reshape([n, g, ic / 4, 4, h, w])
            .pad(&[(0, 0), (0, 0), (0, 0), (0, 0), (ph, ph), (pw, pw)])
            .pool([kh, kw], stride, dilation);
        let (oh, ow) = (x.size(4), x.size(5));
        let x =
            x.permute([0, 4, 5, 1, 2, 6, 7, 3])
                .reshape([n, oh, ow, g, 1, ic / 4, kh, kw, 4, 1]);
        let kernel = weight
            .reshape([g, out, ci, kh, kw])
            .pad_to(&[g, oc, ic, kh, kw])
            .reshape([g, oc / 4, 4, ic / 4, 4, kh, kw])
            .permute([0, 1, 3, 5, 6, 4, 2])
            .contiguous();
        let result = (x.float() * kernel.float())
            .sum_axes(&[-5, -4, -3, -2], false)
            .contiguous()
            .reshape([n, oh, ow, g, oc])
            .narrow(-1, 0, out)
            .reshape([n, oh, ow, o])
            .permute([0, 3, 1, 2]);
        match bias {
            Some(b) => result + b.reshape([1, o, 1, 1]),
            None => result,
        }
    }

    /// Express a broadcast matrix product as a grouped 1x1 image convolution.
    pub fn image_dot(&self, w: &Self) -> Self {
        assert!(self.ndim() > 0 && w.ndim() > 0);
        let (a, b) = (self.ndim() > 1, w.ndim() > 1);
        let x = if a { self.clone() } else { self.unsqueeze(0) };
        let w = if b { w.clone() } else { w.unsqueeze(-1) };
        let (m, k, n) = (x.size(-2), x.size(-1), w.size(-1));
        assert_eq!(k, w.size(-2));
        let mut batch =
            crate::tensor::broadcast(&x.shape()[..x.ndim() - 2], &w.shape()[..w.ndim() - 2]);
        let groups = numel(&batch);
        if groups == 0 {
            return self
                .matmul(&if b { w } else { w.squeeze(Some(-1)) })
                .float();
        }
        let x = x
            .expand([&batch[..], &[m, k]].concat())
            .transpose(-1, -2)
            .reshape([1, numel(&[groups, k]), m, 1]);
        let w = w
            .expand([&batch[..], &[k, n]].concat())
            .transpose(-1, -2)
            .reshape([numel(&[groups, n]), k, 1, 1]);
        let y = x
            .image_conv2d(
                &w,
                None,
                Conv2dOptions {
                    groups,
                    ..Default::default()
                },
            )
            .reshape([groups, n, m])
            .transpose(-1, -2);
        if a {
            batch.push(m);
        }
        if b {
            batch.push(n);
        }
        y.reshape(batch)
    }
}
