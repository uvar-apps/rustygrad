//! Sliding windows, pooling and convolution use movement and reduction
//! primitives so they share the same code generation and gradient rules.
use crate::Tensor;
use crate::tensor::{Reduce, axis_index, numel};

#[derive(Clone, Copy, Debug)]
pub struct Conv2dOptions {
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    /// Symmetric padding on (height, width).
    pub padding: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dOptions {
    fn default() -> Self {
        Self {
            stride: [1; 2],
            dilation: [1; 2],
            padding: [0; 2],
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
