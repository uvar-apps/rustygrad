//! Layers and optimizers. Parameters are ordinary tensors replaced at each step.
pub mod datasets;
mod layers;
use crate::{Device, Generator, Gradients, Result, Tensor};
pub use layers::*;

pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn new(
        input: usize,
        output: usize,
        bias: bool,
        device: Device,
        rng: &mut Generator,
    ) -> Self {
        let bound = (input as f32).sqrt().recip();
        Self {
            weight: rng.uniform([output, input], -bound, bound).to(device),
            bias: bias.then(|| rng.uniform([output], -bound, bound).to(device)),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.linear(&self.weight.t(), self.bias.as_ref())
    }

    pub fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        std::iter::once(&mut self.weight).chain(self.bias.iter_mut())
    }
}

pub struct Sgd {
    lr: f32,
}

impl Sgd {
    pub fn new(lr: f32) -> Self {
        assert!(lr >= 0.);
        Self { lr }
    }

    pub fn step<'a>(
        &self,
        params: impl IntoIterator<Item = &'a mut Tensor>,
        grads: &Gradients,
    ) -> Result<()> {
        let mut updates = Vec::new();
        for p in params {
            let g = grads.get(p).ok_or("missing parameter gradient")?;
            let next = (&*p - self.lr * g).materialize()?;
            updates.push((p, next));
        }
        for (p, next) in updates {
            *p = next;
        }
        Ok(())
    }
}

/// Adam with bias correction, using tinygrad's default betas and epsilon.
pub struct Adam {
    lr: f32,
    powers: [f32; 2],
    moments: std::collections::HashMap<usize, (Tensor, Tensor)>,
}

impl Adam {
    pub fn new(lr: f32) -> Self {
        assert!(lr >= 0.);
        Self {
            lr,
            powers: [1.; 2],
            moments: Default::default(),
        }
    }

    pub fn step<'a>(
        &mut self,
        params: impl IntoIterator<Item = &'a mut Tensor>,
        grads: &Gradients,
    ) -> Result<()> {
        let (b1, b2) = (0.9, 0.999);
        let powers = [self.powers[0] * b1, self.powers[1] * b2];
        let mut updates = Vec::new();
        let mut moments = std::collections::HashMap::new();
        // Keep changing values in buffers so CUDA reuses the same kernels.
        let correction = Tensor::from([1. - powers[0], 1. - powers[1]]);
        let mut params = params.into_iter().peekable();
        let device = params.peek().ok_or("no parameters")?.device();
        let correction = correction.to(device);
        let c1 = correction.shrink(&[(0, 1)]).reshape([]);
        let c2 = correction.shrink(&[(1, 2)]).reshape([]);
        for p in params {
            if p.device() != device {
                return Err("Adam parameters must share a device".into());
            }
            let g = grads.get(p).ok_or("missing parameter gradient")?;
            let (m, v) = if self.moments.is_empty() {
                let zero = p.scalar(0.).expand(p.shape());
                (zero.clone(), zero)
            } else {
                self.moments
                    .get(&p.0.id)
                    .ok_or("Adam parameter changed outside step")?
                    .clone()
            };
            let m = (m * b1 + g * (1. - b1)).materialize()?;
            let v = (v * b2 + g.square() * (1. - b2)).materialize()?;
            let update = (&m / &c1) / ((&v / &c2).sqrt() + 1e-8);
            let next = (&*p - self.lr * update).materialize()?;
            moments.insert(next.0.id, (m, v));
            updates.push((p, next));
        }
        if !self.moments.is_empty() && self.moments.len() != updates.len() {
            return Err("Adam parameter set changed".into());
        }
        self.moments = moments;
        self.powers = powers;
        for (p, next) in updates {
            *p = next;
        }
        Ok(())
    }
}

/// Convolution layers store weights as OI... for ordinary convolution and
/// IO... for transposed convolution, with the second axis split by group.
pub struct Convolution<const D: usize, const TRANSPOSE: bool> {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub options: crate::ConvOptions<D>,
    pub output_padding: [usize; D],
}

pub type Conv1d = Convolution<1, false>;
pub type Conv2d = Convolution<2, false>;
pub type ConvTranspose1d = Convolution<1, true>;
pub type ConvTranspose2d = Convolution<2, true>;

impl<const D: usize, const TRANSPOSE: bool> Convolution<D, TRANSPOSE> {
    pub fn new(
        input: usize,
        output: usize,
        kernel: [usize; D],
        options: crate::ConvOptions<D>,
        bias: bool,
        device: Device,
        rng: &mut Generator,
    ) -> Self {
        assert!(matches!(D, 1 | 2));
        assert!(
            options.groups > 0
                && input.is_multiple_of(options.groups)
                && output.is_multiple_of(options.groups)
        );
        let bound = (crate::tensor::numel(&[input, crate::tensor::numel(&kernel)]) as f32)
            .sqrt()
            .recip();
        let dims = if TRANSPOSE {
            [input, output / options.groups]
        } else {
            [output, input / options.groups]
        };
        let shape = [&dims[..], &kernel].concat();
        Self {
            weight: rng.uniform(shape, -bound, bound).to(device),
            bias: bias.then(|| rng.uniform([output], -bound, bound).to(device)),
            options,
            output_padding: [0; D],
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let expand = |v: [usize; D], fill| if D == 1 { [fill, v[0]] } else { [v[0], v[1]] };
        let opts = crate::Conv2dOptions {
            stride: expand(self.options.stride, 1),
            padding: expand(self.options.padding, 0),
            dilation: expand(self.options.dilation, 1),
            groups: self.options.groups,
        };
        let (x, w) = if D == 1 {
            (x.unsqueeze(2), self.weight.unsqueeze(2))
        } else {
            (x.clone(), self.weight.clone())
        };
        let out = if TRANSPOSE {
            x.conv_transpose2d(&w, self.bias.as_ref(), opts, expand(self.output_padding, 0))
        } else {
            x.conv2d(&w, self.bias.as_ref(), opts)
        };
        if D == 1 { out.squeeze(Some(2)) } else { out }
    }

    pub fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        std::iter::once(&mut self.weight).chain(self.bias.iter_mut())
    }
}

pub struct BatchNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub eps: f32,
    pub momentum: f32,
}

impl BatchNorm {
    pub fn new(channels: usize, device: Device) -> Self {
        Self {
            weight: Tensor::ones([channels]).to(device),
            bias: Tensor::zeros([channels]).to(device),
            running_mean: Tensor::zeros([channels]).to(device),
            running_var: Tensor::ones([channels]).to(device),
            eps: 1e-5,
            momentum: 0.1,
        }
    }

    pub fn forward(&mut self, x: &Tensor, training: bool) -> Result<Tensor> {
        let mut shape = vec![1; x.ndim()];
        let channels = x.shape()[1];
        assert_eq!(self.weight.shape(), &[channels]);
        shape[1] = channels;
        let (mean, var) = if training {
            let axes: Vec<_> = (0..x.ndim() as isize).filter(|&i| i != 1).collect();
            let mean = x.mean_axes(&axes, false);
            let var = (x - mean.detach().reshape(&shape))
                .square()
                .mean_axes(&axes, false);
            let n = x.numel() / channels;
            assert!(
                n > 1,
                "batch normalization requires multiple samples per channel"
            );
            let m = self.momentum;
            let new_mean = ((1. - m) * &self.running_mean + m * &mean).materialize()?;
            let new_var = ((1. - m) * &self.running_var + (m * n as f32 / (n - 1) as f32) * &var)
                .materialize()?;
            self.running_mean = new_mean;
            self.running_var = new_var;
            (mean, var)
        } else {
            (self.running_mean.clone(), self.running_var.clone())
        };
        let y = (x - mean.reshape(&shape)) / (var + self.eps).sqrt().reshape(&shape);
        Ok(y * self.weight.reshape(&shape) + self.bias.reshape(&shape))
    }

    pub fn parameters(&mut self) -> [&mut Tensor; 2] {
        [&mut self.weight, &mut self.bias]
    }
}
