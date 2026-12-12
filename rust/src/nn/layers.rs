use crate::{Device, Generator, Tensor, tensor::numel};

pub type BatchNorm2d = super::BatchNorm;
pub type BatchNorm3d = super::BatchNorm;

pub struct LayerNorm {
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub eps: f32,
    shape: Vec<usize>,
}

impl LayerNorm {
    pub fn new(shape: impl AsRef<[usize]>, affine: bool, device: Device) -> Self {
        let shape = shape.as_ref().to_vec();
        assert!(!shape.is_empty());
        Self {
            weight: affine.then(|| Tensor::ones(&shape).to(device)),
            bias: affine.then(|| Tensor::zeros(&shape).to(device)),
            eps: 1e-5,
            shape,
        }
    }
    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert!(x.shape().ends_with(&self.shape));
        let axes: Vec<_> = (-(self.shape.len() as isize)..0).collect();
        let y = x.layernorm(&axes, self.eps);
        if let (Some(w), Some(b)) = (&self.weight, &self.bias) {
            y * w + b
        } else {
            y
        }
    }
    pub fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.weight.iter_mut().chain(self.bias.iter_mut())
    }
}

pub struct LayerNorm2d(pub LayerNorm);

impl LayerNorm2d {
    pub fn new(channels: usize, affine: bool, device: Device) -> Self {
        Self(LayerNorm::new([channels], affine, device))
    }
    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.0
            .forward(&x.permute([0, 2, 3, 1]))
            .permute([0, 3, 1, 2])
    }
    pub fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.0.parameters()
    }
}

pub struct GroupNorm {
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub eps: f32,
    groups: usize,
    channels: usize,
}

impl GroupNorm {
    pub fn new(groups: usize, channels: usize, affine: bool, device: Device) -> Self {
        assert!(groups > 0 && channels.is_multiple_of(groups));
        Self {
            weight: affine.then(|| Tensor::ones([channels]).to(device)),
            bias: affine.then(|| Tensor::zeros([channels]).to(device)),
            eps: 1e-5,
            groups,
            channels,
        }
    }
    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.size(1), self.channels);
        let width = numel(&x.shape()[1..]) / self.groups;
        let y = x
            .reshape([x.size(0), self.groups, width])
            .layernorm(&[-1], self.eps)
            .reshape(x.shape());
        if let (Some(w), Some(b)) = (&self.weight, &self.bias) {
            let mut dims = vec![1; x.ndim()];
            dims[1] = self.channels;
            y * w.reshape(&dims) + b.reshape(&dims)
        } else {
            y
        }
    }
    pub fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.weight.iter_mut().chain(self.bias.iter_mut())
    }
}

pub struct InstanceNorm(pub GroupNorm);

impl InstanceNorm {
    pub fn new(features: usize, affine: bool, device: Device) -> Self {
        Self(GroupNorm::new(features, features, affine, device))
    }
    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.0.forward(x)
    }
    pub fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.0.parameters()
    }
}

pub struct RMSNorm {
    pub weight: Option<Tensor>,
    pub eps: f32,
}

impl RMSNorm {
    pub fn new(dim: usize, affine: bool, device: Device) -> Self {
        Self {
            weight: affine.then(|| Tensor::ones([dim]).to(device)),
            eps: 1e-6,
        }
    }
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let y = x.float().rmsnorm(&[-1], self.eps);
        let y = if let Some(w) = &self.weight { y * w } else { y };
        y.cast(x.dtype())
    }
    pub fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.weight.iter_mut()
    }
}

pub struct Embedding {
    pub weight: Tensor,
}

impl Embedding {
    pub fn new(vocab: usize, dim: usize, device: Device, rng: &mut Generator) -> Self {
        Self {
            weight: rng.glorot_uniform([vocab, dim]).to(device),
        }
    }
    pub fn forward(&self, index: &Tensor) -> Tensor {
        let mask = index.one_hot(self.weight.size(0)).bool().unsqueeze(-1);
        mask.where_cond(&self.weight, &self.weight.scalar(0.))
            .sum_axis(-2, false)
            .cast(self.weight.dtype())
    }
    pub fn parameters(&mut self) -> [&mut Tensor; 1] {
        [&mut self.weight]
    }
}

pub struct LSTMCell {
    pub weight_ih: Tensor,
    pub weight_hh: Tensor,
    pub bias_ih: Option<Tensor>,
    pub bias_hh: Option<Tensor>,
}

impl LSTMCell {
    pub fn new(
        input: usize,
        hidden: usize,
        bias: bool,
        device: Device,
        rng: &mut Generator,
    ) -> Self {
        let bound = (hidden as f32).sqrt().recip();
        let n = numel(&[4, hidden]);
        Self {
            weight_ih: rng.uniform([n, input], -bound, bound).to(device),
            weight_hh: rng.uniform([n, hidden], -bound, bound).to(device),
            bias_ih: bias.then(|| Tensor::zeros([n]).to(device)),
            bias_hh: bias.then(|| Tensor::zeros([n]).to(device)),
        }
    }
    pub fn forward(&self, x: &Tensor, state: Option<(&Tensor, &Tensor)>) -> (Tensor, Tensor) {
        let zero = x.scalar(0.).expand([x.size(0), self.weight_hh.size(1)]);
        let (h, c) = state.unwrap_or((&zero, &zero));
        let gates = x.linear(&self.weight_ih.t(), self.bias_ih.as_ref())
            + h.linear(&self.weight_hh.t(), self.bias_hh.as_ref());
        let gates = gates.chunk(4, 1);
        let cell = gates[1].sigmoid() * c + gates[0].sigmoid() * gates[2].tanh();
        (gates[3].sigmoid() * cell.tanh(), cell)
    }
    pub fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        [&mut self.weight_ih, &mut self.weight_hh]
            .into_iter()
            .chain(self.bias_ih.iter_mut())
            .chain(self.bias_hh.iter_mut())
    }
}
