//! Threefry2x32 and float conversion from tinygrad/mixin/rand.py and
//! tinygrad/codegen/decomp/op.py.
use crate::{Tensor, tensor::numel};

pub(crate) fn threefry([a, b]: [u32; 2], [lo, hi]: [u32; 2]) -> [u32; 2] {
    let keys = [hi, lo ^ hi ^ 0x1bd11bda, lo];
    let mut x = a.wrapping_add(lo);
    let mut y = b.wrapping_add(hi);
    for i in 0..5 {
        for rot in [[13, 15, 26, 6], [17, 29, 16, 24]][i % 2] {
            x = x.wrapping_add(y);
            y = x ^ y.rotate_left(rot);
        }
        x = x.wrapping_add(keys[i % 3]);
        y = y.wrapping_add(keys[(i + 1) % 3]).wrapping_add(i as u32 + 1);
    }
    [x, y]
}

/// A reproducible host-side random stream matching the first device after
/// Tensor.manual_seed in tinygrad. Pass it explicitly to layer constructors.
pub struct Generator {
    seed: u32,
    counter: u64,
}

impl Generator {
    pub fn new(seed: u32) -> Self {
        Self { seed, counter: 0 }
    }

    pub fn rand(&mut self, shape: impl AsRef<[usize]>) -> Tensor {
        let n = numel(shape.as_ref());
        let mut data = vec![0.; n];
        for chunk in data.chunks_mut(u32::MAX as usize) {
            let count = [self.counter as u32, (self.counter >> 32) as u32];
            // Low 32 bits of SHA-256 of the first device ordinal (four zero bytes).
            let key = threefry(count, [0x14b81119, self.seed]);
            let half = chunk.len().div_ceil(2);
            let unit = |bits: u32| f32::from_bits(1f32.to_bits() | (bits >> 9)) - 1.;
            for i in 0..half {
                let [a, b] = threefry([i as u32, (half + i) as u32], key);
                chunk[i] = unit(a);
                if half + i < chunk.len() {
                    chunk[half + i] = unit(b);
                }
            }
            self.counter = self.counter.wrapping_add(chunk.len() as u64);
        }
        Tensor::from_vec(data, shape)
    }

    pub fn uniform(&mut self, shape: impl AsRef<[usize]>, low: f32, high: f32) -> Tensor {
        assert!(low < high, "empty uniform range");
        self.rand(shape) * (high - low) + low
    }
}

impl Generator {
    pub fn manual_seed(&mut self, seed: u32) {
        *self = Self::new(seed);
    }
    pub fn rand_like(&mut self, t: &Tensor) -> Tensor {
        self.rand(t.shape()).to(t.device()).cast(t.dtype())
    }
    pub fn randn(&mut self, shape: impl AsRef<[usize]>) -> Tensor {
        let shape = [&[2usize][..], shape.as_ref()].concat();
        let src = self.rand(shape);
        (src.select(0, 0) * std::f32::consts::TAU).cos()
            * ((1. - src.select(0, 1)).log() * (-2.)).sqrt()
    }
    pub fn randn_like(&mut self, t: &Tensor) -> Tensor {
        self.randn(t.shape()).to(t.device()).cast(t.dtype())
    }
    pub fn normal(&mut self, shape: impl AsRef<[usize]>, mean: f32, std: f32) -> Tensor {
        self.randn(shape) * std + mean
    }
    pub fn randint(&mut self, shape: impl AsRef<[usize]>, low: i32, high: i32) -> Tensor {
        assert!(low < high);
        let x = (self.rand(shape) * (high as i64 - low as i64) as f32).int();
        &x + x.constant(crate::dtype::Scalar::Int(low as i128))
    }
    pub fn randperm(&mut self, n: usize) -> Tensor {
        self.rand([n]).argsort(0, false)
    }
    pub fn scaled_uniform(&mut self, shape: impl AsRef<[usize]>) -> Tensor {
        let bound = (numel(shape.as_ref()) as f32).sqrt().recip();
        self.uniform(shape, -bound, bound)
    }
    pub fn glorot_uniform(&mut self, shape: impl AsRef<[usize]>) -> Tensor {
        let s = shape.as_ref();
        let bound = (6. / (s[0] + numel(&s[1..])) as f32).sqrt();
        self.uniform(s, -bound, bound)
    }
    pub fn kaiming_uniform(&mut self, shape: impl AsRef<[usize]>, a: f32) -> Tensor {
        let bound = (6. / (1. + a * a) / numel(&shape.as_ref()[1..]) as f32).sqrt();
        self.uniform(shape, -bound, bound)
    }
    pub fn kaiming_normal(&mut self, shape: impl AsRef<[usize]>, a: f32) -> Tensor {
        let std = (2. / (1. + a * a) / numel(&shape.as_ref()[1..]) as f32).sqrt();
        self.normal(shape, 0., std)
    }
}

impl Tensor {
    pub fn dropout(&self, p: f32, training: bool, rng: &mut Generator) -> Self {
        assert!((0.0..=1.0).contains(&p));
        if !training || p == 0. {
            return self.clone();
        }
        if p == 1. {
            return self.zeros_like();
        }
        let u = rng.rand(self.shape()).to(self.device());
        u.greater_equal(&u.scalar(p))
            .where_cond(self, &self.scalar(0.))
            / (1. - p)
    }
    pub fn multinomial(&self, samples: usize, replacement: bool, rng: &mut Generator) -> Self {
        assert!((1..=2).contains(&self.ndim()) && samples > 0);
        let w = if self.ndim() == 1 {
            self.unsqueeze(0)
        } else {
            self.clone()
        };
        assert!(replacement || samples <= w.size(1));
        let idx = if replacement || samples == 1 {
            let cw = w.cumsum(1).float();
            let cdf = &cw / cw.select(1, -1).unsqueeze(1);
            let u = rng.rand([samples, w.size(0), 1]).to(self.device());
            u.greater_equal(&cdf).sum_axis(2, false).t()
        } else {
            (rng.rand(w.shape()).to(self.device()).log2() / w)
                .topk(samples, 1, true)
                .1
        };
        if self.ndim() == 1 {
            idx.squeeze(Some(0))
        } else {
            idx
        }
    }
}

impl Tensor {
    pub fn threefry(&self, seed: &Self) -> Self {
        assert_eq!(self.dtype(), crate::DType::U64);
        assert_eq!(seed.dtype(), crate::DType::U64);
        self.binary(seed, crate::tensor::Binary::Threefry)
    }

    /// A counter-based, stateless stream in the same low-half, high-half order
    /// as Tensor.random_bits. The key and counter each contain two uint32 words.
    pub fn random_bits(key: &Self, counter: &Self, count: usize) -> Self {
        use crate::{
            DType::{U32, U64},
            dtype::Scalar,
        };
        for t in [key, counter] {
            assert_eq!(t.shape(), [2]);
            assert_eq!(t.dtype(), U32);
        }
        assert_eq!(key.device(), counter.device());
        if count == 0 {
            return counter.narrow(0, 0, 0);
        }
        let pack = |t: &Self| t.bitcast(U64).reshape([]);
        let mut parts = vec![];
        let mut offset = 0;
        while offset < count {
            let n = (count - offset).min(u32::MAX as usize);
            let half = n.div_ceil(2);
            let low = Self::indices(half, key.device()).cast(U64);
            let high = &low + low.constant(Scalar::Int(half as i128));
            let counts = low.bitwise_or(&high.lshift(&low.scalar(32.)));
            let k =
                (pack(counter) + low.constant(Scalar::Int(offset as i128))).threefry(&pack(key));
            let bits = counts.threefry(&k);
            let words = Self::cat(
                &[&bits.cast(U32), &bits.rshift(&low.scalar(32.)).cast(U32)],
                0,
            );
            parts.push(words.narrow(0, 0, n));
            offset += n;
        }
        Self::cat(&parts.iter().collect::<Vec<_>>(), 0)
    }
}
