//! Threefry2x32 and float conversion from tinygrad/mixin/rand.py and
//! tinygrad/codegen/decomp/op.py.
use crate::{Tensor, tensor::numel};

fn threefry([a, b]: [u32; 2], [lo, hi]: [u32; 2]) -> [u32; 2] {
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
