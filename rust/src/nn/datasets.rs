//! Readers for local, uncompressed MNIST IDX files.
use crate::{Device, Result, Tensor};
use std::{fs, path::Path};

pub struct Mnist {
    images: Vec<u8>,
    labels: Vec<u8>,
}

impl Mnist {
    pub fn load(path: impl AsRef<Path>, train: bool) -> Result<Self> {
        let split = if train { "train" } else { "t10k" };
        let images = fs::read(path.as_ref().join(format!("{split}-images-idx3-ubyte")))?;
        let labels = fs::read(path.as_ref().join(format!("{split}-labels-idx1-ubyte")))?;
        if images.len() < 16
            || labels.len() < 8
            || images[..4] != 2051u32.to_be_bytes()
            || labels[..4] != 2049u32.to_be_bytes()
            || images[4..8] != labels[4..8]
            || images[8..12] != 28u32.to_be_bytes()
            || images[12..16] != 28u32.to_be_bytes()
        {
            return Err("invalid MNIST headers".into());
        }
        let n = u32::from_be_bytes(labels[4..8].try_into()?) as usize;
        if n == 0
            || labels.len() - 8 != n
            || n.checked_mul(784) != Some(images.len() - 16)
            || labels[8..].iter().any(|&label| label >= 10)
        {
            return Err("invalid MNIST data".into());
        }
        Ok(Self { images, labels })
    }

    pub fn samples(&self) -> usize {
        self.labels.len() - 8
    }

    /// Fetch normalized NCHW images and class indices. Only the selected
    /// batch is converted to floats and transferred to the device.
    pub fn batch(&self, indices: &[usize], device: Device) -> (Tensor, Vec<usize>) {
        let mut images = Vec::with_capacity(indices.len() * 784);
        let mut labels = Vec::with_capacity(indices.len());
        for &i in indices {
            assert!(i < self.samples(), "sample index out of range");
            let start = 16 + i * 784;
            images.extend(
                self.images[start..start + 784]
                    .iter()
                    .map(|&p| p as f32 / 255.),
            );
            labels.push(self.labels[8 + i] as usize);
        }
        (
            Tensor::from_vec(images, [indices.len(), 1, 28, 28]).to(device),
            labels,
        )
    }
}
