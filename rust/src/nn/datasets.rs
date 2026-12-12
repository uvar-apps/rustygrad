//! MNIST, Fashion-MNIST and CIFAR-10 dataset readers.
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

use super::state::{StateDict, bytes, tar_extract};
use std::io::Read;

impl Tensor {
    /// Download raw bytes, optionally decoding a gzip stream.
    pub fn from_url(url: &str, gunzip: bool) -> Result<Self> {
        let mut response = ureq::get(url)
            .header("accept-encoding", "identity")
            .call()?;
        let mut data = Vec::new();
        let reader = response.body_mut().as_reader();
        if gunzip {
            flate2::read::MultiGzDecoder::new(reader).read_to_end(&mut data)?;
        } else {
            reader.take(u64::MAX).read_to_end(&mut data)?;
        }
        Ok(bytes(data))
    }
}

pub type Splits = (Tensor, Tensor, Tensor, Tensor);

/// Return unscaled uint8 NCHW training images, training labels, test images and test labels.
pub fn mnist(device: Device, fashion: bool) -> Result<Splits> {
    let base = if fashion {
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
    } else {
        "https://storage.googleapis.com/cvdf-datasets/mnist/"
    };
    let load = |name: &str, shape: &[usize], header: usize| -> Result<Tensor> {
        let file = Tensor::from_url(&format!("{base}{name}.gz"), true)?;
        let len = crate::tensor::numel(shape);
        if file.numel() != header + len {
            return Err("incorrect MNIST file length".into());
        }
        Ok(file.narrow(0, header, len).reshape(shape).to(device))
    };
    Ok((
        load("train-images-idx3-ubyte", &[60000, 1, 28, 28], 16)?,
        load("train-labels-idx1-ubyte", &[60000], 8)?,
        load("t10k-images-idx3-ubyte", &[10000, 1, 28, 28], 16)?,
        load("t10k-labels-idx1-ubyte", &[10000], 8)?,
    ))
}

/// Parse already extracted CIFAR-10 binary batches. Channel bytes in each
/// record are planar. The first byte is the class label.
pub fn cifar_batches(files: &StateDict, device: Device) -> Result<Splits> {
    let split = |names: Vec<String>| -> Result<(Tensor, Tensor)> {
        let mut images = Vec::new();
        let mut labels = Vec::new();
        for name in names {
            let data = files
                .get(&format!("cifar-10-batches-bin/{name}.bin"))
                .ok_or("missing CIFAR batch")?
                .to_bytes()?;
            if data.is_empty() || !data.len().is_multiple_of(3073) {
                return Err("invalid CIFAR size".into());
            }
            for record in data.as_chunks::<3073>().0 {
                if record[0] >= 10 {
                    return Err("invalid CIFAR label".into());
                }
                labels.push(record[0]);
                images.extend_from_slice(&record[1..]);
            }
        }
        Ok((
            bytes(images).reshape([labels.len(), 3, 32, 32]).to(device),
            bytes(labels).to(device),
        ))
    };
    let (x, y) = split((1..=5).map(|i| format!("data_batch_{i}")).collect())?;
    let (test, labels) = split(vec!["test_batch".into()])?;
    Ok((x, y, test, labels))
}

pub fn cifar(device: Device) -> Result<Splits> {
    let archive = Tensor::from_url(
        "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-binary.tar.gz",
        true,
    )?;
    cifar_batches(&tar_extract(&archive)?, device)
}
