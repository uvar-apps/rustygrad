//! Host arrays and file-backed byte ranges. Cloning a disk view shares its file.
use crate::{DType, Device, Element, Result, Tensor, engine::Buffer};
use ndarray::ArrayD;
use ndarray_npy::{ReadableElement, WritableElement};
use std::{fs::File, io::Write, path::Path, rc::Rc};

pub(crate) struct Disk {
    file: Rc<File>,
    offset: u64,
    len: usize,
}

impl Disk {
    pub fn temporary(bytes: &[u8]) -> Result<Self> {
        let mut file = tempfile::tempfile()?;
        file.write_all(bytes)?;
        Ok(Self {
            file: Rc::new(file),
            offset: 0,
            len: bytes.len(),
        })
    }
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err("disk view out of bounds".into());
        }
        Ok(Self {
            file: self.file.clone(),
            offset: self.offset + start as u64,
            len,
        })
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        let mut data = vec![0u8; self.len];
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(self.file.as_ref(), &mut data, self.offset)?;
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = self.file.as_ref();
            file.seek(SeekFrom::Start(self.offset))?;
            file.read_exact(&mut data)?;
        }
        Ok(data)
    }
}

pub(crate) fn contiguous_range(t: &Tensor) -> Result<(usize, usize)> {
    let crate::tensor::Op::Shrink(bounds) = &t.0.op else {
        return Err("expected a contiguous slice".into());
    };
    let mut start = 0;
    let mut end = 0;
    for (&(lo, hi), &n) in bounds.iter().zip(t.0.src[0].shape()) {
        if lo == hi {
            return Ok((0, 0));
        }
        start = start * n + lo;
        end = end * n + hi - 1;
    }
    if end + 1 - start != t.numel() {
        return Err("view is not a contiguous byte range".into());
    }
    Ok((start * t.element_size(), t.nbytes()))
}

impl Tensor {
    /// A read-only vector of file bytes. Narrow it before transferring to read
    /// only the selected range, including during compiled graph replay.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())?;
        let storage = Disk {
            file: Rc::new(file),
            offset: 0,
            len,
        };
        Ok(Self::from_buffer(
            Rc::new(Buffer::Disk(storage)),
            vec![len],
            Device::Disk,
            DType::U8,
        ))
    }
    /// Return an owned file handle, starting byte offset and byte count for a
    /// contiguous disk tensor. Nested disk views include all parent offsets.
    /// This realizes the disk view without reading its bytes into memory.
    /// Use positioned I/O on the handle and keep reads inside the returned range.
    /// The handle shares its open file description with the tensor.
    #[cfg(unix)]
    pub fn file_range(&self) -> Result<(File, u64, usize)> {
        if self.device() != Device::Disk {
            return Err("expected a disk tensor".into());
        }
        let storage = self.buffer()?;
        let Buffer::Disk(view) = storage.as_ref() else {
            return Err("expected file-backed storage".into());
        };
        Ok((view.file.try_clone()?, view.offset, view.len))
    }

    /// Write raw little-endian storage to a file and return a typed disk view.
    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut temp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        temp.write_all(&self.to_bytes()?)?;
        temp.persist(path)?;
        Ok(Self::from_file(path)?
            .bitcast(self.dtype())
            .reshape(self.shape()))
    }
    pub fn from_numpy<T: Element>(array: &ArrayD<T>) -> Self {
        let data = array.as_standard_layout();
        Self::from_slice(data.as_slice().unwrap(), array.shape()).to(Device::Npy)
    }
    /// Return a dynamic-rank Rust array, casting to the requested element type.
    pub fn numpy<T: Element>(&self) -> Result<ArrayD<T>> {
        Ok(ArrayD::from_shape_vec(
            self.shape(),
            self.to_vec_as::<T>()?,
        )?)
    }
    pub fn read_npy<T: Element + ReadableElement>(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self::from_numpy::<T>(&ndarray_npy::read_npy(path)?))
    }
    pub fn write_npy<T: Element + WritableElement>(&self, path: impl AsRef<Path>) -> Result<()> {
        ndarray_npy::write_npy(path, &self.numpy::<T>()?)?;
        Ok(())
    }
}
