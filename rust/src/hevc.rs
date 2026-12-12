//! Annex B HEVC decoding to 8-bit NV12. FFmpeg owns the reference picture
//! buffer and handles picture reordering. CUDA selects the NVIDIA CUVID decoder.
use crate::{CustomKernel, DType, Device, Result, Tensor};
use ffmpeg_next::{self as av, format::Pixel, frame::Video};

pub struct HevcDecoder {
    codec: av::decoder::Video,
    device: Device,
}

impl HevcDecoder {
    pub fn new(device: Device) -> Result<Self> {
        av::init()?;
        let decoder = match device {
            Device::Cpu => av::decoder::find(av::codec::Id::HEVC),
            #[cfg(feature = "cuda")]
            Device::Cuda | Device::CudaOn(_) => av::decoder::find_by_name("hevc_cuvid"),
            _ => return Err("HEVC decoding requires CPU or CUDA".into()),
        }
        .ok_or("HEVC decoder unavailable")?;
        let mut context = av::codec::context::Context::new_with_codec(decoder).decoder();
        context.set_packet_time_base((1, 90_000));
        let codec = context.open_as(decoder)?.video()?;
        Ok(Self { codec, device })
    }

    /// Supply one access unit, including parameter sets before the first frame.
    /// B-frames may delay the first output. Call finish after the last unit.
    pub fn push(&mut self, unit: &Tensor) -> Result<Vec<Tensor>> {
        if unit.dtype() != DType::U8 || unit.numel() == 0 {
            return Err("expected nonempty HEVC bytes".into());
        }
        self.send(Some(&unit.to_bytes()?))?;
        self.frames()
    }
    pub fn finish(&mut self) -> Result<Vec<Tensor>> {
        self.send(None)?;
        self.frames()
    }
    fn frames(&mut self) -> Result<Vec<Tensor>> {
        let mut frames = vec![];
        while let Some(frame) = self.receive()? {
            let shape = [frame.height() as usize * 3 / 2, frame.width() as usize];
            let mut bytes = vec![0; crate::tensor::numel(&shape)];
            nv12(&frame, shape, &mut bytes)?;
            frames.push(Tensor::from_bytes(bytes, shape, DType::U8).to(self.device));
        }
        Ok(frames)
    }

    fn send(&mut self, unit: Option<&[u8]>) -> Result<()> {
        if let Some(data) = unit {
            if data.len() > i32::MAX as usize {
                return Err("oversized access unit".into());
            }
            self.codec.send_packet(&av::Packet::copy(data))?;
        } else {
            self.codec.send_eof()?;
        }
        Ok(())
    }
    fn receive(&mut self) -> Result<Option<Video>> {
        let mut frame = Video::empty();
        match self.codec.receive_frame(&mut frame) {
            Ok(()) => Ok(Some(frame)),
            Err(
                av::Error::Other {
                    errno: av::error::EAGAIN,
                }
                | av::Error::Eof,
            ) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
}

fn nv12(frame: &Video, [rows, pitch]: [usize; 2], dest: &mut [u8]) -> Result<()> {
    let (w, h) = (frame.width() as usize, frame.height() as usize);
    if w > pitch || rows != h + h / 2 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err(format!("invalid NV12 output [{rows},{pitch}] for {w}x{h}").into());
    }
    let planar = match frame.format() {
        Pixel::NV12 => false,
        Pixel::YUV420P | Pixel::YUVJ420P => true,
        _ => return Err("only 8-bit 4:2:0 video is supported".into()),
    };
    let row = |plane: usize, y: usize| &frame.data(plane)[y * frame.stride(plane)..];
    for y in 0..rows {
        let dst = &mut dest[y * pitch..y * pitch + w];
        if y < h {
            dst.copy_from_slice(&row(0, y)[..w]);
        } else if planar {
            let (u, v) = (row(1, y - h), row(2, y - h));
            for (i, pixel) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *pixel = [u[i], v[i]];
            }
        } else {
            dst.copy_from_slice(&row(1, y - h)[..w]);
        }
    }
    Ok(())
}

/// Split Annex B units at the first slice of each new picture. Keep all
/// slices of a tiled frame together and carry prefix NALs into the next unit.
pub fn access_units(data: &[u8]) -> Vec<&[u8]> {
    let mut start = 0;
    let mut picture = false;
    let mut units = vec![];
    for (i, prefix) in data.windows(3).enumerate() {
        if prefix != [0, 0, 1] || i + 6 > data.len() {
            continue;
        }
        let ty = (data[i + 3] >> 1) & 63;
        let first = ty <= 31 && (data[i + 5] & 128) != 0;
        if picture && (first || matches!(ty,32..=35|39|41..=44|48..=55)) {
            let end = if i > 0 && data[i - 1] == 0 { i - 1 } else { i };
            units.push(&data[start..end]);
            start = end;
            picture = false;
        }
        picture |= first;
    }
    if picture {
        units.push(&data[start..]);
    }
    units
}

#[derive(Debug)]
struct Decode {
    index: usize,
    shape: [usize; 2],
    device: Device,
}
// SAFETY: this operation only implements the checked host slice interface.
// CUDA video acceleration is requested through libavcodec.
unsafe impl CustomKernel for Decode {
    fn cpu(&self, inputs: &[&[u8]], out: &mut [u8]) -> Result<()> {
        let mut decoder = HevcDecoder::new(self.device)?;
        let mut index = 0;
        for packet in access_units(inputs[0]).into_iter().map(Some).chain([None]) {
            decoder.send(packet)?;
            while let Some(frame) = decoder.receive()? {
                if index == self.index {
                    return nv12(&frame, self.shape, out);
                }
                index += 1;
            }
        }
        Err("requested HEVC frame was not decoded".into())
    }
}

impl Tensor {
    /// Decode a display-order frame from an Annex B stream including its
    /// reference history. Shape is [height * 3 / 2, pitch] in NV12 bytes.
    pub fn decode_hevc_frame(&self, index: usize, shape: [usize; 2]) -> Self {
        assert_eq!(self.dtype(), DType::U8);
        assert!(shape.iter().all(|&d| d > 0));
        let device = self.device();
        Self::custom_kernel(
            &[&self.to(Device::Cpu)],
            shape,
            DType::U8,
            Decode {
                index,
                shape,
                device,
            },
        )
        .to(device)
    }
}
