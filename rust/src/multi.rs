//! Keep the logical graph for differentiation and a set of device-local graphs
//! for execution. Operations that span partitions gather on the first device.
use crate::{
    DType, Device, Tensor,
    tensor::{Op, Reduce, axis_index, numel},
};

pub(crate) struct Shards {
    axis: Option<usize>,
    parts: Vec<Tensor>,
}
impl Shards {
    fn devices(&self) -> Vec<Device> {
        self.parts.iter().map(Tensor::device).collect()
    }
    pub fn gather(&self) -> Tensor {
        let Some(axis) = self.axis else {
            return self.parts[0].clone();
        };
        let first = self.parts[0].device();
        let pieces: Vec<_> = self.parts.iter().map(|p| p.to(first)).collect();
        Tensor::cat(&pieces.iter().collect::<Vec<_>>(), axis as isize)
    }
}

impl Tensor {
    /// Assemble local device tensors without copying them through a central buffer.
    pub fn from_shards(parts: Vec<Self>, axis: Option<usize>) -> Self {
        let first = parts.first().expect("empty device list");
        assert!(parts.iter().all(|p| p.dtype() == first.dtype()
            && p.shape() == first.shape()
            && p.shards().is_none()));
        if parts.len() == 1 {
            return first.clone();
        }
        let mut shape = first.shape().to_vec();
        if let Some(a) = axis {
            shape[a] = shape[a].checked_mul(parts.len()).expect("shape overflow");
        }
        let (device, dtype) = (first.device(), first.dtype());
        Self::new(Op::FromShards(axis), parts, shape, device, dtype)
    }

    /// Partition equally on one axis or replicate on all devices with None.
    pub fn shard(&self, devices: &[Device], axis: Option<isize>) -> Self {
        assert!(!devices.is_empty(), "empty device group");
        assert!(self.0.shards.is_none(), "already sharded");
        if devices.len() == 1 {
            return self.to(devices[0]);
        }
        let axis = if self.ndim() == 0 {
            None
        } else {
            axis.map(|a| axis_index(a, self.ndim()))
        };
        if let Some(a) = axis {
            assert!(
                self.shape()[a].is_multiple_of(devices.len()),
                "uneven partition"
            );
        }
        Self::new(
            Op::Shard(devices.to_vec(), axis),
            vec![self.clone()],
            self.shape().to_vec(),
            devices[0],
            self.dtype(),
        )
        .is_param_(self.is_param())
    }
    pub fn shard_(&mut self, devices: &[Device], axis: Option<isize>) -> &mut Self {
        self.replace(&self.shard(devices, axis))
    }
    pub fn shard_like(&self, other: &Self) -> Self {
        let Some(layout) = &other.0.shards else {
            return self.to(other.device());
        };
        let devices = layout.devices();
        if let Some(s) = &self.0.shards {
            if s.devices() == devices && s.axis == layout.axis {
                return self.clone();
            }
            return self.to(devices[0]).shard_like(other);
        }
        self.shard(&devices, layout.axis.map(|a| a as isize))
    }
    pub fn shard_axis(&self) -> Option<usize> {
        self.0.shards.as_ref().and_then(|s| s.axis)
    }
    pub fn shards(&self) -> Option<&[Self]> {
        self.0.shards.as_ref().map(|s| s.parts.as_slice())
    }
    pub fn devices(&self) -> Vec<Device> {
        self.0
            .shards
            .as_ref()
            .map_or_else(|| vec![self.device()], Shards::devices)
    }
}

fn part(t: &Tensor, i: usize, n: usize, axis: Option<usize>, device: Device) -> Tensor {
    if let Some(a) = axis {
        let size = t.shape()[a] / n;
        t.narrow(a as isize, i * size, size).to(device)
    } else {
        t.to(device)
    }
}

pub(crate) fn distribute(op: &Op, src: &[Tensor], shape: &[usize], dtype: DType) -> Option<Shards> {
    if let Op::FromShards(axis) = op {
        return Some(Shards {
            axis: *axis,
            parts: src.to_vec(),
        });
    }
    if let Op::Shard(devices, axis) = op {
        let parts = devices
            .iter()
            .enumerate()
            .map(|(i, &d)| part(&src[0], i, devices.len(), *axis, d))
            .collect();
        return Some(Shards { parts, axis: *axis });
    }
    let first = src.iter().find_map(|s| s.0.shards.as_ref())?;
    let devices = first.devices();
    let n = devices.len();
    let mut axis = src.iter().find_map(Tensor::shard_axis);
    let input_axis = axis;
    let mut reverse = false;
    let mut combine = None;
    for layout in src.iter().filter_map(|t| t.0.shards.as_ref()) {
        if layout.devices() != devices || (layout.axis.is_some() && layout.axis != axis) {
            return None;
        }
    }
    match op {
        Op::Binary(_)
        | Op::Unary(_)
        | Op::Where
        | Op::Cast
        | Op::Contiguous
        | Op::ContiguousBackward
        | Op::Detach => {}
        // A wider dtype can straddle a partition boundary on the last axis.
        Op::Bitcast if axis.is_none_or(|a| shape[a].is_multiple_of(n)) => {}
        Op::Permute(order) => axis = axis.map(|a| order.iter().position(|&i| i == a).unwrap()),
        Op::Expand => axis = axis.map(|a| a + shape.len() - src[0].ndim()),
        Op::Flip(axes) => reverse = axis.is_some_and(|a| axes.contains(&a)),
        Op::Reshape => {
            if let Some(a) = axis {
                let prefix = numel(&src[0].shape()[..a]);
                axis = Some(
                    (0..shape.len())
                        .find(|&i| numel(&shape[..i]) == prefix && shape[i].is_multiple_of(n))?,
                );
            }
        }
        Op::Reduce(kind, k) => {
            if let Some(a) = axis {
                if a < *k {
                    combine = Some(*kind);
                    axis = None;
                } else {
                    axis = Some(a - *k);
                }
            }
        }
        // Views crossing a partition boundary require the logical input.
        _ => return None,
    }
    let mut local_shape = shape.to_vec();
    if let Some(a) = axis {
        local_shape[a] /= n;
    }
    let mut parts = Vec::with_capacity(n);
    for (i, &d) in devices.iter().enumerate() {
        let index = if reverse { n - 1 - i } else { i };
        let args = src
            .iter()
            .map(|x| {
                if let Some(layout) = &x.0.shards {
                    let piece = &layout.parts[index];
                    if layout.axis == input_axis {
                        piece.to(d)
                    } else {
                        part(piece, index, n, input_axis, d)
                    }
                } else {
                    part(x, index, n, input_axis, d)
                }
            })
            .collect();
        parts.push(Tensor::new(op.clone(), args, local_shape.clone(), d, dtype));
    }
    if let Some(reduce) = combine {
        let global = parts
            .iter()
            .map(|p| p.to(devices[0]))
            .reduce(|x, y| match reduce {
                Reduce::Sum => x + y,
                Reduce::Max => x.maximum(&y),
                Reduce::Prod => x * y,
            })
            .unwrap()
            .contiguous();
        parts = devices.iter().map(|&d| global.to(d)).collect();
    }
    Some(Shards { parts, axis })
}
