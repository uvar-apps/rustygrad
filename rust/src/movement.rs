//! Shape, slice and concatenation operations.
use crate::{
    Tensor,
    tensor::{Op, axis_index, numel},
};

impl Tensor {
    pub fn size(&self, axis: isize) -> usize {
        self.shape()[axis_index(axis, self.ndim())]
    }
    pub fn view(&self, shape: &[isize]) -> Self {
        let mut infer = None;
        let mut dims = Vec::with_capacity(shape.len());
        for (i, &s) in shape.iter().enumerate() {
            if s == -1 {
                assert!(
                    infer.replace(i).is_none(),
                    "only one inferred dimension allowed"
                );
                dims.push(1);
            } else {
                dims.push(usize::try_from(s).expect("negative dimension"));
            }
        }
        if let Some(i) = infer {
            let known = numel(&dims);
            assert!(
                known != 0 && self.numel().is_multiple_of(known),
                "invalid inferred shape"
            );
            dims[i] = self.numel() / known;
        }
        self.reshape(dims)
    }
    pub fn unsqueeze(&self, axis: isize) -> Self {
        let mut dims = self.shape().to_vec();
        dims.insert(axis_index(axis, self.ndim() + 1), 1);
        self.reshape(dims)
    }
    pub fn squeeze(&self, axis: Option<isize>) -> Self {
        let target = axis.map(|a| axis_index(a, self.ndim()));
        let dims: Vec<_> = self
            .shape()
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(i, n)| (n != 1 || target.is_some_and(|j| i != j)).then_some(n))
            .collect();
        self.reshape(dims)
    }
    pub fn unflatten(&self, axis: isize, sizes: &[usize]) -> Self {
        let i = axis_index(axis, self.ndim());
        assert_eq!(numel(sizes), self.shape()[i]);
        let mut shape = self.shape().to_vec();
        shape.splice(i..=i, sizes.iter().copied());
        self.reshape(shape)
    }
    pub fn narrow(&self, axis: isize, start: usize, len: usize) -> Self {
        let mut bounds: Vec<_> = self.shape().iter().map(|&s| (0, s)).collect();
        bounds[axis_index(axis, self.ndim())] =
            (start, start.checked_add(len).expect("slice overflow"));
        self.shrink(&bounds)
    }
    pub fn select(&self, axis: isize, index: isize) -> Self {
        self.narrow(axis, axis_index(index, self.size(axis)), 1)
            .squeeze(Some(axis))
    }
    pub fn shrink_to(&self, shape: &[usize]) -> Self {
        self.shrink(&shape.iter().map(|&s| (0, s)).collect::<Vec<_>>())
    }
    pub fn pad_to(&self, shape: &[usize]) -> Self {
        assert_eq!(shape.len(), self.ndim());
        self.pad(
            &shape
                .iter()
                .zip(self.shape())
                .map(|(&out, &s)| (0, out.checked_sub(s).expect("cannot pad to smaller shape")))
                .collect::<Vec<_>>(),
        )
    }
    pub fn pad_value(&self, padding: &[(usize, usize)], value: f32) -> Self {
        if value == 0. {
            return self.pad(padding);
        }
        self.ones_like()
            .bool()
            .pad(padding)
            .where_cond(&self.pad(padding), &self.scalar(value))
    }
    pub fn flip(&self, axes: &[isize]) -> Self {
        let mut axes: Vec<_> = axes.iter().map(|&a| axis_index(a, self.ndim())).collect();
        axes.sort_unstable();
        assert!(axes.windows(2).all(|x| x[0] != x[1]), "duplicate axis");
        self.apply(Op::Flip(axes), self.shape().to_vec())
    }
    pub fn repeat(&self, repeats: &[usize]) -> Self {
        assert!(repeats.len() >= self.ndim());
        let mut dims = vec![1; repeats.len() - self.ndim()];
        dims.extend_from_slice(self.shape());
        let mut initial = vec![];
        let mut expand = vec![];
        let mut out = vec![];
        for (&s, &r) in dims.iter().zip(repeats) {
            initial.extend([1, s]);
            expand.extend([r, s]);
            out.push(numel(&[s, r]));
        }
        self.reshape(initial).expand(expand).reshape(out)
    }
    pub fn repeat_interleave(&self, repeats: usize, axis: isize) -> Self {
        let i = axis_index(axis, self.ndim());
        let mut shape = self.shape().to_vec();
        shape.insert(i + 1, repeats);
        let x = self.unsqueeze((i + 1) as isize).expand(&shape);
        shape.remove(i + 1);
        shape[i] = numel(&[shape[i], repeats]);
        x.reshape(shape)
    }
    pub fn cat(tensors: &[&Self], axis: isize) -> Self {
        let t = tensors.first().expect("empty concatenation");
        let i = axis_index(axis, t.ndim());
        let mut shape = t.shape().to_vec();
        shape[i] = 0;
        for x in tensors {
            assert_eq!(x.ndim(), t.ndim());
            assert!(
                x.shape()
                    .iter()
                    .enumerate()
                    .all(|(j, &s)| j == i || s == shape[j]),
                "concatenation shape mismatch"
            );
            shape[i] = shape[i].checked_add(x.shape()[i]).expect("shape overflow");
        }
        let mut offset = 0;
        let mut padding = vec![(0, 0); shape.len()];
        tensors
            .iter()
            .map(|x| {
                let start = offset;
                offset += x.shape()[i];
                padding[i] = (start, shape[i] - offset);
                x.pad(&padding)
            })
            .reduce(|x, y| x + y)
            .unwrap()
    }
    pub fn stack(tensors: &[&Self], axis: isize) -> Self {
        let xs: Vec<_> = tensors.iter().map(|x| x.unsqueeze(axis)).collect();
        Self::cat(&xs.iter().collect::<Vec<_>>(), axis)
    }
    pub fn split(&self, size: usize, axis: isize) -> Vec<Self> {
        assert!(size > 0);
        let n = self.size(axis);
        if n == 0 {
            return vec![self.clone()];
        }
        (0..n)
            .step_by(size)
            .map(|i| self.narrow(axis, i, size.min(n - i)))
            .collect()
    }
    pub fn chunk(&self, chunks: usize, axis: isize) -> Vec<Self> {
        assert!(chunks > 0);
        let n = self.size(axis);
        if n == 0 {
            return vec![self.clone(); chunks];
        }
        self.split(n.div_ceil(chunks), axis)
    }
    pub fn roll(&self, shift: isize, axis: isize) -> Self {
        let n = self.size(axis);
        if n == 0 {
            return self.clone();
        }
        let k = shift.rem_euclid(n as isize) as usize;
        Self::cat(
            &[&self.narrow(axis, n - k, k), &self.narrow(axis, 0, n - k)],
            axis,
        )
    }
    pub fn meshgrid(inputs: &[&Self], xy: bool) -> Vec<Self> {
        let mut shape: Vec<_> = inputs
            .iter()
            .map(|t| {
                assert!(t.ndim() <= 1);
                t.numel()
            })
            .collect();
        let swap = xy && inputs.len() > 1;
        if swap {
            shape.swap(0, 1);
        }
        inputs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let mut dims = vec![1; inputs.len()];
                dims[if swap && i < 2 { 1 - i } else { i }] = x.numel();
                x.reshape(dims).expand(&shape)
            })
            .collect()
    }
}
