//! Batched Householder QR and one-sided Jacobi SVD.
//! Column pairs are scheduled at graph construction. All matrix arithmetic
//! (including the choice of rotation angles) runs on the tensor's device.
use crate::Tensor;

impl Tensor {
    fn batched_eye(&self, n: usize) -> Self {
        let mut shape = self.shape().to_vec();
        shape[self.ndim() - 2..].fill(n);
        Self::eye(n)
            .cast(self.dtype())
            .to(self.device())
            .expand(shape)
    }

    pub fn qr(&self) -> (Self, Self) {
        assert!(self.ndim() >= 2 && self.is_floating_point());
        let (m, n) = (self.size(-2), self.size(-1));
        let (mut q, mut r) = (self.batched_eye(m), self.clone());
        let (zero, one) = (self.scalar(0.), self.scalar(1.));
        let idx = Self::indices(m, self.device());
        for i in 0..m.min(n) {
            let pos = idx.scalar(i as f32);
            let eq = idx.equal(&pos);
            let x = idx
                .greater_equal(&pos)
                .where_cond(&r.select(-1, i as isize), &zero);
            let norm = x.square().sum_axis(-1, true).sqrt();
            let x0 = eq.where_cond(&x, &zero).sum_axis(-1, true);
            let sign = x0.ne(&zero).where_cond(&x0.sign(), &one);
            let active = norm.ne(&zero);
            let u0 = &x0 + &sign * &norm;
            let v = (eq.where_cond(&u0, &x) / active.where_cond(&u0, &one))
                .unsqueeze(-1)
                .contiguous();
            let tau = active.where_cond(&(sign * u0 / active.where_cond(&norm, &one)), &zero);
            let w = (tau.unsqueeze(-1) * &v).contiguous();
            r = (&r - w.matmul(&v.transpose(-2, -1).matmul(&r))).contiguous();
            q = (&q - q.matmul(&v).matmul(&w.transpose(-2, -1))).contiguous();
        }
        (q, r)
    }

    /// Returns U, descending singular values, and V transposed.
    pub fn svd(&self, full_matrices: bool) -> (Self, Self, Self) {
        assert!(self.ndim() >= 2 && self.is_floating_point());
        let (m, n) = (self.size(-2), self.size(-1));
        if m < n {
            let (u, s, vt) = self.transpose(-2, -1).svd(full_matrices);
            return (vt.transpose(-2, -1), s, u.transpose(-2, -1));
        }
        let (q, r) = self.qr();
        let eye = self.batched_eye(n);
        let mut u = r.narrow(-2, 0, n).contiguous();
        let mut v = eye.contiguous();
        let h = n / 2;
        let mut perm: Vec<i32> = (0..h as i32).chain((h as i32..n as i32).rev()).collect();
        let cols = Self::indices(n, self.device());
        let (zero, one) = (self.scalar(0.), self.scalar(1.));
        // Round-robin pairing, leaving one unpaired column when n is odd.
        if h > 0 {
            for _ in 0..4 * n {
                let pairs = Self::from_slice(&perm[..2 * h], [2 * h, 1])
                    .to(self.device())
                    .equal(&cols)
                    .cast(self.dtype())
                    .contiguous();
                let i = pairs.narrow(0, 0, h);
                let j = pairs.narrow(0, h, h);
                let selected = u.matmul(&pairs.transpose(0, 1));
                let l = selected.narrow(-1, 0, h);
                let r = selected.narrow(-1, h, h);
                let gamma = (&l * &r).sum_axis(-2, false);
                let delta = r.square().sum_axis(-2, false) - l.square().sum_axis(-2, false);
                let active = gamma.ne(&zero);
                let tau = delta / (2. * active.where_cond(&gamma, &one));
                let t = tau.ne(&zero).where_cond(&tau.sign(), &one)
                    / (tau.abs() + (&one + tau.square()).sqrt());
                let t = active.where_cond(&t, &zero);
                let c = (&one + t.square()).rsqrt();
                let s = &c * t;
                let outer = |a: &Self, b: &Self| a.unsqueeze(-1) * b.unsqueeze(-2);
                let diagonal =
                    (c - 1.).unsqueeze(-1).unsqueeze(-1) * (outer(&i, &i) + outer(&j, &j));
                let off = s.unsqueeze(-1).unsqueeze(-1) * (outer(&i, &j) - outer(&j, &i));
                let rotation = (&eye + (diagonal + off).sum_axis(-3, false)).contiguous();
                u = u.matmul(&rotation).contiguous();
                v = v.matmul(&rotation).contiguous();
                let fixed = i32::from(n.is_multiple_of(2));
                for p in &mut perm[fixed as usize..] {
                    *p = (*p - 1 - fixed).rem_euclid(n as i32 - fixed) + fixed;
                }
            }
        }
        let (s, idx) = u.square().sum_axis(-2, false).sqrt().sort(-1, true);
        let idx = idx.unsqueeze(-2).expand(eye.shape());
        let u = u.gather(-1, &idx) / s.ne(&zero).where_cond(&s, &one).unsqueeze(-2);
        let v = v.gather(-1, &idx);
        let mut pad = vec![(0, 0); self.ndim()];
        pad[self.ndim() - 2..].fill((0, m - n));
        let mut u = q.matmul(&(u.pad(&pad) + (self.batched_eye(m) - eye.pad(&pad))));
        if !full_matrices {
            u = u.narrow(-1, 0, n);
        }
        (u, s, v.transpose(-2, -1))
    }
}
