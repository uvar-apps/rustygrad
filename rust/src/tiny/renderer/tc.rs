//! Port of `tinygrad/renderer/tc.py` at `cdabdcba`: the `TensorCore` description and the AMD ones.
//!
//! Not ported yet: `frag_coords`, `pm_validate_wmma_rdna3` and the CUDA, Metal and Intel lists.

use super::super::dtype::DType::{self, *};

/// A fragment: (lane bits, element bits), least significant bit first, in tile bits m<i>/n<i>/k<i>.
pub type Frag = (Vec<String>, Vec<String>);

/// `TensorCore`: D = A * B + C, A is (M x K), B is (K x N), C and D are (M x N)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorCore {
    /// dtype for A and B
    pub dtype_in: DType,
    /// dtype for C and D
    pub dtype_out: DType,
    /// C lanes are locals, elements upcasts. a foreign lane bit is broadcast. the k bits may be
    /// permuted, identically in A and B
    pub frag_a: Frag,
    pub frag_b: Frag,
    pub frag_c: Frag,
}

fn bit(c: &str) -> usize {
    c[1..]
        .parse()
        .expect("a tile bit is a letter and its index")
}

fn frag(lane: &[&str], elem: &[&str]) -> Frag {
    (
        lane.iter().map(|s| s.to_string()).collect(),
        elem.iter().map(|s| s.to_string()).collect(),
    )
}

impl TensorCore {
    pub fn new(
        dtype_in: DType,
        dtype_out: DType,
        frag_a: Frag,
        frag_b: Frag,
        frag_c: Frag,
    ) -> TensorCore {
        let tc = TensorCore {
            dtype_in,
            dtype_out,
            frag_a,
            frag_b,
            frag_c,
        };
        tc.post_init();
        tc
    }
    /// tile bit of each tc axis in creation order, n then m then the k unrolls. split j of a dim is bit j
    pub fn axis_coords(&self) -> Vec<String> {
        let used: Vec<&String> = self
            .frag_a
            .0
            .iter()
            .chain(&self.frag_a.1)
            .chain(&self.frag_c.0)
            .chain(&self.frag_c.1)
            .collect();
        let mut out = vec![];
        for d in ['n', 'm', 'k'] {
            let top = used
                .iter()
                .filter(|c| c.starts_with(d))
                .map(|c| bit(c) as i64)
                .max()
                .unwrap_or(-1);
            out.extend((0..=top).map(|i| format!("{d}{i}")));
        }
        out
    }
    /// tc axis -> fragment slot axis, per operand
    pub fn relabel(&self) -> Vec<Vec<(String, String)>> {
        let base = self.base_upcast_axes();
        [&self.frag_a, &self.frag_b]
            .iter()
            .map(|f| {
                let ys: Vec<&String> = self
                    .frag_c
                    .0
                    .iter()
                    .chain(base[..f.1.len()].iter().rev())
                    .collect();
                // a dict: a later slot of the same axis wins
                let mut d: Vec<(String, String)> = vec![];
                for (y, c) in ys.into_iter().zip(f.0.iter().chain(&f.1)) {
                    match d.iter_mut().find(|(k, _)| k == c) {
                        Some(e) => e.1 = y.clone(),
                        None => d.push((c.clone(), y.clone())),
                    }
                }
                d
            })
            .collect()
    }
    /// N, M, K. every axis has size 2
    pub fn dims(&self) -> (i128, i128, i128) {
        let ac = self.axis_coords();
        let n = |d: char| 1i128 << ac.iter().filter(|c| c.starts_with(d)).count();
        (n('n'), n('m'), n('k'))
    }
    /// threads that construct the warp
    pub fn threads(&self) -> i128 {
        1 << self.frag_c.0.len()
    }
    /// element slots, most significant bit first: upcast then reduce
    pub fn base_upcast_axes(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .axis_coords()
            .into_iter()
            .filter(|c| c.starts_with('k'))
            .collect();
        v.extend(self.frag_c.1.iter().cloned());
        v.reverse();
        v
    }
    /// each own bit appears once, only lane bits may be foreign and k never is
    fn post_init(&self) {
        let coords = self.axis_coords();
        for (f, dims) in [
            (&self.frag_a, "mk"),
            (&self.frag_b, "kn"),
            (&self.frag_c, "mn"),
        ] {
            let in_dims = |c: &String, ds: &str| ds.contains(c.chars().next().unwrap());
            let own: Vec<&String> = coords.iter().filter(|c| in_dims(c, dims)).collect();
            assert_eq!(
                f.0.len(),
                self.frag_c.0.len(),
                "fragment {f:?} has the wrong lane count"
            );
            let all: Vec<&String> = f.0.iter().chain(&f.1).collect();
            let distinct = all.iter().enumerate().all(|(i, c)| !all[..i].contains(c));
            let mn: Vec<&String> = coords.iter().filter(|c| in_dims(c, "mn")).collect();
            assert!(
                distinct
                    && f.1.iter().all(|c| own.contains(&c))
                    && own.iter().all(|c| all.contains(c))
                    && all.iter().all(|c| own.contains(c) || mn.contains(c)),
                "fragment {f:?} isn't distinct bits covering {dims}"
            );
        }
        // A and B must relabel k identically
        let ks = |f: &Frag| {
            f.1.iter()
                .chain(&f.0)
                .filter(|c| c.starts_with('k'))
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(
            ks(&self.frag_a),
            ks(&self.frag_b),
            "A and B must relabel k identically"
        );
    }
}

// ***** AMD *****

/// `amd_rdna3`: https://gpuopen.com/learn/wmma_on_rdna3/ (16,16,16)
pub fn amd_rdna3() -> Vec<TensorCore> {
    [(F16, F32), (F16, F16), (BF16, F32), (I8, I32)]
        .into_iter()
        .map(|(di, d_o)| {
            TensorCore::new(
                di,
                d_o,
                frag(&["m0", "m1", "m2", "m3", "n0"], &["k0", "k1", "k2", "k3"]),
                frag(&["n0", "n1", "n2", "n3", "m0"], &["k0", "k1", "k2", "k3"]),
                frag(&["n0", "n1", "n2", "n3", "m0"], &["m1", "m2", "m3"]),
            )
        })
        .collect()
}

/// `amd_rdna4` (16,16,16)
pub fn amd_rdna4() -> Vec<TensorCore> {
    [
        (F16, F32),
        (F16, F16),
        (BF16, F32),
        (BF16, BF16),
        (Fp8E4M3, F32),
        (Fp8E5M2, F32),
        (I8, I32),
    ]
    .into_iter()
    .map(|(di, d_o)| {
        TensorCore::new(
            di,
            d_o,
            frag(&["m0", "m1", "m2", "m3", "k2"], &["k0", "k1", "k3"]),
            frag(&["n0", "n1", "n2", "n3", "k2"], &["k0", "k1", "k3"]),
            frag(&["n0", "n1", "n2", "n3", "m3"], &["m0", "m1", "m2"]),
        )
    })
    .collect()
}

/// `mfma(K, di, do)`: 16x16xK (CDNA4 ISA 7.1.4.1). A[i,k] is item k%K_L of lane i + 16*(k//K_L),
/// K_L = K/4; fp8 K=128 is two K=64 halves, k//64 the high item (7.1.5.1)
pub fn mfma(k_size: i128, di: DType, d_o: DType) -> TensorCore {
    let k: Vec<String> = (0..k_size.ilog2()).map(|i| format!("k{i}")).collect();
    let kl = ((k_size.min(64) / 4).ilog2()) as usize;
    let lane: Vec<&str> = k[kl..kl + 2].iter().map(String::as_str).collect();
    let elem: Vec<&str> = k[..kl]
        .iter()
        .chain(&k[kl + 2..])
        .map(String::as_str)
        .collect();
    let with = |head: &[&'static str]| -> Vec<&str> {
        head.iter().copied().chain(lane.iter().copied()).collect()
    };
    TensorCore::new(
        di,
        d_o,
        frag(&with(&["m0", "m1", "m2", "m3"]), &elem),
        frag(&with(&["n0", "n1", "n2", "n3"]), &elem),
        frag(&["n0", "n1", "n2", "n3", "m2", "m3"], &["m0", "m1"]),
    )
}

/// `get_amd(arch)`
pub fn get_amd(arch: &str) -> Vec<TensorCore> {
    let m = |k: i128, dts: &[DType]| dts.iter().map(|&d| mfma(k, d, F32)).collect::<Vec<_>>();
    match arch {
        // amd_cdna3 = amd_cdna3_161632 + amd_cdna_161616
        "gfx942" => [m(32, &[Fp8E5M2Fnuz, Fp8E4M3Fnuz]), m(16, &[F16, BF16])].concat(),
        // amd_cdna4 = amd_cdna_1616128 + amd_cdna_161632 + amd_cdna_161616
        "gfx950" => [
            m(128, &[Fp8E5M2, Fp8E4M3]),
            m(32, &[Fp8E5M2, Fp8E4M3, F16, BF16]),
            m(16, &[F16, BF16]),
        ]
        .concat(),
        "gfx1200" | "gfx1201" => amd_rdna4(),
        _ => amd_rdna3(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdna3_shape() {
        let tc = &amd_rdna3()[0];
        assert_eq!(tc.dims(), (16, 16, 16));
        assert_eq!(tc.threads(), 32);
        assert_eq!(
            tc.axis_coords(),
            [
                "n0", "n1", "n2", "n3", "m0", "m1", "m2", "m3", "k0", "k1", "k2", "k3"
            ]
        );
        assert_eq!(
            tc.base_upcast_axes(),
            ["m3", "m2", "m1", "k3", "k2", "k1", "k0"]
        );
        for arch in ["gfx942", "gfx950", "gfx1201"] {
            for tc in get_amd(arch) {
                assert_eq!(
                    tc.threads(),
                    if arch.starts_with("gfx12") { 32 } else { 64 }
                );
            }
        }
    }
}
