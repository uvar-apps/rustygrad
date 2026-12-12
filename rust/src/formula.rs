//! Named-axis transformations lowered to ordinary differentiable views and reductions.
use crate::Tensor;
use std::collections::{BTreeMap, BTreeSet};

fn index<T: PartialEq>(names: &[T], name: &T) -> usize {
    names.iter().position(|n| n == name).expect("unknown axis")
}

fn parse(side: &str) -> Vec<Vec<String>> {
    let mut groups = Vec::new();
    let mut current: Option<Vec<String>> = None;
    for token in side
        .replace('…', "...")
        .replace('(', " ( ")
        .replace(')', " ) ")
        .split_whitespace()
    {
        match token {
            "(" => {
                assert!(current.is_none(), "nested groups");
                current = Some(Vec::new());
            }
            ")" => groups.push(current.take().expect("unmatched ')'")),
            "1" if current.is_none() => groups.push(Vec::new()),
            name => {
                assert!(
                    name == "..."
                        || (name.starts_with(char::is_alphabetic)
                            && !name.ends_with('_')
                            && name.chars().all(|c| c.is_alphanumeric() || c == '_')),
                    "bad axis {name}"
                );
                if let Some(group) = &mut current {
                    group.push(name.into())
                } else {
                    groups.push(vec![name.into()])
                }
            }
        }
    }
    assert!(current.is_none(), "unmatched '('");
    groups
}

fn expand_ellipsis(groups: Vec<Vec<String>>, width: usize) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for group in groups {
        if group == ["..."] {
            out.extend((0..width).map(|i| vec![format!("...{i}")]));
        } else {
            let mut axes = Vec::new();
            for name in group {
                if name == "..." {
                    axes.extend((0..width).map(|i| format!("...{i}")));
                } else {
                    axes.push(name);
                }
            }
            out.push(axes);
        }
    }
    out
}

impl Tensor {
    /// Split, permute and combine named axes. Each split can infer one unknown size.
    pub fn rearrange(&self, formula: &str, sizes: &[(&str, usize)]) -> Self {
        let (l, r) = formula.split_once("->").expect("expected ->");
        let (lhs, rhs) = (parse(l), parse(r));
        let names =
            |groups: &Vec<Vec<String>>| groups.iter().flatten().cloned().collect::<Vec<_>>();
        let left = names(&lhs);
        let unique: BTreeSet<_> = left.iter().cloned().collect();
        let right = names(&rhs);
        assert_eq!(left.len(), unique.len(), "repeated axis");
        assert_eq!(right.len(), left.len());
        assert_eq!(unique, right.into_iter().collect(), "mismatched axes");
        assert!(sizes.iter().all(|&(s, _)| unique.contains(s)));
        let width = if unique.contains("...") {
            assert!(
                lhs.iter().any(|g| g == &["..."]),
                "collapsed input ellipsis"
            );
            (self.ndim() + 1)
                .checked_sub(lhs.len())
                .expect("rank mismatch")
        } else {
            0
        };
        let (lhs, rhs) = (expand_ellipsis(lhs, width), expand_ellipsis(rhs, width));
        assert_eq!(self.ndim(), lhs.len());
        let mut lengths: BTreeMap<String, usize> =
            sizes.iter().map(|&(s, n)| (s.to_owned(), n)).collect();
        for (group, &size) in lhs.iter().zip(self.shape()) {
            let mut unknown = None;
            let mut known = 1usize;
            for name in group {
                if let Some(&n) = lengths.get(name) {
                    known = known.checked_mul(n).expect("shape overflow");
                } else {
                    assert!(unknown.replace(name).is_none(), "ambiguous split");
                }
            }
            if let Some(name) = unknown {
                assert!(known != 0 && size.is_multiple_of(known), "invalid split");
                lengths.insert(name.clone(), size / known);
            } else {
                assert_eq!(known, size, "axis size mismatch");
            }
        }
        let axes = names(&lhs);
        let split: Vec<_> = axes.iter().map(|a| lengths[a]).collect();
        let perm: Vec<_> = rhs.iter().flatten().map(|n| index(&axes, n)).collect();
        let out: Vec<usize> = rhs
            .iter()
            .map(|g| g.iter().map(|n| lengths[n]).product())
            .collect();
        self.reshape(split).permute(perm).reshape(out)
    }

    /// Einstein summation with implicit output order, ellipses and repeated labels.
    pub fn einsum(formula: &str, operands: &[&Self]) -> Self {
        let formula = formula.replace(' ', "");
        let (lhs, output) = match formula.split_once("->") {
            Some((l, r)) => (l, r.to_owned()),
            None => {
                let mut counts = BTreeMap::new();
                for c in formula.chars().filter(char::is_ascii_alphabetic) {
                    *counts.entry(c).or_insert(0) += 1;
                }
                let mut out = if formula.contains("...") {
                    "...".to_owned()
                } else {
                    String::new()
                };
                out.extend(
                    counts
                        .into_iter()
                        .filter_map(|(c, n)| (n == 1).then_some(c)),
                );
                (formula.as_str(), out)
            }
        };
        let patterns: Vec<_> = lhs.split(',').collect();
        assert_eq!(operands.len(), patterns.len());
        let ellipsis = |s: &str, n: usize| {
            assert!(s.matches("...").count() <= 1);
            let letters = s.chars().filter(char::is_ascii_alphabetic).count();
            if s.contains("...") {
                n.checked_sub(letters).expect("rank mismatch")
            } else {
                assert_eq!(letters, n);
                0
            }
        };
        let width = patterns
            .iter()
            .zip(operands)
            .map(|(s, x)| ellipsis(s, x.ndim()))
            .max()
            .unwrap();
        let labels = |s: &str, len: usize| {
            let mut v = Vec::new();
            for part in s.split_inclusive("...") {
                for c in part.trim_end_matches("...").bytes() {
                    assert!(c.is_ascii_alphabetic(), "invalid label");
                    v.push(c as usize);
                }
                if part.ends_with("...") {
                    v.extend(128 + width - len..128 + width);
                }
            }
            v
        };
        let mut sizes = BTreeMap::new();
        let mut args = Vec::new();
        for (s, &t) in patterns.iter().zip(operands) {
            let mut x = t.clone();
            let mut axes = labels(s, ellipsis(s, t.ndim()));
            for (&label, &size) in axes.iter().zip(t.shape()) {
                if let Some(old) = sizes.insert(label, size) {
                    assert_eq!(old, size, "inconsistent label sizes");
                }
            }
            while let Some(b) = (0..axes.len()).find(|&b| axes[..b].contains(&axes[b])) {
                let a = index(&axes, &axes[b]);
                x = x.diagonal(0, a as isize, b as isize);
                let label = axes.remove(b);
                axes.remove(a);
                axes.push(label);
            }
            args.push((axes, x));
        }
        let mut order = labels(&output, width);
        let rank = order.len();
        let keep: BTreeSet<_> = order.iter().copied().collect();
        assert_eq!(keep.len(), rank);
        assert!(keep.iter().all(|k| sizes.contains_key(k)));
        order.extend(sizes.keys().filter(|k| !keep.contains(*k)));
        let product = args
            .into_iter()
            .map(|(axes, x)| {
                let perm: Vec<_> = order
                    .iter()
                    .filter(|n| axes.contains(n))
                    .map(|n| index(&axes, n))
                    .collect();
                let shape: Vec<_> = order
                    .iter()
                    .map(|n| if axes.contains(n) { sizes[n] } else { 1 })
                    .collect();
                x.permute(perm).reshape(shape)
            })
            .reduce(|a, b| a * b)
            .unwrap();
        product.sum_axes(
            &(rank as isize..order.len() as isize).collect::<Vec<_>>(),
            false,
        )
    }
}
