//! Port of the parts of `tinygrad/helpers.py` (tinygrad `cdabdcba`) the ported modules use.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Mutex, OnceLock};

/// `prod` over integers.
pub fn prod<I: IntoIterator<Item = i128>>(x: I) -> i128 {
    x.into_iter().product()
}

/// `dedup`: keep the first occurrence, in order.
pub fn dedup<T: Clone + Eq + Hash>(x: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut seen = std::collections::HashSet::new();
    x.into_iter().filter(|v| seen.insert(v.clone())).collect()
}

pub fn all_same<T: PartialEq>(items: &[T]) -> bool {
    items.iter().all(|x| *x == items[0])
}

/// C-style division (truncates toward zero); 0 when dividing by zero.
pub fn cdiv(x: i128, y: i128) -> i128 {
    if y == 0 {
        return 0;
    }
    let q = x.abs() / y.abs();
    if (x < 0) != (y < 0) && x != 0 { -q } else { q }
}

pub fn cmod(x: i128, y: i128) -> i128 {
    x - cdiv(x, y) * y
}

/// Python floor division; 0 when dividing by zero.
pub fn floordiv(x: i128, y: i128) -> i128 {
    if y == 0 {
        0
    } else {
        x.div_euclid(y) - if y < 0 && x.rem_euclid(y) != 0 { 1 } else { 0 }
    }
}

pub fn floormod(x: i128, y: i128) -> i128 {
    x - floordiv(x, y) * y
}

pub fn ceildiv_int(num: i128, amt: i128) -> i128 {
    -floordiv(-num, amt)
}

pub fn round_up(num: i128, amt: i128) -> i128 {
    (num + amt - 1).div_euclid(amt) * amt
}

pub fn next_power2(x: u64) -> u64 {
    if x == 0 {
        1
    } else {
        1 << (64 - (x - 1).leading_zeros())
    }
}

/// Python's `int.bit_length()`.
pub fn bit_length(x: i128) -> u32 {
    128 - x.unsigned_abs().leading_zeros()
}

/// `strides_for_shape` (with `canonicalize_strides`: size-1 dims get stride 0).
pub fn strides_for_shape(shape: &[i128]) -> Vec<i128> {
    let mut strides = vec![0i128; shape.len()];
    let mut acc = 1;
    for i in (0..shape.len()).rev() {
        strides[i] = if shape[i] == 1 { 0 } else { acc };
        acc *= shape[i];
    }
    strides
}

/// `ansistrip`.
pub fn ansistrip(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            // \x1b\[(K|.*?m)
            let mut rest = String::new();
            for d in chars.by_ref() {
                rest.push(d);
                if d == 'm' || (rest == "K") {
                    break;
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

pub fn ansilen(s: &str) -> usize {
    ansistrip(s).chars().count()
}

/// `to_function_name`: letters, digits and `_` stay; anything else becomes its hex code.
pub fn to_function_name(s: &str) -> String {
    ansistrip(s)
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c.to_string()
            } else {
                format!("{:02X}", c as u32)
            }
        })
        .collect()
}

pub fn is_image_shape(shape: &[i128]) -> bool {
    shape.len() == 3 && shape[2] == 4
}

/// `is_disk_device`.
pub fn is_disk_device(device: &[String]) -> bool {
    device.iter().any(|d| {
        matches!(
            d.split(':').next().unwrap_or("").to_uppercase().as_str(),
            "DISK" | "NVME"
        )
    })
}

/// `canonicalize_device_name`: upper-case the backend name and drop a trailing `:0`.
pub fn canonicalize_device_name(device: &str) -> String {
    let (d, rest) = match device.split_once(':') {
        Some((d, r)) => (d.to_uppercase(), format!(":{r}")),
        None => (device.to_uppercase(), String::new()),
    };
    let s = d + &rest;
    s.strip_suffix(":0").map(str::to_string).unwrap_or(s)
}

/// `getenv(key, default)` for ints (Python: `int(os.getenv(key, default))`).
pub fn getenv_int(key: &str, default: i64) -> i64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

pub fn getenv_str(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

/// A `ContextVar` value: tinygrad's are ints or strings.
#[derive(Clone, Debug, PartialEq)]
pub enum CVal {
    Int(i64),
    Str(String),
}

impl CVal {
    pub fn int(&self) -> i64 {
        match self {
            CVal::Int(i) => *i,
            CVal::Str(s) => s.parse().unwrap_or(0),
        }
    }
    pub fn str(&self) -> String {
        match self {
            CVal::Int(i) => i.to_string(),
            CVal::Str(s) => s.clone(),
        }
    }
}

fn registry() -> &'static Mutex<HashMap<&'static str, CVal>> {
    static R: OnceLock<Mutex<HashMap<&'static str, CVal>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// `ContextVar`: a process-wide setting read from the environment once, overridable with [`Context`].
pub struct ContextVar {
    pub key: &'static str,
    default: CValConst,
}

enum CValConst {
    Int(i64),
    Str(&'static str),
}

impl ContextVar {
    pub const fn int(key: &'static str, default: i64) -> Self {
        ContextVar {
            key,
            default: CValConst::Int(default),
        }
    }
    pub const fn str(key: &'static str, default: &'static str) -> Self {
        ContextVar {
            key,
            default: CValConst::Str(default),
        }
    }
    pub fn get(&self) -> CVal {
        let mut r = registry().lock().unwrap();
        r.entry(self.key)
            .or_insert_with(|| match self.default {
                CValConst::Int(d) => CVal::Int(getenv_int(self.key, d)),
                CValConst::Str(d) => CVal::Str(getenv_str(self.key, d)),
            })
            .clone()
    }
    pub fn value(&self) -> i64 {
        self.get().int()
    }
    pub fn string(&self) -> String {
        self.get().str()
    }
    pub fn set(&self, v: CVal) {
        self.get();
        registry().lock().unwrap().insert(self.key, v);
    }
    pub fn on(&self) -> bool {
        match self.get() {
            CVal::Int(i) => i != 0,
            CVal::Str(s) => !s.is_empty(),
        }
    }
}

/// `Context(**kwargs)`: overrides that last until the guard drops.
pub struct Context {
    old: Vec<(&'static ContextVar, CVal)>,
}

impl Context {
    pub fn new(kv: &[(&'static ContextVar, CVal)]) -> Context {
        let old = kv.iter().map(|(var, _)| (*var, var.get())).collect();
        for (var, v) in kv {
            var.set(v.clone());
        }
        Context { old }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        for (var, v) in self.old.drain(..) {
            var.set(v);
        }
    }
}

pub static DEBUG: ContextVar = ContextVar::int("DEBUG", 0);
pub static BEAM: ContextVar = ContextVar::int("BEAM", 0);
pub static NOOPT: ContextVar = ContextVar::int("NOOPT", 0);
pub static IMAGE: ContextVar = ContextVar::int("IMAGE", 0);
pub static JIT: ContextVar = ContextVar::int("JIT", 1);
pub static NO_COLOR: ContextVar = ContextVar::int("NO_COLOR", 0);
pub static USE_TC: ContextVar = ContextVar::int("TC", 1);
pub static TC_SELECT: ContextVar = ContextVar::int("TC_SELECT", -1);
pub static TC_OPT: ContextVar = ContextVar::int("TC_OPT", 0);
pub static TC_MIN_GLOBALS: ContextVar = ContextVar::int("TC_MIN_GLOBALS", 0);
pub static ALLOW_TF32: ContextVar = ContextVar::int("ALLOW_TF32", 0);
pub static TRANSCENDENTAL: ContextVar = ContextVar::int("TRANSCENDENTAL", 1);
pub static SPLIT_REDUCEOP: ContextVar = ContextVar::int("SPLIT_REDUCEOP", 1);
pub static CACHELEVEL: ContextVar = ContextVar::int("CACHELEVEL", 2);
pub static IGNORE_BEAM_CACHE: ContextVar = ContextVar::int("IGNORE_BEAM_CACHE", 0);
pub static DISABLE_FAST_IDIV: ContextVar = ContextVar::int("DISABLE_FAST_IDIV", 1);
pub static SPEC: ContextVar = ContextVar::int("SPEC", 0);
pub static CHECK_OOB: ContextVar = ContextVar::int("CHECK_OOB", 0);
pub static DISALLOW_BROADCAST: ContextVar = ContextVar::int("DISALLOW_BROADCAST", 0);
pub static TRACK_MATCH_STATS: ContextVar = ContextVar::int("TRACK_MATCH_STATS", 0);
pub static REWRITE_STACK_LIMIT: ContextVar = ContextVar::int("REWRITE_STACK_LIMIT", 250000);

/// `colored`: ANSI color names and `#rrggbb`.
pub fn colored(st: &str, color: Option<&str>, background: bool) -> String {
    let Some(color) = color else {
        return st.to_string();
    };
    if NO_COLOR.on() {
        return st.to_string();
    }
    if let Some(hex) = color.strip_prefix('#') {
        let c = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).unwrap_or(0);
        return format!(
            "\u{1b}[{};2;{};{};{}m{st}\u{1b}[0m",
            if background { 48 } else { 38 },
            c(0),
            c(2),
            c(4)
        );
    }
    let colors = [
        "black", "red", "green", "yellow", "blue", "magenta", "cyan", "white",
    ];
    let lower = color.to_lowercase();
    let idx = colors.iter().position(|c| *c == lower).unwrap_or(7) as u32;
    let bright = if color.to_uppercase() == color { 60 } else { 0 };
    format!(
        "\u{1b}[{}m{st}\u{1b}[0m",
        10 * background as u32 + bright + 30 + idx
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_set_order_matches_cpython() {
        assert_eq!(
            py_int_set_order(&[2, 3, 6, 12, 4, 8, 16, 24, 1000, 9, 17]),
            vec![2, 3, 4, 6, 8, 1000, 9, 12, 16, 17, 24]
        );
        assert_eq!(py_int_set_order(&[8, 2, 4]), vec![8, 2, 4]);
        assert_eq!(py_int_set_order(&[4, 2, 8, 16]), vec![8, 16, 2, 4]);
        assert_eq!(
            py_int_set_order(&[3, 11, 19, 27, 35, 43, 51, 59, 67]),
            vec![3, 35, 67, 59, 11, 43, 19, 51, 27]
        );
        assert_eq!(
            py_int_set_order(&[1, 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97]),
            vec![89, 1, 33, 65, 97, 9, 41, 73, 17, 49, 81, 25, 57]
        );
        assert_eq!(
            py_int_set_order(&[64, 32, 16, 8, 4, 2]),
            vec![64, 32, 2, 4, 8, 16]
        );
        assert_eq!(
            py_int_set_order(&[
                5, 13, 21, 29, 37, 45, 53, 61, 69, 77, 85, 93, 101, 109, 117, 125, 133
            ]),
            vec![
                37, 5, 69, 101, 133, 13, 45, 77, 109, 61, 93, 21, 53, 85, 117, 125, 29
            ]
        );
    }

    #[test]
    fn integer_helpers_match_python() {
        assert_eq!(cdiv(-7, 2), -3);
        assert_eq!(cmod(-7, 2), -1);
        assert_eq!(floordiv(-7, 2), -4);
        assert_eq!(floormod(-7, 2), 1);
        assert_eq!(floordiv(7, -2), -4);
        assert_eq!(floormod(7, -2), -1);
        assert_eq!(floordiv(5, 0), 0);
        assert_eq!(cdiv(5, 0), 0);
        assert_eq!(bit_length(255), 8);
        assert_eq!(bit_length(-256), 9);
        assert_eq!(strides_for_shape(&[2, 1, 3]), vec![3, 0, 1]);
        assert_eq!(to_function_name("r_4:3"), "r_43A3");
        assert_eq!(canonicalize_device_name("amd:0"), "AMD");
    }

    #[test]
    fn context_restores() {
        static V: ContextVar = ContextVar::int("RG_TEST_CTX", 3);
        assert_eq!(V.value(), 3);
        {
            let _c = Context::new(&[(&V, CVal::Int(7))]);
            assert_eq!(V.value(), 7);
        }
        assert_eq!(V.value(), 3);
    }
}

/// The iteration order of a CPython set of non-negative ints built by adding `values` in order
/// (`setobject.c`: an 8-slot table, linear probes then perturbation, growth at 3/5 full).
/// tinygrad iterates such sets where ties are broken by order.
pub fn py_int_set_order(values: &[i128]) -> Vec<i128> {
    const LINEAR_PROBES: usize = 9;
    const PERTURB_SHIFT: u32 = 5;
    const MODULUS: i128 = (1 << 61) - 1;
    let hash = |v: i128| -> u64 {
        assert!(v >= 0, "py_int_set_order handles non-negative ints");
        (v % MODULUS) as u64
    };
    fn insert_clean(table: &mut [Option<i128>], v: i128, h: u64) {
        let mask = table.len() - 1;
        let (mut perturb, mut i) = (h, (h as usize) & mask);
        loop {
            if table[i].is_none() {
                table[i] = Some(v);
                return;
            }
            if i + LINEAR_PROBES <= mask {
                for j in 1..=LINEAR_PROBES {
                    if table[i + j].is_none() {
                        table[i + j] = Some(v);
                        return;
                    }
                }
            }
            perturb >>= PERTURB_SHIFT;
            i = (i
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & mask;
        }
    }
    let mut table: Vec<Option<i128>> = vec![None; 8];
    let mut used = 0usize;
    for &v in values {
        let h = hash(v);
        let mask = table.len() - 1;
        let (mut perturb, mut i) = (h, (h as usize) & mask);
        let mut found = false;
        'probe: loop {
            let probes = if i + LINEAR_PROBES <= mask {
                LINEAR_PROBES
            } else {
                0
            };
            for j in 0..=probes {
                match table[i + j] {
                    None => {
                        table[i + j] = Some(v);
                        break 'probe;
                    }
                    Some(x) if x == v => {
                        found = true;
                        break 'probe;
                    }
                    _ => {}
                }
            }
            perturb >>= PERTURB_SHIFT;
            i = (i
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & mask;
        }
        if found {
            continue;
        }
        used += 1;
        // fill == used: nothing is ever removed
        if used * 5 >= mask * 3 {
            let minused = if used > 50000 { used * 2 } else { used * 4 };
            let mut newsize = 8;
            while newsize <= minused {
                newsize <<= 1;
            }
            let mut new_table = vec![None; newsize];
            for x in table.iter().flatten() {
                insert_clean(&mut new_table, *x, hash(*x));
            }
            table = new_table;
        }
    }
    table.into_iter().flatten().collect()
}

/// `Target`: where a program runs, `[interface[:indices]+]device[:renderer[:arch]]`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Target {
    pub device: String,
    pub renderer: String,
    pub arch: String,
    pub interface: String,
    pub indices: String,
}

impl Target {
    /// `Target.parse`
    pub fn parse(s: &str) -> Target {
        let split: Vec<&str> = s.split('+').collect();
        let (iface, indices, s) = match split.len() {
            2 => {
                let (i, x) = split[0].rsplit_once(':').unwrap_or((split[0], ""));
                (i.to_string(), x.to_string(), split[1])
            }
            1 => (String::new(), String::new(), s),
            _ => panic!("RuntimeError: too many '+' in target string: {s:?}"),
        };
        let parts: Vec<String> = s
            .split(':')
            .enumerate()
            .map(|(i, x)| {
                if i < 2 {
                    x.to_uppercase()
                } else {
                    x.to_string()
                }
            })
            .collect();
        let (device, renderer, arch) = match parts.as_slice() {
            [d, r, a] => (d.clone(), r.clone(), a.clone()),
            [d, r] => (d.clone(), r.clone(), String::new()),
            [d] => (d.clone(), String::new(), String::new()),
            _ => panic!("RuntimeError: too many ':' in target string: {s:?}"),
        };
        Target {
            device,
            renderer,
            arch,
            interface: iface,
            indices,
        }
    }
}

impl Target {
    /// `repr(target)`: the same as its string form.
    pub fn repr(&self) -> String {
        self.to_string()
    }
}

impl std::fmt::Display for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let strip = |v: [&str; 3]| v.join(":").trim_end_matches(':').to_string();
        let fst = strip([&self.interface, &self.indices, ""]);
        let snd = strip([&self.device, &self.renderer, &self.arch]);
        if fst.is_empty() {
            write!(f, "{snd}")
        } else {
            write!(f, "{fst}+{snd}")
        }
    }
}

/// `_is_balanced(s)`: the parentheses never close more than they opened, and end even.
fn is_balanced(s: &str) -> bool {
    let mut d: i64 = 0;
    for c in s.chars() {
        d += (c == '(') as i64 - (c == ')') as i64;
        if d < 0 {
            return false;
        }
    }
    d == 0
}

/// `strip_parens(fst)`: one pair of enclosing parentheses removed, if they enclose it all.
pub fn strip_parens(fst: &str) -> String {
    if fst.starts_with('(')
        && fst.ends_with(')')
        && fst.len() >= 2
        && is_balanced(&fst[1..fst.len() - 1])
    {
        fst[1..fst.len() - 1].to_string()
    } else {
        fst.to_string()
    }
}

/// Test-only branch coverage: `cov!()` records that its line ran. The census gate lists the markers that never did.
macro_rules! cov {
    () => {
        #[cfg(test)]
        $crate::tiny::helpers::cov_hit(file!(), line!());
    };
}
pub(crate) use cov;

#[cfg(test)]
thread_local! {
    static COV: std::cell::RefCell<std::collections::HashMap<(&'static str, u32), usize>> = Default::default();
}
#[cfg(test)]
pub(crate) fn cov_hit(file: &'static str, line: u32) {
    COV.with(|c| *c.borrow_mut().entry((file, line)).or_default() += 1);
}
/// Test-only: how often each `cov!()` line ran.
#[cfg(test)]
pub(crate) fn cov_hits() -> std::collections::HashMap<(&'static str, u32), usize> {
    COV.with(|c| c.borrow().clone())
}
