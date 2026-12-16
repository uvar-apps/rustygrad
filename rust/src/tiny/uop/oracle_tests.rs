//! Comparisons against graphs dumped from the pinned tinygrad.
//!
//! The dumps come from a script kept outside the repository, run on tinygrad `cdabdcba`. Each line
//! holds one node: its op, src ids, arg, dtype, shape, bounds and key. These tests rebuild every
//! node with `UOp::new` and compare each property. Run with `UOP_ORACLE=/path/to/uops.jsonl
//! cargo test -- --ignored tiny::uop::oracle_tests`.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use serde_json::Value;

use super::super::dtype::{AddrSpace, Const, DType, dtypes};
use super::super::helpers::Target;
use super::super::mixin::elementwise::ElementwiseMixin;
use super::Ops;
use super::ops::{
    Arg, AxisType, CallInfo, Device, KernelInfo, NativeInfo, ParamArg, ProgramInfo, Sint, UOp,
};
use std::rc::Rc;

fn dtype_named(n: &str) -> DType {
    dtypes::EVERY
        .iter()
        .copied()
        .find(|d| d.name() == n)
        .unwrap_or_else(|| panic!("no dtype {n}"))
}

fn op_named(n: &str) -> Ops {
    Ops::ALL
        .iter()
        .copied()
        .find(|o| o.name() == n)
        .unwrap_or_else(|| panic!("no op {n}"))
}

fn axis_named(n: &str) -> AxisType {
    use AxisType::*;
    [DEVICE, GLOBAL, LOCAL, WARP, WEAK, LOOP, UPCAST, PLACEHOLDER]
        .into_iter()
        .find(|a| format!("{a:?}") == n)
        .unwrap()
}

fn addrspace_named(n: &str) -> AddrSpace {
    match n {
        "GLOBAL" => AddrSpace::Global,
        "LOCAL" => AddrSpace::Local,
        "REG" => AddrSpace::Reg,
        "ALU" => AddrSpace::Alu,
        _ => panic!("no addrspace {n}"),
    }
}

fn konst(v: &Value) -> Const {
    match v["t"].as_str().unwrap() {
        "bool" => Const::Bool(v["v"].as_bool().unwrap()),
        // past i128 (weakint's +-2**799 bounds): the saturated stand-ins the port uses
        "int" => {
            let t = v["v"].as_str().unwrap();
            Const::Int(t.parse().unwrap_or(if t.starts_with('-') {
                i128::MIN
            } else {
                i128::MAX
            }))
        }
        "float" => Const::Float(f64::from_bits(v["bits"].as_str().unwrap().parse().unwrap())),
        "invalid" => Const::Invalid,
        t => panic!("not a const: {t}"),
    }
}

thread_local! {
    /// The nodes loaded so far, for the UOps an arg refers to by id.
    static LOADED: std::cell::RefCell<HashMap<u64, UOp>> = std::cell::RefCell::new(HashMap::new());
}

/// A dumped sint: an int, or a node dumped before the arg that holds it.
fn sint(v: &Value) -> Sint {
    if v["t"] == "uop" {
        return Sint::UOp(LOADED.with(|l| l.borrow()[&v["id"].as_u64().unwrap()].clone()));
    }
    match konst(v) {
        Const::Int(i) => Sint::Int(i),
        c => panic!("not a sint: {c}"),
    }
}

fn arg(v: &Value) -> Arg {
    match v["t"].as_str().unwrap() {
        "none" => Arg::None,
        "bool" | "int" | "float" | "invalid" => Arg::Const(konst(v)),
        "dtype" => Arg::DType(dtype_named(v["v"].as_str().unwrap())),
        "ops" => Arg::Ops(op_named(v["v"].as_str().unwrap())),
        "axis" => Arg::Axis(axis_named(v["v"].as_str().unwrap())),
        "addrspace" => Arg::AddrSpace(addrspace_named(v["v"].as_str().unwrap())),
        "str" => Arg::str(v["v"].as_str().unwrap()),
        "tuple" => Arg::tuple(v["v"].as_array().unwrap().iter().map(arg)),
        "param" => {
            let mut p = ParamArg::new(
                v["slot"].as_str().unwrap().parse().unwrap(),
                dtype_named(v["dtype"].as_str().unwrap()),
            );
            if let Some(mm) = v["vmin_vmax"].as_array() {
                p.vmin_vmax = Some((konst(&mm[0]), konst(&mm[1])));
            }
            p.name = v["name"].as_str().map(|s| s.into());
            p.addrspace = addrspace_named(v["addrspace"].as_str().unwrap());
            p.device = match &v["device"] {
                Value::Null => None,
                Value::String(d) => Some(Device::One(d.as_str().into())),
                Value::Array(ds) => Some(Device::Multi(
                    ds.iter().map(|d| Rc::from(d.as_str().unwrap())).collect(),
                )),
                d => panic!("not a device: {d}"),
            };
            p.volatile = v["volatile"].as_bool().unwrap();
            p.image = v["image"].as_array().map(|i| {
                (
                    i[0].as_str().unwrap().parse().unwrap(),
                    i[1].as_str().unwrap().parse().unwrap(),
                )
            });
            p.bind_on_realize = v["bind_on_realize"].as_bool().unwrap();
            p.val = if v["val"]["t"] == "none" {
                None
            } else {
                Some(konst(&v["val"]))
            };
            Arg::from(p)
        }
        "kernel" => Arg::from(KernelInfo {
            name: v["name"].as_str().unwrap().into(),
            beam: v["beam"].as_i64().unwrap(),
            optimized: v["optimized"].as_bool().unwrap(),
            kernel: v["kernel"].as_bool().unwrap(),
            opts_to_apply: v
                .get("opts_to_apply")
                .and_then(|o| o.as_array())
                .map(|o| o.iter().map(arg).collect()),
            applied_opts: v
                .get("applied_opts")
                .and_then(|o| o.as_array())
                .map(|o| o.iter().map(arg).collect())
                .unwrap_or_else(|| Rc::from(vec![])),
            estimates: v.get("estimates").filter(|e| !e.is_null()).map(|e| {
                let f = |k: &str| sint(&e[k]);
                Arg::Obj(Rc::new(crate::tiny::renderer::Estimates {
                    ops: f("ops"),
                    lds: f("lds"),
                    mem: f("mem"),
                }))
            }),
        }),
        "call" => Arg::Call(Rc::new(CallInfo {
            grad_fxn: None,
            name: v["name"].as_str().map(|s| s.into()),
            precompile: v["precompile"].as_bool().unwrap(),
            precompile_backward: v["precompile_backward"].as_bool().unwrap(),
            inline: v["inline"].as_bool().unwrap(),
            hcq: None,
        })),
        "opt" => Arg::Obj(Rc::new(crate::tiny::codegen::opt::Opt {
            op: crate::tiny::codegen::opt::OptOps::named(v["op"].as_str().unwrap()),
            axis: v["axis"].as_str().map(|a| a.parse().unwrap()),
            arg: arg(&v["arg"]),
        })),
        "program" => {
            let ints = |k: &str| {
                v[k].as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_str().unwrap().parse().unwrap())
                    .collect()
            };
            let sints = |k: &str| v[k].as_array().unwrap().iter().map(sint).collect();
            let t = &v["target"];
            let field = |k: &str| t[k].as_str().unwrap().to_string();
            Arg::Obj(Rc::new(ProgramInfo {
                global_size: sints("global_size"),
                local_size: sints("local_size"),
                params: v["params"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| LOADED.with(|l| l.borrow()[&p["id"].as_u64().unwrap()].clone()))
                    .collect(),
                globals: ints("globals"),
                outs: ints("outs"),
                ins: ints("ins"),
                target: Target {
                    device: field("device"),
                    renderer: field("renderer"),
                    arch: field("arch"),
                    interface: field("interface"),
                    indices: field("indices"),
                },
            }))
        }
        "native" => Arg::Native(Rc::new(NativeInfo {
            code: arg(&v["code"]),
            fmt: v["fmt"].as_bool().unwrap(),
        })),
        "bytes" => {
            let h = v["hex"].as_str().unwrap();
            Arg::Bytes(
                (0..h.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
                    .collect(),
            )
        }
        "other" => {
            let r = v["repr"].as_str().unwrap();
            match r
                .strip_prefix("BufferizeOpts(device=")
                .and_then(|x| x.strip_suffix(')'))
            {
                Some(fields) => bufferize_opts(fields),
                // an arg the dump cannot rebuild yet: its node loads with a stand-in and fails the key check
                None => Arg::Obj(Rc::new(Unloaded(r.to_string()))),
            }
        }
        t => panic!("arg type {t} is not supported yet: {v}"),
    }
}

/// `BufferizeOpts` from its repr's fields: `None|'DEV', addrspace=AddrSpace.X, removable=True|False`
fn bufferize_opts(fields: &str) -> Arg {
    let parts: Vec<&str> = fields.split(", ").collect();
    let [dev, sp, rm] = parts[..] else {
        panic!("a BufferizeOpts repr with a tuple device: {fields}")
    };
    let device = match dev {
        "None" => None,
        d => Some(Device::One(
            d.strip_prefix('\'')
                .and_then(|d| d.strip_suffix('\''))
                .expect("a quoted device")
                .into(),
        )),
    };
    let addrspace = addrspace_named(
        sp.strip_prefix("addrspace=AddrSpace.")
            .expect("an addrspace"),
    );
    let removable = match rm {
        "removable=True" => true,
        "removable=False" => false,
        r => panic!("no removable {r}"),
    };
    crate::tiny::codegen::indexing::BufferizeOpts {
        device,
        addrspace,
        removable,
    }
    .arg()
}

/// The stand-in for an arg the dump does not rebuild.
#[derive(Debug)]
struct Unloaded(String);

impl super::ops::ArgObj for Unloaded {
    fn repr(&self) -> String {
        self.0.clone()
    }
    fn eq_obj(&self, o: &dyn super::ops::ArgObj) -> bool {
        o.as_any()
            .downcast_ref::<Unloaded>()
            .is_some_and(|o| o.0 == self.0)
    }
    fn hash_obj(&self, h: &mut dyn std::hash::Hasher) {
        h.write(self.0.as_bytes());
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn type_name(&self) -> &'static str {
        "Unloaded"
    }
}

fn hex(k: [u8; 32]) -> String {
    k.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn try_get<T>(f: impl FnOnce() -> T) -> Result<T, ()> {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = catch_unwind(AssertUnwindSafe(f)).map_err(|_| ());
    std::panic::set_hook(prev);
    r
}

/// Runs `f`, giving back a panic's message.
pub(crate) fn try_msg<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = catch_unwind(AssertUnwindSafe(f)).map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    });
    std::panic::set_hook(prev);
    r
}

/// Rebuilds the dumped nodes. Returns the nodes by id, the roots by case and the mismatches.
pub(crate) fn load(path: &str) -> (HashMap<u64, UOp>, HashMap<String, UOp>, Vec<String>) {
    use std::io::BufRead;
    // streamed: a census dump runs to gigabytes
    let file = std::io::BufReader::new(std::fs::File::open(path).expect("open the oracle dump"));
    let mut nodes: HashMap<u64, UOp> = HashMap::new();
    LOADED.with(|l| l.borrow_mut().clear());
    let mut roots = HashMap::new();
    let mut bad = vec![];
    for line in file.lines() {
        let v: Value = serde_json::from_str(&line.expect("read the oracle dump")).unwrap();
        if let Some(case) = v["root"].as_str() {
            roots.insert(case.to_string(), nodes[&v["id"].as_u64().unwrap()].clone());
            continue;
        }
        let id = v["id"].as_u64().unwrap();
        let case = v["case"].as_str().unwrap();
        let op = op_named(v["op"].as_str().unwrap());
        let src: Vec<UOp> = v["src"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| nodes[&s.as_u64().unwrap()].clone())
            .collect();
        let a = arg(&v["arg"]);
        let u = UOp::new(op, src, a);
        let what = format!("[{case}] #{id} {op}");
        let mut check = |field: &str, ok: bool, got: String, want: String| {
            if !ok {
                bad.push(format!("{what} {field}: rust {got} != tinygrad {want}"));
            }
        };
        let dt = u.dtype();
        check(
            "dtype",
            dt.name() == v["dtype"].as_str().unwrap(),
            dt.name().into(),
            v["dtype"].to_string(),
        );
        // arg repr, except KernelInfo whose dumped fields are partial
        if v["arg"]["t"] != "kernel" && v["arg"]["t"] != "other" {
            let r = u.arg().repr();
            check(
                "arg repr",
                r == v["repr_arg"].as_str().unwrap(),
                r.clone(),
                v["repr_arg"].to_string(),
            );
        }
        let shape = try_get(|| u.shape_opt());
        let want_shape = &v["shape"];
        match (&shape, want_shape) {
            (Err(()), w) if w.get("error").is_some() => {}
            (Ok(None), w) if w.is_null() => {}
            (Ok(Some(s)), w) if w.is_array() => {
                let w = w.as_array().unwrap();
                let same = s.len() == w.len()
                    && s.iter().zip(w).all(|(d, x)| match d {
                        Sint::Int(i) => x["i"].as_str() == Some(&i.to_string()),
                        Sint::UOp(d) => x["k"].as_str() == Some(&hex(d.key())),
                    });
                check("shape", same, format!("{s:?}"), want_shape.to_string());
            }
            _ => check("shape", false, format!("{shape:?}"), want_shape.to_string()),
        }
        let mm = try_get(|| u.min_max());
        match (&mm, &v["minmax"]) {
            (Err(()), w) if w.get("error").is_some() => {}
            (Ok((lo, hi)), w) if w.is_array() => {
                let (wl, wh) = (konst(&w[0]), konst(&w[1]));
                check(
                    "min_max",
                    lo.strict_eq(wl) && hi.strict_eq(wh),
                    format!("({lo:?}, {hi:?})"),
                    format!("({wl:?}, {wh:?})"),
                );
            }
            _ => check("min_max", false, format!("{mm:?}"), v["minmax"].to_string()),
        }
        let k = hex(u.key());
        check(
            "key",
            k == v["key"].as_str().unwrap(),
            k.clone(),
            v["key"].to_string(),
        );
        LOADED.with(|l| l.borrow_mut().insert(id, u.clone()));
        nodes.insert(id, u);
    }
    (nodes, roots, bad)
}

#[test]
#[ignore = "needs UOP_ORACLE, a dump from the pinned tinygrad"]
fn nodes_match_tinygrad() {
    let Some(path) = crate::tiny::oracle_env("UOP_ORACLE") else {
        return;
    };
    let (nodes, _, bad) = load(&path);
    for b in bad.iter().take(60) {
        eprintln!("{b}");
    }
    assert!(
        bad.is_empty(),
        "{} mismatches over {} nodes",
        bad.len(),
        nodes.len()
    );
}

#[test]
#[ignore = "needs UOP_ORACLE, a dump from the pinned tinygrad"]
fn builders_match_tinygrad() {
    let Some(path) = crate::tiny::oracle_env("UOP_ORACLE") else {
        return;
    };
    let (_, roots, _) = load(&path);
    let a = UOp::variable("a", Const::Int(0), Const::Int(10), DType::WeakInt);
    let b = UOp::variable("b", Const::Int(-5), Const::Int(5), DType::WeakInt);
    let c = UOp::variable("c", Const::Int(1), Const::Int(8), DType::I32);
    let u = UOp::variable("u", Const::Int(0), Const::Int((1 << 32) - 1), DType::U32);
    let f = UOp::variable("f", Const::Float(-1.5), Const::Float(2.5), DType::F32);
    let vars = UOp::sink(
        vec![
            a.clone(),
            b,
            c.clone(),
            u,
            f,
            a.bind(Const::Int(3)),
            c.bind(Const::Int(2)),
        ],
        Arg::None,
    );
    assert_eq!(hex(vars.key()), hex(roots["vars"].key()), "vars");
    let consts = UOp::sink(
        vec![
            UOp::konst_int(3),
            UOp::konst_int(-7),
            UOp::konst(Const::Float(2.5), None),
            UOp::konst(Const::Float(-0.0), None),
            UOp::konst(Const::Float(0.0), None),
            UOp::konst(Const::Float(f64::NAN), None),
            UOp::konst(Const::Float(f64::INFINITY), None),
            UOp::konst(Const::Bool(true), None),
            UOp::konst(Const::Bool(false), None),
            UOp::konst(Const::Invalid, None),
            UOp::konst(Const::Int(3), Some(DType::I32)),
            UOp::konst(Const::Int(3), Some(DType::F16)),
            UOp::konst(Const::Int(300), Some(DType::U8)),
            UOp::konst(Const::Float(1.0), Some(DType::Bool)),
            UOp::konst(Const::Int(1 << 40), Some(DType::I64)),
            UOp::cconst(Const::Int(1), DType::Bool),
        ],
        Arg::None,
    );
    assert_eq!(hex(consts.key()), hex(roots["consts"].key()), "consts");
    let r0 = UOp::range(Sint::Int(16), 0, AxisType::LOOP, DType::WeakInt);
    let r1 = UOp::range(Sint::UOp(a.add(1)), 1, AxisType::GLOBAL, DType::WeakInt);
    let gid = UOp::special(Sint::Int(64), "gidx0");
    let ranges = UOp::sink(
        vec![
            r0.clone(),
            r1.clone(),
            gid.clone(),
            r0.add(&r1),
            r0.mul(4).add(&gid),
            UOp::range(Sint::Int(8), 2, AxisType::UPCAST, DType::WeakInt),
            UOp::range(
                Sint::Int(4),
                Arg::tuple([Arg::int(3), Arg::int(1)]),
                AxisType::LOCAL,
                DType::WeakInt,
            ),
        ],
        Arg::None,
    );
    assert_eq!(hex(ranges.key()), hex(roots["ranges"].key()), "ranges");
}

fn matcher_named(n: &str) -> super::pattern::PatternMatcher {
    use super::{divandmod, movement, symbolic as s, weak as w};
    match n {
        "pm_data_invalid" => s::pm_data_invalid(),
        "pm_remove_invalid" => s::pm_remove_invalid(),
        "symbolic_simple" => s::symbolic_simple(),
        "commutative" => s::commutative(),
        "symbolic" => s::symbolic(),
        "pm_keep_range" => s::pm_keep_range(),
        "pm_drop_and_clauses" => s::pm_drop_and_clauses(),
        "pm_move_where_on_load" => s::pm_move_where_on_load(),
        "pm_simplify_valid" => s::pm_simplify_valid(),
        "pm_clean_up_group_sink" => s::pm_clean_up_group_sink(),
        "sym" => s::sym(),
        "mop_cleanup" => movement::mop_cleanup(),
        "div_and_mod_symbolic" => divandmod::div_and_mod_symbolic(),
        "pm_commit_weak" => w::pm_commit_weak(),
        "pm_lower_weak" => w::pm_lower_weak(),
        "pm_uncast_const" => w::pm_uncast_const(),
        "pm_cast_const" => w::pm_cast_const(),
        // every decomposition, as for a renderer with none of EXP2, LOG2, SIN or SQRT
        "transcendental" => {
            crate::tiny::codegen::decomp::transcendental::get_transcendental_patterns(&[], false)
        }
        _ => panic!("no matcher {n}"),
    }
}

/// Every pattern of the ported matchers, in order, against tinygrad's (`describe` and early reject).
#[test]
#[ignore = "needs UPAT_ORACLE, a dump from the pinned tinygrad"]
fn patterns_match_tinygrad() {
    let Some(path) = crate::tiny::oracle_env("UPAT_ORACLE") else {
        return;
    };
    let text = std::fs::read_to_string(path).unwrap();
    let mut bad = vec![];
    let mut counts: Vec<(String, usize)> = vec![];
    for line in text.lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        let name = v["pm"].as_str().unwrap();
        match counts.last_mut() {
            Some((n, c)) if n == name => *c += 1,
            _ => counts.push((name.to_string(), 1)),
        }
        let pm = matcher_named(name);
        let i = v["i"].as_u64().unwrap() as usize;
        let Some((p, _)) = pm.patterns().get(i) else {
            bad.push(format!("{name}[{i}] missing: {}", v["desc"]));
            continue;
        };
        let desc = p.describe();
        // tinygrad caches UPat.cvar, and cvar(arg=0) hashes and compares equal to cvar(arg=False):
        // whichever was made first is returned for both. They match the same UOps.
        let norm = |d: &str| d.replace("arg=False", "arg=0").replace("arg=True", "arg=1");
        if desc != v["desc"].as_str().unwrap() && norm(&desc) != norm(v["desc"].as_str().unwrap()) {
            bad.push(format!(
                "{name}[{i}]\n  rust     {desc}\n  tinygrad {}",
                v["desc"].as_str().unwrap()
            ));
        }
        let mut er: Vec<String> = p.node().early_reject.iter().map(|o| o.name()).collect();
        er.sort();
        if er.join("|") != v["er"].as_str().unwrap() {
            bad.push(format!(
                "{name}[{i}] early reject: rust {} != tinygrad {}",
                er.join("|"),
                v["er"]
            ));
        }
    }
    for (name, n) in &counts {
        let have = matcher_named(name).patterns().len();
        if have != *n {
            bad.push(format!("{name}: rust has {have} patterns, tinygrad {n}"));
        }
    }
    for b in bad.iter().take(40) {
        eprintln!("{b}");
    }
    assert!(bad.is_empty(), "{} pattern mismatches", bad.len());
}

/// A compact form for diffs: consts by value, variables by name, ranges by axis.
pub(crate) fn short(u: &UOp) -> String {
    match u.op() {
        Ops::CONST => format!("{}:{}", u.argstr(), u.dtype().name()),
        Ops::PARAM if u.arg().as_param().name.is_some() => {
            u.arg().as_param().name.as_ref().unwrap().to_string()
        }
        Ops::RANGE => format!("r{:?}", u.axis_id()),
        Ops::SPECIAL => u.argstr().to_string(),
        op => {
            let src: Vec<String> = u.src().iter().map(short).collect();
            let a = if u.arg().is_none() {
                String::new()
            } else {
                format!("[{}]", u.argstr())
            };
            format!("{}{a}:{}({})", op.name(), u.dtype().name(), src.join(", "))
        }
    }
}

/// `simplify()` and `graph_rewrite(sym)` on a seeded corpus give tinygrad's graphs.
#[test]
#[ignore = "needs SYM_ORACLE, a dump from the pinned tinygrad"]
fn simplify_matches_tinygrad() {
    let Some(path) = crate::tiny::oracle_env("SYM_ORACLE") else {
        return;
    };
    let (nodes, roots, node_bad) = load(&path);
    for b in node_bad.iter().take(20) {
        eprintln!("node: {b}");
    }
    let mut cases: Vec<(&String, &UOp)> =
        roots.iter().filter(|(n, _)| n.ends_with("#in")).collect();
    cases.sort_by_key(|(n, _)| {
        n.split('/')
            .nth(1)
            .unwrap()
            .trim_end_matches("#in")
            .parse::<u64>()
            .unwrap()
    });
    let mut bad = vec![];
    super::pattern::reset_hits();
    for (name, x) in &cases {
        let base = name.trim_end_matches("#in");
        let how = base.split('/').next().unwrap();
        let got = try_get(|| {
            let h = how.trim_end_matches("-err");
            // builders applied to the input (trans_dump.py)
            let poly = |p: &[f64]| crate::tiny::mixin::poly_n(*x, p);
            match h {
                "simplify" => return x.simplify(),
                "erf" => return x.erf(),
                "asin" => return x.asin(),
                "polyN2" => return poly(&[0.5, -2.0]),
                "polyN3" => return poly(&[0.5, -2.0, 3.25]),
                "polyN7" => {
                    return poly(&[
                        0.1535920892e-3,
                        0.1339262701e-2,
                        0.9618384764e-2,
                        0.5550347269e-1,
                        0.2402264476e+0,
                        0.6931471825e+0,
                        1.0,
                    ]);
                }
                _ => {}
            }
            super::pattern::graph_rewrite(x, &matcher_named(h), None, false, Some(h))
        });
        if how.ends_with("-err") {
            if let Ok(g) = &got {
                bad.push(format!("{base}: tinygrad raised, rust gave {}", short(g)));
            }
            continue;
        }
        let want = &roots[&format!("{base}#out")];
        match got {
            Err(()) => bad.push(format!("{base}: rust panicked on {}", short(x))),
            Ok(g) if g != *want => bad.push(format!(
                "{base}: {}\n  rust     {}\n  tinygrad {}",
                short(x),
                short(&g),
                short(want)
            )),
            Ok(_) => {}
        }
    }
    for b in bad.iter().take(40) {
        eprintln!("{b}");
    }
    // the rules this corpus never fired, by matcher
    for name in [
        "sym",
        "pm_remove_invalid",
        "pm_drop_and_clauses",
        "pm_move_where_on_load",
        "pm_commit_weak",
        "pm_lower_weak",
        "pm_cast_const",
    ] {
        let pm = matcher_named(name);
        let cold: Vec<String> = pm
            .patterns()
            .iter()
            .enumerate()
            .filter(|(_, (p, _))| super::pattern::hits(p) == 0)
            .map(|(i, _)| i.to_string())
            .collect();
        eprintln!(
            "{name}: {} of {} rules never fired: {}",
            cold.len(),
            pm.patterns().len(),
            cold.join(" ")
        );
    }
    eprintln!(
        "{} of {} cases differ, {} node mismatches over {} nodes",
        bad.len(),
        cases.len(),
        node_bad.len(),
        nodes.len()
    );
    crate::tiny::codegen::oracle_tests::report_coverage(
        &std::path::Path::new(&path).with_extension("coverage.tsv"),
    );
    assert!(bad.is_empty() && node_bad.is_empty());
}

fn const_like(v: &Value) -> super::ops::ConstLike {
    use super::ops::ConstLike;
    match v["t"].as_str().unwrap() {
        "tuple" => ConstLike::T(v["v"].as_array().unwrap().iter().map(const_like).collect()),
        _ => ConstLike::C(konst(v)),
    }
}

/// Identical values: bit-identical floats, ints equal, and the same kind.
fn same_const(a: &super::ops::ConstLike, b: &super::ops::ConstLike) -> bool {
    use super::ops::ConstLike::*;
    match (a, b) {
        (C(Const::Float(x)), C(Const::Float(y))) => {
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
        }
        (C(x), C(y)) => std::mem::discriminant(x) == std::mem::discriminant(y) && x == y,
        (T(x), T(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_const(p, q)),
        _ => false,
    }
}

/// `exec_alu`, `truncate`, `bitcast` and `DType.const` over a grid of operands give tinygrad's values.
///
/// tinygrad raises on some cases the generated code never reaches (a float result truncated to an
/// int dtype, a negative shift, `int(nan)`). These are counted apart: Rust panicking there or not
/// is not a parity gap. Python ints past `i128` are compared against the saturated stand-ins.
#[test]
#[ignore = "needs ALU_ORACLE, a dump from the pinned tinygrad"]
fn alu_matches_tinygrad() {
    use super::super::dtype::{bitcast, truncate};
    use super::ops::{ConstLike, exec_alu_v};
    let Some(path) = crate::tiny::oracle_env("ALU_ORACLE") else {
        return;
    };
    let text = std::fs::read_to_string(path).unwrap();
    let (mut bad, mut n, mut raised, mut raised_ok) = (vec![], 0, 0, 0);
    for line in text.lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        let kind = v["kind"].as_str().unwrap();
        let dt = dtype_named(v["dt"].as_str().unwrap());
        let args: Vec<ConstLike> = v["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(const_like)
            .collect();
        let got = try_get(|| match kind {
            "alu" => exec_alu_v(op_named(v["op"].as_str().unwrap()), dt, &args),
            "truncate" => ConstLike::C(truncate(dt, args[0].scalar())),
            "bitcast" => ConstLike::C(bitcast(
                truncate(dt, args[0].scalar()),
                dt,
                dtype_named(v["dt2"].as_str().unwrap()),
            )),
            "const" => ConstLike::C(dt.konst(args[0].scalar())),
            k => panic!("no kind {k}"),
        });
        n += 1;
        if v.get("error").is_some() {
            raised += 1;
            raised_ok += got.is_err() as usize;
            continue;
        }
        let want = const_like(&v["out"]);
        match got {
            Ok(g) if same_const(&g, &want) => {}
            g => bad.push(format!("{line}\n  rust {:?}", g)),
        }
    }
    if let Some(out) = std::env::var("ALU_BAD").ok().filter(|o| !o.is_empty()) {
        std::fs::write(out, bad.join("\n")).unwrap();
    }
    for b in bad.iter().take(40) {
        eprintln!("{b}");
    }
    eprintln!(
        "{} of {n} cases differ; tinygrad raised on {raised}, rust panicked on {raised_ok} of those",
        bad.len()
    );
    assert!(bad.is_empty());
}
