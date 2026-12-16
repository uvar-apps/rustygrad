//! The codegen stages against the pinned tinygrad, stage by stage.
//!
//! The dump holds each kernel's AST and its sink after every named stage of `do_to_program`
//! (`stage_dump.py`, kept outside the repository). Each Rust stage starts from tinygrad's previous
//! sink, so one mismatch or panic does not hide the next. The linearized program and the rendered
//! source are compared too, the source with `stage_src.json` next to the dump. Run with
//! `STAGE_ORACLE=/path/to/stages.jsonl cargo test -- --ignored tiny::codegen::oracle_tests`.

use std::collections::HashMap;

use super::super::helpers::Target;
use super::super::renderer::cstyle::{clang_renderer, hip_renderer};
use super::super::uop::Ops;
use super::super::uop::ops::{ProgramInfo, Sint, UOp};
use super::super::uop::oracle_tests::{load, short, try_msg};
use super::Stages;
use super::opt::Opt;
use super::opt::search::{BEAM_CACHE, BeamKey, BeamLookup};

/// BEAM's search is not ported: its cache answers with the opts tinygrad chose, from the dumped `apply_opts`
/// stage. apply_opts searches only for an unoptimized kernel without opts_to_apply.
fn set_beam_cache(ast: &UOp, want: &[(String, UOp)]) -> bool {
    let beam = !ast.arg().is_none() && {
        let ki = ast.arg().as_kernel();
        ki.beam >= 1 && !ki.optimized && ki.opts_to_apply.is_none()
    };
    let chosen: Option<Vec<Opt>> = want
        .iter()
        .find(|(s, _)| s == "apply_opts")
        .filter(|_| beam)
        .map(|(_, u)| {
            u.arg()
                .as_kernel()
                .applied_opts
                .iter()
                .map(|a| a.as_obj::<Opt>().clone())
                .collect()
        });
    BEAM_CACHE.with(|c| {
        *c.borrow_mut() = chosen.map(|v| Box::new(move |_: &BeamKey| Some(v.clone())) as BeamLookup)
    });
    beam
}

/// The first line where two sources differ, with its neighbours.
fn source_diff(got: &str, want: &str) -> String {
    let (g, w): (Vec<&str>, Vec<&str>) = (got.lines().collect(), want.lines().collect());
    let i = (0..g.len().max(w.len()))
        .find(|&i| g.get(i) != w.get(i))
        .unwrap_or(0);
    format!(
        "    first difference at line {}\n    rust     {:?}\n    tinygrad {:?}",
        i + 1,
        g.get(i).copied().unwrap_or("<end>"),
        w.get(i).copied().unwrap_or("<end>")
    )
}

/// The stand-in compiler of the stage gates: render only, an empty binary, as the replay stubs tinygrad's.
struct RenderOnly;

impl super::super::renderer::Compiler for RenderOnly {
    fn cachekey(&self) -> Option<&str> {
        None
    }
    fn compile(&self, _: &str) -> Result<Vec<u8>, super::super::renderer::CompileError> {
        Ok(vec![])
    }
}

/// The stages each dumped kernel went through, by its name prefix, in order.
fn kernel_stages(roots: &HashMap<String, UOp>) -> Vec<(String, Vec<(String, UOp)>)> {
    let mut by_kernel: HashMap<String, Vec<(String, UOp)>> = HashMap::new();
    for (name, u) in roots {
        let (k, stage) = name.split_once('/').unwrap();
        by_kernel
            .entry(k.to_string())
            .or_default()
            .push((stage.to_string(), u.clone()));
    }
    let mut out: Vec<(String, Vec<(String, UOp)>)> = by_kernel.into_iter().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    // "NN-stage" in tinygrad's order, by number: a kernel that lowers nested calls has over 99 stages,
    // and "100-..." sorts before "11-..." as a string. "00-ast" first and "99-linear" last.
    let rank = |s: &str| match s {
        "00-ast" => (0, 0),
        "99-linear" => (2, 0),
        s => (
            1,
            s.split_once('-')
                .and_then(|(n, _)| n.parse::<usize>().ok())
                .unwrap_or(usize::MAX),
        ),
    };
    for (_, v) in &mut out {
        v.sort_by_key(|a| rank(&a.0));
    }
    out
}

/// Runs each stage from tinygrad's input and keeps tinygrad's output, so every stage is checked
/// on its own: a stage that panics (not ported yet, or a bug) does not stop the ones after it.
struct Oracle<'a> {
    ast: UOp,
    want: &'a [(String, UOp)],
    i: usize,
    lines: Vec<String>,
    ok: usize,
    diff: usize,
    unported: usize,
    panicked: usize,
}

impl Stages for Oracle<'_> {
    fn stage(&mut self, name: &str, _input: UOp, f: &mut dyn FnMut(&UOp) -> UOp) -> UOp {
        let Some((wname, wu)) = self.want.get(self.i) else {
            panic!("stage {name:?} past the dumped stages")
        };
        assert_eq!(wname, name, "stage order");
        let input = if self.i == 0 {
            self.ast.clone()
        } else {
            self.want[self.i - 1].1.clone()
        };
        self.i += 1;
        let changed = if input == *wu { "" } else { " (changes)" };
        match try_msg(|| f(&input)) {
            Ok(u) if u == *wu => {
                self.ok += 1;
                self.lines.push(format!("  ok     {name}{changed}"));
            }
            Ok(u) => {
                self.diff += 1;
                self.lines.push(format!(
                    "  DIFF   {name}{changed}\n    rust     {}\n    tinygrad {}",
                    short(&u),
                    short(wu)
                ));
            }
            Err(e) if e.starts_with("not ported yet") => {
                self.unported += 1;
                self.lines.push(format!("  todo   {name}{changed}: {e}"));
            }
            Err(e) => {
                self.panicked += 1;
                self.lines.push(format!("  PANIC  {name}{changed}: {e}"));
            }
        }
        wu.clone()
    }
}

/// What one dump gave: mismatches or panics, unported steps, and each issue with the kernels it hit.
struct Outcome {
    /// nodes of checked kernels the dump does not rebuild faithfully
    node_bad: usize,
    /// kernels checked, and those with no issue at all
    checked: usize,
    clean: usize,
    bad: usize,
    todo: usize,
    /// kernels of renderers CENSUS_RENDERERS leaves out
    filtered: usize,
    issues: std::collections::BTreeMap<String, Vec<String>>,
    /// the Rust pipeline alone, AST to source: its total time, and tinygrad's for the kernels the replay timed
    rust_secs: f64,
    timed: usize,
    timed_rust_secs: f64,
    timed_py_secs: f64,
}

/// The first line of a message, at most `n` characters.
fn first_line(s: &str, n: usize) -> String {
    s.lines().next().unwrap_or("").chars().take(n).collect()
}

/// The renderer classes the census checks; a kernel of another is counted as not ported.
const PORTED_RENDERERS: &[&str] = &["HIPRenderer", "ClangRenderer", "CPULLVMRenderer"];

/// Runs every kernel of a dump through the Rust codegen against tinygrad's stages, then compares the
/// LINEAR program, the source and `ProgramInfo`, and runs the Rust pipeline alone from the AST.
/// `sources` holds each kernel's source and `ProgramInfo`, and for a census its renderer.
fn run_dump(path: &str, sources: &serde_json::Value, verbose: bool) -> Outcome {
    let (nodes, roots, mut node_bad) = load(path);
    // CENSUS_RENDERERS=Name[,Name...] checks only those renderers' kernels: a census's CPU kernels are checked from
    // its oracle-cpu dump, which holds the nested programs' ProgramInfo whole
    let only: Vec<String> = std::env::var("CENSUS_RENDERERS")
        .map(|v| {
            v.split(',')
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    let wanted = |r: &str| only.is_empty() || only.iter().any(|o| o == r);
    // a kernel the oracle skips may hold nodes the dump cannot rebuild yet: a mismatch counts when a checked
    // kernel's graph reaches the node (nodes are shared across cases, each dumped with the first case that had it)
    let skipped = |case: &str| {
        let kernel = case.split('/').next().unwrap_or("");
        let r = sources[kernel]["renderer"]
            .as_str()
            .unwrap_or("HIPRenderer");
        !PORTED_RENDERERS.contains(&r) || !wanted(r)
    };
    let checked_nodes: std::collections::HashSet<UOp> = if node_bad.is_empty() {
        Default::default()
    } else {
        roots
            .iter()
            .filter(|(c, _)| !skipped(c))
            .flat_map(|(_, r)| r.backward_slice_with_self())
            .collect()
    };
    // "[case] #id Ops.X field: ..."
    let node_of = |b: &str| {
        b.split_whitespace()
            .nth(1)
            .and_then(|i| i.strip_prefix('#'))
            .and_then(|i| i.parse::<u64>().ok())
            .map(|i| nodes[&i].clone())
    };
    let (in_checked, other): (Vec<String>, Vec<String>) = node_bad
        .drain(..)
        .partition(|b| node_of(b).is_none_or(|u| checked_nodes.contains(&u)));
    node_bad = in_checked;
    if !other.is_empty() {
        let mut by: std::collections::BTreeMap<String, usize> = Default::default();
        for b in &other {
            let w: Vec<&str> = b.split_whitespace().collect();
            *by.entry(format!(
                "{} {}",
                w.get(2).unwrap_or(&"?"),
                w.get(3).unwrap_or(&"?")
            ))
            .or_default() += 1;
        }
        eprintln!(
            "{} node mismatches only in kernels of other renderers, not checked: {by:?}",
            other.len()
        );
    }
    for b in node_bad.iter().take(20) {
        eprintln!("node: {b}");
    }
    // each kernel's renderer is for the target tinygrad rendered it for (the reference runs DEV=KFD+AMD)
    let mut renderers: HashMap<String, super::super::renderer::Renderer> = HashMap::new();
    let mut out = Outcome {
        node_bad: node_bad.len(),
        checked: 0,
        clean: 0,
        bad: 0,
        todo: 0,
        filtered: 0,
        issues: Default::default(),
        rust_secs: 0.0,
        timed: 0,
        timed_rust_secs: 0.0,
        timed_py_secs: 0.0,
    };
    let issue = |out: &mut Outcome, kernel: &str, what: String| {
        out.issues.entry(what).or_default().push(kernel.to_string())
    };
    for (kernel, stages) in kernel_stages(&roots) {
        let info = &sources[&kernel];
        let rname = info["renderer"]
            .as_str()
            .unwrap_or("HIPRenderer")
            .to_string();
        if !wanted(&rname) {
            out.filtered += 1;
            continue;
        }
        if let Some(r) = Some(rname.as_str()).filter(|r| !PORTED_RENDERERS.contains(r)) {
            out.todo += 1;
            issue(&mut out, &kernel, format!("not ported yet: {r}"));
            continue;
        }
        let target = info["target"]
            .as_str()
            .or(info["program"]["target"].as_str())
            .map(Target::parse)
            .unwrap_or_else(|| Target {
                device: "AMD".into(),
                arch: "gfx1151".into(),
                ..Target::default()
            });
        let ren = renderers
            .entry(format!("{rname} {}", target))
            .or_insert_with(|| {
                let mut ren = match rname.as_str() {
                    "ClangRenderer" => clang_renderer(target.clone()),
                    "CPULLVMRenderer" => {
                        super::super::renderer::llvmir::cpu_llvm_renderer(target.clone())
                    }
                    _ => hip_renderer(target.clone()),
                };
                // render only, like the dump
                ren.compiler = Some(std::rc::Rc::new(RenderOnly));
                ren
            });
        let ren = &*ren;
        out.checked += 1;
        let issues_before: usize = out.issues.values().map(Vec::len).sum();
        // "00-ast", then "NN-stage name" in tinygrad's order, then "99-linear"
        let ast = stages
            .iter()
            .find(|(s, _)| s == "00-ast")
            .unwrap()
            .1
            .clone();
        let want: Vec<(String, UOp)> = stages
            .iter()
            .filter(|(s, _)| s != "00-ast" && s != "99-linear")
            .map(|(s, u)| (s.split_once('-').unwrap().1.to_string(), u.clone()))
            .collect();
        // a kernel that calls others lowers each of them first, through stages of their own: the oracle
        // starts at the outermost "lower calls", whose output holds the lowered programs whole
        let start = want
            .iter()
            .rposition(|(s, _)| s == "lower calls")
            .unwrap_or(0);
        let want: Vec<(String, UOp)> = want[start..].to_vec();
        let beam = set_beam_cache(&ast, &want);
        let mut o = Oracle {
            ast: ast.clone(),
            want: &want,
            i: 0,
            lines: vec![],
            ok: 0,
            diff: 0,
            unported: 0,
            panicked: 0,
        };
        let got = try_msg(|| super::do_to_program(&ast, ren, &mut o));
        let mut ends: Vec<String> = vec![];
        match &got {
            Ok(prg) => {
                let find = |op: Ops| prg.src().iter().find(|u| u.op() == op).cloned();
                let want_lin = &stages.iter().find(|(s, _)| s == "99-linear").unwrap().1;
                match find(Ops::LINEAR) {
                    Some(l) if l == *want_lin => ends.push("linear ok".into()),
                    Some(l) => {
                        let n = l
                            .src()
                            .iter()
                            .zip(want_lin.src())
                            .position(|(a, b)| a != b)
                            .unwrap_or(l.src().len().min(want_lin.src().len()));
                        ends.push(format!(
                            "LINEAR DIFFERS ({} vs {} lines, first at {n}: rust {} tinygrad {})",
                            l.src().len(),
                            want_lin.src().len(),
                            l.src().get(n).map(short).unwrap_or_default(),
                            want_lin.src().get(n).map(short).unwrap_or_default()
                        ));
                    }
                    None => ends.push("NO LINEAR".into()),
                }
                let want_src = info["source"].as_str().unwrap();
                match find(Ops::SOURCE) {
                    Some(s) if s.arg().as_str() == want_src => ends.push("source ok".into()),
                    Some(s) => ends.push(format!(
                        "SOURCE DIFFERS\n{}",
                        source_diff(s.arg().as_str(), want_src)
                    )),
                    None => ends.push("NO SOURCE".into()),
                }
                let pi = prg.arg().as_obj::<ProgramInfo>();
                let sv = |v: &[Sint]| {
                    serde_json::Value::from(
                        v.iter()
                            .map(|x| match x {
                                Sint::Int(i) => serde_json::Value::from(*i as i64),
                                Sint::UOp(u) => serde_json::Value::from(u.render(true)),
                            })
                            .collect::<Vec<_>>(),
                    )
                };
                let iv = |v: &[i128]| {
                    serde_json::Value::from(v.iter().map(|&i| i as i64).collect::<Vec<_>>())
                };
                let got_pi = serde_json::json!({
                    "global_size": sv(&pi.global_size), "local_size": sv(&pi.local_size),
                    "params": iv(&pi.params.iter().map(|p| p.arg().as_param().slot).collect::<Vec<_>>()),
                    "globals": iv(&pi.globals), "outs": iv(&pi.outs), "ins": iv(&pi.ins), "target": pi.target.repr(),
                });
                if got_pi == info["program"] {
                    ends.push("program info ok".into());
                } else {
                    ends.push(format!(
                        "PROGRAM INFO DIFFERS: rust {got_pi} tinygrad {}",
                        info["program"]
                    ));
                }
                // and the Rust pipeline alone, AST to source
                let t0 = std::time::Instant::now();
                let alone = try_msg(|| super::do_to_program(&ast, ren, &mut super::Run));
                let secs = t0.elapsed().as_secs_f64();
                out.rust_secs += secs;
                if let Some(py) = info["seconds"].as_f64() {
                    out.timed += 1;
                    out.timed_rust_secs += secs;
                    out.timed_py_secs += py;
                }
                match alone {
                    Ok(p) => match p.src().iter().find(|u| u.op() == Ops::SOURCE) {
                        Some(s) if s.arg().as_str() == want_src => {
                            ends.push("end to end ok".into())
                        }
                        _ => ends.push("END TO END DIFFERS".into()),
                    },
                    Err(e) if e.starts_with("not ported yet") => {
                        ends.push(format!("end to end: {e}"))
                    }
                    Err(e) => ends.push(format!("END TO END PANIC {e}")),
                }
            }
            Err(e) if e.starts_with("not ported yet") => ends.push(format!("then {e}")),
            Err(e) => ends.push(format!("then PANIC {e}")),
        }
        for e in &ends {
            if e.starts_with("then not ported") || e.starts_with("end to end: not ported") {
                out.todo += 1;
            } else if !e.ends_with(" ok") {
                out.bad += 1;
            }
            if !e.ends_with(" ok") {
                issue(&mut out, &kernel, first_line(e, 200));
            }
        }
        for l in &o.lines {
            let t = l.trim_start();
            if !t.starts_with("ok") {
                issue(&mut out, &kernel, first_line(t, 200));
            }
        }
        BEAM_CACHE.with(|c| *c.borrow_mut() = None);
        let head = format!(
            "{kernel}{}: {} of {} stages match, {} differ, {} panic, {} not ported; {}",
            if beam { " (BEAM: tinygrad's opts)" } else { "" },
            o.ok,
            want.len(),
            o.diff,
            o.panicked,
            o.unported,
            ends.join(", ")
        );
        if verbose {
            eprintln!("{head}\n{}", o.lines.join("\n"));
        } else {
            eprintln!("{}", first_line(&head, 300));
        }
        out.bad += o.diff + o.panicked;
        out.todo += o.unported;
        if out.issues.values().map(Vec::len).sum::<usize>() == issues_before {
            out.clean += 1;
        }
    }
    eprintln!(
        "{} of {} checked kernels match fully; {} stage mismatches or panics, {} not ported, {} node mismatches in checked graphs ({} nodes in the dump)",
        out.clean,
        out.checked,
        out.bad,
        out.todo,
        node_bad.len(),
        nodes.len()
    );
    if out.filtered > 0 {
        eprintln!(
            "{} kernels of other renderers left out (CENSUS_RENDERERS={})",
            out.filtered,
            only.join(",")
        );
    }
    out
}

#[test]
#[ignore = "needs STAGE_ORACLE, a dump from the pinned tinygrad"]
fn stages_match_tinygrad() {
    let Some(path) = crate::tiny::oracle_env("STAGE_ORACLE") else {
        return;
    };
    let src_path = std::path::Path::new(&path).with_file_name("stage_src.json");
    let sources: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&src_path).expect("stage_src.json next to the dump"),
    )
    .unwrap();
    let out = run_dump(&path, &sources, true);
    report_coverage(&std::path::Path::new(&path).with_extension("coverage.tsv"));
    assert!(out.node_bad == 0, "the dump does not load faithfully");
    assert!(out.bad == 0 && out.todo == 0, "{:?}", out.issues);
}

/// Test-only coverage of this run: the `cov!()` branch markers and the rules (`rule`, `srule`) of every matcher built,
/// each with how often it ran or rewrote. Prints the markers that never ran and the rule counts per file, and writes
/// every entry to `out` (kind, place, hits), so runs can be merged.
pub(crate) fn report_coverage(out: &std::path::Path) {
    use std::fmt::Write;
    let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tiny");
    let norm = |f: &str| {
        f.rsplit_once("src/tiny/")
            .map_or(f.to_string(), |(_, r)| r.to_string())
    };
    let hits: HashMap<(String, u32), usize> = crate::tiny::helpers::cov_hits()
        .into_iter()
        .map(|((f, l), n)| ((norm(f), l), n))
        .collect();
    // the markers, from the sources
    let mut markers: Vec<(String, u32, String)> = vec![];
    let mut dirs = vec![tiny.clone()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap().map(Result::unwrap) {
            let p = e.path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("oracle_tests.rs") {
                let rel = p.strip_prefix(&tiny).unwrap().to_string_lossy().to_string();
                let text = std::fs::read_to_string(&p).unwrap();
                let lines: Vec<&str> = text.lines().collect();
                for (i, l) in lines.iter().enumerate() {
                    if l.trim() == "cov!();" {
                        // the code the marker stands for: the nearest line above that is not a brace
                        let ctx = lines[..i]
                            .iter()
                            .rev()
                            .map(|x| x.trim())
                            .find(|x| !x.is_empty() && *x != "{" && *x != "}")
                            .unwrap_or("");
                        markers.push((rel.clone(), i as u32 + 1, ctx.to_string()));
                    }
                }
            }
        }
    }
    markers.sort();
    let mut tsv = String::new();
    let cold: Vec<&(String, u32, String)> = markers
        .iter()
        .filter(|(f, l, _)| !hits.contains_key(&(f.clone(), *l)))
        .collect();
    eprintln!(
        "branch markers: {} of {} ran",
        markers.len() - cold.len(),
        markers.len()
    );
    for (f, l, ctx) in &cold {
        eprintln!("  never ran: {f}:{l}  {ctx}");
    }
    for (f, l, _) in &markers {
        writeln!(
            tsv,
            "branch\t{f}:{l}\t{}",
            hits.get(&(f.clone(), *l)).unwrap_or(&0)
        )
        .unwrap();
    }
    let rules: Vec<((String, u32), usize)> = {
        let mut v: Vec<_> = crate::tiny::uop::pattern::rule_coverage()
            .into_iter()
            .map(|((f, l), n)| ((norm(f), l), n))
            .collect();
        v.sort();
        v
    };
    let mut per_file: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
    for ((f, l), n) in &rules {
        let e = per_file.entry(f.as_str()).or_default();
        e.0 += 1;
        e.1 += usize::from(*n > 0);
        writeln!(tsv, "rule\t{f}:{l}\t{n}").unwrap();
    }
    let fired = rules.iter().filter(|(_, n)| *n > 0).count();
    eprintln!(
        "rules of the matchers built: {fired} of {} rewrote at least once; by file (fired/written):",
        rules.len()
    );
    for (f, (all, fired)) in per_file {
        eprintln!("  {fired:4}/{all:<4} {f}");
    }
    std::fs::write(out, tsv).unwrap();
    eprintln!("coverage written to {}", out.display());
}

/// The kernels a reference serving run built (`census_capture.py`, replayed by `census_replay.py`):
/// what blocks each, ranked by how many kernels it blocks. Run with `CENSUS_ORACLE=prefix.jsonl`;
/// `prefix.json` holds the sources.
#[test]
#[ignore = "needs CENSUS_ORACLE, a replayed census"]
fn census() {
    let Some(path) = crate::tiny::oracle_env("CENSUS_ORACLE") else {
        return;
    };
    let src_path = std::path::Path::new(&path).with_extension("json");
    let sources: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&src_path).expect("the census sources"))
            .unwrap();
    let out = run_dump(&path, &sources, false);
    eprintln!(
        "the Rust pipeline alone took {:.1} s over {} kernels",
        out.rust_secs, out.checked
    );
    if out.timed > 0 {
        eprintln!(
            "on the {} kernels the replay timed: Rust {:.1} s, tinygrad {:.1} s (Rust's run follows the staged run, so its UOps are interned already)",
            out.timed, out.timed_rust_secs, out.timed_py_secs
        );
    }
    report_coverage(&std::path::Path::new(&path).with_extension("coverage.tsv"));
    let mut ranked: Vec<(&String, &Vec<String>)> = out.issues.iter().collect();
    ranked.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));
    eprintln!("\nissues by kernels hit:");
    for (what, ks) in ranked {
        eprintln!(
            "{:5}  {what}  [{}{}]",
            ks.len(),
            ks.iter().take(4).cloned().collect::<Vec<_>>().join(" "),
            if ks.len() > 4 { " ..." } else { "" }
        );
    }
    assert!(out.node_bad == 0, "the dump does not load faithfully");
    assert!(
        out.bad == 0 && out.clean == out.checked,
        "{} of {} checked kernels have issues",
        out.checked - out.clean,
        out.checked
    );
}

/// Each CPU kernel of a census run, run as tinygrad ran it (`EXEC_ORACLE=<run>/exec-cpu.jsonl` from `exec_dump.py`,
/// beside the run's `oracle-cpu.jsonl` and `.json`). The Rust pipeline builds the program with the renderer's real
/// compiler, `get_runtime` loads it with the programs it links, and it runs once on the scenario's buffers, mapped at
/// the same fixed addresses as in tinygrad. Every buffer must start as tinygrad's did and then hash as tinygrad's did;
/// the programs each entry reaches through its links, recursively, must be tinygrad's objects. Reported: how many
/// buffers each program changed (a program that changes none passes vacuously), and how many of the programs only
/// ever called by others ran inside an entry program.
#[cfg(any(feature = "rocm", feature = "clang"))]
#[test]
#[ignore = "needs EXEC_ORACLE, a census run's exec_dump.py output"]
fn cpu_kernels_run_as_tinygrad() {
    use super::super::renderer::{Renderer, TinyELF};
    use super::super::runtime::ops_cpu::{CPUDevice, get_runtime};
    use super::super::runtime::support::elf_tests::{sha3_256, shake_128};
    use std::io::BufRead;
    const PAGE: usize = 4096;
    let Some(path) = crate::tiny::oracle_env("EXEC_ORACLE") else {
        return;
    };
    let dir = std::path::Path::new(&path).parent().unwrap();
    let sources: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("oracle-cpu.json")).unwrap())
            .unwrap();
    let (_, roots, _) = load(dir.join("oracle-cpu.jsonl").to_str().unwrap());
    let stages: HashMap<String, Vec<(String, UOp)>> = kernel_stages(&roots).into_iter().collect();
    let dev = CPUDevice::new("CPU");
    let mut renderers: HashMap<String, Renderer> = HashMap::new();
    let (mut ran, mut nested, mut skipped, mut bad) = (0usize, 0usize, vec![], vec![]);
    let mut by_name: std::collections::BTreeMap<String, usize> = Default::default();
    // (buffers, changed) over the entry programs, and those that changed none
    let (mut n_bufs, mut n_changed, mut unchanged) = (0usize, 0usize, vec![]);
    // the objects of the nested programs, and of the programs the entries reached
    let (mut nested_objs, mut reached_objs) = (
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    );
    fn reached(prg: &UOp, out: &mut std::collections::BTreeSet<(String, String)>) {
        for c in prg.src()[1].src() {
            if c.op() == Ops::CALL && c.src()[0].op() == Ops::PROGRAM {
                let b = &c.src()[0];
                out.insert((
                    b.src()[0].arg().as_kernel().function_name(),
                    sha3_256(&TinyELF::from_program(b).lib),
                ));
                reached(b, out);
            }
        }
    }
    let sv = |s: &Sint| match s {
        Sint::Int(i) => serde_json::json!(*i as i64),
        Sint::UOp(u) => serde_json::json!(u.render(true)),
    };
    for line in std::io::BufReader::new(std::fs::File::open(&path).unwrap()).lines() {
        let rec: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let kernel = rec["kernel"].as_str().unwrap().to_string();
        let what = format!(
            "{} {} {}",
            rec["run"].as_str().unwrap(),
            kernel,
            rec["name"].as_str().unwrap_or("?")
        );
        if rec.get("source_sha").is_none() {
            skipped.push(format!(
                "{what}: tinygrad could not build it: {}",
                rec["error"]
            ));
            continue;
        }
        let info = &sources[&kernel];
        let rname = info["renderer"].as_str().unwrap().to_string();
        let target = info["target"]
            .as_str()
            .or(info["program"]["target"].as_str())
            .map(Target::parse)
            .unwrap();
        let ren = renderers
            .entry(format!("{rname} {}", target))
            .or_insert_with(|| match rname.as_str() {
                "ClangRenderer" => clang_renderer(target.clone()),
                "CPULLVMRenderer" => {
                    super::super::renderer::llvmir::cpu_llvm_renderer(target.clone())
                }
                r => panic!("{r} is not a CPU renderer"),
            });
        let ks = &stages[&kernel];
        let ast = ks.iter().find(|(s, _)| s == "00-ast").unwrap().1.clone();
        let want: Vec<(String, UOp)> = ks
            .iter()
            .filter(|(s, _)| s != "00-ast" && s != "99-linear")
            .map(|(s, u)| (s.split_once('-').unwrap().1.to_string(), u.clone()))
            .collect();
        let start = want
            .iter()
            .rposition(|(s, _)| s == "lower calls")
            .unwrap_or(0);
        set_beam_cache(&ast, &want[start..]);
        let prg = super::do_to_program(&ast, ren, &mut super::Run);
        let mut fail = |m: String| bad.push(format!("{what}: {m}"));
        let src = prg
            .src()
            .iter()
            .find(|u| u.op() == Ops::SOURCE)
            .unwrap()
            .arg()
            .as_str()
            .to_string();
        if sha3_256(src.as_bytes()) != rec["source_sha"] {
            fail("the source differs".into());
            continue;
        }
        let elf = TinyELF::from_program(&prg);
        if sha3_256(&elf.lib) != rec["lib_sha"] {
            fail("the compiled object differs".into());
        }
        let sig: Vec<serde_json::Value> = elf
            .signature
            .iter()
            .map(|e| {
                let shape = e
                    .shape
                    .as_ref()
                    .map(|sh| sh.iter().map(sv).collect::<Vec<_>>());
                serde_json::json!([
                    e.name.as_deref(),
                    format!("{:?}", e.addrspace).to_uppercase(),
                    e.dtype.to_string(),
                    shape
                ])
            })
            .collect();
        if serde_json::Value::from(sig.clone()) != rec["signature"] {
            fail(format!(
                "the signature differs: rust {} tinygrad {}",
                serde_json::Value::from(sig),
                rec["signature"]
            ));
        }
        let mut links: Vec<String> = prg.src()[1]
            .src()
            .iter()
            .filter(|c| c.op() == Ops::CALL && c.src()[0].op() == Ops::PROGRAM)
            .map(|c| c.src()[0].src()[0].arg().as_kernel().function_name())
            .collect();
        links.sort();
        if serde_json::json!(links) != rec["links"] {
            fail(format!(
                "the links differ: rust {links:?} tinygrad {}",
                rec["links"]
            ));
        }
        // a nested program runs only through the programs that link it
        if rec["entry"] == false {
            nested += 1;
            nested_objs.insert(sha3_256(&elf.lib));
            continue;
        }
        let mut objs = std::collections::BTreeSet::new();
        reached(&prg, &mut objs);
        if serde_json::json!(objs.iter().map(|(n, h)| [n, h]).collect::<Vec<_>>()) != rec["reached"]
        {
            fail(format!(
                "the programs it reaches differ: rust {objs:?} tinygrad {}",
                rec["reached"]
            ));
        }
        if rec.get("hashes").is_none() {
            skipped.push(format!(
                "{what}: tinygrad's run failed: {}",
                rec.get("error").or(rec.get("crash")).unwrap()
            ));
            continue;
        }
        // the scenario's buffers, at tinygrad's addresses
        let (base, slot) = (rec["base"].as_u64().unwrap(), rec["slot"].as_u64().unwrap());
        let bufs = rec["buffers"].as_array().unwrap();
        let mut addrs: Vec<u64> = vec![];
        for (j, b) in bufs.iter().enumerate() {
            let n = b["nbytes"].as_u64().unwrap() as usize;
            let at = base + j as u64 * slot;
            // SAFETY: a fresh private mapping at an address nothing else uses (FIXED_NOREPLACE refuses otherwise)
            let p = unsafe {
                libc::mmap(
                    at as *mut libc::c_void,
                    n.max(PAGE),
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE
                        | libc::MAP_ANONYMOUS
                        | libc::MAP_NORESERVE
                        | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            assert_eq!(
                p as u64,
                at,
                "mmap at {at:#x}: {}",
                std::io::Error::last_os_error()
            );
            // SAFETY: [at, at + n) is the mapping just made
            let mem = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, n) };
            for op in b["fill"].as_array().unwrap() {
                match op[0].as_str().unwrap() {
                    "shake" => {
                        mem.copy_from_slice(&shake_128(op[1].as_str().unwrap().as_bytes(), n))
                    }
                    "byte" => {
                        mem[..op[2].as_u64().unwrap() as usize].fill(op[1].as_u64().unwrap() as u8)
                    }
                    "u64" => {
                        let k = op[1].as_u64().unwrap() as usize * 8;
                        mem[k..k + 8].copy_from_slice(&op[2].as_u64().unwrap().to_le_bytes());
                    }
                    o => panic!("unknown fill {o}"),
                }
            }
            if sha3_256(mem) != rec["before"][j] {
                fail(format!(
                    "buffer {j} ({n} bytes) starts differently from tinygrad's"
                ));
            }
            addrs.push(at);
        }
        let args: Vec<i128> = rec["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| match a.get("buf") {
                Some(j) => addrs[j.as_u64().unwrap() as usize] as i128,
                None => a["value"]
                    .as_i64()
                    .map(i128::from)
                    .or(a["value"].as_u64().map(i128::from))
                    .unwrap(),
            })
            .collect();
        let rt = get_runtime(&dev, &prg, false);
        // SAFETY: every buffer argument is one of the scenario's mappings, sized as the signature says
        unsafe { rt.call(&args, [1, 1, 1], [1, 1, 1], true) };
        ran += 1;
        reached_objs.extend(objs.into_iter().map(|(_, h)| h));
        *by_name
            .entry(rec["name"].as_str().unwrap().to_string())
            .or_default() += 1;
        let mut changed = 0;
        for (j, b) in bufs.iter().enumerate() {
            let n = b["nbytes"].as_u64().unwrap() as usize;
            // SAFETY: as above
            let mem = unsafe { std::slice::from_raw_parts(addrs[j] as *const u8, n) };
            let after = sha3_256(mem);
            changed += (after != rec["before"][j]) as usize;
            if after != rec["hashes"][j] {
                fail(format!("buffer {j} ({n} bytes) differs after the run"));
            }
            // SAFETY: the mapping is the test's and the program is done with it
            unsafe { libc::munmap(addrs[j] as *mut libc::c_void, n.max(PAGE)) };
        }
        n_bufs += bufs.len();
        n_changed += changed;
        if changed == 0 {
            unchanged.push(what.clone());
        }
    }
    eprintln!("ran {ran} entry programs: {by_name:?}");
    eprintln!(
        "they changed {n_changed} of their {n_bufs} buffers; {} changed none: {unchanged:?}",
        unchanged.len()
    );
    eprintln!(
        "checked {nested} nested programs without running them; {} of their {} objects ran inside an entry program",
        nested_objs.intersection(&reached_objs).count(),
        nested_objs.len()
    );
    eprintln!("{} not run (tinygrad's own run failed):", skipped.len());
    for s in skipped.iter().take(20) {
        eprintln!("  {s}");
    }
    for b in bad.iter().take(30) {
        eprintln!("DIFF {b}");
    }
    assert!(bad.is_empty(), "{} differences", bad.len());
}
