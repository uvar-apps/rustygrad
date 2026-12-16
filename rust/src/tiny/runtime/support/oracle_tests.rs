//! The compilers against tinygrad's: the same source gives the same bytes.

use std::collections::HashMap;
use std::io::BufRead;
use std::rc::Rc;

use super::super::super::helpers::Target;
use super::super::super::renderer::{Compiler, cstyle, llvmir};

pub(super) fn unhex(h: &str) -> Vec<u8> {
    (0..h.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
        .collect()
}

/// Every source in `COMPILE_ORACLE` (`census_compiled.py`: tinygrad's bytes for each census kernel, read back
/// from the server's disk cache) compiled by the renderer's own compiler, comgr for HIP, a `clang` subprocess
/// and libLLVM for the CPU. `COMPILE_LIMIT=N` takes the first N of each renderer.
#[test]
#[ignore = "needs COMPILE_ORACLE, tinygrad's compiled census sources"]
fn compile_matches_tinygrad() {
    let Some(path) = crate::tiny::oracle_env("COMPILE_ORACLE") else {
        return;
    };
    let limit: usize = std::env::var("COMPILE_LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let mut compilers: HashMap<(String, String), Rc<dyn Compiler>> = HashMap::new();
    let mut per: HashMap<String, (usize, usize, f64)> = HashMap::new();
    let mut bad: Vec<String> = vec![];
    for line in std::io::BufReader::new(std::fs::File::open(&path).unwrap()).lines() {
        let v: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let (rname, target) = (
            v["renderer"].as_str().unwrap().to_string(),
            v["target"].as_str().unwrap().to_string(),
        );
        let e = per.entry(rname.clone()).or_default();
        if e.0 >= limit {
            continue;
        }
        let compiler = compilers
            .entry((rname.clone(), target.clone()))
            .or_insert_with(|| {
                let t = Target::parse(&target);
                let ren = match rname.as_str() {
                    "HIPRenderer" => cstyle::hip_renderer(t),
                    "ClangRenderer" => cstyle::clang_renderer(t),
                    "CPULLVMRenderer" => llvmir::cpu_llvm_renderer(t),
                    r => panic!("no renderer {r}"),
                };
                ren.compiler.expect("a compiler")
            })
            .clone();
        let want = unhex(v["hex"].as_str().unwrap());
        let t0 = std::time::Instant::now();
        let got = compiler.compile(v["source"].as_str().unwrap());
        e.2 += t0.elapsed().as_secs_f64();
        e.0 += 1;
        let what = format!(
            "{} {} {} ({})",
            v["run"].as_str().unwrap(),
            v["kernel"].as_str().unwrap(),
            v["kind"].as_str().unwrap(),
            rname
        );
        match got {
            Ok(b) if b == want => e.1 += 1,
            Ok(b) => {
                let first = b
                    .iter()
                    .zip(&want)
                    .position(|(x, y)| x != y)
                    .unwrap_or(b.len().min(want.len()));
                bad.push(format!(
                    "{what}: {} bytes vs tinygrad's {}, first difference at byte {first}",
                    b.len(),
                    want.len()
                ));
            }
            Err(err) => bad.push(format!("{what}: {err}")),
        }
    }
    let mut names: Vec<&String> = per.keys().collect();
    names.sort();
    for r in names {
        let (n, ok, secs) = per[r];
        eprintln!("{r}: {ok} of {n} sources compile to tinygrad's bytes ({secs:.1} s)");
    }
    for b in bad.iter().take(30) {
        eprintln!("{b}");
    }
    assert!(bad.is_empty(), "{} sources compile differently", bad.len());
}
