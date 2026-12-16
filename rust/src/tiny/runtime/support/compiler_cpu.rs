//! Port of `tinygrad/runtime/support/compiler_cpu.py`: `ClangCompiler`, C source to an ELF object through a
//! `clang` subprocess. `TCCCompiler` and `X86Compiler` are not ported.

use std::io::Write;
use std::process::{Command, Stdio};

use super::super::super::renderer::{CompileError, Compiler};

/// `ClangCompiler(arch, cachekey="compile_clang_obj")`, from the target's `<arch>,<cpu>[,<feats>...]`.
pub struct ClangCompiler {
    pub arch: String,
    pub args: Vec<String>,
    cachekey: String,
}

impl ClangCompiler {
    pub fn new(arch: &[&str]) -> ClangCompiler {
        ClangCompiler::with_cachekey(arch, "compile_clang_obj")
    }

    pub fn with_cachekey(arch: &[&str], cachekey: &str) -> ClangCompiler {
        assert!(
            arch.len() >= 2,
            "invalid arch string: {:?}, expected '<arch>,<cpu>,[<feats>]' (eg. 'x86_64,znver2')",
            arch.join(",")
        );
        let (a, cpu, feats) = (arch[0], arch[1], &arch[2..]);
        let args: Vec<String> = match a {
            "x86_64" => std::iter::once(format!("-march={cpu}"))
                .chain(feats.iter().map(|f| {
                    if let Some(rest) = f.strip_prefix('-') {
                        format!("-mno-{rest}")
                    } else {
                        format!("-m{f}")
                    }
                }))
                .collect(),
            // on arm march means "runs on this arch and superset" instead of "optimize for this arch". x86 march == arm mcpu
            // x18 is a reserved platform register. It is clobbered on context switch in macos and is used to store TEB pointer in windows on arm
            "arm64" => vec![
                "-ffixed-x18".into(),
                format!(
                    "-mcpu={}",
                    std::iter::once(cpu.to_string())
                        .chain(
                            feats
                                .iter()
                                .map(|f| if let Some(rest) = f.strip_prefix('-') {
                                    format!("no{rest}")
                                } else {
                                    f.to_string()
                                })
                        )
                        .collect::<Vec<_>>()
                        .join("+")
                ),
            ],
            "riscv64" => vec![format!(
                "-march={}",
                std::iter::once(if cpu == "native" {
                    "rv64g".to_string()
                } else {
                    cpu.to_string()
                })
                .chain(feats.iter().map(|f| f.to_string()))
                .collect::<Vec<_>>()
                .join("_")
            )],
            _ => panic!("RuntimeError: unsupported arch: {a:?}"),
        };
        ClangCompiler {
            arch: a.to_string(),
            args,
            cachekey: format!("{cachekey}_{}", arch.join("_")),
        }
    }
}

impl Compiler for ClangCompiler {
    fn cachekey(&self) -> Option<&str> {
        Some(&self.cachekey)
    }

    /// Compile C source to an ELF object file (before linking). `-fno-math-errno` is required for
    /// `__builtin_sqrt` to become an instruction instead of a function call.
    fn compile(&self, src: &str) -> Result<Vec<u8>, CompileError> {
        let cc = std::env::var("CC").unwrap_or_else(|_| "clang".into());
        let target = format!("--target={}-none-unknown-elf", self.arch);
        let mut child = Command::new(&cc)
            .args([
                "-c",
                "-x",
                "c",
                "-O2",
                "-fPIC",
                "-ffreestanding",
                "-fno-math-errno",
                "-nostdlib",
                "-fno-ident",
                &target,
            ])
            .args(&self.args)
            .args(["-", "-o", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("FileNotFoundError: {cc}: {e}"));
        let mut stdin = child.stdin.take().unwrap();
        let src = src.as_bytes().to_vec();
        // write from a thread: a large object on stdout must not block the source going in
        let writer = std::thread::spawn(move || stdin.write_all(&src));
        let out = child.wait_with_output().unwrap();
        writer.join().unwrap().unwrap();
        // subprocess.check_output raises CalledProcessError, which is not a CompileError
        if !out.status.success() {
            panic!("CalledProcessError: {cc} returned {}", out.status);
        }
        Ok(out.stdout)
    }
}
