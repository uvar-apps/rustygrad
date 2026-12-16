//! Port of `tinygrad/renderer/__init__.py` at `cdabdcba`: the renderer base and the kernel estimates.
//!
//! Python's `Renderer` subclasses set class attributes; here a [`Renderer`] holds that
//! configuration and its language ([`Lang`]) does the rendering. Not yet ported: `Compiler`
//! (the compile step is in the runtime port), `TinyELF`, `with_storage` and the tensor cores
//! (`renderer/tc.py`), which only `apply_opts` reads.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use super::dtype::{AddrSpace, Const, DType, dtypes};
use super::helpers::Target;
use super::mixin::elementwise::ElementwiseMixin;
use super::mixin::movement::MovementMixin;
use super::uop::ops::{Arg, ArgObj, Sint, UOp, sint_add, sint_mul, ssimplify};
use super::uop::pattern::PatternMatcher;
use super::uop::{Ops, group};

/// One argument of a program, as `TinyELF.signature` holds it: (name, addrspace, dtype, shape). An ALU argument is a
/// value, the rest are buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct SigEntry {
    pub name: Option<Rc<str>>,
    pub addrspace: AddrSpace,
    pub dtype: DType,
    pub shape: Option<super::uop::ops::Shape>,
}

/// `TinyELF`: what a device's runtime loads, a compiled program with its name, target and signature.
#[derive(Clone, Debug)]
pub struct TinyELF {
    pub lib: Rc<[u8]>,
    pub name: String,
    pub target: Target,
    /// one per arg in the kernel's order
    pub signature: Vec<SigEntry>,
    pub profile_key: Option<[u8; 32]>,
}

impl TinyELF {
    /// `TinyELF.from_program(prg)`
    pub fn from_program(prg: &UOp) -> TinyELF {
        let signature = prg
            .kernel_params()
            .iter()
            .map(|p| {
                let a = p.arg().as_param();
                SigEntry {
                    name: a.name.clone(),
                    addrspace: a.addrspace,
                    dtype: p.dtype(),
                    shape: p.shape_opt(),
                }
            })
            .collect();
        let lib = match prg.src()[3].arg() {
            Arg::Bytes(b) => b.clone(),
            a => panic!("a PROGRAM's fourth src holds its binary, not {}", a.repr()),
        };
        TinyELF {
            lib,
            name: prg.src()[0].arg().as_kernel().function_name(),
            target: prg
                .arg()
                .as_obj::<super::uop::ops::ProgramInfo>()
                .target
                .clone(),
            signature,
            profile_key: Some(prg.key()),
        }
    }

    /// `TinyELF.iter_sig(signature, offset)`: each argument's offset in the packed block and its dtype. A buffer
    /// is passed by its address.
    pub fn iter_sig(signature: &[SigEntry], offset: usize) -> Vec<(usize, DType)> {
        let mut offset = offset;
        signature
            .iter()
            .map(|e| {
                let dt = if e.addrspace != AddrSpace::Alu {
                    DType::U64
                } else {
                    e.dtype
                };
                offset = offset.div_ceil(dt.itemsize()) * dt.itemsize();
                let at = offset;
                offset += dt.itemsize();
                (at, dt)
            })
            .collect()
    }
}

/// `CompileError`
#[derive(Clone, Debug)]
pub struct CompileError(pub String);

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompileError: {}", self.0)
    }
}

/// `Compiler`: source to a binary.
pub trait Compiler {
    /// `cachekey`: the disk cache's table (`compile_hip_gfx1151`, ...), `None` when CCACHE is off.
    fn cachekey(&self) -> Option<&str>;
    /// `compile(src)`
    fn compile(&self, src: &str) -> Result<Vec<u8>, CompileError>;
    /// `compile_cached(src)`: tinygrad's disk cache (`diskcache_get`/`diskcache_put` in `cache.db`) is
    /// not ported yet, so this compiles every time. The bytes are the same.
    fn compile_cached(&self, src: &str) -> Result<Vec<u8>, CompileError> {
        self.compile(src)
    }
}

/// The compilers the renderers' `__init__`s construct. They load comgr or libLLVM at run time, so a build
/// without the `rocm` or `clang` feature has none.
pub mod compilers {
    use super::Compiler;
    use std::rc::Rc;

    /// `HIPCompiler(target.arch)`, for `HIPRenderer`
    pub fn hip(arch: &str) -> Option<Rc<dyn Compiler>> {
        #[cfg(any(feature = "rocm", feature = "clang"))]
        return Some(Rc::new(
            super::super::runtime::support::compiler_amd::HIPCompiler::new(arch),
        ));
        #[cfg(not(any(feature = "rocm", feature = "clang")))]
        return {
            let _ = arch;
            None
        };
    }

    /// `ClangCompiler(target.arch.split(","))`, for `ClangRenderer`
    pub fn clang(arch: &str) -> Option<Rc<dyn Compiler>> {
        #[cfg(any(feature = "rocm", feature = "clang"))]
        return Some(Rc::new(
            super::super::runtime::support::compiler_cpu::ClangCompiler::new(
                &arch.split(',').collect::<Vec<_>>(),
            ),
        ));
        #[cfg(not(any(feature = "rocm", feature = "clang")))]
        return {
            let _ = arch;
            None
        };
    }

    /// `CPULLVMCompiler(target.arch.split(","))`, for `CPULLVMRenderer`
    pub fn cpu_llvm(arch: &str) -> Option<Rc<dyn Compiler>> {
        #[cfg(any(feature = "rocm", feature = "clang"))]
        return Some(Rc::new(
            super::super::runtime::support::compiler_llvm::cpu_llvm_compiler(
                &arch.split(',').collect::<Vec<_>>(),
                None,
            ),
        ));
        #[cfg(not(any(feature = "rocm", feature = "clang")))]
        return {
            let _ = arch;
            None
        };
    }
}

/// tinygrad's base `Compiler`: "empty compiler is the default", the source's own bytes.
pub struct BaseCompiler;

impl Compiler for BaseCompiler {
    fn cachekey(&self) -> Option<&str> {
        None
    }
    fn compile(&self, src: &str) -> Result<Vec<u8>, CompileError> {
        Ok(src.as_bytes().to_vec())
    }
}

/// `Estimates`: the FLOPs, the bytes loaded and stored, and the distinct bytes of memory a kernel touches.
#[derive(Clone, Debug)]
pub struct Estimates {
    pub ops: Sint,
    pub lds: Sint,
    pub mem: Sint,
}

impl Default for Estimates {
    fn default() -> Self {
        Estimates {
            ops: Sint::Int(0),
            lds: Sint::Int(0),
            mem: Sint::Int(0),
        }
    }
}

impl ArgObj for Estimates {
    fn repr(&self) -> String {
        format!(
            "Estimates(ops={}, lds={}, mem={})",
            self.ops.repr(),
            self.lds.repr(),
            self.mem.repr()
        )
    }
    fn eq_obj(&self, o: &dyn ArgObj) -> bool {
        o.as_any()
            .downcast_ref::<Estimates>()
            .is_some_and(|o| o.ops == self.ops && o.lds == self.lds && o.mem == self.mem)
    }
    fn hash_obj(&self, h: &mut dyn Hasher) {
        let mut h = h;
        self.repr().hash(&mut h);
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn type_name(&self) -> &'static str {
        "Estimates"
    }
}

impl Estimates {
    /// `Estimates.from_uops(uops, ignore_indexing)`
    pub fn from_uops(uops: &[UOp], ignore_indexing: bool) -> Estimates {
        let mut flops = Sint::Int(0);
        let mut lds = Sint::Int(0);
        // insertion ordered, like the dict
        let mut mem: Vec<((UOp, Ops), Sint)> = vec![];
        let mut mults = Sint::Int(1);
        let mut mult_stack: Vec<Sint> = vec![];
        // ALUs used for indexing don't count as flops. the toposort stops at END/BACKEDGE so loop bodies still count
        let idxs: Vec<UOp> = if ignore_indexing {
            uops.iter()
                .filter(|u| matches!(u.op(), Ops::INDEX | Ops::SHRINK))
                .flat_map(|u| u.src()[1..].to_vec())
                .collect()
        } else {
            vec![]
        };
        let gate = |x: &UOp| !matches!(x.op(), Ops::END | Ops::BACKEDGE);
        let excluded: HashSet<UOp> = UOp::sink(idxs, Arg::None)
            .toposort_gated(Some(&gate), false)
            .into_iter()
            .collect();
        for u in uops {
            if matches!(u.op(), Ops::LOAD | Ops::STORE) {
                let mut buf = u.clone();
                while !buf.src().is_empty() && !group::DEFINES.contains(buf.op()) {
                    buf = buf.src()[0].clone();
                }
                if buf.op() == Ops::PARAM {
                    // u.src[0] is INDEX, cap at buffer size for re-reads (e.g. matmul)
                    let s0 = &u.src()[0];
                    let key = (buf.clone(), u.op());
                    let prev = mem
                        .iter()
                        .find(|(k, _)| *k == key)
                        .map(|(_, v)| v.clone())
                        .unwrap_or(Sint::Int(0));
                    let accessed = sint_add(
                        &prev,
                        &sint_mul(
                            &Sint::Int(s0.max_numel() * s0.dtype().itemsize() as i128),
                            &mults,
                        ),
                    );
                    let v = smin(&[
                        accessed,
                        Sint::Int(buf.max_numel() * buf.dtype().itemsize() as i128),
                    ]);
                    match mem.iter_mut().find(|(k, _)| *k == key) {
                        Some(e) => e.1 = v,
                        None => mem.push((key, v)),
                    }
                }
            }
            if u.op() == Ops::RANGE {
                mult_stack.push(mults.clone());
                // unbounded loop, unknown trip count
                if u.dtype() != DType::Void {
                    let bound = u.src()[0].without_after().simplify();
                    let b = if !bound.ranges().is_empty() {
                        Sint::Int(bound.vmax().as_int())
                    } else {
                        bound.ssimplify()
                    };
                    mults = sint_mul(&mults, &b);
                    // SPECIAL are already counted in mults
                    if let Sint::UOp(m) = &mults {
                        let subs: HashMap<UOp, UOp> = m
                            .toposort()
                            .into_iter()
                            .filter(|x| x.op() == Ops::SPECIAL)
                            .map(|x| (x.clone(), x.const_like(Const::Int(0))))
                            .collect();
                        mults = Sint::UOp(m.substitute(&subs, None, false));
                    }
                }
            } else if matches!(u.op(), Ops::END | Ops::BACKEDGE) {
                mults = mult_stack.pop().expect("an END without a RANGE");
            } else if u.op() == Ops::SPECIAL {
                // NOTE: we don't push to the mult_stack here, you can't end these
                mults = sint_mul(&mults, &u.src()[0].ssimplify());
            } else if u.op() == Ops::LOAD && u.src()[0].addrspace() != Some(AddrSpace::Reg) {
                lds = sint_add(
                    &lds,
                    &sint_mul(
                        &Sint::Int(u.max_numel() * u.dtype().itemsize() as i128),
                        &mults,
                    ),
                );
            } else if u.op() == Ops::STORE && u.src()[0].addrspace() != Some(AddrSpace::Reg) {
                lds = sint_add(
                    &lds,
                    &sint_mul(
                        &Sint::Int(u.max_numel() * u.src()[1].dtype().itemsize() as i128),
                        &mults,
                    ),
                );
            } else if group::ALU.contains(u.op()) && !excluded.contains(u) {
                let k = Sint::Int(if u.op() == Ops::MULACC { 2 } else { 1 });
                flops = sint_add(
                    &flops,
                    &sint_mul(&sint_mul(&mults, &k), &Sint::Int(u.max_numel())),
                );
            } else if u.op() == Ops::WMMA && !excluded.contains(u) {
                // 2 * prod(dims) // threads * mults
                let a = u.arg().as_tuple();
                let dims: i128 = a[0].as_tuple().iter().map(Arg::as_int).product();
                let threads = a[2].as_int();
                flops = sint_add(
                    &flops,
                    &sint_mul(&Sint::Int((2 * dims).div_euclid(threads)), &mults),
                );
            }
        }
        let mut total = Sint::Int(0);
        for (_, v) in &mem {
            total = sint_add(&total, v);
        }
        Estimates {
            ops: ssimplify(&flops),
            lds,
            mem: total,
        }
    }
}

/// `smin(*lst)`: the min of the ints, then `UOp.minimum` over the UOps and it, simplified.
pub fn smin(lst: &[Sint]) -> Sint {
    let uops: Vec<UOp> = lst
        .iter()
        .filter_map(|s| {
            if let Sint::UOp(u) = s {
                Some(u.clone())
            } else {
                None
            }
        })
        .collect();
    let nums: Vec<i128> = lst.iter().filter_map(Sint::as_int).collect();
    if uops.is_empty() {
        return Sint::Int(*nums.iter().min().expect("smin of nothing"));
    }
    let mut acc = uops[0].clone();
    for u in &uops[1..] {
        acc = acc.minimum(u.clone());
    }
    if let Some(n) = nums.iter().min() {
        acc = acc.minimum(Const::Int(*n));
    }
    ssimplify(&Sint::UOp(acc))
}

/// The language a renderer writes.
#[derive(Clone)]
pub enum Lang {
    /// `CStyleLanguage` and its subclasses ([`super::renderer::cstyle`]).
    CStyle(Rc<cstyle::CStyleLanguage>),
    /// `LLVMRenderer` and its subclasses ([`super::renderer::llvmir`]).
    Llvm(Rc<llvmir::LLVMLanguage>),
}

/// `Renderer`: the class attributes of a renderer subclass, and its language.
#[derive(Clone)]
pub struct Renderer {
    pub target: Target,
    pub suffix: &'static str,
    pub inline_prefix: Option<&'static str>,
    pub supports_float4: bool,
    pub has_local: bool,
    pub has_shared: bool,
    /// In (x, y, z) order, matching the `max_sizes` argument of `get_grouped_dims`.
    pub global_max: Option<Vec<i128>>,
    pub local_max: Option<Vec<i128>>,
    pub global_prod_max: Option<Vec<i128>>,
    pub shared_max: i128,
    pub extra_matcher: Option<PatternMatcher>,
    pub packed_args: bool,
    /// The keys of `code_for_op`: the ops the language renders directly.
    pub code_for_op: Vec<Ops>,
    /// `compiler`: source to binary (`runtime/support/compiler_*.rs`). `None` where this build has
    /// no compiler for the renderer (the dynamic-library compilers need the `rocm` or `clang` feature).
    pub compiler: Option<Rc<dyn Compiler>>,
    pub tensor_cores: Vec<tc::TensorCore>,
    pub lang: Lang,
}

impl Renderer {
    /// `supported_dtypes()`: the base `Renderer`'s, every dtype less double when long is emulated
    /// (EMULATED_DTYPES is empty by default; the setting itself is not ported), then the language's.
    pub fn supported_dtypes(&self) -> Vec<DType> {
        let all = dtypes::ALL.to_vec();
        match &self.lang {
            Lang::CStyle(l) => match l.dialect {
                // HIPRenderer: fp8 only where the arch has it
                cstyle::Dialect::Hip => {
                    let fp8 = cstyle::amd_fp8s(&self.target.arch);
                    all.into_iter()
                        .filter(|d| !dtypes::FP8S.contains(d) || fp8.contains(d))
                        .collect()
                }
                // ClangRenderer: bfloat16 only on x86 and arm, and no fp8
                cstyle::Dialect::Clang => {
                    let bf16 =
                        self.target.arch.starts_with("x86") || self.target.arch.starts_with("arm");
                    all.into_iter()
                        .filter(|d| (*d != DType::BF16 || bf16) && !dtypes::FP8S.contains(d))
                        .collect()
                }
            },
            // CPULLVMRenderer: bfloat16 only on x86 and arm, and no fp8
            Lang::Llvm(l) => match l.flavor {
                llvmir::Flavor::Cpu => {
                    let bf16 =
                        self.target.arch.starts_with("x86") || self.target.arch.starts_with("arm");
                    all.into_iter()
                        .filter(|d| (*d != DType::BF16 || bf16) && !dtypes::FP8S.contains(d))
                        .collect()
                }
            },
        }
    }
    pub fn render(&self, uops: &[UOp]) -> String {
        match &self.lang {
            Lang::CStyle(l) => l.render(self, uops),
            Lang::Llvm(l) => l.render(self, uops),
        }
    }
    /// `type(renderer).__name__`
    pub fn class_name(&self) -> &'static str {
        match &self.lang {
            Lang::CStyle(l) => match l.dialect {
                cstyle::Dialect::Hip => "HIPRenderer",
                cstyle::Dialect::Clang => "ClangRenderer",
            },
            Lang::Llvm(l) => match l.flavor {
                llvmir::Flavor::Cpu => "CPULLVMRenderer",
            },
        }
    }
}

pub mod cstyle;
pub mod llvmir;
pub mod tc;
