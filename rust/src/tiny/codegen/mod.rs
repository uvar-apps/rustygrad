//! Port of `tinygrad/codegen/` at `cdabdcba`.
//!
//! `codegen/__init__.py` is ported here: [`do_to_program`] and [`full_rewrite_to_sink`] run the
//! stages in tinygrad's order, each through a [`Stages`] runner, which the oracle tests use to run
//! every stage from tinygrad's input. Stages not yet ported panic with their name.

pub mod decomp;
pub mod gpudims;
pub mod indexing;
pub mod late;
pub mod multi;
pub mod opt;
pub mod passes;
pub mod prepare;
pub mod simplify;

#[cfg(test)]
pub(crate) mod oracle_tests;

use std::any::Any;
use std::collections::HashMap;
use std::rc::Rc;

use super::dtype::{AddrSpace, Const, DType};
use super::helpers::getenv_int;
use super::helpers::{round_up, to_function_name};
use super::mixin::dtype::DTypeMixin;
use super::renderer::{Estimates, Renderer};
use super::uop::Ops;
use super::uop::movement::mop_cleanup;
use super::uop::ops::{Arg, KernelInfo, ParamArg, ProgramInfo, Sint, UOp, shape_to_shape_arg};
use super::uop::pattern::{PatternMatcher, Rewrite, UPat, graph_rewrite, rule};
use super::uop::symbolic::{
    pm_move_where_on_load, pm_remove_invalid, sym, symbolic, symbolic_simple,
};
use super::uop::weak::{pm_cast_const, pm_commit_weak, pm_lower_weak};

/// Runs the named stages of `do_to_program` in order. A stage gets its input sink and the function
/// that computes its output; the oracle tests run each stage from tinygrad's input instead.
pub trait Stages {
    fn stage(&mut self, name: &str, input: UOp, f: &mut dyn FnMut(&UOp) -> UOp) -> UOp;
}

/// Runs every stage as it is.
pub struct Run;

impl Stages for Run {
    fn stage(&mut self, _: &str, input: UOp, f: &mut dyn FnMut(&UOp) -> UOp) -> UOp {
        f(&input)
    }
}

/// `LowerCallsCtx`: the renderer, and per call name the distinct bodies lowered under it, in order.
pub struct LowerCallsCtx {
    pub renderer: Renderer,
    pub names: HashMap<String, Vec<UOp>>,
}

/// `lower_call(ctx, call, b)`: a called SINK or PROGRAM becomes a compiled PROGRAM of its own, named
/// after the call (`_1`, `_2` for other bodies under the same name).
fn lower_call(ctx: &mut LowerCallsCtx, call: &UOp, b: &UOp) -> Option<UOp> {
    if b.op() == Ops::PROGRAM && b.src().last().is_some_and(|s| s.op() == Ops::BINARY) {
        return None;
    }
    let name = to_function_name(
        call.arg()
            .as_call()
            .name
            .as_deref()
            .expect("TypeError: a CALL to lower needs a name"),
    );
    let bodies = ctx.names.entry(name.clone()).or_default();
    let i = bodies.iter().position(|x| x == b).unwrap_or_else(|| {
        bodies.push(b.clone());
        bodies.len() - 1
    });
    let ki = KernelInfo {
        name: if i > 0 { format!("{name}_{i}") } else { name }.into(),
        optimized: true,
        kernel: false,
        ..Default::default()
    };
    if ctx.renderer.inline_prefix.is_some() {
        panic!("not ported yet: lower_call inlining a CALL (a renderer with inline_prefix)");
    }
    let ki = Arg::Kernel(Rc::new(ki));
    let ast = if b.op() == Ops::PROGRAM {
        b.substitute(
            &HashMap::from([(b.src()[0].clone(), b.src()[0].with_arg(ki))]),
            None,
            false,
        )
    } else {
        b.with_arg(ki)
    };
    let mut src = vec![to_program(&ast, &ctx.renderer)];
    src.extend(call.src()[1..].iter().cloned());
    Some(call.with_src(src))
}

thread_local! {
    static PM_LOWER_CALLS: PatternMatcher = PatternMatcher::new(vec![rule(
        UPat::new(Ops::CALL).src(vec![UPat::ops(&[Ops::SINK, Ops::PROGRAM]).named("b")]).allow_any_len().named("call"),
        |m, ctx| lower_call(ctx.downcast_mut::<LowerCallsCtx>().expect("a LowerCallsCtx"), &m["call"], &m["b"]),
    )]);
    /// `to_program_cache`, keyed by the AST and the renderer's class and target. The config tinygrad
    /// also keys on (NOOPT, USE_TC and the rest) is not read per call yet.
    static TO_PROGRAM_CACHE: std::cell::RefCell<HashMap<(UOp, String), UOp>> = Default::default();
}

/// `to_program(ast, renderer)`: [`do_to_program`] through a per-thread cache.
pub fn to_program(ast: &UOp, ren: &Renderer) -> UOp {
    let key = (ast.clone(), format!("{} {}", ren.class_name(), ren.target));
    if let Some(p) = TO_PROGRAM_CACHE.with(|c| c.borrow().get(&key).cloned()) {
        return p;
    }
    let prg = do_to_program(ast, ren, &mut Run);
    TO_PROGRAM_CACHE.with(|c| c.borrow_mut().insert(key, prg.clone()));
    prg
}

/// `pm_lower_calls`
pub fn pm_lower_calls() -> PatternMatcher {
    PM_LOWER_CALLS.with(|p| p.clone())
}

/// `full_rewrite_to_sink(ast, ren, optimize)`
pub fn full_rewrite_to_sink(ast: &UOp, ren: &Renderer, optimize: bool, st: &mut dyn Stages) -> UOp {
    // SPEC's `type_verify(ast, spec_tensor)` is not ported yet (uop/spec.py)

    // resolve UNSHARDs (multi-device UNSHARDs are already resolved by the scheduler; this handles in-kernel shards, e.g. fragments)
    let mut sink = st.stage("multi_pm", ast.clone(), &mut |s| {
        graph_rewrite(s, &multi::multi_pm(), None, false, Some("multi_pm"))
    });

    // preprocess
    let pm = prepare::pm_mops().plus(&prepare::pm_expand_value_bitcast());
    sink = st.stage("early movement ops", sink, &mut |s| {
        graph_rewrite(s, &pm, None, true, Some("early movement ops"))
    });

    // first we optimize
    if optimize {
        // collapse loads reduce (indexing by a tensor)
        sink = st.stage("load collapse", sink, &mut |s| {
            graph_rewrite(
                s,
                &simplify::pm_load_collapse(),
                None,
                false,
                Some("load collapse"),
            )
        });

        // split ranges
        let pm = simplify::pm_split_ranges().plus(&simplify::pm_flatten_range());
        let mut ctx = simplify::MapCtx::new();
        sink = st.stage("split ranges", sink, &mut |s| {
            graph_rewrite(s, &pm, Some(&mut ctx), false, Some("split ranges"))
        });

        // symbolic (NOTE: this is a requirement for pm_simplify_ranges to be correct)
        let pm = sym().plus(&simplify::pm_flatten_range());
        sink = st.stage("initial symbolic", sink, &mut |s| {
            graph_rewrite(s, &pm, None, false, Some("initial symbolic"))
        });

        // optimize (schedule) the AST
        let pm = simplify::pm_flatten_range().plus(&simplify::pm_simplify_ranges());
        let mut ctx = simplify::MapCtx::new();
        sink = st.stage("simplify ranges", sink, &mut |s| {
            graph_rewrite(s, &pm, Some(&mut ctx), false, Some("simplify ranges"))
        });

        // do postrange optimization, BEAM or hand_coded_optimizations
        sink = st.stage("apply_opts", sink, &mut |s| {
            opt::postrange::apply_opts(s, ren, ast.arg().as_kernel().beam)
        });
    }

    // ** expander (expand_rewrite) **
    // reduce_unparented: a REDUCE whose src folded to a CONST (e.g. x*0) has no parented ranges, collapse it before the expander
    let pm = sym()
        .plus(&pm_move_where_on_load())
        .plus(&simplify::pm_flatten_range())
        .plus(&simplify::pm_reduce_unparented());
    sink = st.stage("postopt symbolic", sink, &mut |s| {
        graph_rewrite(s, &pm, None, false, Some("postopt symbolic"))
    });

    // expand
    sink = st.stage("expander", sink, &mut |s| {
        let mut ctx = passes::build_range_map(s);
        graph_rewrite(
            s,
            &passes::expander(),
            Some(&mut ctx),
            false,
            Some("expander"),
        )
    });

    // the slot counter "remove reduces" starts and "add local buffers" continues
    let mut slots = passes::Slots(0);

    // remove reduce
    let pm = mop_cleanup().plus(&passes::pm_reduce_local());
    sink = st.stage("remove reduces", sink, &mut |s| {
        let start = s
            .toposort()
            .iter()
            .filter(|u| matches!(u.op(), Ops::ALLOC | Ops::BUFFER))
            .map(|u| u.arg().as_param().slot + 1)
            .max();
        slots = passes::Slots(start.unwrap_or(0));
        graph_rewrite(s, &pm, Some(&mut slots), false, Some("remove reduces"))
    });

    // add locals
    let pm = passes::pm_add_local_buffers();
    sink = st.stage("add local buffers", sink, &mut |s| {
        graph_rewrite(s, &pm, Some(&mut slots), false, Some("add local buffers"))
    });

    // group GPU dimensions early so their index arithmetic goes through normal lowering
    let mut r = ren.clone();
    sink = st.stage("group gpudims", sink, &mut |s| {
        Rewrite::new(&gpudims::pm_group_gpudims())
            .walk()
            .name("group gpudims")
            .run(s, &mut r)
    });

    // **** optimizations are done, now we lower to actual code ****

    let pm = symbolic_simple()
        .plus(&passes::pm_expand_broadcast())
        .plus(&passes::pm_add_loads());
    sink = st.stage("*** expand broadcast / add loads", sink, &mut |s| {
        graph_rewrite(
            s,
            &pm,
            None,
            false,
            Some("*** expand broadcast / add loads"),
        )
    });

    // devectorize
    let pm = symbolic_simple()
        .plus(&passes::devectorizer2())
        .plus(&late::coalesce::indexing_simplify());
    sink = st.stage("devectorize2", sink, &mut |s| {
        graph_rewrite(s, &pm, None, false, Some("devectorize2"))
    });

    // some coalescing misses without this
    sink = st.stage("early symbolic", sink, &mut |s| {
        graph_rewrite(s, &sym(), None, false, Some("early symbolic"))
    });

    // do memory coalescing (late)
    sink = st.stage("memory_coalescing", sink, &mut |s| {
        late::coalesce::memory_coalescing(s, ren)
    });
    // an image is read_only or write_only, so a PARAM that is both loaded and stored stays a buffer
    sink = st.stage("add images", sink, &mut |s| {
        let topo = s.toposort();
        let bufs_of = |op: Ops| -> std::collections::HashSet<UOp> {
            topo.iter()
                .filter(|u| u.op() == op)
                .map(|u| u.src()[0].buf_uop())
                .collect()
        };
        let (loaded, stored) = (bufs_of(Ops::LOAD), bufs_of(Ops::STORE));
        let mut ctx = late::coalesce::AddImageCtx {
            shapes: Default::default(),
            ren: ren.clone(),
            read_write: loaded.intersection(&stored).cloned().collect(),
        };
        graph_rewrite(
            s,
            &late::coalesce::pm_simplify_add_image(),
            Some(&mut ctx),
            true,
            Some("add images"),
        )
    });

    // extra symbolic before decomp. crashes without this?
    // NOTE: also run indexing_simplify here, while the index is still weakint and (x+y)*c -> x*c+y*c applies
    // commit widths minted in this fixpoint before lowering inspects INDEX shapes
    let pm = sym()
        .plus(&late::coalesce::indexing_simplify())
        .plus(&pm_commit_weak());
    sink = st.stage("extra symbolic", sink, &mut |s| {
        graph_rewrite(s, &pm, None, false, Some("extra symbolic"))
    });

    // the boundary: required compute dtypes settle here; derivable const edges may stay bare
    // NOTE: we need indexing_simplify to remove the cast to long using the Invalid
    // NOTE: symbolic must NOT be composed here -- pm_data_invalid pushes the weak result CAST into a gated WHERE, remaking the weak node, and it cycles
    let pm = pm_lower_weak().plus(&late::coalesce::indexing_simplify());
    sink = st.stage("lower all index dtypes", sink, &mut |s| {
        graph_rewrite(s, &pm, None, false, Some("lower all index dtypes"))
    });

    // final symbolic before decomp
    sink = st.stage("final symbolic", sink, &mut |s| {
        graph_rewrite(s, &symbolic(), None, false, Some("final symbolic"))
    });

    sink = st.stage("cast float alu operands", sink, &mut |s| {
        graph_rewrite(
            s,
            &passes::pm_cast_float_alu(),
            None,
            false,
            Some("cast float alu operands"),
        )
    });

    // **** decomps ****
    // floordiv+mod / dtype decomp (early)
    let supported_ops = ren.code_for_op.clone();
    let pm_decomp = symbolic_simple().plus(&decomp::op::get_simplifying_rewrite_patterns(
        &supported_ops,
    ));
    sink = st.stage("early decompositions", sink, &mut |s| {
        graph_rewrite(s, &pm_decomp, None, false, Some("early decompositions"))
    });

    // late decomps + move gates from unrenderable INVALID where
    let pm_decomp = pm_decomp
        .plus(&decomp::op::get_late_rewrite_patterns(
            &supported_ops,
            getenv_int("DISABLE_FAST_IDIV", 1) != 0,
        ))
        .plus(&decomp::transcendental::get_transcendental_patterns(
            &supported_ops,
            getenv_int("TRANSCENDENTAL", 1) >= 2,
        ));
    sink = st.stage("late decompositions", sink, &mut |s| {
        let mut ctx = ren.clone();
        graph_rewrite(
            s,
            &pm_decomp,
            Some(&mut ctx),
            false,
            Some("late decompositions"),
        )
    });
    // Transcendental decompositions can introduce unsupported dtypes, e.g. uint64 in Payne-Hanek reduction.
    let pm = decomp::dtype::pm_dtype_decomps().plus(&pm_commit_weak());
    sink = st.stage("decomp dtypes", sink, &mut |s| {
        let mut ctx = decomp::dtype::DTypeDecompCtx::new(ren.clone());
        graph_rewrite(s, &pm, Some(&mut ctx), false, Some("decomp dtypes"))
    });
    let pm = late::gater::pm_move_gates_from_index();
    sink = st.stage("move gates from index", sink, &mut |s| {
        graph_rewrite(s, &pm, None, false, Some("move gates from index"))
    });

    // final rules for the renderer (without sym)
    let extra_matcher = ren
        .extra_matcher
        .clone()
        .unwrap_or_else(|| PatternMatcher::new(vec![]));
    let pm_final_rewrite = pm_commit_weak()
        .plus(&pm_decomp)
        .plus(&extra_matcher)
        .plus(&late::linearizer::pm_split_ends());
    let pm = pm_final_rewrite.plus(&pm_remove_invalid());
    sink = st.stage("final rewrite", sink, &mut |s| {
        let mut ctx = ren.clone();
        graph_rewrite(s, &pm, Some(&mut ctx), false, Some("final rewrite"))
    });

    // commit every const still bare so no renderer reads one
    let pm = pm_cast_const();
    sink = st.stage("cast consts", sink, &mut |s| {
        Rewrite::new(&pm).walk().name("cast consts").run(s, &mut ())
    });

    // add implicit barriers (stores/loads through LOCAL memory ordered by AFTER or across loop iterations need workgroup barriers)
    let pm = passes::pm_implicit_barriers();
    sink = st.stage("add implicit barriers", sink, &mut |s| {
        graph_rewrite(s, &pm, None, false, Some("add implicit barriers"))
    });

    // hardware ranges are no longer loops; preserve their already lowered bounds
    let pm = gpudims::pm_range_to_special();
    sink = st.stage("range to special", sink, &mut |s| {
        graph_rewrite(s, &pm, None, false, Some("range to special"))
    });

    // this was the linearizer
    let pm = late::linearizer::pm_add_control_flow();
    sink = st.stage("add control flow", sink, &mut |s| {
        let mut ctx = late::linearizer::CFGContext::new(s);
        graph_rewrite(s, &pm, Some(&mut ctx), true, Some("add control flow"))
    });

    // put the variables in slots
    let pm = passes::pm_number_params();
    sink = st.stage("number variables", sink, &mut |s| {
        let num_params = s
            .toposort()
            .iter()
            .filter(|x| x.op() == Ops::PARAM && x.arg().as_param().slot != -1)
            .map(|x| x.arg().as_param().slot + 1)
            .max()
            .unwrap_or(0);
        let mut ctx = passes::NumberParams {
            num_params,
            names: vec![],
        };
        Rewrite::new(&pm)
            .walk()
            .name("number variables")
            .run(s, &mut ctx)
    });

    // SPEC's `type_verify(sink, spec_program)` is not ported yet (uop/spec.py)

    // return the rewritten sink
    sink
}

/// `pm_linearize_cleanups`: a gated STORE becomes IF-STORE-ENDIF, the only use of IF-ENDIF.
/// (A line rule returns the replacement and the lines that replace it.)
fn linearize_cleanup(u: &UOp) -> Option<(UOp, Vec<UOp>)> {
    // if statements are not allowed in the graph
    if matches!(u.op(), Ops::IF | Ops::ENDIF) {
        panic!("RuntimeError: if not allowed in graph");
    }
    if u.op() != Ops::STORE || u.src().len() != 3 || u.src()[2].dtype() != DType::Bool {
        return None;
    }
    let s0 = &u.src()[0];
    let idx = |x: &UOp| matches!(x.op(), Ops::INDEX | Ops::SHRINK);
    if !(idx(s0) || (s0.op() == Ops::CAST && idx(&s0.src()[0]))) {
        return None;
    }
    let gate = u.src()[2].clone();
    let st = u.with_src(u.src()[0..2].to_vec());
    let mif = UOp::new(Ops::IF, vec![gate, s0.clone()], Arg::None);
    let endif = UOp::new(Ops::ENDIF, vec![mif.clone()], Arg::None);
    Some((st.clone(), vec![mif, st, endif]))
}

/// A `line_rewrite` rule: the replacement of a line and the lines it expands to, or `None` to keep it.
pub type LineRule<'a> = dyn Fn(&UOp) -> Option<(UOp, Vec<UOp>)> + 'a;

/// `line_rewrite(lst, pm)`: like graph rewrite, but for lines. Requires `lst` be toposorted.
pub fn line_rewrite(lst: &[UOp], pm: &LineRule<'_>) -> Vec<UOp> {
    let mut newlst = vec![];
    let mut replaced: HashMap<UOp, UOp> = HashMap::new();
    for u in lst {
        let nu = u.with_src(
            u.src()
                .iter()
                .map(|x| replaced.get(x).cloned().unwrap_or_else(|| x.clone()))
                .collect(),
        );
        let (r, lines) = pm(&nu).unwrap_or_else(|| (nu.clone(), vec![nu.clone()]));
        replaced.insert(u.clone(), r);
        newlst.extend(lines);
    }
    newlst
}

/// `linearize_cleanups(lst)`
pub fn linearize_cleanups(lst: &[UOp]) -> Vec<UOp> {
    line_rewrite(lst, &linearize_cleanup)
}

fn ctx_renderer(ctx: &mut dyn Any) -> &Renderer {
    ctx.downcast_ref::<Renderer>().expect("a Renderer ctx")
}

/// `pm_to_program`: linearize, render and compile a PROGRAM.
pub fn pm_to_program() -> PatternMatcher {
    PatternMatcher::new(vec![
        // do_linearize
        rule(
            UPat::new(Ops::PROGRAM)
                .src(vec![UPat::new(Ops::SINK).named("sink")])
                .named("prg"),
            |m, _ctx| {
                let lst = linearize_cleanups(&late::linearizer::linearize(&m["sink"]));
                // isa renderers need to allocate registers: none is ported
                let prg = m["prg"].with_src(vec![lst.last().unwrap().clone()]);
                let mut src = prg.src().to_vec();
                src.push(UOp::new(Ops::LINEAR, lst, Arg::None));
                Some(prg.with_src(src))
            },
        ),
        // do_assemble: it returns None for a renderer without `asm`, and no ported renderer has one
        // (the ISA renderers are not ported)
        rule(
            UPat::new(Ops::PROGRAM)
                .src(vec![UPat::any_uop(), UPat::new(Ops::LINEAR).named("lin")])
                .named("prg"),
            |_, _| None::<UOp>,
        ),
        // do_render
        rule(
            UPat::new(Ops::PROGRAM)
                .src(vec![UPat::any_uop(), UPat::new(Ops::LINEAR).named("lin")])
                .named("prg"),
            |m, ctx| {
                let src = ctx_renderer(ctx).render(m["lin"].src());
                let prg = &m["prg"];
                let mut s = prg.src().to_vec();
                s.push(UOp::new(Ops::SOURCE, vec![], Arg::str(&src)));
                Some(prg.with_src(s))
            },
        ),
        // do_compile
        rule(
            UPat::new(Ops::PROGRAM)
                .src(vec![
                    UPat::any_uop(),
                    UPat::new(Ops::LINEAR),
                    UPat::new(Ops::SOURCE).named("source"),
                ])
                .named("prg"),
            |m, ctx| {
                let ren = ctx_renderer(ctx);
                let compiler = ren.compiler.as_ref().unwrap_or_else(|| {
                    panic!(
                        "no compiler for {} in this build (features rocm or clang)",
                        ren.target
                    )
                });
                let lib = compiler
                    .compile_cached(m["source"].arg().as_str())
                    .unwrap_or_else(|e| panic!("{e}"));
                let prg = &m["prg"];
                let mut s = prg.src().to_vec();
                s.push(UOp::new(Ops::BINARY, vec![], Arg::Bytes(lib.into())));
                Some(prg.with_src(s))
            },
        ),
    ])
}

/// `TinyELF.iter_sig(signature)`: each argument's byte offset and dtype in the packed block. A buffer
/// is passed by its address.
pub fn iter_sig(params: &[UOp]) -> Vec<(i128, DType)> {
    let mut offset = 0;
    params
        .iter()
        .map(|p| {
            let dt = if p.addrspace() != Some(AddrSpace::Alu) {
                DType::U64
            } else {
                p.dtype()
            };
            offset = round_up(offset, dt.itemsize() as i128);
            let at = offset;
            offset += dt.itemsize() as i128;
            (at, dt)
        })
        .collect()
}

/// `pack_args(sink, params)`: the kernel takes one byte buffer of its arguments, read at their offsets.
pub fn pack_args(sink: &UOp, params: &[UOp]) -> UOp {
    let sig = iter_sig(params);
    let mut pa = ParamArg::new(0, DType::U8);
    pa.name = Some("args".into());
    let args = UOp::new(
        Ops::PARAM,
        vec![shape_to_shape_arg(&[Sint::Int(params.len() as i128 * 8)])],
        pa.into(),
    );
    let loads: Vec<UOp> = sig
        .iter()
        .map(|(off, dt)| {
            args.bitcast(*dt)
                .index(&[UOp::cconst(
                    Const::Int(off / dt.itemsize() as i128),
                    DType::I32,
                )])
                .load(&[])
        })
        .collect();
    let reads: HashMap<UOp, UOp> = params
        .iter()
        .zip(loads)
        .map(|(p, v)| {
            let r = if p.addrspace() == Some(AddrSpace::Alu) {
                v
            } else {
                UOp::new(Ops::REFPARAM, vec![p.src()[0].clone(), v], p.arg().clone())
            };
            (p.clone(), r)
        })
        .collect();
    sink.substitute(&reads, Some("pack args"), false)
}

/// `do_to_program(ast, renderer)`: an AST into a PROGRAM with its source and binary.
pub fn do_to_program(ast: &UOp, ren: &Renderer, st: &mut dyn Stages) -> UOp {
    let mut ctx = LowerCallsCtx {
        renderer: ren.clone(),
        names: HashMap::new(),
    };
    let ast = st.stage("lower calls", ast.clone(), &mut |s| {
        Rewrite::new(&pm_lower_calls())
            .walk()
            .name("lower calls")
            .run(s, &mut ctx)
    });
    let prg = match ast.op() {
        Ops::PROGRAM => ast,
        Ops::SINK => {
            let ki: &KernelInfo = ast.arg().as_kernel();
            let mut full_sink = full_rewrite_to_sink(&ast, ren, !ki.optimized, st);
            let prog_info = ProgramInfo::from_sink(&full_sink, &ren.target);
            if full_sink.arg().as_kernel().estimates.is_none() {
                let est = Estimates::from_uops(&late::linearizer::linearize(&full_sink), true);
                let mut k = full_sink.arg().as_kernel().clone();
                k.estimates = Some(Arg::Obj(Rc::new(est)));
                full_sink = full_sink.with_arg(Arg::Kernel(Rc::new(k)));
            }
            if ren.packed_args && full_sink.arg().as_kernel().kernel {
                full_sink = pack_args(&full_sink, &prog_info.params);
            }
            // instruction selection: no ISARenderer is ported
            UOp::new(Ops::PROGRAM, vec![full_sink], Arg::Obj(Rc::new(prog_info)))
        }
        op => panic!("RuntimeError: can't call to_program on {op}"),
    };
    let prg = match prg.arg() {
        Arg::Obj(o) if o.as_any().is::<ProgramInfo>() => prg.clone(),
        _ => prg.with_arg(Arg::Obj(Rc::new(ProgramInfo::from_sink(
            &prg.src()[0],
            &ren.target,
        )))),
    };
    graph_rewrite(
        &prg,
        &pm_to_program(),
        Some(&mut ren.clone()),
        false,
        Some("linearize/render"),
    )
}
