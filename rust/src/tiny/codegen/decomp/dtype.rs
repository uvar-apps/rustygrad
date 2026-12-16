//! Port of `tinygrad/codegen/decomp/dtype.py` at `cdabdcba`: emulating the dtypes a renderer lacks.
//!
//! The detection and `do_dtype_decomps` are ported. The long-as-two-ints (`pm_long_decomp`) and
//! float-as-float (`pm_float_decomp`) rewrites panic until ported: HIP on gfx1151 emulates only fp8.

use super::super::super::dtype::{DType, dtypes};
use super::super::super::renderer::Renderer;
use super::super::super::uop::ops::UOp;
use super::super::super::uop::pattern::{PatternMatcher, UPat, rule};
use super::super::super::uop::{Ops, group};

/// `DTypeDecompCtx`
pub struct DTypeDecompCtx {
    pub renderer: Renderer,
    pub dtypes: Vec<DType>,
}

impl DTypeDecompCtx {
    pub fn new(renderer: Renderer) -> Self {
        DTypeDecompCtx {
            renderer,
            dtypes: vec![],
        }
    }
}

fn do_dtype_decomps(sink: &UOp, ctx: &mut DTypeDecompCtx) -> UOp {
    // EMULATED_DTYPES is empty by default; the setting itself is not ported
    let supported = ctx.renderer.supported_dtypes();
    let mut emulate: Vec<DType> = ctx
        .dtypes
        .iter()
        .copied()
        .filter(|dt| !supported.contains(dt))
        .collect();
    emulate.sort();
    if let Some(fr) = emulate.first() {
        let to = if *fr == DType::I64 {
            DType::I32
        } else {
            DType::F32
        };
        let which = if dtypes::FLOATS.contains(fr) {
            "pm_float_decomp"
        } else {
            "pm_long_decomp"
        };
        panic!("not ported yet: {which}, emulating {fr} as {to}");
    }
    ctx.dtypes.clear();
    sink.clone()
}

const DECOMP_DTYPES: [DType; 8] = [
    DType::Fp8E4M3,
    DType::Fp8E5M2,
    DType::Fp8E4M3Fnuz,
    DType::Fp8E5M2Fnuz,
    DType::BF16,
    DType::F16,
    DType::I64,
    DType::U64,
];

thread_local! {
    static PM_DTYPE_DECOMPS: PatternMatcher = PatternMatcher::new(vec![
        // detect dtypes to decompose
        rule(UPat::opset(group::ALL).dtypes(&DECOMP_DTYPES).named("x"), |m, ctx| {
            let ctx = ctx.downcast_mut::<DTypeDecompCtx>().expect("a DTypeDecompCtx");
            let dt = m["x"].dtype();
            let dt = if dt == DType::U64 { DType::I64 } else { dt };
            if !ctx.dtypes.contains(&dt) {
                ctx.dtypes.push(dt);
            }
            None::<UOp>
        }),
        // do the rewrites
        rule(UPat::new(Ops::SINK).named("sink"), |m, ctx| {
            do_dtype_decomps(&m["sink"], ctx.downcast_mut::<DTypeDecompCtx>().expect("a DTypeDecompCtx"))
        }),
    ]);
}

/// `pm_dtype_decomps` (ctx: a [`DTypeDecompCtx`])
pub fn pm_dtype_decomps() -> PatternMatcher {
    PM_DTYPE_DECOMPS.with(|p| p.clone())
}
