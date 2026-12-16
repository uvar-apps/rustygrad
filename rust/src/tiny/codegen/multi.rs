//! Port of `tinygrad/codegen/multi.py` at `cdabdcba`: `multi_pm`, which resolves UNSHARDs.
//!
//! Only the inline-call rule is ported. Every other rule needs an UNSHARD, a COPY or an
//! ALLREDUCE, which single-device kernels do not have; those rules match as tinygrad's do and
//! fail loudly until the multi-device port.

use super::super::uop::ops::UOp;
use super::super::uop::pattern::{PatternMatcher, UPat, graph_rewrite, rule};
use super::super::uop::{OpSet, Ops, group};

/// `rewrite_into_function(call)`: the call body is a plain parametric program: multi rewrites it
/// like anything else, and all srcs (args and RETURNEDs) become their per-shard views
fn rewrite_into_function(call: &UOp) -> Option<UOp> {
    if !call.is_inline_call() {
        return None;
    }
    let new_body = graph_rewrite(&call.body(), &multi_pm(), None, false, Some("subcall"));
    assert!(new_body.op() == Ops::SINK);
    let mut src = vec![new_body];
    src.extend(call.src()[1..].iter().map(|a| {
        if a.op() == Ops::UNSHARD {
            a.src()[0].clone()
        } else {
            a.clone()
        }
    }));
    Some(call.with_src(src))
}

fn unported(
    what: &'static str,
) -> impl Fn(&super::super::uop::pattern::Captures, &mut dyn std::any::Any) -> Option<UOp> {
    move |_, _| panic!("not ported yet: multi.py {what}")
}

thread_local! {
    static MULTI_PM: PatternMatcher = {
        let unshard = || OpSet::of(&[Ops::UNSHARD]);
        let m = || UPat::new(Ops::UNSHARD).named("multi");
        PatternMatcher::new(vec![
            rule(UPat::opset(group::ALU).named("root").early_reject(unshard()), unported("alu_multi")),
            rule(UPat::new(Ops::REDUCE).src(vec![m()]).named("root"), unported("reduce_multi")),
            rule(UPat::new(Ops::RESHAPE).src(vec![m(), UPat::any_uop()]).named("root"), unported("reshape_multi")),
            rule(UPat::new(Ops::EXPAND).src(vec![m(), UPat::any_uop()]).named("root"), unported("passthrough_multi")),
            rule(UPat::new(Ops::PAD).src(vec![m(), UPat::any_uop(), UPat::any_uop()]).named("root"), unported("pad_multi")),
            rule(UPat::new(Ops::SHRINK).src(vec![m(), UPat::any_uop(), UPat::any_uop()]).named("root"), unported("shrink_multi")),
            rule(UPat::new(Ops::PERMUTE).src(vec![m(), UPat::any_uop()]).named("root"), unported("passthrough_multi")),
            rule(UPat::new(Ops::STACK).named("root").early_reject(unshard()), unported("stack_multi")),
            rule(UPat::new(Ops::INDEX).src(vec![m()]).named("root").allow_any_len(), unported("index_multi")),
            rule(
                UPat::new(Ops::AFTER).src(vec![
                    UPat::new(Ops::UNSHARD),
                    UPat::new(Ops::STORE).src(vec![UPat::new(Ops::UNSHARD).named("dest"), UPat::new(Ops::UNSHARD).named("src")]),
                ]),
                unported("store_after_multi"),
            ),
            rule(UPat::new(Ops::COPY).src(vec![m()]).allow_any_len().named("copy"), unported("copy_multi")),
            rule(UPat::new(Ops::ALLREDUCE).src(vec![m()]).named("red"), unported("allreduce of an UNSHARD")),
            rule(UPat::new(Ops::CALL).named("call"), |m, _| rewrite_into_function(&m["call"])),
            rule(UPat::new(Ops::AFTER).src(vec![m()]).named("root").allow_any_len(), unported("passthrough_multi")),
            rule(
                UPat::new(Ops::CALL).dtype(super::super::dtype::DType::Void).named("root").early_reject(unshard()),
                unported("strip UNSHARD from a CALL"),
            ),
            rule(
                UPat::ops(&[Ops::CAST, Ops::BITCAST, Ops::STAGE, Ops::DETACH, Ops::CONTIGUOUS_BACKWARD]).src(vec![m()]).named("root"),
                unported("passthrough_multi"),
            ),
            rule(UPat::new(Ops::STORE).src(vec![UPat::var("dest"), m()]), unported("store_value_multi")),
            rule(UPat::new(Ops::STORE).src(vec![m()]).named("root").allow_any_len(), unported("store_dest_multi")),
            // replace_allreduce: COPY lowering
            rule(UPat::new(Ops::COPY).named("c").src(vec![UPat::var("x")]).allow_any_len(), unported("replace_allreduce")),
            rule(UPat::new(Ops::ALLREDUCE).named("red"), unported("replace_allreduce")),
            rule(UPat::ops(&[Ops::MSTACK, Ops::MSELECT]), unported("replace_allreduce")),
        ])
    };
}

/// `multi_pm`
pub fn multi_pm() -> PatternMatcher {
    MULTI_PM.with(|p| p.clone())
}
