//! Fuse a pointwise consumer into the preceding reduction. Only the thread
//! owning the final accumulator executes the consumer.
use super::{Linear, Plan, Step};
use crate::{cstyle::Epilogue, engine::Instr};

fn eligible(producer: &Step<Plan>, consumer: &Step<Plan>, slot: usize) -> Option<usize> {
    let Step::Run(Plan::Scalar(src, device, _), _) = producer else {
        return None;
    };
    let Step::Run(Plan::Scalar(dst, target, inputs), indices) = consumer else {
        return None;
    };
    if src.epilogue.is_some()
        || !device.is_native_gpu()
        || target != device
        || src.reduce.is_none()
        || dst.reduce.is_some()
        || src.size == 0
        || src.size != dst.size
        || src.dtype != dst.dtype
    {
        return None;
    }
    let acc = indices.iter().position(|&i| i == slot)?;
    // A dtype-changing bitcast or any reindexing of the reduction output
    // would need a different lane's value or its packed storage bits.
    if inputs[acc].dtype() != src.dtype
        || dst
            .code
            .iter()
            .any(|(_, op)| matches!(op,Instr::Load(i,idx) if *i==acc && *idx!=0))
    {
        return None;
    }
    Some(acc)
}

pub(super) fn reductions(linear: &mut Linear<Plan>) {
    if linear.steps.len() < 2 || crate::gpu::option("NOOPT", 0) != 0 {
        return;
    }
    let first = linear.specs.len();
    let mut uses = vec![0; first + linear.steps.len()];
    for step in &linear.steps {
        match step {
            Step::Run(_, args) => {
                for &i in args {
                    uses[i] += 1;
                }
            }
            Step::Copy(i, _) => uses[*i] += 1,
            Step::Fixed(_) => {}
        }
    }
    for &(i, _) in &linear.outputs {
        uses[i] += 1;
    }

    let mut remap = (0..first).collect::<Vec<_>>();
    let mut steps = Vec::with_capacity(linear.steps.len());
    for mut step in linear.steps.drain(..) {
        let prev = remap.len().saturating_sub(1);
        let acc = if uses[prev] == 1 {
            steps
                .last()
                .and_then(|producer| eligible(producer, &step, prev))
        } else {
            None
        };
        match &mut step {
            Step::Run(_, args) => {
                for i in args {
                    *i = remap[*i];
                }
            }
            Step::Copy(i, _) => *i = remap[*i],
            Step::Fixed(_) => {}
        }
        if let Some(acc) = acc {
            let Step::Run(Plan::Scalar(kernel, _, mut inputs), mut args) = step else {
                unreachable!()
            };
            let Some(Step::Run(Plan::Scalar(src, _, src_inputs), src_args)) = steps.last_mut()
            else {
                unreachable!()
            };
            src.epilogue = Some(Box::new(Epilogue {
                kernel,
                acc,
                base: src_inputs.len(),
            }));
            inputs.remove(acc);
            args.remove(acc);
            src_inputs.append(&mut inputs);
            src_args.append(&mut args);
        } else {
            steps.push(step);
        }
        remap.push(first + steps.len() - 1);
    }
    for (i, _) in &mut linear.outputs {
        *i = remap[*i];
    }
    linear.steps = steps;
}
