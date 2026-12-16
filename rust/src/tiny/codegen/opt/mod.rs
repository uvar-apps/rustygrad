//! Port of `tinygrad/codegen/opt/` at `cdabdcba`.

use std::any::Any;
use std::hash::{Hash, Hasher};

use super::super::uop::ops::{Arg, ArgObj};

pub mod heuristic;
pub mod postrange;
pub mod search;

/// `OptOps`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OptOps {
    TC = 1,
    SPLIT,
    PADTO,
    SWAP,
}

impl OptOps {
    pub fn named(s: &str) -> OptOps {
        match s {
            "TC" => OptOps::TC,
            "SPLIT" => OptOps::SPLIT,
            "PADTO" => OptOps::PADTO,
            "SWAP" => OptOps::SWAP,
            s => panic!("no OptOps.{s}"),
        }
    }
}

/// `Opt(op, axis, arg)`: one optimization, an arg of the `KernelInfo`'s opt tuples.
#[derive(Clone, Debug, PartialEq)]
pub struct Opt {
    pub op: OptOps,
    pub axis: Option<i128>,
    /// `int|tuple|None`
    pub arg: Arg,
}

impl ArgObj for Opt {
    fn repr(&self) -> String {
        format!(
            "Opt(op=OptOps.{:?}, axis={}, arg={})",
            self.op,
            self.axis
                .map(|a| a.to_string())
                .unwrap_or_else(|| "None".into()),
            self.arg.repr()
        )
    }
    fn eq_obj(&self, o: &dyn ArgObj) -> bool {
        o.as_any().downcast_ref::<Opt>().is_some_and(|o| o == self)
    }
    fn hash_obj(&self, h: &mut dyn Hasher) {
        let mut h = h;
        (self.op, self.axis).hash(&mut h);
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn type_name(&self) -> &'static str {
        "Opt"
    }
}
