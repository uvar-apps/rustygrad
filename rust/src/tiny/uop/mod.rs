//! Port of `tinygrad/uop/__init__.py` at tinygrad `cdabdcba`: the `Ops` enum and `GroupOp`.

use std::fmt;

/// `Ops`. The declaration order is tinygrad's `auto()` order, which controls the toposort.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[repr(u8)]
#[allow(non_camel_case_types)] // tinygrad's names, so ports read like the source
pub enum Ops {
    // ** 1 -- defines/special **
    /// A RANGE for GPU dimensions.
    SPECIAL = 1,
    BUFFER,
    ALLOC,
    EXTERN,
    // ** 2 -- non op uops **
    NOOP,
    REWRITE_ERROR,
    PARAM,
    REFPARAM,
    CALL,
    PROGRAM,
    LINEAR,
    SOURCE,
    BINARY,
    SINK,
    AFTER,
    STACK,
    GETADDR,
    // ** 3 -- load/store **
    INDEX,
    SHRINK,
    LOAD,
    STORE,
    // ** 4 -- math **
    WMMA,
    CAST,
    BITCAST,
    EXP2,
    LOG2,
    SIN,
    SQRT,
    RECIP,
    NEG,
    TRUNC,
    ADD,
    MUL,
    SHL,
    SHR,
    TRUNCDIV,
    MAX,
    TRUNCMOD,
    CMPLT,
    CMPNE,
    CMPEQ,
    XOR,
    OR,
    AND,
    THREEFRY,
    SUB,
    FDIV,
    POW,
    DIV,
    MOD,
    WHERE,
    MULACC,
    // ** 5 -- control flow / consts / custom **
    BARRIER,
    RANGE,
    IF,
    END,
    ENDIF,
    /// (body, unbounded RANGE, condition): repeat while condition is true.
    BACKEDGE,
    CONST,
    // ** 6 -- ops that don't exist in programs **
    CONTIGUOUS_BACKWARD,
    DETACH,
    STAGE,
    COPY,
    MSELECT,
    MSTACK,
    NATIVE,
    RESHAPE,
    PERMUTE,
    EXPAND,
    PAD,
    UNSHARD,
    REDUCE,
    ALLREDUCE,
    // ** 7 -- pattern compiler IR **
    PYLITERAL,
}

pub use Ops::*;

impl Ops {
    pub const ALL: [Ops; 74] = [
        SPECIAL,
        BUFFER,
        ALLOC,
        EXTERN,
        NOOP,
        REWRITE_ERROR,
        PARAM,
        REFPARAM,
        CALL,
        PROGRAM,
        LINEAR,
        SOURCE,
        BINARY,
        SINK,
        AFTER,
        STACK,
        GETADDR,
        INDEX,
        SHRINK,
        LOAD,
        STORE,
        WMMA,
        CAST,
        BITCAST,
        EXP2,
        LOG2,
        SIN,
        SQRT,
        RECIP,
        NEG,
        TRUNC,
        ADD,
        MUL,
        SHL,
        SHR,
        TRUNCDIV,
        MAX,
        TRUNCMOD,
        CMPLT,
        CMPNE,
        CMPEQ,
        XOR,
        OR,
        AND,
        THREEFRY,
        SUB,
        FDIV,
        POW,
        DIV,
        MOD,
        WHERE,
        MULACC,
        BARRIER,
        RANGE,
        IF,
        END,
        ENDIF,
        BACKEDGE,
        CONST,
        CONTIGUOUS_BACKWARD,
        DETACH,
        STAGE,
        COPY,
        MSELECT,
        MSTACK,
        NATIVE,
        RESHAPE,
        PERMUTE,
        EXPAND,
        PAD,
        UNSHARD,
        REDUCE,
        ALLREDUCE,
        PYLITERAL,
    ];
    /// The `auto()` value.
    pub const fn value(self) -> u8 {
        self as u8
    }
    pub fn name(self) -> String {
        format!("{self:?}")
    }
}

/// `FastEnum.__str__`: `Ops.ADD`.
impl fmt::Display for Ops {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Ops.{self:?}")
    }
}

/// A set of `Ops`, as a bitset over their values.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct OpSet(u128);

impl OpSet {
    pub const fn of(ops: &[Ops]) -> Self {
        let mut bits = 0u128;
        let mut i = 0;
        while i < ops.len() {
            bits |= 1u128 << (ops[i] as u8);
            i += 1;
        }
        OpSet(bits)
    }
    pub const fn contains(self, op: Ops) -> bool {
        self.0 & (1u128 << (op as u8)) != 0
    }
    pub const fn union(self, o: OpSet) -> OpSet {
        OpSet(self.0 | o.0)
    }
    pub const fn minus(self, o: OpSet) -> OpSet {
        OpSet(self.0 & !o.0)
    }
    pub const fn with(self, ops: &[Ops]) -> OpSet {
        self.union(OpSet::of(ops))
    }
    pub fn iter(self) -> impl Iterator<Item = Ops> {
        Ops::ALL.into_iter().filter(move |&o| self.contains(o))
    }
}

impl fmt::Debug for OpSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

/// `GroupOp`.
pub mod group {
    use super::*;
    pub const UNARY: OpSet = OpSet::of(&[EXP2, LOG2, SIN, SQRT, RECIP, NEG, TRUNC]);
    pub const BINARY: OpSet = OpSet::of(&[
        ADD, MUL, TRUNCDIV, MAX, TRUNCMOD, CMPLT, CMPNE, CMPEQ, XOR, SHL, SHR, OR, AND, THREEFRY,
        SUB, FDIV, POW, DIV, MOD,
    ]);
    pub const TERNARY: OpSet = OpSet::of(&[WHERE, MULACC]);
    pub const ALU: OpSet = UNARY.union(BINARY).union(TERNARY);
    pub const BROADCASTABLE: OpSet = BINARY.union(TERNARY);
    pub const ELEMENTWISE: OpSet = ALU.with(&[CAST, BITCAST]);
    pub const UNARY_ELEMENTWISE: OpSet = UNARY.with(&[CAST]);
    pub const DEFINES: OpSet =
        OpSet::of(&[PARAM, REFPARAM, Ops::BUFFER, ALLOC, EXTERN, Ops::BINARY]);
    pub const IRREDUCIBLE: OpSet = OpSet::of(&[CONST, SPECIAL, RANGE, PARAM, GETADDR]);
    pub const MOVEMENT: OpSet = OpSet::of(&[RESHAPE, EXPAND, PERMUTE, PAD, SHRINK]);
    /// Ops with a shape from the shape of src[0] and the arg.
    pub const SHAPE_CHANGING: OpSet = MOVEMENT.with(&[UNSHARD, Ops::REDUCE]);
    /// Ops with the dtype of their first src.
    pub const PASSTHROUGH_DTYPE: OpSet = MOVEMENT.with(&[
        LOAD,
        UNSHARD,
        Ops::REDUCE,
        AFTER,
        RANGE,
        CONTIGUOUS_BACKWARD,
        COPY,
        STAGE,
        DETACH,
        MSTACK,
        MSELECT,
        ALLREDUCE,
        SPECIAL,
        END,
        NEG,
        TRUNC,
    ]);
    /// Ops that may have a side effect each time they run.
    pub const EFFECT: OpSet = OpSet::of(&[STORE, CALL, BARRIER]);
    /// BinaryOps that can be flipped.
    pub const COMMUTATIVE: OpSet = OpSet::of(&[ADD, MUL, MAX, CMPNE, CMPEQ, XOR, AND, OR]);
    /// BinaryOps where f(f(a,b),c) = f(a,f(b,c)).
    pub const ASSOCIATIVE: OpSet = OpSet::of(&[ADD, MUL, AND, OR, MAX, XOR]);
    /// BinaryOps that satisfy f(x,x)=x.
    pub const IDEMPOTENT: OpSet = OpSet::of(&[OR, AND, MAX]);
    /// ALU ops valid as the reduce op in REDUCE/ALLREDUCE arg.
    pub const REDUCE: OpSet = OpSet::of(&[ADD, MUL, MAX]);
    /// These can change the dtype to bool.
    pub const COMPARISON: OpSet = OpSet::of(&[CMPLT, CMPNE, CMPEQ]);
    pub const PROMOTE_DTYPE: OpSet = BROADCASTABLE
        .minus(COMPARISON)
        .minus(OpSet::of(&[WHERE, THREEFRY, FDIV, SHL, SHR]));
    pub const ALL: OpSet = OpSet(u128::MAX);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_follow_tinygrad_auto_order() {
        // tinygrad cdabdcba: Ops.SPECIAL == 1, Ops.ADD == 32, Ops.CONST == 59, Ops.PYLITERAL == 74
        assert_eq!(SPECIAL.value(), 1);
        assert_eq!(ADD.value(), 32);
        assert_eq!(CONST.value(), 59);
        assert_eq!(PYLITERAL.value(), 74);
        for (i, op) in Ops::ALL.iter().enumerate() {
            assert_eq!(op.value() as usize, i + 1);
        }
        assert!(group::PROMOTE_DTYPE.contains(ADD) && !group::PROMOTE_DTYPE.contains(CMPLT));
        assert_eq!(format!("{}", ADD), "Ops.ADD");
    }
}

pub mod divandmod;
pub mod movement;
pub mod ops;
pub mod pattern;
pub mod render;
pub mod symbolic;
pub mod weak;

#[cfg(test)]
pub(crate) mod oracle_tests;
