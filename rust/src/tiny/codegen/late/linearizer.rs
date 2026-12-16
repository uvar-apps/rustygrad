//! Port of `tinygrad/codegen/late/linearizer.py` at `cdabdcba`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use super::super::super::dtype::AddrSpace;
use super::super::super::helpers::dedup;
use super::super::super::uop::Ops;
use super::super::super::uop::ops::{AxisType, UOp};
use super::super::super::uop::pattern::{PatternMatcher, UPat, rule};

/// `linearize(sink)`: a toposort with priority
pub fn linearize(sink: &UOp) -> Vec<UOp> {
    let lst = sink.toposort();
    let mut out_degree: HashMap<UOp, usize> = HashMap::new();
    let mut priorities: HashMap<UOp, (usize, i32, Option<i128>)> = HashMap::new();

    // get consumers and assign priorities
    // NOTE: this requires the lst be locally toposorted
    for u in lst.iter().rev() {
        for s in u.src_without_body() {
            *out_degree.entry(s.clone()).or_default() += 1;
        }
        // simple priority override. this is all bottom up now, smaller numbers will be closer to the top
        let mut extra = None;
        let priority = match u.op() {
            // the order and placement of these defines is important
            Ops::PARAM => {
                extra = Some(u.arg().as_param().slot);
                -20
            }
            Ops::BUFFER => {
                if u.addrspace() == Some(AddrSpace::Local) {
                    -17
                } else {
                    -18
                }
            }
            Ops::LOAD => -1,                // place loads early
            Ops::STORE => 1,                // place stores late
            Ops::RANGE => 5,                // placing RANGE is good
            Ops::END | Ops::BACKEDGE => -5, // placing loop exits is bad
            _ => 0,                         // everything else has priority 0
        };
        priorities.insert(u.clone(), (u.ranges().len(), priority, extra));
    }

    // number the uops in "ideal" order (TUPLE_ORDER=1 adds the tuplize)
    let mut sorted = lst.clone();
    sorted.sort_by(|a, b| {
        let (pa, pb) = (&priorities[a], &priorities[b]);
        pa.0.cmp(&pb.0)
            .then(pa.1.cmp(&pb.1))
            .then_with(|| match (pa.2, pb.2) {
                (Some(x), Some(y)) => x.cmp(&y),
                (None, None) => Ordering::Equal,
                _ => {
                    panic!("TypeError: '<' not supported between instances of 'NoneType' and 'int'")
                }
            })
            .then_with(|| a.tuplize_cmp(b))
    });
    let nkey: HashMap<UOp, usize> = sorted
        .into_iter()
        .enumerate()
        .map(|(i, u)| (u, i))
        .collect();

    // then force them to be toposorted in as close to the ideal order as possible
    let mut heap: BinaryHeap<(usize, usize)> = BinaryHeap::new();
    let mut by_key: HashMap<usize, UOp> = HashMap::new();
    let push =
        |heap: &mut BinaryHeap<(usize, usize)>, by_key: &mut HashMap<usize, UOp>, u: &UOp| {
            let k = nkey[u];
            by_key.insert(k, u.clone());
            heap.push((k, k));
        };
    push(&mut heap, &mut by_key, sink);
    let mut newlst = vec![];
    while let Some((k, _)) = heap.pop() {
        let u = by_key[&k].clone();
        for v in u.src_without_body() {
            let d = out_degree.get_mut(v).unwrap();
            *d -= 1;
            if *d == 0 {
                push(&mut heap, &mut by_key, v);
            }
        }
        newlst.push(u);
    }
    newlst.reverse();
    newlst
}

/// An insertion-ordered set (a `dict[UOp, None]`).
#[derive(Clone, Default)]
struct OrderedSet {
    items: Vec<UOp>,
    set: HashSet<UOp>,
}

impl OrderedSet {
    fn insert(&mut self, u: &UOp) {
        if self.set.insert(u.clone()) {
            self.items.push(u.clone());
        }
    }
    fn extend(&mut self, o: &OrderedSet) {
        for u in &o.items {
            self.insert(u);
        }
    }
    fn contains(&self, u: &UOp) -> bool {
        self.set.contains(u)
    }
}

/// `CFGContext`: the ordering edges between sibling loops.
pub struct CFGContext {
    pub edges: HashMap<UOp, UOp>,
}

impl CFGContext {
    pub fn new(sink: &UOp) -> CFGContext {
        // there are 3 relationships between ranges:
        // nested, meaning endrange y is a dependency of endrange x and range x is a dependency of endrange y
        // dependent, meaning endrange y is a dependency of endrange x and range x is not a dependency of endrange y
        // independent, endrange y is not a dependency of endrange x
        // everything is nested inside the sink
        let mut deps: HashMap<UOp, OrderedSet> = HashMap::new();
        let mut nesting: Vec<(UOp, UOp)> = vec![];
        let mut nested: HashSet<UOp> = HashSet::new();
        for u in sink.toposort() {
            // get the deps from the src
            let mut d = OrderedSet::default();
            for s in u.src_without_body() {
                d.extend(&deps[s]);
            }
            if matches!(u.op(), Ops::END | Ops::BACKEDGE | Ops::SINK) {
                for x in &d.items {
                    if matches!(x.op(), Ops::END | Ops::BACKEDGE)
                        && (u.op() == Ops::SINK || deps[x].contains(&u.src()[1]))
                        && !nested.contains(x)
                    {
                        nesting.push((x.clone(), u.clone()));
                    }
                }
                for (x, _) in &nesting {
                    nested.insert(x.clone());
                }
            }
            if matches!(u.op(), Ops::RANGE | Ops::END | Ops::BACKEDGE) {
                d.insert(&u);
            }
            deps.insert(u, d);
        }

        let mut edges = HashMap::new();
        let mut siblings: Vec<(UOp, Vec<UOp>)> = vec![];
        for (k, vv) in &nesting {
            match siblings.iter_mut().find(|(s, _)| s == vv) {
                Some(e) => e.1.push(k.clone()),
                None => siblings.push((vv.clone(), vec![k.clone()])),
            }
        }
        for (k, v) in &siblings {
            // ranges that have dependencies on other siblings need to be scheduled after them
            let mut order = v.clone();
            order.sort_by_key(|x| v.iter().filter(|u| deps[x].contains(u)).count());
            let zipped: Vec<(UOp, UOp)> = if k.op() == Ops::SINK {
                order
                    .iter()
                    .cloned()
                    .zip(order[1..].iter().cloned())
                    .collect()
            } else {
                std::iter::once(k.src()[1].clone())
                    .chain(order.iter().cloned())
                    .zip(order.iter().cloned())
                    .collect()
            };
            for (x, y) in zipped {
                // TODO: this can happen! it causes infinite loop in shufflenet
                assert!(!x.backward_slice_with_self().contains(&y.src()[1]));
                edges.insert(y.src()[1].clone(), x);
            }
        }
        CFGContext { edges }
    }
}

fn do_split_ends(e: &UOp) -> UOp {
    let mut ret = e.src()[0].clone();
    let rngs = dedup(
        e.src()[1..]
            .iter()
            .flat_map(|s| {
                if s.op() == Ops::RANGE {
                    vec![s.clone()]
                } else {
                    s.ranges()
                }
            })
            .collect::<Vec<_>>(),
    );
    let mut rngs = rngs;
    let key = |x: &UOp| -> (AxisType, Vec<i128>) { (x.axis_type(), x.axis_id()) };
    // descending and stable, as Python's sorted(..., reverse=True)
    rngs.sort_by_key(|x| std::cmp::Reverse(key(x)));
    for r in rngs {
        ret = ret.end(&[r]);
    }
    ret
}

thread_local! {
    static PM_ADD_CONTROL_FLOW: PatternMatcher = PatternMatcher::new(vec![
        // the ordering dep goes on the bound wrapped in AFTER, so a RANGE always has exactly one src
        rule(UPat::new(Ops::RANGE).named("x"), |m, ctx| {
            let ctx = ctx.downcast_ref::<CFGContext>().expect("a CFGContext");
            let x = &m["x"];
            ctx.edges.get(x).map(|y| x.with_src(vec![x.src()[0].after(std::slice::from_ref(y))]))
        }),
    ]);

    static PM_SPLIT_ENDS: PatternMatcher = PatternMatcher::new(vec![
        // split the ends
        rule(UPat::new(Ops::END).named("e"), |m, _| do_split_ends(&m["e"])),
    ]);
}

/// `pm_add_control_flow` (ctx: [`CFGContext`])
pub fn pm_add_control_flow() -> PatternMatcher {
    PM_ADD_CONTROL_FLOW.with(|p| p.clone())
}
/// `pm_split_ends`
pub fn pm_split_ends() -> PatternMatcher {
    PM_SPLIT_ENDS.with(|p| p.clone())
}
