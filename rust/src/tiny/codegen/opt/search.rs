//! Port of `tinygrad/codegen/opt/search.py` at `cdabdcba`: `beam_search`'s cached path.
//!
//! Not ported yet: the search itself, which compiles and times candidates on the device, and the
//! disk cache (`diskcache_get`/`diskcache_put`), whose lookup is the `BEAM_CACHE` hook until then.

use std::cell::RefCell;

use super::super::super::helpers::{CACHELEVEL, IGNORE_BEAM_CACHE};
use super::super::super::uop::ops::UOp;
use super::Opt;
use super::postrange::Scheduler;

/// The key `beam_search` caches its choice under.
pub struct BeamKey<'a> {
    pub ast: &'a UOp,
    pub amt: i64,
    pub allow_test_size: bool,
    pub device: &'a str,
    pub suffix: &'a str,
}

/// `diskcache_get("beam_search", key)`
pub type BeamLookup = Box<dyn Fn(&BeamKey) -> Option<Vec<Opt>>>;

thread_local! {
    pub static BEAM_CACHE: RefCell<Option<BeamLookup>> = const { RefCell::new(None) };
}

/// `beam_search(s, amt, allow_test_size)`
pub fn beam_search<'r>(s: &Scheduler<'r>, amt: i64, allow_test_size: bool) -> Scheduler<'r> {
    let key = BeamKey {
        ast: &s.ast,
        amt,
        allow_test_size,
        device: &s.ren.target.device,
        suffix: s.ren.suffix,
    };
    let val = if !IGNORE_BEAM_CACHE.on() && CACHELEVEL.value() >= 1 {
        BEAM_CACHE.with(|c| c.borrow().as_ref().and_then(|f| f(&key)))
    } else {
        None
    };
    if let Some(val) = val {
        let mut ret = s.copy();
        for o in &val[s.applied_opts().len()..] {
            if let Err(e) = ret.apply_opt(o, true) {
                panic!("KernelOptError: {}", e.0);
            }
        }
        return ret;
    }
    panic!("not ported yet: beam_search's search")
}
