use std::cell::RefCell;
use std::rc::Rc;

use crate::resoperation::OpRc;
use crate::value::InputArgRc;

/// Per-compile keepalive for iterator-minted `Op` / `InputArg` payloads.
///
/// Upstream boxes are GC objects (`resoperation.py AbstractValue`).
/// `history.py TargetToken.short_preamble`, `unroll.py ExportedState`,
/// and `compile.py compile_retrace` `partial_trace` keep those objects
/// reachable after `compile_*` returns. This list is that reachability.
///
/// Single-thread compile only. `TargetToken` already `unsafe impl Send
/// + Sync` over `Rc`-carrying `ShortPreamble` (`history.rs` TargetToken).
#[derive(Debug)]
pub struct CompileArena {
    ops: RefCell<Vec<OpRc>>,
    inputargs: RefCell<Vec<InputArgRc>>,
}

impl CompileArena {
    pub fn new() -> Rc<Self> {
        Rc::new(Self {
            ops: RefCell::new(Vec::new()),
            inputargs: RefCell::new(Vec::new()),
        })
    }

    pub fn adopt_op(&self, op: &OpRc) {
        self.ops.borrow_mut().push(OpRc::clone(op));
    }

    pub fn adopt_inputarg(&self, ia: &InputArgRc) {
        self.inputargs.borrow_mut().push(InputArgRc::clone(ia));
    }

    pub fn op_count(&self) -> usize {
        self.ops.borrow().len()
    }

    pub fn holds_op(&self, op: &OpRc) -> bool {
        self.ops.borrow().iter().any(|o| OpRc::ptr_eq(o, op))
    }

    pub fn holds_inputarg(&self, ia: &InputArgRc) -> bool {
        self.inputargs
            .borrow()
            .iter()
            .any(|a| InputArgRc::ptr_eq(a, ia))
    }
}
