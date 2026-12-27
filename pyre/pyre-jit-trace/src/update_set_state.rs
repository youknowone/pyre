//! jd8 (`set.update` / `_update_from_iterable`) symbolic + `JitState` scaffolding.
//!
//! `setobject.py`
//! `update_set_driver = JitDriver(greens=['tp', 'strategy'],
//! reds='auto', name='update_set')`
//! drives `_update_from_iterable`. Declared greens here are `(strategy, tp)`
//! because `strategy` is an Int and `decode_hp_hint_args` wants ints first.
//! This module supplies the eighth-driver types for the generic LLBC
//! meta-tracer, via [`UpdateSetJitState`]'s [`JitState`] implementation.
//!
//! * [`UpdateSetSym`] — the extracted `reds='auto'` of the split portal:
//!   `root_base`, `item_slot`, `wrap_hash_error`, and
//!   `RootScope.save_point`. The source pins `[w_iter, w_set, w_item, tp]`.
//!   `split_portal` copies the loop to `update_set_portal_portal`.
//! * [`UpdateSetJitState`] — `Meta = PyreMeta`, `Sym = UpdateSetSym`,
//!   `Env = PyreEnv`.
//!
//! `strategy` is an Int green: the address of `W_SetObject.strategy`
//! (`&'static SetStrategyRef`). `tp` is a Ref (`iterator_greenkey`).
//! Upstream's greens are `['tp', 'strategy']`.

use majit_ir::{GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitCodeSym, JitDriverStaticData, JitState};

use crate::state::{PyreEnv, PyreMeta};
use pyre_object::{PY_NULL, PyObjectRef};

/// Registered main-jitcode key after `split_portal` copies the loop.
pub const UPDATE_SET_PORTAL_KEY: &str = "objspace::std::setobject::update_set_portal_portal";

/// `jitdrivers_sd` index of `update_set_driver`: registered right
/// after `sortkey_jmp` (`jitdriver_sd.index`).
pub const UPDATE_SET_JD_INDEX: usize = 8;

/// jd8 symbolic state carried across the `update_set_driver` back-edge.
///
/// `setobject.py` `reds='auto'` names the Python objects `w_set` and
/// `w_iter` and the live `w_item`. The extracted Rust portal cannot keep
/// those objects as traced locals, so they live on the shadow stack and
/// `reds='auto'` names `root_base`, `item_slot`, `wrap_hash_error`, and
/// `RootScope.save_point`. JUMP / enter must match the extracted banks.
pub struct UpdateSetSym {
    /// `setobject.py` `jit_merge_point(tp=tp)` green.
    pub tp: PyObjectRef,
    /// `setobject.py` `jit_merge_point(strategy=w_set.strategy)` green.
    pub strategy: i64,
    /// Shadow-stack slot of the pinned iterator.
    pub root_base: OpRef,
    /// Shadow-stack slot of the pinned item (`root_base + 2`).
    pub item_slot: OpRef,
    /// `wrap_hash_error` as 0/1 (`_update_from_iterable`).
    pub wrap_hash_error: OpRef,
    /// `RootScope.save_point`. Equal to `root_base` in this portal
    /// (`push_roots` then `pin_roots` with nothing in between).
    pub save_point: OpRef,
}

impl JitCodeSym for UpdateSetSym {
    fn total_slots(&self) -> usize {
        0
    }

    fn loop_header_pc(&self) -> usize {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(UPDATE_SET_PORTAL_KEY)
            .expect("jd8 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd8 drain body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py opimpl_jit_merge_point → reached_loop_header redboxes
        if let Some(&(op, _)) = redboxes.first() {
            self.save_point = op;
        }
        if let Some(&(op, _)) = redboxes.get(1) {
            self.root_base = op;
        }
        if let Some(&(op, _)) = redboxes.get(2) {
            self.item_slot = op;
        }
        if let Some(&(op, _)) = redboxes.get(3) {
            self.wrap_hash_error = op;
        }
    }
}

/// jd8 `JitState`: reuses [`PyreMeta`] and the empty [`PyreEnv`], driving
/// [`UpdateSetSym`]. Novable, so the meta carries no virtualizable payload.
pub struct UpdateSetJitState {
    /// The merge-point Ref green pinned for this driver activation.
    pub tp: PyObjectRef,
    /// The merge-point Int green pinned for this driver activation.
    pub strategy: i64,
}

/// Shadow-stack slot of the iterator pinned by `update_set_portal`.
///
/// The portal pins `[w_iter, w_set, w_item, tp]`. Call this only while
/// those four pins are still the top of the stack. The merge-point hook
/// prefers the portal's live `root_base` local over this reconstruction.
pub fn jd8_root_base() -> i64 {
    pyre_object::gc_roots::shadow_stack_len().saturating_sub(4) as i64
}

/// Loop-carried reds in merge-point bank order (four Ints).
///
/// `jtransform.py` `sort_vars` keeps declaration order when every red is
/// the int bank. The portal declares `_roots` / `root_base` / `item_slot`
/// / `wrap_hash_error`, so the extracted registers are save_point,
/// root_base, item_slot, wrap_hash_error.
pub fn jd8_live_values_at(root_base: i64, wrap_hash_error: i64) -> Vec<Value> {
    vec![
        Value::Int(root_base),
        Value::Int(root_base),
        Value::Int(root_base + 2),
        Value::Int(wrap_hash_error),
    ]
}

/// Declared greens `(strategy, tp)` — Int then Ref.
/// Upstream `greens=['tp', 'strategy']`; `strategy` is an Int here.
pub const UPDATE_SET_GREEN_TYPES: [GreenType; 2] = [GreenType::Int, GreenType::Ref];

/// jd8 greens `(strategy, tp)` as a `GreenKey`.
/// Upstream `greens=['tp', 'strategy']`; `strategy` is an Int here.
pub fn update_set_green_key(strategy: i64, tp: PyObjectRef) -> GreenKey {
    GreenKey::with_types(vec![strategy, tp as i64], UPDATE_SET_GREEN_TYPES)
}

/// Hash of the jd8 greens `(strategy, tp)`.
#[inline]
pub fn update_set_green_hash(strategy: i64, tp: PyObjectRef) -> u64 {
    majit_metainterp::green_key_hash_typed(&[strategy, tp as i64], &UPDATE_SET_GREEN_TYPES)
}

/// `warmstate.py JitCell.get_jitcell`: resolve the cell once for the door.
///
/// `JitCell.get_jitcell(*greenargs)` compares the live greens in place, so
/// this builds no [`GreenKey`]. The caller hashes first and passes the greens
/// re-read from their pin, because hashing a ref can collect
/// (`incminimark.py _find_shadow`).
#[inline]
pub fn update_set_resolve_jit_cell(
    warm: &majit_metainterp::warmstate::WarmEnterState,
    hash: u64,
    strategy: i64,
    tp: PyObjectRef,
) -> majit_metainterp::warmstate::ResolvedJitCell {
    let greenargs = [strategy, tp as i64];
    warm.resolve_jit_cell(hash, &greenargs, &UPDATE_SET_GREEN_TYPES)
}

impl UpdateSetJitState {
    /// jd8 (`update_set_driver`) portal descriptor.
    /// Declared greens `(strategy, tp)`, `reds='auto'`.
    /// Upstream `greens=['tp', 'strategy']`; `strategy` is an Int here.
    /// The extracted body names `root_base`, `item_slot`,
    /// `wrap_hash_error`, and `RootScope.save_point`.
    pub fn update_set_driver_descriptor() -> JitDriverStaticData {
        let mut sd = JitDriverStaticData::new(
            vec![("strategy", Type::Int), ("tp", Type::Ref)],
            vec![
                ("save_point", Type::Int),
                ("root_base", Type::Int),
                ("item_slot", Type::Int),
                ("wrap_hash_error", Type::Int),
            ],
        );
        // setobject.py update_set_driver = jit.JitDriver(name='update_set', ...)
        sd.name = "update_set".into();
        // setobject.py `update_set_driver` = reds='auto', only a
        // `jit_merge_point` in the `while True` drain (no `can_enter_jit`, no
        // `loop_header`). warmspot.py rewrite_can_enter_jits leaves `no_loop_header` at its
        // `True` default for such a driver, so `opimpl_jit_merge_point`
        // (pyjitpl.py) auto-adds the loop header unconditionally.
        sd.no_loop_header = true;
        sd.frame_value_count_fn = Some(crate::state::build_time_frame_value_count_at);
        sd
    }
}

impl JitState for UpdateSetJitState {
    type Meta = PyreMeta;
    type Sym = UpdateSetSym;
    type Env = PyreEnv;

    fn build_meta(&self, header_pc: usize, env: &Self::Env) -> Self::Meta {
        let _ = (header_pc, env);
        PyreMeta {
            num_locals: 0,
            ns_len: 0,
            namespace_dependent: false,
            valuestackdepth: 0,
            array_capacity: 0,
            trace_extra_reds: 0,
            has_virtualizable: false,
            slot_types: Vec::new(),
        }
    }

    fn extract_live(&mut self, meta: &Self::Meta) -> Vec<i64> {
        let _ = meta;
        Vec::new()
    }

    fn create_sym(meta: &Self::Meta, header_pc: usize) -> Self::Sym {
        let _ = (meta, header_pc);
        UpdateSetSym {
            tp: PY_NULL,
            strategy: 0,
            save_point: OpRef::input_arg_typed(0, Type::Int),
            root_base: OpRef::input_arg_typed(1, Type::Int),
            item_slot: OpRef::input_arg_typed(2, Type::Int),
            wrap_hash_error: OpRef::input_arg_typed(3, Type::Int),
        }
    }

    fn is_compatible(&self, meta: &Self::Meta) -> bool {
        let _ = meta;
        true
    }

    fn restore(&mut self, meta: &Self::Meta, values: &[i64]) {
        let _ = (meta, values);
    }

    fn collect_jump_args(sym: &Self::Sym) -> Vec<OpRef> {
        vec![
            sym.save_point,
            sym.root_base,
            sym.item_slot,
            sym.wrap_hash_error,
        ]
    }

    fn validate_close(sym: &Self::Sym, meta: &Self::Meta) -> bool {
        let _ = (sym, meta);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_jitcode::jitcode::BhDescr;
    use majit_metainterp::{JitCode, RuntimeBhDescr};

    #[test]
    fn jd8_build_time_descrs_resolve_through_global_pool() {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(UPDATE_SET_PORTAL_KEY)
            .expect("jd8's extracted main JitCode must be registered");
        let merge_points: Vec<_> = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .filter(|op| op.opname == "jit_merge_point")
            .collect();
        assert_eq!(merge_points.len(), 1);
        let banks =
            majit_metainterp::decode_jit_merge_point_banks(&canonical.code, merge_points[0].pc);
        assert_eq!(
            banks.green_i.len(),
            1,
            "extracted portal carries strategy as a green Int"
        );
        assert_eq!(banks.green_r.len(), 1);
        assert_eq!(banks.green_f.len(), 0);
        assert_eq!(
            banks.red_i.len(),
            4,
            "extracted portal carries root_base, item_slot, wrap_hash_error, and save_point as red Ints"
        );
        assert_eq!(
            banks.red_r.len(),
            0,
            "RootScope.save_point lives in the int bank"
        );
        assert_eq!(banks.red_f.len(), 0);

        crate::jitcode_runtime::install_global_build_descr_pool();
        let jitcode = JitCode::from_canonical((*canonical).clone());
        assert!(jitcode.exec.descrs.is_empty());

        let inline = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname.starts_with("inline_call_"))
            .expect("jd8 body has an inline call");
        let callee_idx = canonical.code[inline.pc + 1] as usize
            | ((canonical.code[inline.pc + 2] as usize) << 8);
        assert!(
            jitcode
                .descr_at(callee_idx)
                .and_then(RuntimeBhDescr::as_jitcode)
                .is_some(),
            "inline_call callee must resolve to a JitCode through the global pool"
        );

        let n = crate::jitcode_runtime::all_descrs().len();
        assert!(n > 0, "build_time descr pool must be non-empty");
        let mut jitcodes = 0usize;
        let mut calls = 0usize;
        for i in 0..n {
            let d = jitcode
                .descr_at(i)
                .expect("every global build-time descr slot must resolve");
            if d.as_jitcode().is_some() {
                jitcodes += 1;
            }
            if matches!(d.as_bh_descr(), Some(BhDescr::Call { .. })) {
                calls += 1;
            }
        }
        assert!(jitcodes > 0, "pool must resolve inline-call callees");
        assert!(calls > 0, "pool must resolve residual-call descrs");
    }
}
