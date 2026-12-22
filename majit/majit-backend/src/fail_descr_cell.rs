//! MiniMark type for a fail-descr cell whose payload is one `DescrRef`.
//!
//! `llsupport/assembler.py get_gcref_from_faildescr`: a fail descr is a GC
//! object. `compile.py ResumeGuardDescr._attrs_` traces `rd_numb` / `rd_consts`
//! as ordinary GC fields. The payload address is the word baked into
//! `jf_descr` (`FailDescrCell::thin_ptr`).
use std::mem::size_of;
use std::ptr;

use majit_ir::{Const, DescrRef, GcRef};

const _: () = assert!(majit_gc::header::GcHeader::SIZE == majit_ir::GC_HEADER_WORD_SIZE);
const _: () = assert!(size_of::<DescrRef>() == 2 * size_of::<usize>());
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<DescrRef>() == 16);

/// `TypeInfo` for a MiniMark fail-descr cell.
///
/// Payload is exactly one `DescrRef`. `custom_trace` walks
/// `ResumeGuardDescr._attrs_` (`rd_numb` / `rd_consts`); the old-style
/// finalizer drops the `DescrRef` from `GCBase.execute_finalizers`.
pub fn fail_descr_cell_type_info() -> majit_gc::TypeInfo {
    majit_gc::TypeInfo::with_custom_trace(size_of::<DescrRef>(), fail_descr_cell_custom_trace)
        .with_old_style_finalizer_fn(fail_descr_cell_finalizer)
}

/// Trace `rd_numb` and `rd_consts` the way `MetaInterp::walk_rd_numb_refs_rooting`
/// / `walk_rd_consts_refs_kind` visit descrs reached through CLT tracers.
///
/// `compile.py ResumeGuardDescr._attrs_`.
unsafe fn fail_descr_cell_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut GcRef)) {
    unsafe {
        if *(obj_addr as *const usize) == 0 {
            return;
        }
        let descr = &*(obj_addr as *const DescrRef);
        let Some(fd) = descr.as_fail_descr() else {
            return;
        };
        fd.visit_rd_numb(&mut |r: &mut GcRef| f(r as *mut GcRef));
        if let Some(pool) = fd.rd_consts_pool() {
            for c in pool.as_mut_vec_for_gc().iter_mut() {
                if let Const::Ref(gcref) = c {
                    f(gcref as *mut GcRef);
                }
            }
        }
    }
}

/// Release the payload `DescrRef` from `GCBase.execute_finalizers`.
///
/// Upstream releases the descr by GC reachability. The descr owns Rust state
/// whose last drop can run `CompiledLoopToken::drop` (`model.py
/// CompiledLoopToken.__del__`, an old-style finalizer upstream), so the
/// release runs from `GCBase.execute_finalizers`, not inside the sweep.
unsafe fn fail_descr_cell_finalizer(obj_addr: usize) {
    unsafe {
        let d = ptr::read(obj_addr as *const DescrRef);
        ptr::write_bytes(obj_addr as *mut u8, 0, size_of::<DescrRef>());
        drop(d);
    }
}

/// Write `descr` into the cell payload and return the `jf_descr` word.
///
/// # Safety
/// `obj` is a live MiniMark payload of [`fail_descr_cell_type_info`].
pub unsafe fn init_fail_descr_cell(obj: GcRef, descr: DescrRef) -> usize {
    unsafe {
        ptr::write(obj.0 as *mut DescrRef, descr);
    }
    obj.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::jitframe::register_jitframe_gc_types;
    use majit_gc::GcAllocator;
    use majit_gc::collector::MiniMarkGC;
    use majit_ir::FailDescrCell;
    use majit_ir::descr::make_finish_descr;

    #[test]
    fn fail_descr_cell_finalizer_releases_descr_after_unreachable() {
        let mut gc = MiniMarkGC::new();
        register_jitframe_gc_types(&mut gc);
        let cell_tid = gc.fail_descr_cell_type_id().expect("cell type id");
        let descr: DescrRef = make_finish_descr(0, vec![]);
        let obj = gc.alloc_oldgen_typed(cell_tid, size_of::<DescrRef>());
        assert!(!obj.is_null());
        unsafe { init_fail_descr_cell(obj, descr.clone()) };
        assert_eq!(Arc::strong_count(&descr), 2);

        gc.do_collect_full();
        assert_eq!(Arc::strong_count(&descr), 1);
        assert!(gc.is_managed_heap_object(obj.0));

        gc.do_collect_full();
        assert!(!gc.is_managed_heap_object(obj.0));
    }

    #[test]
    fn fail_descr_cell_rooted_survives() {
        let mut gc = MiniMarkGC::new();
        register_jitframe_gc_types(&mut gc);
        let cell_tid = gc.fail_descr_cell_type_id().expect("cell type id");
        let descr: DescrRef = make_finish_descr(0, vec![]);
        let mut obj = gc.alloc_oldgen_typed(cell_tid, size_of::<DescrRef>());
        assert!(!obj.is_null());
        unsafe { init_fail_descr_cell(obj, descr.clone()) };
        unsafe { gc.roots.add(&mut obj) };

        gc.do_collect_full();
        gc.do_collect_full();
        assert_eq!(Arc::strong_count(&descr), 2);
        unsafe {
            assert!(Arc::ptr_eq(
                &FailDescrCell::from_thin_ptr(obj.0).descr,
                &descr
            ));
            gc.roots.remove(&mut obj);
        }
    }
}
