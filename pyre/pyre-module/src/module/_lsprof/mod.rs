//! `_lsprof` module — PyPy: `pypy/module/_lsprof/interp_lsprof.py`.
//!
//! `moduledef.py` publishes only `Profiler`; the stats entry objects are
//! returned by `Profiler.getstats()` but are not bound in the module namespace.

use pyre_object::identitydict::{
    AddressAddressDictStorage, IdentityAddressDictStorage, IdentityKey, address_as_ptr,
    address_from_ptr,
};
use pyre_object::rordereddict::RDict;
use pyre_object::*;
use rustpython_wtf8::Wtf8Buf;

use std::sync::OnceLock;
use std::time::Instant;

/// `interp_lsprof.py W_Profiler`. The entry trees and the context stack
/// belong to the wrapper object. A user subclass (`cProfile.Profile`) is
/// `typedef.py` `_getusercls` (`MapdictStorageMixin`).
// CPython 3.14 Modules/_lsprof.c:_lsprof_exec uses
// PyType_FromModuleAndSpec with IMMUTABLETYPE.
#[pyre_interpreter::pyre_class("_lsprof.Profiler", cpython_heaptype, user_layout)]
#[derive(Default)]
pub struct W_Profiler {
    subcalls: bool,
    builtins: bool,
    current_context: Option<Box<ProfilerContext>>,
    w_callable: PyObjectRef,
    time_unit: f64,
    data: Box<IdentityAddressDictStorage>,
    builtin_data: Box<IdentityAddressDictStorage>,
    // Inner identity maps for `(w_func, w_type)`: `builtin_data[func]` holds
    // an address of one of these. Lookup never walks this vector.
    owned_builtin_inners: Vec<Box<IdentityAddressDictStorage>>,
    // Rust ownership adaptation: upstream's dictionaries own these objects.
    // Neither vector participates in lookup.
    owned_entries: Vec<Box<ProfilerEntry>>,
    is_enabled: bool,
    total_timestamp: i64,
    total_real_time: f64,
}

/// `interp_lsprof.py W_StatsEntry`.  Its typedef publishes no `__new__`, so
/// no subclass of it can be instantiated and it carries no mapdict prefix; the
/// two references below are ordinary inline `gc_ptr_offsets` edges.
// CPython 3.14 Modules/_lsprof.c creates this with PyStructSequence_NewType;
// the resulting struct-sequence type is a mutable heap type.
#[pyre_interpreter::pyre_class("_lsprof.profiler_entry", cpython_mutable)]
pub struct W_StatsEntry {
    frame: PyObjectRef,
    callcount: i64,
    reccallcount: i64,
    tt: f64,
    it: f64,
    w_calls: PyObjectRef,
}

/// `interp_lsprof.py W_StatsSubEntry`, likewise not instantiable and
/// therefore prefix-free.
// Same PyStructSequence_NewType mutable heap owner as profiler_entry.
#[pyre_interpreter::pyre_class("_lsprof.profiler_subentry", cpython_mutable)]
pub struct W_StatsSubEntry {
    frame: PyObjectRef,
    callcount: i64,
    reccallcount: i64,
    tt: f64,
    it: f64,
}

#[derive(Clone)]
struct ProfilerSubEntry {
    entry: *mut ProfilerEntry,
    frame: PyObjectRef,
    ll_tt: i64,
    ll_it: i64,
    callcount: i64,
    recursivecallcount: i64,
    recursion_level: i64,
}

struct ProfilerEntry {
    frame: PyObjectRef,
    ll_tt: i64,
    ll_it: i64,
    callcount: i64,
    recursivecallcount: i64,
    recursion_level: i64,
    calls: Box<AddressAddressDictStorage>,
    // Rust ownership adaptation: `calls` owns these objects upstream.
    // This vector does not participate in lookup.
    owned_subentries: Vec<Box<ProfilerSubEntry>>,
}

type CodeKey = IdentityKey;

struct ProfilerContext {
    entry: *mut ProfilerEntry,
    ll_subt: i64,
    previous: Option<Box<ProfilerContext>>,
    ll_t0: i64,
}

fn profiler_clock() -> &'static Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now)
}

pub(crate) extern "C" fn read_timestamp() -> i64 {
    // Composed from the seconds/subsecond pair rather than `Duration::as_nanos`,
    // whose `u128` result the codewriter cannot give a kind to.  The saturating
    // seconds term keeps the nanosecond product inside `i64` for the ~292 years
    // the type can name; past that the counter stops advancing rather than
    // wrapping into a negative interval.
    let elapsed = profiler_clock().elapsed();
    let seconds = elapsed.as_secs().min(i64::MAX as u64 / 1_000_000_000) as i64;
    seconds * 1_000_000_000 + i64::from(elapsed.subsec_nanos())
}

fn read_real_time() -> f64 {
    read_timestamp() as f64 * 1.0e-9
}

fn timer_factor_for_external_timer(time_unit: f64) -> f64 {
    if time_unit > 0.0 {
        time_unit
    } else {
        1.0 / i64::MAX as f64
    }
}

impl ProfilerSubEntry {
    fn new(entry: *mut ProfilerEntry, frame: PyObjectRef) -> Self {
        Self {
            entry,
            frame,
            ll_tt: 0,
            ll_it: 0,
            callcount: 0,
            recursivecallcount: 0,
            recursion_level: 0,
        }
    }

    fn stats(&self, factor: f64) -> PyObjectRef {
        let _roots = pyre_object::gc_roots::push_roots();
        let frame_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self.frame);
        W_StatsSubEntry::allocate_stable(W_StatsSubEntry {
            ob: PyObject::default(),
            frame: pyre_object::gc_roots::shadow_stack_get(frame_slot),
            callcount: self.callcount,
            reccallcount: self.recursivecallcount,
            tt: factor * self.ll_tt as f64,
            it: factor * self.ll_it as f64,
        })
    }

    fn stop(&mut self, tt: i64, it: i64) {
        if self.recursion_level > 0 {
            self.recursion_level -= 1;
        }
        if self.recursion_level == 0 {
            self.ll_tt += tt;
        } else {
            self.recursivecallcount += 1;
        }
        self.ll_it += it;
        self.callcount += 1;
    }
}

impl ProfilerEntry {
    fn new(frame: PyObjectRef) -> Self {
        Self {
            frame,
            ll_tt: 0,
            ll_it: 0,
            callcount: 0,
            recursivecallcount: 0,
            recursion_level: 0,
            calls: Box::new(RDict::new()),
            owned_subentries: Vec::new(),
        }
    }

    fn stats(&self, factor: f64) -> PyObjectRef {
        let _roots = pyre_object::gc_roots::push_roots();
        let frame_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self.frame);
        let w_sublist = if self.calls.is_empty() {
            w_none()
        } else {
            let root_base = pyre_object::gc_roots::shadow_stack_len();
            for subentry in self.calls.values() {
                let subentry = unsafe { &*address_as_ptr::<ProfilerSubEntry>(*subentry) };
                let _ = pyre_object::gc_roots::pin_root(subentry.stats(factor));
            }
            let items = (root_base..pyre_object::gc_roots::shadow_stack_len())
                .map(pyre_object::gc_roots::shadow_stack_get)
                .collect();
            pyre_object::w_list_new(items)
        };
        // Take the sublist's own slot rather than assuming it follows the frame:
        // each subentry pinned above sits between them, so `frame_slot + 1` is
        // the first subentry whenever there is one.
        let sublist_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_sublist);
        W_StatsEntry::allocate_stable(W_StatsEntry {
            ob: PyObject::default(),
            frame: pyre_object::gc_roots::shadow_stack_get(frame_slot),
            callcount: self.callcount,
            reccallcount: self.recursivecallcount,
            tt: factor * self.ll_tt as f64,
            it: factor * self.ll_it as f64,
            w_calls: pyre_object::gc_roots::shadow_stack_get(sublist_slot),
        })
    }

    fn get_or_make_subentry(
        &mut self,
        entry: *mut ProfilerEntry,
        frame: PyObjectRef,
        make: bool,
    ) -> Option<*mut ProfilerSubEntry> {
        let key = address_from_ptr(entry);
        if let Some(subentry) = self.calls.get_value(&key) {
            return Some(address_as_ptr(subentry));
        }
        if make {
            let mut subentry = Box::new(ProfilerSubEntry::new(entry, frame));
            let subentry_ref = &mut *subentry as *mut ProfilerSubEntry;
            // Publish the frame through the profiler's custom owner trace
            // before `RDict::insert` can allocate and collect.
            self.owned_subentries.push(subentry);
            self.calls.insert(key, address_from_ptr(subentry_ref));
            return Some(subentry_ref);
        }
        None
    }

    fn stop(&mut self, tt: i64, it: i64) {
        if self.recursion_level > 0 {
            self.recursion_level -= 1;
        }
        if self.recursion_level == 0 {
            self.ll_tt += tt;
        } else {
            self.recursivecallcount += 1;
        }
        self.ll_it += it;
        self.callcount += 1;
    }
}

fn returns_code(w_frame: PyObjectRef) -> PyObjectRef {
    w_frame
}

/// The `("<frame>", callcount, reccallcount, tt, it` opening both stats reprs
/// share, up to but not including the closing paren.
///
/// The two numeric pairs arrive already rendered.  A helper taking `tt`/`it` as
/// `f64` alongside the frame and both counts is a six-argument float-bearing
/// residual call, and the blackhole's dispatch table enumerates float-bearing
/// signatures only to five — a deopt through it would panic.
fn stats_repr_open(
    w_frame: PyObjectRef,
    callcount: i64,
    reccallcount: i64,
    tt: &str,
    it: &str,
) -> Result<Wtf8Buf, pyre_interpreter::PyError> {
    let frame_repr = unsafe { pyre_interpreter::display::py_repr_wtf8(w_frame)? };
    Ok(pyre_interpreter::wtf8_format!(
        "(\"",
        frame_repr,
        "\", ",
        callcount.to_string(),
        ", ",
        reccallcount.to_string(),
        ", ",
        tt,
        ", ",
        it
    ))
}

mod stats_entry_methods {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_StatsEntry {
        #[getter]
        fn code(&self) -> PyObjectRef {
            returns_code(self.frame)
        }

        #[getter]
        fn callcount(&self) -> i64 {
            self.callcount
        }

        #[getter]
        fn reccallcount(&self) -> i64 {
            self.reccallcount
        }

        #[getter]
        fn inlinetime(&self) -> f64 {
            self.it
        }

        #[getter]
        fn totaltime(&self) -> f64 {
            self.tt
        }

        #[getter]
        fn calls(&self) -> PyObjectRef {
            self.w_calls
        }

        fn __repr__(&self) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            let open = stats_repr_open(
                self.frame,
                self.callcount,
                self.reccallcount,
                &format!("{:.6}", self.tt),
                &format!("{:.6}", self.it),
            )?;
            let calls_repr = if unsafe { pyre_object::is_none(self.w_calls) } {
                Wtf8Buf::from_string("None".to_string())
            } else {
                unsafe { pyre_interpreter::display::py_repr_wtf8(self.w_calls)? }
            };
            Ok(pyre_object::w_str_from_wtf8_managed(
                pyre_interpreter::wtf8_format!(open, ", ", calls_repr, ")"),
            ))
        }
    }
}

mod stats_subentry_methods {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_StatsSubEntry {
        #[getter]
        fn code(&self) -> PyObjectRef {
            returns_code(self.frame)
        }

        #[getter]
        fn callcount(&self) -> i64 {
            self.callcount
        }

        #[getter]
        fn reccallcount(&self) -> i64 {
            self.reccallcount
        }

        #[getter]
        fn inlinetime(&self) -> f64 {
            self.it
        }

        #[getter]
        fn totaltime(&self) -> f64 {
            self.tt
        }

        fn __repr__(&self) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            let open = stats_repr_open(
                self.frame,
                self.callcount,
                self.reccallcount,
                &format!("{:.6}", self.tt),
                &format!("{:.6}", self.it),
            )?;
            Ok(pyre_object::w_str_from_wtf8_managed(
                pyre_interpreter::wtf8_format!(open, ")"),
            ))
        }
    }
}

fn module_name_wtf8(w_module: PyObjectRef) -> Option<Wtf8Buf> {
    if w_module.is_null()
        || unsafe { pyre_object::is_none(w_module) || !pyre_object::is_str(w_module) }
    {
        None
    } else {
        Some(unsafe { pyre_object::w_str_get_wtf8(w_module) }.to_wtf8_buf())
    }
}

#[pyre_macros::gc_roots]
fn create_spec_for_method(w_function: PyObjectRef, w_type: PyObjectRef) -> PyObjectRef {
    let name = if !w_function.is_null()
        && unsafe { pyre_interpreter::function::is_function(w_function) }
    {
        unsafe { pyre_interpreter::function::function_get_name(w_function) }.to_string()
    } else {
        "?".to_string()
    };
    let class_name = if !w_function.is_null()
        && unsafe { pyre_interpreter::function::is_function(w_function) }
        && !w_type.is_null()
        && unsafe { pyre_object::is_type(w_type) }
    {
        unsafe { pyre_interpreter::baseobjspace::lookup_where_pair(w_type, &name) }
            .map(|(w_realclass, _)| unsafe { pyre_object::w_type_get_name(w_realclass) })
            .unwrap_or_else(|| unsafe { pyre_object::w_type_get_name(w_type) })
    } else if !w_type.is_null() && unsafe { pyre_object::is_type(w_type) } {
        unsafe { pyre_object::w_type_get_name(w_type) }
    } else {
        "object"
    };
    pyre_object::w_str_new_managed(&format!("<method '{name}' of '{class_name}' objects>"))
}

fn create_spec_for_function(w_func: PyObjectRef) -> PyObjectRef {
    let name = unsafe { pyre_interpreter::function::function_get_name(w_func) }.to_string();
    let w_module = unsafe { (*(w_func as *const pyre_interpreter::function::Function)).w_module };
    let text = if unsafe { pyre_interpreter::function::function_has_builtin_code(w_func) } {
        if let Some(module) = module_name_wtf8(w_module) {
            pyre_interpreter::wtf8_format!("<built-in method ", module, ".", name, ">")
        } else {
            pyre_interpreter::wtf8_format!("<built-in function ", name, ">")
        }
    } else if let Some(module) = module_name_wtf8(w_module) {
        pyre_interpreter::wtf8_format!("<", module, ".", name, ">")
    } else {
        pyre_interpreter::wtf8_format!("<", name, ">")
    };
    pyre_object::w_str_from_wtf8_managed(text)
}

fn create_spec_for_object(w_type: PyObjectRef) -> PyObjectRef {
    let class_name = if !w_type.is_null() && unsafe { pyre_object::is_type(w_type) } {
        unsafe { pyre_object::w_type_get_name(w_type) }
    } else {
        "object"
    };
    pyre_object::w_str_new_managed(&format!("<'{class_name}' object>"))
}

fn prepare_spec(w_arg: PyObjectRef) -> (PyObjectRef, PyObjectRef, PyObjectRef) {
    if !w_arg.is_null() && unsafe { pyre_object::function::is_method(w_arg) } {
        let w_func = unsafe { pyre_object::function::w_method_get_func(w_arg) };
        let w_self = unsafe { pyre_object::function::w_method_get_self(w_arg) };
        let w_type = pyre_interpreter::typedef::r#type(w_self)
            .map_or(pyre_object::PY_NULL, |ty| ty.as_ptr());
        let w_frame = create_spec_for_method(w_func, w_type);
        (w_func, w_type, w_frame)
    } else if !w_arg.is_null() && unsafe { pyre_interpreter::function::is_function(w_arg) } {
        let w_frame = create_spec_for_function(w_arg);
        (w_arg, pyre_object::PY_NULL, w_frame)
    } else {
        let w_type =
            pyre_interpreter::typedef::r#type(w_arg).map_or(pyre_object::PY_NULL, |ty| ty.as_ptr());
        let w_frame = create_spec_for_object(w_type);
        (pyre_object::PY_NULL, w_type, w_frame)
    }
}

fn lsprof_call(
    _space: PyObjectRef,
    w_self: PyObjectRef,
    frame: *mut pyre_interpreter::pyframe::PyFrame,
    event: &str,
    w_arg: PyObjectRef,
) -> Result<(), pyre_interpreter::PyError> {
    let Some(profiler) = W_Profiler::from_obj(w_self) else {
        return Ok(());
    };
    match event {
        "call" => {
            if !frame.is_null() {
                profiler.enter_call(unsafe { (*frame).fget_f_code() });
            }
        }
        "return" => {
            if !frame.is_null() {
                profiler.enter_return(unsafe { (*frame).fget_f_code() });
            }
        }
        "c_call" => {
            if profiler.builtins {
                profiler.enter_builtin_call(w_self, w_arg);
            }
        }
        "c_return" | "c_exception" if profiler.builtins => {
            profiler.enter_builtin_return(w_arg);
        }
        _ => {}
    }
    Ok(())
}

impl W_Profiler {
    fn ll_timer(&self) -> i64 {
        if self.w_callable.is_null() {
            return read_timestamp();
        }
        match pyre_interpreter::call::call_function_impl_result(self.w_callable, &[])
            .and_then(pyre_interpreter::baseobjspace::int_w)
        {
            Ok(value) => value,
            Err(err) => {
                let _roots = pyre_object::gc_roots::push_roots();
                let mut err = err;
                let slot = err.pin(&_roots);
                let repr = unsafe { pyre_interpreter::display::py_repr_wtf8(self.w_callable) };
                err.reload(&_roots, slot);
                let repr = repr.unwrap_or_else(|_| Wtf8Buf::from_string("<timer>".to_string()));
                err.write_unraisable_with_traceback(
                    w_none(),
                    &pyre_interpreter::wtf8_format!("while calling _lsprof timer ", repr),
                    w_none(),
                    true,
                    rustpython_wtf8::Wtf8::new(""),
                );
                0
            }
        }
    }

    fn write_barrier(&self) {
        let self_obj = self as *const Self as PyObjectRef;
        pyre_object::gc_hook::try_gc_write_barrier(self_obj as pyre_object::gc_hook::GCREF);
    }

    fn get_or_make_entry(
        &mut self,
        mut frame: PyObjectRef,
        make: bool,
    ) -> Option<*mut ProfilerEntry> {
        // `get_value` / `insert` hash the key, which can collect; the key is
        // rebuilt from the reloaded `frame` after each call.
        let found = pyre_object::with_roots!(frame => {
            let key: CodeKey = IdentityKey(frame);
            self.data.get_value(&key)
        });
        if let Some(entry) = found {
            return Some(address_as_ptr(entry));
        }
        if make {
            self.write_barrier();
            let mut entry = Box::new(ProfilerEntry::new(frame));
            let entry_ref = &mut *entry as *mut ProfilerEntry;
            // Publish `frame` through the custom owner trace before insertion.
            self.owned_entries.push(entry);
            let key: CodeKey = IdentityKey(frame);
            self.data.insert(key, address_from_ptr(entry_ref));
            return Some(entry_ref);
        }
        None
    }

    fn get_or_make_builtin_entry(
        &mut self,
        mut w_func: PyObjectRef,
        mut w_type: PyObjectRef,
        mut w_frame: PyObjectRef,
        make: bool,
    ) -> Option<*mut ProfilerEntry> {
        // Nested struct keys have no interior-field descr, so `(w_func, w_type)`
        // is two IdentityKey maps: func then type. Both layouts already lower.
        // `get_value` / `insert` hash their key, which can collect; every key
        // is rebuilt from the reloaded locals after each call.
        let found = pyre_object::with_roots!(w_func, w_type, w_frame => self
            .builtin_data
            .get_value(&IdentityKey(w_func)));
        let inner = match found {
            Some(addr) => address_as_ptr::<IdentityAddressDictStorage>(addr),
            None if make => {
                self.write_barrier();
                let mut inner = Box::new(RDict::new());
                let inner_ref = &mut *inner as *mut IdentityAddressDictStorage;
                self.owned_builtin_inners.push(inner);
                pyre_object::with_roots!(w_type, w_frame => self
                    .builtin_data
                    .insert(IdentityKey(w_func), address_from_ptr(inner_ref)));
                inner_ref
            }
            None => return None,
        };
        let inner = unsafe { &mut *inner };
        let found = pyre_object::with_roots!(w_type, w_frame => inner
            .get_value(&IdentityKey(w_type)));
        if let Some(entry) = found {
            return Some(address_as_ptr(entry));
        }
        if make {
            self.write_barrier();
            let mut entry = Box::new(ProfilerEntry::new(w_frame));
            let entry_ref = &mut *entry as *mut ProfilerEntry;
            self.owned_entries.push(entry);
            inner.insert(IdentityKey(w_type), address_from_ptr(entry_ref));
            return Some(entry_ref);
        }
        None
    }

    fn enter_context(&mut self, entry: *mut ProfilerEntry) {
        let previous = self.current_context.take();
        unsafe {
            (*entry).recursion_level += 1;
        }
        if self.subcalls
            && let Some(previous_context) = previous.as_ref()
        {
            let caller = previous_context.entry;
            let frame = unsafe { (*entry).frame };
            self.write_barrier();
            if let Some(subentry) = unsafe { (*caller).get_or_make_subentry(entry, frame, true) } {
                unsafe {
                    (*subentry).recursion_level += 1;
                }
            }
        }
        let ll_t0 = self.ll_timer();
        self.current_context = Some(Box::new(ProfilerContext {
            entry,
            ll_subt: 0,
            previous,
            ll_t0,
        }));
    }

    fn stop_context(&mut self, context: &mut ProfilerContext, entry: *mut ProfilerEntry) {
        let tt = self.ll_timer() - context.ll_t0;
        let it = tt - context.ll_subt;
        if let Some(previous) = context.previous.as_mut() {
            previous.ll_subt += tt;
        }
        unsafe {
            (*entry).stop(tt, it);
        }
        if self.subcalls
            && let Some(previous) = context.previous.as_ref()
        {
            let caller = previous.entry;
            let frame = unsafe { (*entry).frame };
            if let Some(subentry) = unsafe { (*caller).get_or_make_subentry(entry, frame, false) } {
                unsafe {
                    (*subentry).stop(tt, it);
                }
            }
        }
    }

    fn enter_call(&mut self, f_code: PyObjectRef) {
        if let Some(entry) = self.get_or_make_entry(f_code, true) {
            self.enter_context(entry);
        }
    }

    fn enter_return(&mut self, f_code: PyObjectRef) {
        let Some(mut context) = self.current_context.take() else {
            return;
        };
        if let Some(entry) = self.get_or_make_entry(f_code, false) {
            self.stop_context(&mut context, entry);
        }
        self.current_context = context.previous.take();
    }

    fn enter_builtin_call(&mut self, self_obj: PyObjectRef, w_arg: PyObjectRef) {
        let _roots = pyre_object::gc_roots::push_roots();
        let root_base = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self_obj);
        let _ = pyre_object::gc_roots::pin_root(w_arg);
        let (w_func, w_type, w_frame) =
            prepare_spec(pyre_object::gc_roots::shadow_stack_get(root_base + 1));
        let _ = pyre_object::gc_roots::pin_root(w_frame);
        let this = W_Profiler::from_obj(pyre_object::gc_roots::shadow_stack_get(root_base))
            .expect("profile hook owns a live Profiler");
        if let Some(entry) = this.get_or_make_builtin_entry(
            w_func,
            w_type,
            pyre_object::gc_roots::shadow_stack_get(root_base + 2),
            true,
        ) {
            this.enter_context(entry);
        }
    }

    fn enter_builtin_return(&mut self, w_arg: PyObjectRef) {
        let Some(mut context) = self.current_context.take() else {
            return;
        };
        let (w_func, w_type, w_frame) = prepare_spec(w_arg);
        if let Some(entry) = self.get_or_make_builtin_entry(w_func, w_type, w_frame, false) {
            self.stop_context(&mut context, entry);
        }
        self.current_context = context.previous.take();
    }

    fn flush_unmatched(&mut self) {
        let mut context = self.current_context.take();
        while let Some(mut active) = context {
            let entry = active.entry;
            self.stop_context(&mut active, entry);
            context = active.previous.take();
        }
    }

    fn stats(&self, factor: f64) -> PyObjectRef {
        let _roots = pyre_object::gc_roots::push_roots();
        let root_base = pyre_object::gc_roots::shadow_stack_len();
        for entry in self.data.values() {
            let entry = unsafe { &*address_as_ptr::<ProfilerEntry>(*entry) };
            if entry.callcount != 0 {
                let _ = pyre_object::gc_roots::pin_root(entry.stats(factor));
            }
        }
        for inner in self.builtin_data.values() {
            let inner = unsafe { &*address_as_ptr::<IdentityAddressDictStorage>(*inner) };
            for entry in inner.values() {
                let entry = unsafe { &*address_as_ptr::<ProfilerEntry>(*entry) };
                if entry.callcount != 0 {
                    let _ = pyre_object::gc_roots::pin_root(entry.stats(factor));
                }
            }
        }
        let items = (root_base..pyre_object::gc_roots::shadow_stack_len())
            .map(pyre_object::gc_roots::shadow_stack_get)
            .collect();
        pyre_object::w_list_new(items)
    }

    fn walk_owned_refs(&mut self, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
        fn visit(slot: &mut PyObjectRef, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
            if !slot.is_null() {
                f(slot as *mut PyObjectRef as *mut majit_ir::GcRef);
            }
        }

        fn walk_identity_address_map(
            map: &mut IdentityAddressDictStorage,
            f: &mut dyn FnMut(*mut majit_ir::GcRef),
            visit: fn(&mut PyObjectRef, &mut dyn FnMut(*mut majit_ir::GcRef)),
        ) {
            for (key, _) in map.iter_mut_for_trace() {
                let key_ptr = key as *const IdentityKey as *mut IdentityKey;
                visit(unsafe { &mut (*key_ptr).0 }, f);
            }
            f(map.entries_slot() as *mut majit_ir::GcRef);
            map.visit_indexes(&mut |slot| f(slot as *mut majit_ir::GcRef));
        }

        visit(&mut self.w_callable, f);
        walk_identity_address_map(&mut self.data, f, visit);
        walk_identity_address_map(&mut self.builtin_data, f, visit);
        for inner in &mut self.owned_builtin_inners {
            walk_identity_address_map(inner, f, visit);
        }
        for entry in &mut self.owned_entries {
            visit(&mut entry.frame, f);
            f(entry.calls.entries_slot() as *mut majit_ir::GcRef);
            entry
                .calls
                .visit_indexes(&mut |slot| f(slot as *mut majit_ir::GcRef));
            for subentry in &mut entry.owned_subentries {
                visit(&mut subentry.frame, f);
            }
        }
    }
}

mod profiler_methods {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_Profiler {
        #[staticmethod]
        fn __new__(
            cls: PyObjectRef,
            #[default(w_none())] w_callable: PyObjectRef,
            #[default(0.0f64)] time_unit: f64,
            #[default(1i32)] subcalls: i32,
            #[default(1i32)] builtins: i32,
        ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            pyre_interpreter::typedef::check_user_subclass(type_object(), cls)?;
            let callable = if unsafe { pyre_object::is_none(w_callable) } {
                pyre_object::PY_NULL
            } else {
                w_callable
            };
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(cls);
            let _ = pyre_object::gc_roots::pin_root(callable);
            let cls_slot = pyre_object::gc_roots::shadow_stack_len() - 2;
            let callable_slot = cls_slot + 1;
            // `objspace.py` `allocate_instance`: the builtin is the base
            // layout; a subclass is `typedef.py` `_getusercls` and enqueues
            // `__del__` from that class.
            Ok(W_Profiler::allocate_instance(
                W_Profiler {
                    ob: PyObject::default(),
                    subcalls: subcalls != 0,
                    builtins: builtins != 0,
                    w_callable: pyre_object::gc_roots::shadow_stack_get(callable_slot),
                    time_unit,
                    ..W_Profiler::default()
                },
                pyre_object::gc_roots::shadow_stack_get(cls_slot),
            ))
        }

        fn enable(
            &mut self,
            #[default(w_none())] w_subcalls: PyObjectRef,
            #[default(w_none())] w_builtins: PyObjectRef,
        ) -> Result<(), pyre_interpreter::PyError> {
            if self.is_enabled {
                return Ok(());
            }
            // `subcalls` and `builtins` are declared `bool`, so their truth
            // value is taken while the arguments are parsed -- before
            // `profiler_enable` reaches `use_tool_id`. Converting them after
            // the claim instead would leave the tool id held when `__bool__`
            // raises, and nothing could release it: `disable` returns early
            // while `is_enabled` is still false.
            let flag = |w: PyObjectRef| -> Result<Option<bool>, pyre_interpreter::PyError> {
                if unsafe { pyre_object::is_none(w) } {
                    Ok(None)
                } else {
                    Ok(Some(pyre_interpreter::baseobjspace::is_true(w)?))
                }
            };
            let mut w_builtins = w_builtins;
            let subcalls = pyre_object::with_roots!(w_builtins => flag(w_subcalls))?;
            let builtins = flag(w_builtins)?;
            // The tool id is claimed before any of the profiler's own state is
            // touched, so a second profiler's `enable` reports the conflict and
            // leaves the first one installed.
            pyre_interpreter::module::sys::vm::monitoring_use_tool_id(
                pyre_interpreter::module::sys::vm::MONITORING_PROFILER_ID,
                w_str_new_managed("cProfile"),
            )?;
            if let Some(value) = subcalls {
                self.subcalls = value;
            }
            if let Some(value) = builtins {
                self.builtins = value;
            }
            self.is_enabled = true;
            self.total_real_time -= read_real_time();
            self.total_timestamp -= read_timestamp();
            let ec = pyre_interpreter::call::getexecutioncontext()
                as *mut pyre_interpreter::PyExecutionContext;
            unsafe {
                (*ec).setllprofile(Some(lsprof_call), self as *mut Self as PyObjectRef)?;
            }
            Ok(())
        }

        fn disable(&mut self) -> Result<(), pyre_interpreter::PyError> {
            if !self.is_enabled {
                return Ok(());
            }
            pyre_interpreter::module::sys::vm::monitoring_free_tool_id(
                pyre_interpreter::module::sys::vm::MONITORING_PROFILER_ID,
            );
            self.is_enabled = false;
            self.total_timestamp += read_timestamp();
            self.total_real_time += read_real_time();
            let ec = pyre_interpreter::call::getexecutioncontext()
                as *mut pyre_interpreter::PyExecutionContext;
            unsafe {
                (*ec).setllprofile(None, pyre_object::PY_NULL)?;
            }
            self.flush_unmatched();
            Ok(())
        }

        /// `_lsprof.c profiler_clear` — settle the contexts still on the stack,
        /// then drop the accumulated entries.  `interp_lsprof.py`'s typedef
        /// publishes no `clear`, but `cProfile` and `test_cprofile` both call
        /// it, so the method belongs on the type.
        fn clear(&mut self) {
            self.flush_unmatched();
            self.data.clear();
            self.builtin_data.clear();
            self.owned_builtin_inners.clear();
            self.owned_entries.clear();
        }

        fn getstats(&self) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            let factor = if self.w_callable.is_null() {
                if self.is_enabled {
                    return Err(pyre_interpreter::PyError::runtime_error(
                        "Profiler instance must be disabled before getting the stats",
                    ));
                }
                if self.total_timestamp != 0 {
                    self.total_real_time / self.total_timestamp as f64
                } else {
                    1.0
                }
            } else {
                timer_factor_for_external_timer(self.time_unit)
            };
            Ok(self.stats(factor))
        }
    }
}

/// Drop the Rust-owned profiler bookkeeping.
///
/// # Safety
/// `obj` must be a GC-dead `W_Profiler`.
pub unsafe fn w_profiler_dealloc(obj: PyObjectRef) {
    unsafe {
        std::ptr::drop_in_place(obj as *mut W_Profiler);
    }
}

/// Walk `W_Profiler`'s indirect entry trees.
///
/// # Safety
/// `obj_addr` must point at a live `W_Profiler`.
pub unsafe fn w_profiler_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
    let profiler = unsafe { &mut *(obj_addr as *mut W_Profiler) };
    profiler.walk_owned_refs(f);
}

pyre_interpreter::py_module! {
    "_lsprof",
    interpleveldefs: {
        "Profiler" => profiler_methods::type_object(),
    },
    extra_init: |ns| {
        let _ = ns;
        let _ = stats_entry_methods::type_object();
        let _ = stats_subentry_methods::type_object();
    },
}

/// `_lsprof.Profiler`'s trace: `w_class`, then the entry trees. Mapdict
/// storage belongs to the `_getusercls` layout, not this base.
unsafe fn profiler_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
    let profiler = unsafe { &mut *(obj_addr as *mut W_Profiler) };
    f(std::ptr::addr_of_mut!(profiler.ob.w_class) as *mut majit_ir::GcRef);
    unsafe { w_profiler_custom_trace(obj_addr, f) };
}

/// User layout (`typedef.py` `_getusercls`): the base edges plus
/// `MapdictStorageMixin` storage. The entry trees live in `Vec`s, so this
/// hook walks them itself rather than inheriting fixed offsets.
unsafe fn profiler_user_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
    unsafe { profiler_custom_trace(obj_addr, f) };
    unsafe {
        pyre_interpreter::objspace::std::mapdict::instance_walk_boxed_storage(
            obj_addr as PyObjectRef,
            &mut |slot| f(slot as *mut majit_ir::GcRef),
        );
    }
}

/// The GC types this module owns, in `build_gc` registration order.
pub(crate) fn gc_types(types: &mut Vec<pyre_interpreter::importing::ModuleGcType>) {
    use pyre_interpreter::importing::{ModuleGcLayout, ModuleGcType};
    use pyre_object::lltype::PyreClassPyTypeOf;
    // `interp_lsprof.py` keeps the profiler's entry trees on the W_Root owner,
    // behind Rust vectors no inline offset can name. The user layout is a
    // child of this tid and adds the mapdict storage walk.
    types.push(ModuleGcType {
        descriptor: <W_Profiler as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::CustomTrace(profiler_custom_trace),
        destructor: Some(gc_destructor!(w_profiler_dealloc)),
    });
    types.push(ModuleGcType {
        descriptor: &W_PROFILER_USER_PYRE_CLASS_DESCRIPTOR,
        layout: ModuleGcLayout::CustomTrace(profiler_user_custom_trace),
        destructor: Some(gc_destructor!(w_profiler_dealloc)),
    });
    // The two stats result objects hold their code and call-list references in
    // inline fields and are not instantiable, so they register like any other
    // rclass owner.
    types.push(ModuleGcType {
        descriptor: <W_StatsEntry as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <W_StatsSubEntry as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_reads_are_nondecreasing() {
        let first = read_timestamp();
        let second = read_timestamp();
        assert!(first >= 0);
        assert!(second >= first);
    }

    #[test]
    fn real_time_uses_the_nonnegative_timestamp_clock() {
        assert!(read_real_time() >= 0.0);
    }

    #[test]
    fn profiler_entry_records_a_nonnegative_clock_interval() {
        let mut entry = ProfilerEntry::new(PY_NULL);
        entry.recursion_level = 1;
        let start = read_timestamp();
        let elapsed = read_timestamp() - start;
        entry.stop(elapsed, elapsed);
        assert!(entry.ll_tt >= 0);
        assert!(entry.ll_it >= 0);
    }
}
