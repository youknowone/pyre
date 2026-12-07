# Closure roadmap: flatten-graph / Path 4 (#238) / `pc_map` (#73) — Residual

**Status (2026-12-07): mostly retired.** Phases 1–7 from the 2026-07 closure
roadmap have landed; the full session history lives in git log, and active
tracking lives in `pyre/rework.md`.

## Retired (zero live code hits)

`stack_slot_color_map`, `local_slot_color_map`, `pair_walker_slot`,
`filter_cross_slot_coalesce_pairs`, `walker_slot_for_variable`,
`kept_stack_has_boxed_int_hazard`, `drive_bridge_framestack_walk`, and runtime
`metadata.pc_map` are deleted. The register-section `color == semantic` gate of
`reconstruct_inline_recipe` is gone with them. `walker_slot_for_variable`
survives only as a name in two doc comments on the `_with_pairs` allocators in
`pyre/pyre-jit/src/jit/regalloc.rs`.

## Remaining residual surface

- `semantic_ref_slot_for_reg_color` (`pyre/pyre-jit-trace/src/state.rs`)
- `restore_guard_failure_values` (`jit_state.rs` / `pyre/pyre-jit-trace/src/state.rs`)
- `derive_pc_live_indices_from_sparse` + compile-time exit-recovery `pc_map` (`pyre/pyre-jit/src/jit/codewriter.rs`)
- `perform_register_allocation_with_pairs` / `perform_register_allocation_all_kinds_with_pairs` (`pyre/pyre-jit/src/jit/regalloc.rs`)

## Settled do-not-retry verdicts

- **`#209` dense→sparse `pc_map` migration is refuted:** guard-liveness needs
  carry-forward semantics that a sparse map cannot supply; key resume/liveness
  by jitcode PC (`blackhole.py` model) instead.
- **Do not relax an unexercisable decline.** The 2026-07-10 census (4264
  recipe reconstructions: 4257 through the vable-array branch, 7 int/float-bank
  declines, 0 through the register-section branch) is why the
  `color == semantic` gate was never relaxed in place; it was deleted instead.
  The numbers describe that tree, not the current one. The rule they
  established still holds: an inert relaxation of a decline nothing exercises
  is not landed in the resume zone.
