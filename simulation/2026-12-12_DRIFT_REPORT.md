## docs/experimentation_requirements.md (Phase 1 Scope)

### Critical Evaluation & Telemetry Plumbing Gaps (Incomplete Models / Silent Defaults)
- **Class 0 & Class 1 metrics dropped between `ScoopEnv`, `PolicyHarness`, and `evaluate_trial()` (§6.2, §3.1)**:
  - `ScoopEnv.get_ground_truth_metrics()` (`scoop_sim/env.py`) and `PolicyHarness.run_episode()` (`scoop_sim/tools.py`) do not emit `peak_non_scrape_impulse_ns`, `mechanical_work_j`, `abort_cause`, `max_penetration_m`, or solver-convergence status.
  - Consequently, in `scoop_sim/eval.py:run_suite_crn()` / `evaluate_trial()`, `peak_impulse_ns` and `mechanical_work_j` silently default to `0.0` (bypassing the `C_max_ns` Class 1 gate), `abort_cause` silently defaults to `"NONE"` (bypassing the Class 0 `JOINT_LIMIT` crash check), and `max_penetration_m` / solver convergence are never checked.
  - When `save_archival=False` (the default for `run_suite_crn()` and `scoop-sim eval`), `recording` is `None`, causing `compute_dlj()` to return `0.0` (disabling paired CRN `|dlj|` non-inferiority checks and DLJ contrastive diffs). Even with `save_archival=True`, `run_suite_crn()` only loads `t` and `qpos` from `archive.npz` and omits `kinematics_summary`.
- **Budget telemetry never records tokens or wall-clock time (§6.3 #5)**:
  - `PolicyHarness.run_episode()` (`scoop_sim/tools.py`) calls `_atomic_update_budget()` without passing `tokens` (always `0`) and `_atomic_update_budget()` never writes `wall_clock_s`. As a result, `check_budget_cap()` (`scoop_sim/exp.py`) always reads `total_tokens=0` and `wall_clock_s=0.0` from `runs/budget.json`.

### Logic Shortcuts & Unwired CLI/Orchestration Gates
- **`scoop-sim promote` stubs out oscillation lock and wave report data (§2.2, §2.3)**:
  - `scoop_sim/cli.py` calls `check_oscillation_lock(..., current_changes=[])` with an empty change list and no `numeric_params`, making the 3-wave oscillation lock a no-op via CLI.
  - `scoop_sim/cli.py` calls `generate_wave_report(wave=args.wave, active_evals=[], ...)` with empty evals and no `pinned_evals`, `holdout_evals`, `llm_calls_trend`, or `anomaly_clips`.
- **Automatic `RE-ANCHOR` not wired (§2.2 #4)**:
  - `needs_reanchor()` is defined in `scoop_sim/eval.py` but never invoked in `scoop_sim/cli.py` or any runner to automatically re-run Champion when `scoop_sim/`, `assets/`, or `judge` changes. Also, `compute_reanchor_hash()` only hashes `simulation/assets/gantry_scoop.xml` rather than all files under `assets/`.
- **Blinded Wave-Boundary Judge not wired into `eval` / `promote` (§2.2 #3, §6.2)**:
  - `scoop_sim/cli.py:eval` calls `decide_promotion()` without passing `judge_verdict` (always `"SKIPPED"`) and never invokes `scoop_sim/judge.py`.
  - No automated helper selects/attaches the 2–3 anomaly/disagreement clips required for every Wave Report (§2.2 #6, §6.2 #2); `anomaly_clips` must be passed manually, and `generate_wave_report()` (`scoop_sim/exp.py`) omits a "Next-Wave Plan" section.

### Missing Features (Phase 1 Scope)
- **Canary Screen (§2.1)**: No canary-screen runner or 5-regression-canary selector (1 seed on Active Wave + 5 high-leverage regression canaries) exists in `scoop_sim/eval.py` or `scoop_sim/cli.py`.
- **Autonomous Dual-Cadence Orchestrator & Escalation Triggers (§2.1, §2.2, §2.3, §6.3)**: Individual stateless primitives exist in `scoop_sim/exp.py`, but there is no autonomous sprint/wave loop that tracks 2 consecutive `Exploit` failures to auto-spawn `Explore` branches, enforces the 2–3 micro-step sandbox budget, or triggers escalation pauses on 3-Tier stall exhaustion, `calibration_wave_cadence` (defined in `configs/experimentation.yaml` but never read in `scoop_sim/`), or Phase 1 → 2 transition readiness.
- **Phase 1 → 2 Exit Check (§3.3 #1)**: Although `ScenarioSpec` supports `multi_scoop_k`, `hidden_food_preset`, and `particle_diameter_scale`, no `K=3–5` multi-scoop exit-check scenario YAML (hidden food preset + `6 mm` vs. `8 mm` diameter) or exit-check runner exists; all YAMLs in `scenarios/pinned/` and `scenarios/active/` have `multi_scoop_k: 1` and `hidden_food_preset: false`.
- **Scenario disturbances unused (§4)**: `ScenarioSpec.disturbances` is parsed and serialized (`scoop_sim/scenarios.py`, `scoop_sim/tracing.py`), but never applied or simulated in `ScoopEnv` or `build_scene_xml_string()`.
- **Calibrated parameter bounds check incomplete (§4 #4)**: `check_scenario_feasibility()` (`scoop_sim/scenarios.py`) only checks `particle_diameter_scale in [0.5, 2.0]` and preset name existence; it does not validate food physics parameters (`cohesion_jkr`, `spoon_adhesion`, `friction_slide`, `friction_roll`, `break_dist_m`) against literature bounds from `docs/food_physics_research.md`.
- **Unused `AbortCause` variants and runtime `T_max` abort (§3.1)**: `AbortCause.COLLISION_IMPULSE` and `AbortCause.SENSOR_INVALID` are defined in `scoop_sim/control.py` but never emitted by `SafeRetractReflex` or `ScoopEnv`. Episode timeout `T_max` is only evaluated post-hoc in `eval.py`, never aborted at runtime with `AbortCause.TIMEOUT` during stepping.

### Architectural & Behavioral Divergences
- **Mid-stroke Rewind-and-Probe vs. command-boundary rewind (§2.3 #2, §5)**: `rewind_and_probe()` (`scoop_sim/exp.py`) computes `t_rewind = max(0, t_peak_event - 0.5)`, but restores a snapshot at the start of the whole macro command (`target_idx`) rather than rewinding 0.5 s before failure mid-stroke (for single-stroke episodes, it always rewinds to `t = 0.0`).
- **Class 1 paired CRN non-inferiority & reflex penalty scope (§3.1, §6.2 #1)**:
  - `eval.py:_paired_mean_regressed()` checks paired CRN mean non-inferiority only on `portion_err_g` and `|dlj|`, omitting `spilled_g`, `peak_impulse_ns`, `cycle_time_s`, `mechanical_work_j`, `reflex_triggered`, and `llm_calls_per_scoop`.
  - `reflex_triggered=True` is not applied as a Class 1 gate penalty in `evaluate_trial()` or `decide_promotion()` (it only affects `_trial_score()` for contrastive diffs and tier-0 judge sampling).
- **Self-Contrastive Kinematic Diffs fields (§2.3)**: `compute_contrastive_diffs()` (`scoop_sim/eval.py`) omits `lift_pitch_rate` and `min_rim_clearance` (neither is tracked on `TrialEval`).
- **`BeliefState` field naming (§3.2)**: Implemented as `pan_pose_m` + `bowl_pose_m` (instead of `container_poses`) and `joint_q` + `joint_q_err` (instead of `joint_states`), plus additional operational fields (`pan_grid_bounds_m`, `capture_arm_clear`, `target_mass_g`, `tolerance_g`, `target_scoop_index`, `multi_scoop_k`, `last_scoop_delta_g`, `stroke_index`, `elapsed_s`).
- **Active Wave scenario count (§2.2 #2)**: `scenarios/active/` currently contains 10 scenarios (`w2_01`–`w2_10`), exceeding the specified 5–8 scenarios per Active Wave.

### Coverage Drift (Implemented Code Outside Phase 1 Spec)
- **Phase 2 RGB-D / DR & perception primitives already implemented (§7)**: Contrary to §7 ("Explicitly Deferred Out of Phase 1"), `RgbdBeliefAdapter`, `DomainRandomizationConfig`, `clear_camera_view()`, `inspect_spoon()`, `tare_bowl_scale()`, and `tests/test_m4_rgbd_dr.py` are already present in `scoop_sim/env.py` and `scoop_sim/tools.py`.
- **Unreferenced `session` CLI interface**: `scoop-sim session` (`session_start`, `session_step`, `session_finish` in `scoop_sim/cli.py` and `scoop_sim/tools.py`) is not documented in `docs/experimentation_requirements.md`.
