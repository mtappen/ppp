# Experimentation Milestones & Implementation Plan

> **Status**: v2 (EGM-Reviewed & Implementation-Ready; grounded in [experimentation_requirements.md](experimentation_requirements.md) v3 and [experimentation_architecture.md](experimentation_architecture.md) v2).
> Structured into **6 vertical-slice milestones (M0–M5)** so `champ-w0` runs end-to-end by **M1**, with zero dependency inversions and concrete automated gates at every step.

---

## Milestone Dependency Graph

```mermaid
flowchart LR
    M0["M0: Config, MJCF,\nDeterminism, IK, C2\n& 50 Hz Safe-Retract"] --> M1["M1 (Vertical Slice):\nScoopEnv, Scenarios,\nTracing, Tools & champ-w0"]
    M1 --> M2["M2: Worktree CRN,\nClass 0/1 Gates,\nHoldout & Blinded Judge"]
    M2 --> M3["M3 (Phase 1 Done):\nStateless exp.py Guardrails,\n3 Waves & Phase 1 Exit"]
    M3 --> M4["M4 (Phase 2):\nRealistic RGB-D +\nWeights & Baseline DR"]
    M4 --> M5["M5 (Phase 3):\nTier A/B Hardware\nFaults & Triggered Hardening"]
```

---

## Phase 1: Lean Autonomous Experimentation Loop (Idealized `BeliefState`, Partitioned Active Bed)

### M0 — Prerequisite Compile, Default Config, Determinism & Smooth Motion Stack
**Goal**: Lock down physics/motion prerequisites and default thresholds before building `ScoopEnv`.
- **Prerequisite**: Compile `simulation/assets/gantry_scoop.xml` via `MUJOCO_GL=egl uv run python tools/sc_to_mjcf.py --sc data/Gantry_Scoop_Friction_Gantry.sc`.
- **Files to create / edit**:
  - Create `configs/experimentation.yaml`: Default Class 0/1 thresholds (`F_slam_max=12.0 N`, `F_scrape_max=4.0 N`, `e_max=0.05`, `T_max=25.0 s`, `S_max=3.0 g`, `C_max=2.5 N·s`, `KE_max`, `ik_cond_max=50.0`), CRN seeds, token/time budgets, escalation caps.
  - Create `configs/objective_prompt.md`: Locked Draft v1 natural-language objective (read-only to Builder).
  - Edit `scoop_sim/cohesion.py`: Add sorted `get_bond_state()` / `set_bond_state()` for deterministic DEM 1-bit bond-latch serialization; add `particle_diameter_scale` support to `load_food_preset()` scaling `semi_axes_m` by `s` AND `mass_kg` by `s**3` (preserving particle density); resolve `configs/food_presets.yaml` relative to package root.
  - Create `scoop_sim/control.py`: `RobotConfig` dataclass, verified singularity-damped IK (replacing the legacy `milestone1_scoop.py` IK prototype, verifying spoon-cup facing direction vs. `180°` cable-stop flip, `±175°` soft margin, `is_reachable()`), ~40-LOC `C²` quintic via-point blending, `AbortCause` enum, and 50 Hz scrape-tolerant Safe-Retract Reflex (reading `model.actuator_forcerange` directly; vertical-first `C²` splice + joint-space reverse fallback).
- **Verification Gate (`pytest`)**:
  - `test_cohesion_determinism`: Two subprocesses with different `PYTHONHASHSEED` and `OMP_NUM_THREADS=1` produce bit-identical particle `qpos` and `get_bond_state()`.
  - `test_bond_snapshot_roundtrip`: Saving/loading `mjData` + `get_bond_state()` mid-scoop on `sticky_black_beans` produces bit-identical continuation; `particle_diameter_scale=0.75` preserves density (`mass_kg` scaled by `0.75**3`).
  - `test_ik_and_quintic`: All interior points of the partitioned active bed (`z ≥ 118 mm`, `y ∈ [-435, -260] mm`) solve within `< 1 mm` error with correct spoon-cup facing and without hitting `±175°` stops; `C²` spline has continuous acceleration at via-points.
  - `test_safe_retract_reflex`: Forced rim slam triggers vertical-first retract (`z ≥ 185 mm`, `AbortCause.FORCE_LIMIT`); forced `IK_SINGULARITY` triggers joint-space fallback retract; light pan-floor scrape (`< 4.0 N`) does *not* false-trigger.

### M1 — Vertical Slice: `ScoopEnv`, Scenarios, Tracing, `ScoopToolkit` & `champ-w0` Baseline
**Goal**: Get a complete baseline policy (`champ-w0`) scooping end-to-end through `ScoopEnv` and `ScoopToolkit`, reusing `milestone1_scoop.py`.
- **Files to create / edit**:
  - Edit `pyproject.toml`: Add optional dependency group `exp = ["mcp>=1.0.0", "httpx>=0.27.0"]`.
  - Create `scoop_sim/env.py`: Plain `ScoopEnv` + frozen `BeliefState` dataclass (including `pan_grid_bounds_m`, `capture_arm_clear`, `pan_pose_m`, `bowl_pose_m`, `target_mass_g`, `tolerance_g`, `target_scoop_index`, `multi_scoop_k`) + `OracleBeliefAdapter` (returns cached clear-view heightmap when `capture_arm_clear=False`) + pre-settled snapshot cache keyed by `(scenario_hash, mjcf_hash, food_preset_hash, sim_git_sha)`.
  - Create `scoop_sim/scenarios.py`: Extract `build_food_scene_xml()` from `milestone1_scoop.py` loading via `mujoco.MjModel.from_xml_string()` (zero file races), `ScenarioSpec` (with `scrape_remaining: bool = False`), parameterized pan-fill/clump/depletion generator, and 4-point Feasibility Pre-Flight Gate (KE + `NaN`/tunneling, `≥ 1.5× m_target` unless `scrape_remaining`, `ik.is_reachable()`, literature bounds).
  - Create `scoop_sim/tracing.py`: Extract EGL renderer from `milestone1_scoop.py`, implement `~1 KB trace.json` (with `sim_git_sha`, `mjcf_hash`, `food_preset_hash`, reserved `sensor_seed`/`control_latency_ms`), archival `np.savez_compressed` (15 Hz `float32` `qpos` + gzipped resolved MJCF XML + `ScenarioSpec`), and **10-tile (2×5) `contact_sheet.png`** (8 canonical phase tiles + 2 peak-event tiles + 4-number kinematic strip). Refactor `milestone1_scoop.py` into a thin caller.
  - Create `scoop_sim/tools.py`: JSON-safe `ScoopToolkit` (`NaN -> null`, SI world-frame args, top-up cap scoped per target scoop, `STICKY_CLING_STALL` `< 2.0 g` or `< 5% target_mass_g`, `run_policy_tool(zone="core"|"scratch")`), tamper-proof `PolicyHarness` (0-call fast-path → Antigravity sub-instance escalation + `runs/budget.json` tracking), and thin stdio MCP wrapper (`scoop-sim mcp`, 1:1 per worker subprocess with timeout kill).
  - Create initial scenario suite `scenarios/pinned/` (6 stratified YAMLs across `dry_beans`, `cooked_black_beans`, `sticky_black_beans`, `cooked_jasmine_rice`, depleted/corner beds) and baseline `policy/core_tools/baseline_scoop.py` + `tests/policy/test_baseline_scoop.py`.
  - Edit `scoop_sim/cli.py`: Add `render` and `mcp` subcommands (keeping `run`, `tune`, `viewer`).
- **Verification Gate**:
  - `test_belief_forbidden_fields`: Asserts `BeliefState` exposes zero `FoodPreset` physics, raw particles, or mid-lift `on_spoon` mass; asserts `capture_arm_clear=False` returns cached heightmap; asserts JSON serialization converts `NaN` to `null`.
  - `test_feasibility_gate`: Rejects unreachable corner (`y = -515 mm`) and `< 1.5× m_target` (unless `scrape_remaining=True`); accepts all 6 pinned scenarios.
  - `test_trace_and_archive_replay`: Replaying `trace.json` matches mass/spillage to `1e-6`; rendering from archival `.npz` (with bundled gzipped XML) produces a valid 10-tile `contact_sheet.png` and MP4 without running physics.
  - End-to-end smoke run on `scenarios/pinned/` completes with `0` Class 0 violations and tags baseline `champ-w0`.

### M2 — Tier A Gates, Isolated Worktree CRN Runner, Sealed Holdout & Blinded Judge
**Goal**: Add rigorous head-to-head Champion-vs-Challenger statistical evaluation and the blinded wave-boundary VLM Judge.
- **Files to create / edit**:
  - Create `scoop_sim/eval.py`: Class 0/1 metrics (DLJ, work, impulses, `reflex_triggered`, `llm_calls_per_scoop`), parallel CPU CRN runner using isolated **`git worktree`** checkouts + fresh subprocesses (`OMP_NUM_THREADS=1`), Canary Screen → Two-Stage CRN Gate (`K=3`, expanding to fixed `K=7` only on `2/3` or mean regression), Auto `RE-ANCHOR` (hashing `scoop_sim/`, `assets/`, `configs/`), Promotion Decision Table (`Exploit` / `Refactor/Distill` parity / `Explore`), and Self-Contrastive Kinematic Diffs.
  - Create `scoop_sim/judge.py`: Strictly blinded `VLMClient` (strips version, wave, CoT, tool traces, pass/fail tags), order-swapped Champion-vs-Challenger JSON reconciliation (flip → `TIE` + Disagreement Clip), and passive `runs/anchors.jsonl` logger.
  - Seed 5 sealed holdout scenarios in external `$SCOOP_SIM_HOLDOUT_DIR` (outside Builder repo; activated from Wave 2 onward).
  - Edit `scoop_sim/cli.py`: Add `eval` subcommand.
- **Verification Gate (`pytest`)**:
  - `test_class0_and_crn_gate`: Verifies Class 0 auto-fail, `K=3 -> K=7` expansion without peeking, `Refactor/Distill` parity rule, and Auto `RE-ANCHOR` on mock `configs/` or `scoop_sim/` hash bump.
  - `test_worktree_isolation`: Runs two mock Git refs head-to-head without dirtying the active working tree or leaking `sys.modules`.
  - `test_judge_blinding_and_swap` (using mocked `VLMClient` for offline CI): Asserts Judge payload contains zero metadata/CoT/pass-fail tags, runs both `(A, B)` and `(B, A)`, and maps order-swap flip to `TIE` + anomaly clip.

### M3 — Stateless `exp.py` Guardrails, Autonomous Wave Loop & Phase 1 Exit Check
**Goal**: Close the full Dual-Cadence autonomous loop (`Builder` Inner Sprint → `scoop-sim promote` Wave-Boundary Audit) and complete Phase 1.
- **Files to create / edit**:
  - Create `scoop_sim/exp.py`:
    - `promote`: `git diff` write-scope guard (blocks edits outside `policy/` & `tests/policy/`, blocks `configs/objective_prompt.md`), Compression Gate (AST check banning `scenario_id` literals in `core_tools/`, 2-wave survival ledger `runs/skill_registry.json`, `scratch_skills/` ≤ 5 files), every-3rd-wave `scenarios/archive/` sweep, Wave 2+ `$SCOOP_SIM_HOLDOUT_DIR` check, 3-Wave Oscillation Lock (`runs/wave_history.json` tracking `(file, symbol)` & numeric params), `runs/budget.json` cap check, and markdown Wave Report with 2–3 anomaly clips.
    - `quorum`: Evidence Quorum ($\ge 2$ scenarios or $\ge 2$ seeds; Class 0 exempt) → 1–2 Sprint Bottlenecks + Self-Contrastive Diffs.
    - `rewind-probe`: On-demand replay of `trace.json` to `t_peak - 0.5 s` + 6-point local perturbation sweep → `Exploit` vs. taboo `Explore` verdict.
    - `feedback` & `triage`: Typed human feedback router (`hint|anchor|scenario_defect|global_principle`) and Provisional Quarantine (`<= 1/wave`, still counted as fail until human confirms).
    - Adversarial next-wave YAML generator (gated by `scenarios.py` feasibility).
  - Edit `scoop_sim/cli.py`: Add `promote`, `quorum`, `rewind-probe`, `feedback`, and `triage` subcommands.
- **Verification Gate (`pytest` + Phase 1 Exit Check)**:
  - `pytest`: `test_write_scope_guard`, `test_compression_ast_lint`, `test_quorum_and_oscillation_lock`, `test_rewind_and_probe`, `test_quarantine_counts_as_fail`.
  - Run **3 consecutive autonomous waves** (Wave 1 → Wave 3) demonstrating at least one `scratch_skills/` → `core_tools/` distillation promotion and human Wave Report review.
  - **Phase 1 → 2 Exit Check**: `core_tools/` completes a `K=3–5` multi-scoop episode with `hidden_food_preset=True` and varied particle diameter (`0.75` vs. `1.0` scale) on the partitioned bed with `0` Class 0 violations and per-scoop `|Δm| <= 5.0 g`, `m_spill <= 3.0 g`.

### M3.5 — Phase 1 Drift Remediation (`2026-12-12_DRIFT_REPORT.md`)
**Goal**: Close all Phase 1 telemetry, evaluation, feasibility, and CLI wiring gaps identified in `2026-12-12_DRIFT_REPORT.md` before full Phase 2 waves.
- **Files to edit / create**:
  - `scoop_sim/env.py`, `scoop_sim/control.py`, `scoop_sim/tools.py`: Propagate `peak_non_scrape_impulse_ns`, `mechanical_work_j`, `abort_cause`, `max_penetration_m`, `min_rim_clearance_m`, `solver_converged`, and non-archival `dlj` into `get_ground_truth_metrics()` / `PolicyHarness.run_episode()`; emit `COLLISION_IMPULSE`, `SENSOR_INVALID`, and runtime `TIMEOUT`; persist `tokens` and `wall_clock_s` in `runs/budget.json`.
  - `scoop_sim/scenarios.py` & `scenarios/exit_check/`: Validate food-physics parameters against literature bounds (`food_physics_research.md`) in `check_scenario_feasibility()`; add `K=3` hidden-preset Phase 1 → 2 exit-check scenario YAMLs (`particle_diameter_scale` `0.75` and `1.0`).
  - `scoop_sim/eval.py`: Check `solver_converged` in Class 0; store `min_rim_clearance_m` on `TrialEval` and contrastive diffs; hash all files in `assets/` for `compute_reanchor_hash()`; expand `_paired_mean_regressed()` to cover `spilled_g`, `peak_impulse_ns`, `mechanical_work_j`, and `reflex_triggered` rate; add `run_canary_screen()`.
  - `scoop_sim/exp.py` & `scoop_sim/cli.py`: Extract actual `(file, symbol)` diffs for `check_oscillation_lock()` in `promote`; wire `--eval-json` / `--pinned-eval-json` / `--holdout-eval-json`, `select_anomaly_clips()`, `Next-Wave Plan`, and `check_escalation_triggers()` (including `calibration_wave_cadence`) into `promote`; wire `--canary` and `needs_reanchor()` into `eval`.
- **Verification Gate (`pytest`)**: Full `simulation/tests/` suite passes with new unit tests for every remediated drift item.

---

## Phase 2: Realistic RGB-D + Bowl Scale & Baseline Sim-to-Real DR

### M4 — `RgbdBeliefAdapter`, Realistic Depth Degradation & Domain Randomization
**Goal**: Swap Phase 1's oracle observation adapter for realistic overhead RGB-D + bowl load cell without changing `BeliefState` or rewriting `policy/core_tools/`.
- **Key Deliverables**:
  - Update `simulation/docs/simulator_design.md` to add overhead RGB-D alongside `overhead_cam`.
  - Implement `RgbdBeliefAdapter` in `scoop_sim/env.py` using `renderer.enable_depth_rendering()` / `disable_depth_rendering()` + stainless-steel specular/multipath & black-bean IR dropout masks (`pan_valid_mask`), lighting/exposure jitter, camera extrinsic jitter ($\pm 2^\circ, \pm 5\text{ mm}$), `20–80 ms` latency ring buffer, and food-physics DR.
  - Register Phase 2 active-perception tools (`clear_camera_view()`, `inspect_spoon()`, `tare_bowl_scale()`) in `scoop_sim/tools.py`.
  - Auto `RE-ANCHOR` Champion on Phase 2 and run autonomous waves until `core_tools/` recovers `50 g ± 5 g` accuracy.
- **Verification Gate**: Zero changes to `BeliefState` field signatures; `core_tools/` passes Pinned + Holdout suites under realistic RGB-D dropouts and `20–80 ms` latency.

---

## Phase 3: Minimal Visibility, Structured Hardware Degradation & Triggered Hardening

### M5 — Tier A/B Hardware Faults, Full-Pan Expansion & Optional Hardening
**Goal**: Stress-test policy resilience under gantry wear/faults and expand to full-pan geometry.
- **Key Deliverables**:
  - Implement `DegradedHardwareWrapper` injecting **Tier A recoverable faults** (idler-encoder slip + `recalibrate_gantry()`, bevel-wrist backlash, 20–40% torque derating, load-cell zero drift, partial lens occlusion/steam, container nudges) and **Tier B unrecoverable faults** (actuator jam, dropped spoon, camera blackout → `safe_halt()`).
  - Add ~25-line `GymScoopWrapper(gymnasium.Env)` if Phase 3 RL training is activated; plug full quarter-hotel-pan geometry (`z = 95 mm`, `y = -525 mm`) into `scenarios.py` once Phase 0 CAD/IK reachability is resolved.
  - **Activate Deferred Hardening (Only If Diagnostics Trigger)**: 3D VARP trajectory overlays, 10–15 clip Golden Anchor Bank (pre-seeded from `runs/anchors.jsonl`) + $\ge 85\%$ concordance freeze gate, multi-lineage Behavioral Archive, Stepping-Stone Bridge synthesis, and 1,500-particle cross-fidelity DEM milestone gates.
- **Verification Gate**: Policy completes Tier A fault waves within accuracy/spillage targets and triggers clean `safe_halt()` on 100% of Tier B faults without thrashing.
