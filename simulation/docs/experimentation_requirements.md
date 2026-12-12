# Experimentation Plan & Requirements

> **Status**: v3 (Domain-Expert + EGM Brainstorm Consensus — Architecture-Ready). Living document in the three-doc experimentation suite (`simulation/docs/`):
> 1. `experimentation_requirements.md` (this document) — Requirements & Plan
> 2. `experimentation_architecture.md` — Technical Architecture *(next)*
> 3. `experimentation_milestones.md` — Milestones & Phases *(upcoming)*

---

## 1. Vision & Core Objective

Build a **lean, autonomous, self-recovering simulation experimentation system** grounded in the robot designs in this repository (v1 scoped to the Gantry Scoop Robot in `simulation/` and `cad/`, behind a clean robot/env adapter for future CAD designs).

- **Primary Goal**: Progressively evolve a robust **agentic scooping policy**—running as an **Antigravity sub-instance** equipped with skills and discrete tools—until it can reliably complete increasingly challenging hotel-pan scooping scenarios, progressively distilling recurring behaviors into compact deterministic tools (trending toward a 0-LLM-call fast-path on nominal scoops, escalating to the macro LLM on anomalies or `ABORT_CAUSE`).
- **Core Design Principle**: Maximize **autonomous momentum, clear physical direction, and self-recovery** during iteration, while enforcing lightweight, code-level invariants that prevent reward hacking, one-off feedback whipsaw, and Phase 1 → 2 dead-ends.

---

## 2. Dual-Cadence Loop (Fast Inner Sprint → Wave-Boundary Audit)

To avoid suffocating discovery with synchronous committees while preserving rigor, experimentation runs at **two cadences** with **2 core roles** (**Builder** and **Promoter/Skeptic**):

### 2.1 Inner Loop — Fast Autonomous Sprint (Builder)
- **Single Sprint Objective**: Each sprint targets **at most 1–2 Top Bottlenecks** synthesized from recurring failure signatures.
- **Two-Zone Workspace (`scratch_skills/` vs. `core_tools/`)**:
  - During a sprint, the Builder prototypes freely on a Git branch in `scratch_skills/` (capped at $\le 5$ active files per sprint to avoid tool-selection bloat).
  - **Zero VLM Judge, zero audit committee, zero monotonic regression lock mid-sprint.**
- **Fast Multi-Fidelity Screening**:
  - *Canary Screen*: 1 seed on Active Wave + 5 high-leverage regression canaries (headless quantitative Tier A checks only).
  - *Paired CRN Validation*: Survivors run on identical Common Random Numbers (CRN) seeds with a strict two-stage rule to prevent peeking: at $K=3$, advance on `3/3`, reject on `0/3` or `1/3`, and expand to fixed $K=7$ *only* on `2/3` or borderline cases (requiring $\ge 6/7$ and non-inferior paired CRN mean vs. Champion).
- **Bounded Multi-Hypothesis Git Sandbox**:
  - Keep the tagged **Production Champion** (`champ-wN`) untouched while permitting three branch types:
    - **`Exploit`**: Targeted fix/tuning to beat Champion on Active Wave.
    - **`Refactor / Distill`**: Granted a 2–3 micro-step internal sandbox; promotes on **performance parity** (`pass_rate >= champion - 2%`, `0` Class 0 violations) **plus** strictly fewer LLM calls/tokens per scoop or fewer active skills/LOC.
    - **`Explore` (Escape Hatch)**: Auto-spawned after 2 consecutive `Exploit` failures; allowed to fork from Champion or a prior clean tag with a 2–3 micro-step valley-crossing budget before facing promotion.

### 2.2 Outer Loop — Wave-Boundary Promotion, Compression & Dream Pass (Promoter/Skeptic)
Executed *only* when a Challenger is ready for Wave Promotion or on Stall:
1. **Compression Gate**: Proven patterns from `scratch_skills/` (surviving 2+ waves) are refactored into typed, unit-tested Python modules in `core_tools/` (zero scenario-ID branching), and `scratch_skills/` is pruned/archived.
2. **3-Suite Evaluation**:
   - **Active Wave** (5–8 scenarios)
   - **Pinned Regression Set** (5–8 failure-mode stratified scenarios; full historical archive every 3rd wave or phase boundary)
   - **Mini Sealed Holdout** (5 fixed scenarios stored outside the Builder's read path, evaluated from Wave 2 onward at promotion only — ~15 s CPU)
3. **Blinded Wave-Boundary Judge** (see §6.2) + **Adversarial Next-Wave Expansion** (gated by §4 Feasibility checks).
4. **Automatic `RE-ANCHOR`**: Whenever `scoop_sim/`, `assets/`, or `judge/` `git_sha` changes vs. the Champion's last eval, automatically re-run the Champion head-to-head on identical CRN seeds before scoring the Challenger.
5. **Write-Scope Isolation**: Builder/Policy agents may only edit policy artifacts (`scratch_skills/`, `core_tools/`, policy prompt) and tool unit tests; `scoop_sim/`, `eval/`, `judge/`, and Pinned/Holdout suites are **read-only**.
6. **Human Iteration Report**: Concise summary of changes, CRN scorecard (Active / Regression / Holdout), `llm_calls_per_scoop` distillation trend, **2–3 auto-attached anomaly/disagreement clips**, and next-wave plan.

### 2.3 Anti-Whipsaw Feedback & Autonomous Stall Recovery
- **Evidence Quorum**: Never mutate global policy/tools from a single seed or single scenario (exempting **Class 0 catastrophic physics/safety violations**, which are immediately actionable). Require recurrence across $\ge 2$ scenarios or $\ge 2$ seeds.
- **Typed Human Feedback Routing**: Human spot-check comments are classified before entering the loop:
  - `Hypothesis Hint` → tested on an `Explore` branch (must still beat Champion globally).
  - `Anchor Label` → passively appended to `anchors.jsonl` (zero Phase 1 overhead; pre-seeds Phase 2+ Judge calibration).
  - `Scenario Defect` → quarantines/fixes the scenario.
  - `Global Principle` → updates the natural-language objective (via §6.1) or adds a parameterized scenario family to the Pinned Regression Set.
- **3-Wave Oscillation Lock**: If a proposal reverses an edit from the last 3 waves, block direct mutation and run a paired A/B check or surface the trade-off to the human.
- **Self-Contrastive Kinematic Diffs**: Provide clear physical direction by contrasting the policy's *own* highest- vs. lowest-scored rollouts (e.g., peak DLJ, lift pitch-rate, rim clearance) rather than vague text critiques.
- **Graduated Stall Recovery (Before Paging Human)**:
  1. *Local Hill-Climb* (Attempts 1–2 on `Exploit`).
  2. *`mjData` Rewind-and-Probe + Taboo `Explore` Fork* (Attempt 3): Rewind 0.5 s before failure (using persisted `mjData` + DEM bond-latch state) to test whether a local parameter fix exists; if not, fork a clean-slate `Explore` branch banning the stalled failure signature.
  3. *Provisional Scenario Quarantine*: If a single new adversarial scenario stumps all branches while the rest of the wave passes, tag it `QUARANTINED_PENDING_HUMAN` (capped at $\le 1$ scenario/wave; **still counts as a fail** until human confirms `Scenario Defect`, preventing cherry-picking).

---

## 3. Policy Requirements & Outer Optimization Loop (Antigravity Sub-Instance)

### 3.1 Control Cadence, Runtime Reflex & Extensible MCP/Tool Boundary
- **Extensible MCP / Tool Boundary**: Expose the simulation to the policy sub-instance through a clean, extensible tool interface so observation and control layers swap cleanly across phases.
- **Macro / Phase-Level Control**: Policy operates at macro/phase level (1–3 LLM calls/scoop, trending toward a 0-call `core_tools/` fast-path on high-confidence nominal scoops). High-frequency LLM delta streaming is forbidden.
- **Verified Smooth Motion Stack (Phase 1 Requirement)**:
  - Upgrade from `milestone1_scoop.py`'s hard-coded joint waypoints and piecewise stop-and-go cosine segments to: (a) a **verified, joint-limit-aware, singularity-damped IK solver** (handling `Wrist_Pitch = 0` collinearity), and (b) lightweight **`C²` quintic via-point blending** (~40 lines, shared by nominal motion and safe-retract). *(Defer full TOPP-RA/MPC.)*
- **Multi-Stroke & Retry Loop-Breaker**: Allow multi-stroke top-ups and shake retries within $T_{\max}$ (capped at max 2 top-ups per target scoop, max 2 shakes). Abort shakes early if consecutive bowl-mass delta `< 2.0 g` (or `< 5%` of `target_mass_g`), returning `ABORT_CAUSE = STICKY_CLING_STALL`.
- **50 Hz Low-Level Safe-Retract Reflex**:
  - Triggers on hard rim/wall slam (`F_normal > F_slam_max` for `> 10 ms`) or sustained servo stall (`|q_cmd - q_actual| > e_max` for `> 150 ms` at `≥ 95%` `forcerange`), while **exempting** light controlled pan-floor sliding (`F_normal < F_scrape_max`, low normal impact velocity).
  - Executes a **vertical-first `C²` retract** (curl spoon slightly up + lift `+Z` clear of pan rim before any `X/Y` transit) and returns a typed `ABORT_CAUSE` enum (`FORCE_LIMIT`, `COLLISION_IMPULSE`, `TORQUE_SATURATION`, `IK_SINGULARITY`, `JOINT_LIMIT`, `STICKY_CLING_STALL`, `SENSOR_INVALID`, `TIMEOUT`) to the macro policy.
  - **Anti-Gaming Telemetry**: Log `reflex_triggered=True` as a Class 1 penalty + mandatory Judge sample (Class 0 fail if triggered $> K$ times) so policies cannot learn to slam into rims and rely on the reflex.

### 3.2 Code-Enforced `BeliefState` Dataclass (Zero-Bureaucracy Phase 1 → 2 Bridge)
- Enforce observability strictly at the Python `ScoopEnv` boundary (no LLM Observability Auditor):
  - `ScoopEnv` emits a plain Python `@dataclass` (`BeliefState`) containing **only sensor-reconstructible fields**: `pan_heightmap_m`, `pan_valid_mask` (mask/`NaN`-safe from Day 1, even if all-`True` in Wave 1), `container_poses`, `joint_states`, `bowl_mass_g`, and `abort_cause`.
  - **Pre-Scoop Capture Discipline**: Pan heightmap updates are only guaranteed un-occluded when the arm is clear of the pan, not mid-scoop.
  - **Explicit Forbidden-Field List**: `ScoopEnv` **never** exposes `JKR Δγ`, friction `μ`, bulk density `ρ_b`, raw particle arrays, or mid-lift `on_spoon` mass to the policy.

### 3.3 Outer Optimization Loop — Progressive Visibility & Reliability
1. **Phase 1 — Idealized `BeliefState` (Current Focus)**:
   - Populate `BeliefState` from noiseless ground truth on the current partitioned active bed (`z ≥ 118 mm`, `y ≥ -435 mm`).
   - **Lightweight Phase 1 → 2 Exit Check**: Before transitioning to Phase 2, `core_tools/` must pass a fast $K=3\text{–}5$ multi-scoop episode with a **hidden** food preset and varied particle diameter (`6 mm` vs. `8 mm`) on the partitioned bed.
2. **Phase 2 — Realistic RGB-D + Weights & Baseline Sim-to-Real DR**:
   - Swap the upstream adapter to **overhead RGB-D** + optional **bowl load cell / weights** + low-cost proprioceptive load proxy (`|q_cmd - q_actual|`). *(Update `simulator_design.md` to add RGB-D.)*
   - Launch Phase 2 with **realistic RGB-D degradation** (never clean z-buffers): stainless-steel specular/multipath depth dropouts (`pan_valid_mask`), black-bean IR absorption dropouts, lighting/exposure shifts, camera extrinsic jitter ($\pm 2^\circ, \pm 5\text{ mm}$), `20–80 ms` latency, and food-physics DR.
3. **Phase 3 — Minimal Visibility & Structured Hardware Degradation**:
   - **Tier A (Recoverable — Must Complete)**: Idler-encoder drift (recoverable via fiducials / `recalibrate_gantry()`), bevel-wrist backlash, 20–40% servo torque derating, load-cell zero drift, partial lens occlusion/steam, container nudges.
   - **Tier B (Unrecoverable — Must Detect & Safely Halt)**: Actuator stall/jam, dropped spoon, total camera blackout (clean safe-halt rewarded; false abort on Tier A or thrashing on Tier B penalized).

---

## 4. Scenario Requirements & Automated Feasibility Gate

- **Wave 1 Workspace**: Current partitioned active bed (`z ≥ 118 mm`, `y ≥ -435 mm`). Full quarter-hotel-pan expansion (`z = 95 mm`, `y = -525 mm`) plugs into the same feasibility gate once Phase 0 CAD/IK reachability is resolved.
- **Parameterized Variations**: Fill level (full, half, depleted), spatial placement (centered, edge/wall, post-scoop craters), cohesion/food presets (dry beans, cooked black beans, sticky rice), and disturbances.
- **Automated Feasibility Pre-Flight Gate**: Every generated scenario must pass before entering a wave:
  1. **Settled stability**: Post-settle KE below threshold; no NaN, tunneling, or ejection.
  2. **Mass sufficiency**: Reachable food mass $\ge 1.5 \times m_{\text{target}}$ (unless explicitly tagged as scrape-remaining).
  3. **Kinematic reachability**: Target food centroid/peak inside the verified 6-DOF reachable workspace.
  4. **Calibrated parameter bounds**: Within literature-grounded bounds (`food_physics_research.md`).

---

## 5. Interface, Determinism & Compact Trace Storage

- **No Raw Video Storage**: Never store full rendered videos for all runs.
- **Bit-Exact Determinism (Phase 1 Prerequisite for CRN & Replay)**:
  - Pin `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` and per-env `np.random.Generator` in parallel workers, and sort `active_bonds` during snapshot serialization in `scoop_sim/cohesion.py`.
  - Serialize the **DEM 1-bit bond-latch state** inside `mjData` snapshots so mid-scoop `Rewind-and-Probe` preserves active sticky bonds.
- **Lean Two-Level Storage**:
  - **Every Run (Inner Sprint & Eval)**: Persist `~1 KB trace.json` (pinned to `sim_git_sha`, `mjcf_hash`, `food_preset_hash`, `policy_git_sha`, physics seed, reserved `sensor_seed`/`control_latency_ms` fields, and exact executed low-level commands—never re-invoking the LLM on replay) + `summary.json`. Note honestly that `trace.json` replay is `git_sha`-pinned.
  - **Promoted Champions, Quarantined Scenarios & Escalated Runs Only**: Additionally save a compact `np.savez_compressed` 15 Hz `float32` `qpos` dump + gzipped resolved MJCF XML + `ScenarioSpec` + `contact_sheet.png` so archival video reconstruction survives future simulator physics/DOF upgrades forever.

---

## 6. Policy Objective, Gate Split & Lean Blinded Judge

### 6.1 Natural-Language Policy Objective
- **Draft v1 Objective**: *"Scoop the target weight of food from the hotel pan and deposit it cleanly into the bowl. Aim to hit the target weight as closely as possible with minimal spillage, using smooth, fluid, human-like motion—allowing light, controlled pan-floor contact when needed for depleted pans while avoiding jerky reversals, excessive force, or slamming/jamming into container rims—while keeping total cycle time reasonably low. If an unrecoverable hardware fault occurs, detect it and halt safely."*
- **Trade-Off Priority Order**: (1) Weight accuracy & minimal spillage (and safe halt on Tier B faults) → (2) Smooth, safe, human-like motion → (3) Cycle time / speed.
- **Human-Reviewed Prompt Evolution**: Proposed objective prompt edits always require human approval with 3 motivating failure clips and an explicit label (`Clarification` | `Relaxation` | `Tightening`).
- **Authority Hierarchy**: Hard Gates + Calibrated Judge govern wave promotion; `simulator_design.md §6.2`'s RL reward $R$ is strictly a downstream Phase 3 RL proxy.

### 6.2 Class 0 / Class 1 Gate Split & Lean Wave-Boundary Judge
1. **Tier A — Headless Quantitative Gates (100% of runs)**:
   - **Class 0 Catastrophic Invariants (Zero Tolerance)**: Physics health (mass conservation, solver convergence, zero tunneling/explosion), joint-limit crash, hard cycle-time stall ceiling $T_{\max}$, excessive reflex triggers, Tier B fault thrashing.
   - **Class 1 Stochastic Operational Thresholds**: Portion error $|\Delta m|$, spillage $S_{\max}$, contact impulse $C_{\max}$ (exempting light pan-floor scrape `< F_scrape_max`), cycle time, dimensionless jerk ($\text{DLJ}$), mechanical work $\int \sum |\tau_i \dot{q}_i|\,dt$, `reflex_triggered`, and `llm_calls_per_scoop` — gated by **paired CRN tail-rate vs. Champion**.
2. **Tier B — Blinded Wave-Boundary Judge (Wave Promotion Only, 15–20% Stratified Sample)**:
   - **Strict Blinding (Zero-Cost)**: Strip `policy_version`, `wave_id`, policy CoT, tool-call traces, and Tier A pass/fail tags.
   - **Upgraded `contact_sheet.png`**: Existing 8 canonical phase frames (`settled` → `post_drop`) **plus 2 auto-extracted peak-event tiles** (`peak_jerk_frame`, `peak_impulse_or_min_clearance_frame`) in a 2×5 grid and a 4-number kinematic strip (`peak_jerk`, `max_impulse`, `min_rim_clearance`, `ik_cond_max`).
   - **Order-Swapped Champion-vs-Challenger**: Compare Champion vs. Challenger pairwise (A/B then B/A on identical CRN seeds; ~6–8 VLM calls/wave) to eliminate Likert scale compression without requiring an upfront anchor bank.
   - **Disagreement Surfacing**: Auto-attach 2–3 anomaly/disagreement clips (e.g., passed mass/spill with worst jerk/impulse, or Judge flip) to every Wave Report for a 60-second human eyeball check.

### 6.3 Autonomous Escalation Triggers
Pause and ping the human when:
1. A wave stalls past the 3-Tier Recovery Ladder (or shows unresolved oscillation).
2. Any **objective prompt edit** is proposed.
3. Every **3 waves** for lightweight human spot-check & passive `anchors.jsonl` calibration (or immediately if a quarantined scenario needs triage).
4. An **Outer-Loop phase transition** (Phase 1 → 2 → 3) is ready.
5. Per-wave token, cost, or wall-clock budgets are hit.

---

## 7. Future Phases (Explicitly Deferred Out of Phase 1)

Activated only when Phase 2/3 begins or if Phase 1 diagnostics show real gaming/stalls:
- **Perception & Calibration Primitives**: `clear_camera_view()`, `inspect_spoon()`, `recalibrate_gantry()`, `tare_bowl_scale()`, RGB-D noise/DR, Tier A/B fault injection.
- **Judge Hardening**: Full 3D VARP trajectory-ribbon overlays, 10–15 clip Golden Anchor Bank (pre-seeded from Phase 1's passive `anchors.jsonl`), bracketed pairwise anchor scoring, formal $\ge 85\%$ concordance freeze gate.
- **Meta-Search & Scale**: Multi-lineage Behavioral Archive, automated Stepping-Stone Bridge scenario synthesis, 1,500-particle full-pan cross-fidelity DEM milestone gates, full TOPP-RA/MPC trajectory optimization.

---

## 8. Implementation File Map (`simulation/`)

Direct links to all implementation, policy, configuration, scenario, and asset files governed by or related to these requirements (maintained for automated drift detection):

### Core Simulation & Control (`scoop_sim/`)
- [`scoop_sim/cohesion.py`](../scoop_sim/cohesion.py) — Cohesive DEM force kernel, `FoodPreset` loader, and deterministic bond-latch state serialization (§5).
- [`scoop_sim/control.py`](../scoop_sim/control.py) — `RobotConfig`, `AbortCause`, singularity-damped IK (`solve_ik`, `is_reachable`), `C²` `QuinticTrajectory`, and 50 Hz scrape-tolerant `SafeRetractReflex` (§3.1).
- [`scoop_sim/env.py`](../scoop_sim/env.py) — `ScoopEnv`, frozen `BeliefState`, `ObservationAdapter`, `OracleBeliefAdapter` (Phase 1), `RgbdBeliefAdapter` & `DomainRandomizationConfig` (Phase 2), and `EnvSnapshot` (§3.2, §3.3, §5).
- [`scoop_sim/scenarios.py`](../scoop_sim/scenarios.py) — `ScenarioSpec`, in-memory MJCF scene builder, and 4-point Automated Feasibility Gate (`check_scenario_feasibility`) (§4).
- [`scoop_sim/tracing.py`](../scoop_sim/tracing.py) — Level 1 `trace.json` / `summary.json`, Level 2 `archive.npz`, and zero-physics 10-tile `contact_sheet.png` / MP4 renderers (§5, §6.2).
- [`scoop_sim/tools.py`](../scoop_sim/tools.py) — `ScoopToolkit`, tamper-proof `PolicyHarness`, stdio MCP server wrapper, and stateful `session_*` CLI helpers (§3.1).
- [`scoop_sim/eval.py`](../scoop_sim/eval.py) — Class 0 / Class 1 `evaluate_trial`, `compute_dlj`, Auto `RE-ANCHOR` hashing, two-stage paired CRN gate (`decide_promotion`), isolated git-worktree CRN runner, and `compute_contrastive_diffs` (§2.1, §2.2, §2.3, §6.2).
- [`scoop_sim/judge.py`](../scoop_sim/judge.py) — Blinded order-swapped VLM Judge, stratified sampling (`select_judge_sample`), passive `anchors.jsonl` logger, and external Sealed Holdout helper (§2.2, §2.3, §6.2).
- [`scoop_sim/exp.py`](../scoop_sim/exp.py) — Write-scope guard, Compression Gate, Evidence Quorum, 3-wave oscillation lock, provisional quarantine/triage, `rewind_and_probe`, typed human feedback router, adversarial next-wave generator, budget cap check, and Wave Report generator (§2.2, §2.3, §6.3).
- [`scoop_sim/cli.py`](../scoop_sim/cli.py) — `scoop-sim` CLI entry point (`run`, `tune`, `viewer`, `render`, `mcp`, `run-suite`, `eval`, `promote`, `quorum`, `rewind-probe`, `feedback`, `triage`, `session`).
- [`scoop_sim/milestone1_scoop.py`](../scoop_sim/milestone1_scoop.py) — Legacy M1 baseline scoop demo script (`scoop-sim run`, referenced in §3.1).
- [`scoop_sim/tuner.py`](../scoop_sim/tuner.py) — Interactive 3D viewer and browser food-parameter tuning UI (`scoop-sim viewer` / `tune`).

### Policy, Configs, Scenarios & Assets
- [`policy/core_tools/router.py`](../policy/core_tools/router.py) & [`policy/core_tools/baseline_scoop.py`](../policy/core_tools/baseline_scoop.py) — 0-LLM-call fast-path router and pure `BeliefState`-only baseline scoop planner (§2.1, §3.1, §3.2).
- [`configs/experimentation.yaml`](../configs/experimentation.yaml) — Reflex, Class 0/1, feasibility, CRN, and per-wave budget thresholds (§2, §3.1, §4, §6.2, §6.3).
- [`configs/objective_prompt.md`](../configs/objective_prompt.md) — Locked v1 natural-language policy objective prompt (§6.1).
- [`configs/food_presets.yaml`](../configs/food_presets.yaml) — Calibrated granular food physical presets (§4).
- [`scenarios/pinned/`](../scenarios/pinned/) & [`scenarios/active/`](../scenarios/active/) — Pinned Regression Set and Active Wave scenario YAMLs (§2.2, §4).
- [`assets/gantry_scoop.xml`](../assets/gantry_scoop.xml), [`tools/sc_to_mjcf.py`](../tools/sc_to_mjcf.py), [`tools/mit_cad_to_mjcf.py`](../tools/mit_cad_to_mjcf.py) — Compiled Gantry Scoop Robot MJCF scene and CAD-to-MJCF compilers (§1, §4).
- [`pyproject.toml`](../pyproject.toml) — Package dependencies and `scoop-sim` CLI entry point.
