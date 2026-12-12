# Experimentation Technical Architecture

> **Status**: v2 (EGM-Reviewed & Implementation-Ready; grounded in [experimentation_requirements.md](experimentation_requirements.md) v3, [simulator_design.md](simulator_design.md), and `simulation/scoop_sim/`).
> Paired with [experimentation_milestones.md](experimentation_milestones.md).

---

## 1. System Overview & Trust Boundaries

The experimentation platform wraps the existing MuJoCo cohesive-DEM simulator (`scoop_sim/`) in a **lean, flat, dual-cadence research harness** with strict code-enforced boundaries:
1. **Read-Only Simulation, Eval & Config Core** (`scoop_sim/`, `configs/`, `scenarios/pinned/`, `scenarios/archive/`) — immutable to Builder/Policy agents.
2. **External Sealed Holdout** (`$SCOOP_SIM_HOLDOUT_DIR`, outside the Builder's Git workspace) — readable **only** by the Promoter process from **Wave 2 onward**, preventing Builder grep/read leakage.
3. **Agent-Writable Policy Workspace** (`policy/scratch_skills/`, `policy/core_tools/`, `policy/proposed_objective_prompt.md`, `tests/policy/`) — versioned via Git branches and Champion tags (`champ-wN`).

```mermaid
flowchart TB
    subgraph Inner["Inner Loop: Fast Autonomous Sprint (Builder, Git Branch)"]
        direction LR
        B["Builder Agent\n(1 Sprint Objective)"] --> WS["policy/scratch_skills/\n(<= 5 files) + core_tools/"]
        WS --> HARN["Read-Only Policy Harness\n(0-Call Fast-Path -> Macro LLM)"]
        HARN <-->|"ScoopToolkit / Stdio MCP\n(JSON-Safe BeliefState)"| ENV["ScoopEnv\n(MuJoCo + Cohesive DEM)"]
        ENV --> CTRL["50 Hz Executor:\nIK + C2 Quintic + Safe-Retract"]
        ENV --> T1["Tier A Headless Screen\n(1-seed Canary -> CRN K=3/7)"]
        T1 -->|"Self-Contrastive Diffs +\nFailure Quorum"| B
    end

    subgraph Outer["Outer Loop: Wave-Boundary Audit (Stateless `scoop-sim promote`)"]
        direction LR
        COMP["Compression Gate\n(AST Lint + 2-Wave Survival)"] --> EVAL["Worktree Subprocess Eval\n(Active + Pinned + Holdout[w>=2])"]
        EVAL --> JUDGE["Blinded VLM Judge\n(10-Tile Contact Sheet,\nOrder-Swapped Champ vs Chal)"]
        JUDGE --> PROM{"Promotion Table:\nClass 0=0, CRN Pass/Parity,\nJudge >= TIE"}
        PROM -->|Yes| TAG["Tag champ-wN +\nFloat32+XML .npz Archive +\nWave Report + Next Wave"]
        PROM -->|No| REC["Recovery CLI:\nRewind-Probe -> Explore Fork\n-> Provisional Quarantine -> Human"]
    end

    T1 -->|"Candidate Ready\nor Stall"| COMP
```

---

## 2. Flat Repository Layout & Write-Scope Enforcement

Instead of fragmenting ~1,500–2,000 LOC into nested subpackages, Phase 1 uses **8 flat, cohesive modules** inside `scoop_sim/` (extracting and reusing `milestone1_scoop.py`):

```text
simulation/
├── assets/
│   └── gantry_scoop.xml              # Prerequisite: compiled via `tools/sc_to_mjcf.py`
├── configs/                          # [READ-ONLY to Builder]
│   ├── food_presets.yaml             # Existing DEM presets
│   ├── experimentation.yaml          # Class 0/1 thresholds, CRN seeds, budgets, escalation caps
│   └── objective_prompt.md           # Living NL objective (human-approved edits only)
├── scoop_sim/                        # [READ-ONLY to Builder]
│   ├── cohesion.py                   # Existing kernel + sorted get/set_bond_state() + diameter/mass^3 scale
│   ├── control.py                    # RobotConfig, singularity-damped IK, C2 quintic, AbortCause, 50 Hz Reflex
│   ├── env.py                        # Plain ScoopEnv + frozen BeliefState + ObservationAdapter (Oracle -> RGB-D)
│   ├── scenarios.py                  # ScenarioSpec, in-memory XML builder (from milestone1), 4-pt feasibility, wave gen
│   ├── tracing.py                    # ~1 KB trace.json, float32+XML .npz archive, 10-tile contact_sheet & MP4 render
│   ├── tools.py                      # ScoopToolkit, tamper-proof PolicyHarness, thin stdio MCP wrapper (`scoop-sim mcp`), stateful `session` CLI
│   ├── eval.py                       # Class 0/1 metrics, Canary screen, git-worktree CRN runner (K=3->7), Auto RE-ANCHOR, contrastive diffs
│   ├── judge.py                      # Blinded order-swapped Champion-vs-Challenger VLM Judge + passive anchors.jsonl
│   ├── exp.py                        # Stateless CLI guardrails: promote, quorum, rewind-probe, feedback, triage, escalation, report
│   ├── milestone1_scoop.py           # Thin caller over scenarios.py + tracing.py (backward compatible)
│   └── cli.py                        # Extended `scoop-sim`: run, tune, viewer, eval, render, mcp, promote, quorum, rewind-probe, feedback, triage, session
├── scenarios/                        # [READ-ONLY to Builder]
│   ├── active/                       # Current wave scenarios (5-8 YAML)
│   ├── pinned/                       # Failure-mode stratified regression set (5-8 YAML)
│   ├── archive/                      # Full historical regression archive (run every 3rd wave & phase boundary)
│   └── quarantine/                   # QUARANTINED_PENDING_HUMAN (<= 1/wave; still counts as fail)
├── policy/                           # [AGENT-WRITABLE Workspace]
│   ├── scratch_skills/               # Inner-sprint prototypes (<= 5 active files; pruned on promotion)
│   ├── core_tools/                   # Graduated, typed, unit-tested deterministic Python tools
│   └── proposed_objective_prompt.md  # Staged prompt-edit proposal (triggers Escalation Pause #2)
├── tests/
│   ├── ...                           # Existing & core simulator tests [READ-ONLY to Builder]
│   └── policy/                       # Unit tests for core_tools/ [AGENT-WRITABLE]
└── runs/                             # Git-ignored: trace.json, archival .npz, anchors.jsonl, wave_history.json, budget.json

# External (outside Builder workspace, passed via $SCOOP_SIM_HOLDOUT_DIR to Promoter only):
~/.scoop_sim_holdout/                 # 5 fixed Sealed Holdout YAMLs (evaluated from Wave 2 onward)
```

**Enforcement**: `scoop-sim promote` checks `git diff --name-only <champ>..HEAD` and **hard-rejects** any commit modifying files outside `policy/` and `tests/policy/`. Because `configs/objective_prompt.md` and `scoop_sim/tools.py` (PolicyHarness) live outside `policy/`, the Builder can neither silently weaken its objective nor spoof `llm_calls_per_scoop`.

---

## 3. Core Data Contracts

### 3.1 Code-Enforced `BeliefState` (`scoop_sim/env.py`)
`ScoopEnv` is a plain Python class (`reset(scenario, seed) -> BeliefState`, `execute_scoop_stroke(...)`, `execute_shake_retry(...)`, `snapshot()`/`restore()`); a thin `GymScoopWrapper(gymnasium.Env)` is deferred to Phase 3 RL. `ScoopEnv` **never** exposes raw MuJoCo `mjData`, particle arrays, `FoodPreset` physics (`cohesion_jkr`, `friction`, `mass_kg`), or mid-lift `on_spoon` mass.

```python
@dataclass(frozen=True)
class BeliefState:
    # Pan geometry (24x24 grid over active pan interior, meters above pan floor)
    pan_heightmap_m: np.ndarray                 # (H, W) float32; JSON-serialized as float|null
    pan_valid_mask: np.ndarray                  # (H, W) bool (all-True in Phase 1; dropouts in Phase 2+)
    pan_grid_bounds_m: tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax) in world frame
    capture_arm_clear: bool                     # True only when captured from a clear-view pose
    # Container & robot proprioception
    pan_pose_m: tuple[float, float, float, float]   # (x, y, z, yaw)
    bowl_pose_m: tuple[float, float, float, float]  # (x, y, z, yaw)
    joint_q: tuple[float, ...]                  # 6 active joint positions (m / rad)
    joint_q_err: tuple[float, ...]              # |q_cmd - q_actual| low-cost load/stall proxy
    # Task target, post-pour feedback & runtime status
    target_mass_g: float
    tolerance_g: float
    target_scoop_index: int                     # 0..multi_scoop_k-1
    multi_scoop_k: int
    bowl_mass_g: float | None                   # Cumulative bowl scale (None if disabled)
    last_scoop_delta_g: float | None            # Delta delivered by previous stroke
    stroke_index: int                           # Top-up stroke counter within current target scoop
    elapsed_s: float
    abort_cause: AbortCause
```

- **Pre-Scoop Capture Discipline**: When `capture_arm_clear=False`, `OracleBeliefAdapter` returns the **last cached clear-view heightmap** (or sets `pan_valid_mask[:] = False`), preventing Phase 1 policies from cheating with mid-scoop oracle vision.
- **Phase 2 (`RgbdBeliefAdapter`)**: Uses MuJoCo's real depth API (`renderer.enable_depth_rendering()` → `renderer.render()` → `renderer.disable_depth_rendering()`), injects stainless-steel specular/multipath & black-bean IR dropout masks (`pan_valid_mask`), lighting/extrinsic jitter, and `20–80 ms` ring-buffer latency to populate the exact same `BeliefState`.
- **Phase 3 (`DegradedHardwareWrapper`)**: Injects Tier A recoverable faults (idler drift, bevel backlash, torque derating, container nudges) and Tier B unrecoverable faults (actuator jam, dropped spoon, blackout → `AbortCause.SENSOR_INVALID`).

### 3.2 Typed `AbortCause` Enum (`scoop_sim/control.py`)
```python
class AbortCause(str, Enum):
    NONE = "NONE"
    FORCE_LIMIT = "FORCE_LIMIT"              # Hard rim/wall slam (F_normal > F_slam_max for >10 ms)
    COLLISION_IMPULSE = "COLLISION_IMPULSE"  # Impulsive collision above C_max
    TORQUE_SATURATION = "TORQUE_SATURATION"  # |q_cmd - q_actual| > e_max for >150 ms at >=95% forcerange
    IK_SINGULARITY = "IK_SINGULARITY"        # Manipulability / condition number > ik_cond_max
    JOINT_LIMIT = "JOINT_LIMIT"              # Approaching hard cable/mechanical stop
    STICKY_CLING_STALL = "STICKY_CLING_STALL"# Consecutive shake Δm_bowl < 2.0 g (or < 5% target_mass_g)
    SENSOR_INVALID = "SENSOR_INVALID"        # Phase 2/3 camera blackout or invalid mask
    TIMEOUT = "TIMEOUT"                      # Episode exceeded T_max
```

### 3.3 `ScenarioSpec` (`scoop_sim/scenarios.py`)
```yaml
scenario_id: "w1_depleted_front_beans"
wave: 1
food_preset: "cooked_black_beans"     # Keys from configs/food_presets.yaml
particle_diameter_scale: 1.0          # Scales semi_axes_m by s AND mass_kg by s**3 (preserves density)
n_particles: 360
fill_profile: "corner_front_right"    # uniform | mound | corner_* | crater | depleted
pan_mode: "partitioned_active_bed"    # partitioned_active_bed (Wave 1) | full_pan (future)
scrape_remaining: false               # If true, exempts from >= 1.5x target_mass_g feasibility check
target_mass_g: 50.0
tolerance_g: 5.0
multi_scoop_k: 1                      # 1 for single-portion; 3-5 for multi-scoop episodes
hidden_food_preset: false             # true in Phase 1->2 exit & Phase 2+
disturbances: []                      # Phase 2/3 container nudge, stir, property drift
```

---

## 4. Control Stack, Robot Abstraction & Runtime Safety (`scoop_sim/control.py`)

- **`RobotConfig` Dataclass**: Isolates joint names, limits, safe hover height (`z_clear = 0.185 m`), and `forcerange` (read directly from `model.actuator_forcerange`) so future CAD designs in `cad/` plug in cleanly without rewriting control logic.
- **Verified Singularity-Damped IK**: Replaces the legacy `milestone1_scoop.py` IK prototype to: (a) verify and reconcile spoon-cup facing direction (`Arm_Twist` nominal orientation vs. `milestone1_scoop.py`'s `180°` cable-stop flip) while enforcing a `5°` soft margin from cable stops (`±175°`), (b) apply adaptive damping $\lambda = \lambda_0 + \lambda_s / (\sigma_{\min}^2 + \epsilon)$ (`λ_0=0.01`, `λ_s=0.05`, `ik_cond_max=50.0`) near `Wrist_Pitch = 0`, and (c) expose `is_reachable(xyz, pitch, roll)` for the Feasibility Gate.
- **Lightweight `C²` Quintic Blending**: ~40 LOC closed-form quintic polynomial generator `(q0, dq0, ddq0) -> (q1, dq1, ddq1, T)` shared by nominal macro primitives and safe-retract splices.
- **50 Hz Safe-Retract Reflex**:
  - Monitors pan-rim/wall force (`F_slam_max = 12.0 N` for `> 10 ms`), sustained torque saturation (`|q_cmd - q_actual| > e_max = 0.05 rad/m` for `> 150 ms` at `≥ 95%` `model.actuator_forcerange`), IK condition (`> 50.0`), and joint margins.
  - **Scrape Exemption**: Light pan-floor/false-bottom contact (`F_normal < F_scrape_max = 4.0 N`, $|v_n| < 0.05\text{ m/s}$) is allowed.
  - **Retract Strategy**: Primary **vertical-first `C²` splice** (curl `+10°` + lift to `z_clear = 0.185 m` before `X/Y` transit). **Joint-space fallback** when triggered by `IK_SINGULARITY`, `JOINT_LIMIT`, or rim-jam `TORQUE_SATURATION`: smoothly reverse along the last `0.2 s` joint trajectory buffer; if saturation persists, depower/hold and return `AbortCause`.

---

## 5. Policy Harness, `ScoopToolkit` & Stdio MCP (`scoop_sim/tools.py`)

- **JSON-Safe Unified Schema**: Both in-process Python calls (parallel sweeps) and stdio MCP (`scoop-sim mcp`) share `ScoopToolkit`, serializing `pan_heightmap_m` `NaN` cells as JSON `null` alongside `pan_valid_mask`. All arguments use **SI units (`m`, `rad`, `rad/s`, `Hz`) in world frame**.
- **Tools Exposed**:
  - `get_belief_state()` → JSON-safe `BeliefState`.
  - `execute_scoop_stroke(entry_x, entry_y, entry_z, approach_pitch, drag_len, lift_pitch_rate, drop_x, drop_y, drop_z, pour_angle, shake_amp, shake_hz)` → runs 1 smooth `C²` stroke under 50 Hz Safe-Retract; enforces **max 2 top-ups per target scoop**.
  - `execute_shake_retry(shake_amp_rad, shake_hz, n_cycles)` → capped at **max 2 shakes per stroke**; aborts early if `Δm_bowl < 2.0 g` (or `< 5%` of `target_mass_g`) → `STICKY_CLING_STALL`.
  - `safe_halt(reason)` → clean episode termination (Tier B faults).
  - `run_policy_tool(zone="core"|"scratch", name, kwargs)` → executes `policy/core_tools/` (always) or `policy/scratch_skills/` (inner sprints only; blocked at promotion).
- **Tamper-Proof `PolicyHarness`** (lives in read-only `scoop_sim/tools.py`):
  - **Fast-Path-First Execution**: Invokes `policy/core_tools/router.py` (0 LLM calls) first; escalates to the Antigravity policy sub-instance (passing read-only `configs/objective_prompt.md` + 1:1 ephemeral stdio MCP server with hard `SIGTERM`/`SIGKILL` timeout) **only** on `abort_cause != NONE`, post-stroke mass outside `tolerance_g`, or `NotImplementedError`.
  - Logs `llm_calls_per_scoop`, `total_tokens`, and `wall_clock_s` directly into `runs/budget.json` so Builder code cannot spoof metrics.
- **Ground-Truth Telemetry Propagation**: `ScoopEnv.get_ground_truth_metrics()` emits `peak_non_scrape_impulse_ns`, `mechanical_work_j`, `abort_cause`, `max_penetration_m`, `min_rim_clearance_m`, and `solver_converged`; `PolicyHarness.run_episode()` attaches `dlj` (computed from the rollout recording even when `save_archival=False`) so Tier A Class 0/1 gates and contrastive diffs never silently default to `0.0`.
- **Stateful Episode Session CLI (`scoop-sim session start|step|finish`)**: Deterministic replay-backed step-by-step CLI over `ScoopToolkit` for live agentic policy sub-instances.
- **Dependencies (`simulation/pyproject.toml`)**: Add optional group `exp = ["mcp>=1.0.0", "httpx>=0.27.0"]` (provider-agnostic HTTP/VLM client + MCP server).

---

## 6. Determinism, Snapshots & Two-Level Trace Storage (`scoop_sim/cohesion.py`, `tracing.py`)

1. **Bit-Exact Determinism**:
   - `CohesiveDEMKernel.apply()` already iterates MuJoCo's deterministic C `data.contact[i]` array; add sorted `get_bond_state() -> np.ndarray` and `set_bond_state(arr)` for deterministic snapshot serialization.
   - Pin `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and per-env `np.random.Generator` in all worker subprocesses.
   - Build scene XMLs in memory via `mujoco.MjModel.from_xml_string()` (eliminating `milestone1_scoop.py`'s shared-file write race) and resolve `configs/` paths relative to package root.
   - Key pre-settled snapshot caches by `(scenario_hash, mjcf_hash, food_preset_hash, sim_git_sha)` with an LRU disk cap.
2. **Level 1 — Every Run (`~1 KB trace.json` + `summary.json`)**:
   - Stores `sim_git_sha`, `mjcf_hash`, `food_preset_hash`, `policy_git_sha`, `scenario_id`, `physics_seed`, reserved `sensor_seed`/`control_latency_ms`, exact executed macro commands (never re-invoking LLM on replay), `llm_calls_per_scoop`, and metrics.
3. **Level 2 — Archival Runs Only (Promoted Champions, Quarantined Scenarios, Escalated Runs)**:
   - Saves `archive.npz` (`np.savez_compressed`) containing **15 Hz `float32` `qpos` + `t` + gzipped resolved MJCF XML + `ScenarioSpec` JSON** (~250–400 KB/run) + **10-tile `contact_sheet.png`**. Guarantees permanent, shape-safe, quaternion-accurate video rendering even after future physics/DOF changes.

---

## 7. Evaluation Engine, Promotion Table & Blinded Judge (`scoop_sim/eval.py`, `judge.py`)

### 7.1 Default Thresholds (`configs/experimentation.yaml`) & Class 0 / Class 1 Gates
- **Class 0 Catastrophic Invariants (Zero Tolerance — Auto-Fail)**: Mass conservation error `> 1%`, particle `NaN`/explosion (`|v| > 10 m/s`), penetration `> 5 mm`, solver non-convergence, hard joint-limit crash, `t_episode > T_max` (`25.0 s` single-scoop / `20.0 * K s` multi-scoop), `reflex_count > 2`, or Tier B fault thrashing.
- **Class 1 Operational Metrics**: `|Δm| <= tolerance_g` (`5.0 g`), `m_spill <= S_max` (`3.0 g`), `peak_non_scrape_impulse <= C_max` (`2.5 N·s`), cycle time, dimensionless jerk $\text{DLJ}$, mechanical work $W$, `reflex_triggered`, and `llm_calls_per_scoop`.
- **Per-Trial Pass Predicate**: `0` Class 0 violations AND `|Δm| <= tolerance_g` AND `m_spill <= S_max` AND `peak_impulse <= C_max`.

### 7.2 Isolated `git worktree` CRN Runner & Promotion Decision Table
- **Process & Git Isolation**: Champion (`champ-wN`) and Challenger (`HEAD`) execute in isolated **`git worktree`** checkouts (`.worktrees/<ref>`) inside **fresh worker subprocesses** with `PYTHONPATH` pinned to that worktree—preventing checkout races and stale `sys.modules`.
- **Auto `RE-ANCHOR`**: Whenever the combined hash of `scoop_sim/`, `assets/`, `configs/food_presets.yaml`, or `configs/experimentation.yaml` differs from Champion's last eval, automatically re-evaluate Champion head-to-head on the exact same CRN seeds.
- **Two-Stage Paired CRN Gate (`K=3 → K=7`)**: At `K=3`, advance on `3/3`, reject on `0/3` or `1/3`, expand to **fixed `K=7`** only on `2/3` or when `3/3` regresses paired mean Class 1 metrics (`|Δm|`, `|DLJ|`, `spilled_g`, `peak_impulse_ns`, `mechanical_work_j`, `reflex_triggered` rate) vs. Champion (requiring $\ge 6/7$ and non-inferior paired CRN mean within `ε = 5%`).
- **Canary Screen (`run_canary_screen`)**: Fast 1-seed headless Tier A screen over Active Wave + 5 high-leverage regression canaries from `scenarios/pinned/` (`scoop-sim eval --canary`).

| Branch Type | Internal Sandbox | Promotion Requirements |
| :--- | :--- | :--- |
| **`Exploit`** | 1-step Canary → CRN | `0` Class 0, CRN pass on Active + Pinned + Holdout (`wave >= 2`) + Archive (`wave % 3 == 0`), Judge `>= TIE` |
| **`Refactor/Distill`** | 2–3 micro-steps | `0` Class 0, `pass_rate >= champ - 2%` on CRN, Judge `>= TIE`, AND strictly lower `llm_calls_per_scoop` or fewer skills/LOC |
| **`Explore`** | 2–3 micro-steps | Same as `Exploit` after internal valley-crossing sandbox |

### 7.3 Blinded Wave-Boundary Judge (`scoop_sim/judge.py`)
Runs **only** at Wave Promotion on a **15–20% stratified sample** (~3–4 scenarios, always including `reflex_triggered=True` or worst-DLJ passes):
- **Strict Blinding**: Strips `policy_version`, `wave_id`, policy CoT, tool traces, and Tier A pass/fail tags.
- **10-Tile `contact_sheet.png` (2×5)**: Existing 8 canonical tiles from `milestone1_scoop.py` (`settled, entry, scoop_drag, lift, transit, pour, shake, post_drop`) **plus 2 auto-extracted peak-event tiles** (`peak_jerk_frame`, `peak_impulse_or_min_clearance_frame`) and a 4-number kinematic strip (`peak_jerk`, `max_impulse`, `min_rim_clearance`, `ik_cond_max`).
- **Order-Swapped Pairwise Reconciliation**: Provider-agnostic `VLMClient` returns strict JSON `{"winner": "A"|"B"|"TIE", "smoothness": 1-5, "humanness": 1-5, "reason": "..."}` for both `(A=Champ, B=Chal)` and `(A=Chal, B=Champ)`. Consistent result = Win/Loss; position-bias flip = `TIE` + mandatory Disagreement Clip in Wave Report. Human ratings passively append to `runs/anchors.jsonl`.

---

## 8. Stateless Experimentation Guardrails (`scoop_sim/exp.py`)

Rather than building a stateful mini-CI daemon, `exp.py` exposes deterministic CLI primitives invoked by the Antigravity workflow:
- `scoop-sim promote`: Runs `git diff` write-scope guard, Compression Gate (AST check banning `scenario_id` literals in `core_tools/`, verifies 2-wave survival in `runs/skill_registry.json`, checks `scratch_skills/` ≤ 5 files), Auto `RE-ANCHOR`, worktree CRN eval, blinded Judge, 3-Wave Oscillation Lock (`runs/wave_history.json` checking AST-extracted `(file, symbol)` reversals from `git diff` or params returning within 10% of `w-2`/`w-3`), budget check (`runs/budget.json`), escalation checks (including `calibration_wave_cadence`), and emits the markdown Wave Report with real CRN scorecards, 2–3 auto-selected anomaly clips, and a Next-Wave Plan section.
- `scoop-sim quorum`: Aggregates recurring failure signatures ($\ge 2$ scenarios or $\ge 2$ seeds; Class 0 exempt) into 1–2 Sprint Bottlenecks + Self-Contrastive Kinematic Diffs.
- `scoop-sim rewind-probe --trace <path>`: Deterministically replays `trace.json` up to `t_rewind = max(0, t_peak_event - 0.5 s)` to capture `(qpos, qvel, ctrl, time, bond_state, rng_state)` on demand (zero normal-run RAM overhead), then runs a 6-point local perturbation grid on `[lift_pitch_rate, drag_len, entry_z, pour_angle]`: `>= 1` passing probe → local `Exploit` fix; `0` passing → structural failure → taboo `Explore` fork.
- `scoop-sim feedback --type {hint|anchor|scenario_defect|global_principle} --text ...`: Routes typed human feedback without global whipsaw.
- `scoop-sim triage`: Promotes or removes `scenarios/quarantine/` items (`QUARANTINED_PENDING_HUMAN`, capped at `<= 1/wave`, still counted as fail until human confirms `Scenario Defect`).
