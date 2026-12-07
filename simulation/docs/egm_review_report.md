# EGM Review Report: Gantry Scoop Robot Simulator

**Targets Reviewed:**
- `docs/simulator_design.md`
- `docs/food_physics_research.md`
- `data/Gantry_Scoop_Friction_Gantry.sc`

| Reviewer Lens | Status |
| :--- | :--- |
| `egm-design` | completed |
| `egm-zoom-out` | completed |
| `egm-implementation-readiness` | completed |
| `egm-inventive-catalyst` | completed |

---

## Readiness Verdict: **Ready with Targeted Edits**

The core architecture (MuJoCo + Cohesive DEM + literature-grounded food presets + bench calibration + agent-first CLI) is sound, but **3 Blocker-level physics/geometry/contract gaps** will stall Phase 0–1 implementation if left unaddressed. Apply the 8-item edit checklist below before writing Phase 0/1 code.

---

## 1. Top Critical & High-Impact Findings (Deduplicated & Prioritized)

### Theme A: Granular Physics, Scaling & CPU Performance

1. **BLOCKER — Pan Volume vs. Particle Count/Size Math Breaks Scooping & Depletion**
   - **Lenses:** `egm-design`, `egm-implementation-readiness`
   - **Discrepancy:** The quarter hotel pan (`182 × 285 × 65 mm`, footprint `519 cm²`) holds `~2,075 cm³` at 40 mm depth. With "Fast RL Mode" (`150–300` particles at `~8–10 mm`—also ambiguous whether diameter or radius):
     - If `8–10 mm` is **diameter**, 300 particles occupy only `~200 cm³` bulk volume → a **3.8 mm thin layer** on the pan bottom (impossible to scoop or run 5–15 scoop depletion).
     - Filling the full pan to 40 mm depth with 10 mm diameter particles requires **~2,300 particles** (~18,400 at 5 mm), which will crush CPU speed.
     - Conversely, scaling 300 particles up to fill the pan yields **20 mm marbles**—deeper than the entire `Serving_Spoon` bowl (`14 mm` Z-bounds).
   - **Fix:** Specify **diameter** explicitly (`6–8 mm` for Fast RL, `4–5 mm` for Eval), adopt a **partitioned / active-zone pan bed** (e.g., removable virtual divider / raised false bottom creating a `120 × 120 × 35 mm` scoopable bed of `400–600` particles for Fast RL) + **particle sleep/deactivation** for full-pan multi-scoop runs. Replace the unverified `>500 steps/sec` target with a Phase 1 empirical benchmark gate.

2. **BLOCKER — Unspecified Cohesive DEM Force Law, Missing Hysteresis & Concave-Mesh Adhesion Trap**
   - **Lenses:** `egm-design`, `egm-implementation-readiness`, `egm-inventive-catalyst`
   - **Discrepancy:**
     - Applying a short-range attractive spring-damper via `mjData.xfrc_applied` every substep without specifying the force law, timestep, or solver settings risks severe numerical instability (especially with quadratic coarse-grain scaling $\Delta\gamma_{\text{sim}}$ for sticky rice $Bo = 8\text{–}20$).
     - Applying attraction whenever $d < d_{\text{cutoff}}$ without **contact-formation hysteresis** (bond forms at $d \le 0$, breaks at $d > d_{\text{break}}$) causes unphysical magnetic clumping across air gaps.
     - A point spatial-hash grid does **not** cover surface adhesion to a convex-decomposed concave `Serving_Spoon` / `Quarter_Hotel_Pan` mesh (which requires GJK/mesh-distance queries).
   - **Fix:** Use **MuJoCo's native `margin` / `gap` contact detection** (`margin = gap = d_break`) so MuJoCo's C engine detects all near-contact particle–particle AND particle–spoon/pan pairs automatically with exact `dist` and surface normals in `mjData.contact`. Drive bounded, velocity-damped attractive forces with a 1-bit bond hysteresis state from a small Numba/Cython kernel. Document the exact force equation, `dt` (e.g., `1–2 ms`), solver (`Newton`/`PGS`), and `solref`/`solimp`.

### Theme B: Kinematics, CAD Grounding & Hardware Modeling

3. **BLOCKER — Kinematic Reachability, Vertical Z-Clearance & Singularity Unverified**
   - **Lenses:** `egm-design`, `egm-implementation-readiness`
   - **Discrepancy:**
     - There is **no prismatic Z-axis** on the gantry; vertical motion comes from `Shoulder_Pitch` (`z=630 mm`) + `Wrist_Pitch` (`z=230 mm`). In the nominal vertical pose, `Serving_Spoon` Z-bounds are `[128, 142] mm` while the hotel pan bottom is at `z = 95 mm` (**33 mm lower**). Pitching the shoulder raises the wrist; only pitching the spoon nose-down can reach `z = 95 mm`, meaning flat horizontal bottom-scraping may be kinematically impossible.
     - `Quarter_Hotel_Pan` extends to `Y = -525 mm`, 100 mm beyond `Gantry_Y`'s `-425 mm` limit (requiring shoulder swing).
     - `Arm_Twist` (`+Z`) and `Wrist_Roll` (`+Z`) are **collinear** at `Wrist_Pitch = 0` (gimbal singularity in nominal pose).
     - Joint limits for all 4 revolute joints are omitted from Table 2.2; `Wrist_Pitch` and `Wrist_Roll` are driven by a coupled **differential bevel wrist**.
   - **Fix:** Add an explicit **Phase 0 kinematic reachability & workspace audit** (verifying spoon-tip reach to all 4 pan corners at `z = 95 mm` and bowl center), populate exact joint limits in Table 2.2, document singularity-damped IK constraints, and note differential wrist coupling in Phase 3 hardware modeling.

4. **MAJOR — Missing Phase 0–2 Implementation Contracts & Schemas**
   - **Lenses:** `egm-implementation-readiness`
   - **Fix:** Add a compact **Contracts section** specifying canonical units (SI meters/kg/s/rad internally; mm/g in CLI/reports), `parametric_scoop` parameter table, `m_target` in **grams** (e.g., `50 g ± 5 g`), region-scoring bounds + `0.5 s` post-pour settle window, `coacd` concavity tolerance for `Serving_Spoon`, and pre-settled snapshot caching for `env.reset()`.

5. **MAJOR — Hardware Drift Model Contradicts Idler Encoder Architecture**
   - **Lenses:** `egm-design`
   - **Fix:** Clarify exact drift failure mode (idler-encoder missed ticks / uncalibrated zero offset vs. servo backlash and torque saturation via MuJoCo `forcerange` + `kp`/`kv`), and defer drift/recalibration modeling to Phase 3.

6. **NIT — Internal Document Inconsistencies**
   - **Fix:** Reconcile action tier count (4 vs 3), CLI name (`sim_cli.py` vs `scoop_sim/cli.py`), and directory tree (`diagnostics/`, `perception/`, `calibration_data/`).

---

## 2. YAGNI / Scope-Trimming Recommendations (`egm-zoom-out`)

| Component | Build in MVP (Phases 0–2) | Defer to Phase 3+ | Rationale |
| :--- | :--- | :--- | :--- |
| **CAD Pipeline (Sec 2.3)** | Direct `tools/sc_to_mjcf.py` (`.sc` → STL + MJCF) with clean internal dataclasses | Pluggable `CADImporter` plugin framework, `RobotSpec` YAML schema, `MitCadImporter`, `UrdfImporter` | Only 1 CAD file exists today; designing a generic abstraction before seeing MIT CAD's schema guarantees rework. |
| **Action Tiers (Sec 5)** | **Tier 1 (`parametric_scoop`)** as primary `ScoopEnv` action + **Tier 2 (`task_space` IK)** as internal trajectory executor; thin CLI wrapper for **Tier 0 (`image_delta`)** | **Tier 3 (`joint_space`)** low-level torque/position RL | Collapses 4 competing Gym action spaces into 1 clean MVP env + 1 trajectory engine. |
| **Perception Stack (Sec 6.1a)** | OpenCV background subtraction + HSV ROI baseline (or MuJoCo native segmentation masks) behind `extract_scene_features(rgb)` | **MobileSAM / FastSAM / YOLOv8-nano-seg** ONNX pipelines | Heavy neural segmentation adds dependency bloat before a single scoop works; defer until real-camera sim-to-real. |
| **Self-Improvement Harness (Sec 7.1)** | 3 scriptable virtual bench tests (AoR, slide, spoon inversion) + `summary.json` + `contact_sheet.png` + Stage 2 Critic subagent | Custom `scoop-sim diff` harness & real-to-sim camera twin matching | Agents can already compare two JSON summaries and two PNG contact sheets directly. |
| **Disturbances & Drift (Sec 4)** | Single-scoop & fixed-pan multi-scoop depletion | Human stirring, container pose jitter, cooling drift, backlash/slip, `recalibrate()` | Validate stable scooping physics first; layer non-static disturbances in Phase 3. |

---

## 3. Key Inventive Breakthroughs (`egm-inventive-catalyst`)

1. **Partitioned Active Bed + Pre-Settled Snapshot Caching**: Keep spoon-to-particle ratio realistic (`400–600` particles at `6–8 mm` diameter in a `120 × 120 × 35 mm` active zone) and load cached settled `mjData` snapshots on `env.reset()` in `<2 ms`.
2. **MuJoCo Native `margin = gap = d_break` Cohesion**: Reuse MuJoCo's C narrowphase (`mjData.contact`) for exact particle–particle AND particle–concave-spoon gaps/normals + 1-bit contact-formation hysteresis latch.
3. **Zero-Cost Fiducial Visual Drift Correction**: Place printed AprilTag/color markers on the spoon wrist and pan/bowl rim visible to `overhead_cam` for zero-cycle-time drift tracking, plus asymmetric actor-critic for vision-only portioning.
4. **Deterministic Trace-Replay Rendering**: Run headless RL/sweeps with zero rendering overhead, saving a ~1 KB seed + action trace per episode, and render full multi-cam contact sheets / MP4s on demand only for selected episodes.

---

## 4. Exact 8-Item Edit Checklist for `docs/simulator_design.md`

1. Fix Pan-Volume / Particle-Budget Math + add partitioned active bed & pre-settled snapshot caching.
2. Specify Cohesive DEM via MuJoCo `margin`/`gap` + 1-bit hysteresis + bounded force law & solver defaults.
3. Complete Kinematic Table (revolute limits) + add Phase 0 workspace reachability & singularity gate.
4. Trim CAD Pipeline to direct `tools/sc_to_mjcf.py` with clean internal dataclasses (defer plugin framework until MIT CAD schema is known).
5. Consolidate MVP Action Tiers (Tier 1 primary + internal Tier 2 IK + thin Tier 0 wrapper) + lock SI internal units, `m_target` in grams, and explicit `ScoopEnv` contracts.
6. Trim Perception & Diagnostics to MVP scope (OpenCV/MuJoCo masks + virtual bench tests + deterministic trace-replay rendering; keep the two-stage Critic subagent loop).
7. Reconcile Hardware Drift vs. Idler Encoders + specify servo `forcerange` saturation + fiducial visual drift correction.
8. Fix internal naming/tree inconsistencies.
