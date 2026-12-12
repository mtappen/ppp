# Gantry Scoop Robot Simulator — Design Document

## 1. Executive Summary & Framing

This document specifies an open-source, agent-friendly physics simulation environment for the **Gantry Scoop Robot** (`data/Gantry_Scoop_Friction_Gantry.sc`). The robot uses a serving spoon mounted on a 6-DOF gantry-arm mechanism to scoop clumping granular solids (beans, rice, diced/sticky foods) from a **quarter hotel pan** and transfer them into a **round bowl**.

### Core Objectives
1. **Portion Accuracy**: Deliver a target mass/volume per scoop (`m_target`) with minimal variance.
2. **Minimal Waste & Spillage**: Pick up cleanly and deposit into the bowl without dropping food onto the worktable, pan rim, or bowl exterior.
3. **Speed**: Minimize end-to-end scoop-and-deposit cycle time.
4. **Robustness to Non-Static Conditions**: Operate reliably as the source pan depletes, food temperature/stickiness drifts, and the pile or containers are disturbed (e.g., human stirring, partial removal, container nudging).

### Target Workflow & Controller Progression
The simulator is designed primarily for **developing, testing, and training control policies**—not photorealistic rendering—and must support three progressive control paradigms on the exact same physics backend:
1. **Manual / Parametric Policies**: Scripted scooping primitives with tunable parameters so humans and AI agents can rapidly test hypotheses and establish baselines.
2. **Agentic / VLM-in-the-Loop ("Hydrogen Agent")**: A high-level reasoning/vision agent inspects scene images and telemetry between scoops (or mid-scoop) and selects updated control settings or macro-actions.
3. **Formal RL Training Loop**: Standard `gymnasium.Env` interface with fast headless rollouts, domain randomization, and structured reward shaping.

### Constraints & Design Principles
- **100% Open Source & Free**: No proprietary licenses or paid runtimes.
- **Agent-First Introspection**: An AI agent must be able to run rollouts, inspect structured telemetry, render multi-angle snapshots at any timestamp, rewind/branch from saved states, and sweep parameters purely via CLI/Python.
- **CAD-Grounded**: Geometry and kinematics are generated directly from the SolidCraft `.sc` file so hardware CAD updates propagate automatically into the simulator.

---

## 2. Physical System & CAD Grounding

Inspection of `data/Gantry_Scoop_Friction_Gantry.sc` (`solidcraft/78`, units in `mm`) yields the following exact mechanical structure:

### 2.1 Workspace & Container Geometry
| Component | X Bounds (mm) | Y Bounds (mm) | Z Bounds (mm) | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Worktable** | `[-240.0, 280.0]` | `[-540.0, 460.0]` | `[75.0, 95.0]` | Support surface (`z = 95 mm`) |
| **Quarter_Hotel_Pan** | `[-91.0, 91.0]` | `[-525.0, -240.0]` | `[95.0, 160.0]` | **Source** container (182 × 285 × 65 mm) |
| **Table_Bowl** | `[-99.9, 99.9]` | `[-214.9, -15.1]` | `[95.0, 170.0]` | **Destination** container (Ø 200 × 75 mm) |
| **Serving_Spoon** | `[-27.0, 27.0]` | `[-225.0, -25.0]` | `[128.0, 142.0]` | End-effector scoop (54 mm wide, 200 mm length) |

### 2.2 Kinematic Chain (6 Active DOFs + 2 Gripper DOFs)
| Joint Name | Type | Parent → Child | Origin (mm) | Axis | Initial Range / Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `Gantry_X` | Prismatic | `Base_Frame` → `Gantry_X_Stage` | `[0, 0, 720]` | `+X` | `[-135, +175]` mm (friction-wheel drive) |
| `Gantry_Y` | Prismatic | `Gantry_X_Stage` → `Gantry_Y_Stage` | `[0, 0, 720]` | `+Y` | `[-425, +345]` mm (friction-wheel drive) |
| `Shoulder_Pitch` | Revolute | `Gantry_Y_Stage` → `Shoulder_Link` | `[0, 0, 630]` | `+X` | `[-75°, +75°]` (geared 2-stage reduction; provides vertical Z reach) |
| `Arm_Twist` | Revolute | `Shoulder_Link` → `Arm_Twist_Link` | `[0, 0, 570]` | `+Z` | `[-180°, +180°]` (limited by cabling) |
| `Wrist_Pitch` | Revolute | `Arm_Twist_Link` → `Wrist_Pitch_Link` | `[0, 0, 230]` | `+X` | `[-90°, +90°]` (differential bevel wrist) |
| `Wrist_Roll` | Revolute | `Wrist_Pitch_Link` → `Claw_Roll_Link` | `[0, 0, 195]` | `+Z` | `[-180°, +180°]` (differential bevel wrist) |
| `Claw_Open_L/R` | Prismatic | `Claw_Roll_Link` → `Claw_Jaw_L/R` | `[±11, 0, 165]` | `∓X` | Held closed on `Spoon_Hex_Shaft` |
| `Spoon_Grasp` | Fixed | `Claw_Roll_Link` → `Spoon_Assembly` | `[0, 0, 140]` | `+Z` | Rigid attachment during scooping |

> **Phase 0 Kinematic Audit Gate (Critical)**: Because there is **no prismatic Z-axis**, in the nominal vertical pose `Serving_Spoon` sits at `z = 128–142 mm` while the hotel pan bottom is at `z = 95 mm` (33 mm lower); `Quarter_Hotel_Pan` also extends to `Y = -525 mm` (100 mm beyond `Gantry_Y`'s `-425 mm` limit); and `Arm_Twist` (`+Z`) is collinear with `Wrist_Roll` (`+Z`) at `Wrist_Pitch = 0` (gimbal singularity). Phase 0 **must** verify spoon-tip workspace reachability to all 4 pan corners at `z = 95 mm` and the bowl center, and configure singularity-damped IK before Phase 1 begins.

### 2.3 CAD-to-Sim Pipeline (MVP Direct Compiler, Refactor-Ready for MIT CAD)
To avoid premature abstraction before the **MIT CAD** export schema exists, Phase 0 implements a clean, direct compiler (`tools/sc_to_mjcf.py`) backed by simple internal Python dataclasses (`LinkSpec`, `JointSpec`, `MeshSpec`) so a future `mit_cad_to_mjcf.py` parser can swap in cleanly without touching the physics or RL layers:

1. **SolidCraft Parser**: Reads `document.json` (mapping the 53 bodies to the 8 articulated links + 3 static worktable/container objects) and decodes `cache/preview.bin` (`SCMESH02` float64 triangle meshes) to `.stl` scaled `mm → m` (SI units internally).
2. **Convex Decomposition & Inertias**: Runs `coacd` with tight concavity tolerance (`threshold ≤ 0.03`) specifically on concave collision-critical meshes (`Quarter_Hotel_Pan`, `Table_Bowl`, `Serving_Spoon`) so the 14 mm-deep spoon bowl stays hollow and never seals flat. Estimates link masses/inertias from material density defaults (aluminum frame, PLA/PETG printed parts, stainless steel spoon/pan) overridable in `hardware.yaml`.
3. **MJCF Emission**: Emits `assets/gantry_scoop.xml` with `position` actuators (`forcerange` torque saturation + `kp`/`kv` damping), joint limits, and `overhead_cam` / debug camera mounts.

---

## 3. Physics Engine & Clumping Solids Architecture

### 3.1 Engine Choice: MuJoCo (Primary)
| Criterion | **MuJoCo** (Recommended) | Genesis / Taichi (MPM) | PyBullet |
| :--- | :--- | :--- | :--- |
| **License** | Apache 2.0 (Free) | Apache 2.0 / MIT | zlib |
| **CPU Speed** | Very fast (C engine, no GPU required) | Slow on CPU; needs CUDA GPU for speed | Moderate |
| **Articulated Robot Fidelity** | Gold standard (gears, friction, constraints) | Good, younger ecosystem | Good, older solver |
| **Headless Agent Rendering** | Native EGL/OSMesa (`mujoco.Renderer`) | Heavier headless setup | TinyRenderer / EGL |
| **RL / Ecosystem** | Native Gymnasium, SB3, CleanRL, MJX (GPU later) | Emerging | Mature but legacy |

**Decision**: Use **MuJoCo** as the primary physics backend. It installs cleanly via `uv`, runs deterministically on CPU today, scales to GPU later via MuJoCo MJX if needed, and offers fast headless rendering for agent inspection.

### 3.2 Modeling Clumping Solids (Beans, Rice, Sticky Foods)
Standard rigid spheres roll like marbles and fail to capture clumping foods. We will model clumping solids in MuJoCo using a **Cohesive Discrete Element Method (DEM)** layer:

1. **Particle Geometry, Pan-Volume Budget & Fast Resets**:
   - Configurable **particle primitives**: capsules/ellipsoids (for beans/rice grains) or 2-sphere clumps to create geometric interlocking and natural angle of repose.
   - **Volume-Accurate Particle Sizing (Diameter, not Radius)**: The full quarter hotel pan (`182 × 285 mm`) holds `~2,075 cm³` at 40 mm depth (~2,300 particles at 10 mm diameter). To keep particle-to-spoon proportions physically realistic (`Serving_Spoon` depth is `14 mm`) without crushing CPU speed:
     - *Fast RL Mode (Partitioned Active Bed)*: Uses a removable virtual divider / raised false-bottom creating a **`120 × 120 × 35 mm` active scoopable bed** filled with **400–600 particles at `6–8 mm` diameter**. Throughput is measured empirically as a Phase 1 benchmark gate.
     - *High-Fidelity Eval / Multi-Scoop Mode*: **800–1,500 particles at `4–6 mm` diameter** with far-field particle sleeping/deactivation outside an active radius around the spoon.
   - **Pre-Settled Snapshot Caching**: `env.reset()` loads a pre-settled `mjData` snapshot (`<2 ms`) rather than simulating gravity settling from scratch every episode.

2. **Cohesive DEM via MuJoCo Native `margin`/`gap` + 1-Bit Hysteresis**:
   - Rather than a custom Python spatial hash (which cannot compute exact gap distances to a convex-decomposed concave spoon), we set MuJoCo geom **`margin = gap = d_break`** on particles, `Serving_Spoon`, and `Quarter_Hotel_Pan`. MuJoCo's C broadphase/narrowphase automatically computes exact particle–particle *and* particle–concave-mesh surface gap $d$ and contact normal $\hat{n}$ in `mjData.contact` without activating repulsive constraints while $d > 0$.
   - A small **Numba/Cython kernel** iterates `mjData.contact` each substep (`dt = 1–2 ms`, `Newton`/`PGS` solver, inelastic `solref`/`solimp` damping) and writes bounded, velocity-damped attractive forces to `mjData.xfrc_applied` with a **1-bit contact-formation hysteresis latch**:
     - Bond **activates** only upon true contact ($d \le 0$) and **breaks** when stretched past $d > d_{\text{break}}$ (eliminating unphysical air-gap magnetic suction).
     - Active bond pull-off force is bounded by JKR theory: $F_{\text{coh}}(d, v_n) = \min\!\left(F_{\text{pull}}\!\left(1 - \frac{d}{d_{\text{break}}}\right),\, F_{\max}\right) - c_n v_n$, where $F_{\text{pull}} = \frac{3}{2}\pi \Delta\gamma R^*$ for inter-particle ($\Delta\gamma_{gg}$) and particle–stainless-steel ($\Delta\gamma_{gw}$) pairs.
   - **Literature-Grounded Initial Presets (Cooked Black Beans & Cooked Rice)** (full derivation and citations in `docs/food_physics_research.md`):

     | Parameter | Cooked Black Beans (Drained) | Cooked Jasmine / White Rice | Cooked Sticky Short-Grain Rice |
     | :--- | :---: | :---: | :---: |
     | **True Particle Size ($L \times W \times T$)** | `11 × 7 × 5 mm` ($R_{\text{eq}} \approx 4.1$ mm) | `9.5 × 3.0 × 2.6 mm` ($R_{\text{eq}} \approx 2.3$ mm) | `7.4 × 3.8 × 2.8 mm` ($R_{\text{eq}} \approx 2.3$ mm) |
     | **Bulk / True Density ($\rho_b / \rho_p$)** | `727 / 1,150 kg/m³` | `668 / 1,120 kg/m³` | `680 / 1,120 kg/m³` |
     | **Restitution ($e$)** | `0.08 – 0.20` (inelastic) | `0.05 – 0.20` | `0.05 – 0.15` |
     | **Friction ($\mu_{s,gg} / \mu_{s,gw} / \mu_r$)** | `0.30–0.55 / 0.30–0.60 / 0.05–0.15` | `0.50–0.80 / 0.55–0.80 / 0.10–0.30` | `0.60–0.90 / 0.65–0.95 / 0.15–0.40` |
     | **Bond Number ($Bo = F_{\text{pull}}/mg$)** | `0.1 – 0.25` (weakly cohesive) | `2 – 8` (moderately sticky) | `8 – 20` (strongly clumping) |
     | **JKR Cohesion $\Delta\gamma_{gg}$ (real grain)** | `0.02 – 0.15 J/m²` *(up to 0.40 in thick aquafaba)* | `0.22 – 0.90 J/m²` | `0.90 – 2.20 J/m²` |
     | **Stainless Steel Adhesion $\Delta\gamma_{gw}$** | `0.02 – 0.15 J/m²` | `0.5–1.0 × Δγ_gg` | `0.5–1.0 × Δγ_gg` |
     | **Target Angle of Repose (AoR)** | `32° – 45°` | `45° – 60°` | `55° – 75°+` (clump/plug) |

   - **Coarse-Graining Scaling Law**: When using upscaled pseudo-particles ($R_{\text{sim}} > R_{\text{real}}$) for fast CPU RL rollouts, JKR surface energy **must** scale quadratically to preserve the macro-scale Bond number ($Bo \propto \Delta\gamma / R^2$):
     $$\Delta\gamma_{\text{sim}} = \Delta\gamma_{\text{real}} \left(\frac{R_{\text{sim}}}{R_{\text{real}}}\right)^2$$

### 3.3 Sim-to-Real Calibration Protocol (Physical Test Environment)
To validate and tune simulator parameters against real cooked black beans and cooked rice using only a 0.1 g kitchen scale, a phone camera/inclinometer, and an open cylinder (80–100 mm) in the actual quarter hotel pan + serving spoon (full procedure in `docs/food_physics_research.md`):
1. **Bulk Density & Grain Mass**: Match settled bed height and total pan mass first.
2. **Inclined-Plane Pan Slide/Stick Test** + **Spoon-Inversion Adhesion Test**: Measure incipient slide angle ($\theta_{\text{slide}}$), detachment tilt ($\theta_{\text{detach}}$), and residual stuck mass ($m_{\text{stuck}}$) to isolate food–stainless-steel parameters ($\mu_{s,gw}, \Delta\gamma_{gw}$) from bulk cohesion.
3. **Cylinder-Lift Angle of Repose / Slump Test**: Fit bulk grain–grain friction and cohesion ($\mu_{s,gg}, \mu_r, \Delta\gamma_{gg}$) via a small simulated DoE grid.
4. **Standardized Scoop Mass Distribution**: Validate end-to-end scooped mass vs. depth and dump-angle release, and set domain-randomization bounds to bracket real-world cooling/moisture variance.

---

## 4. Non-Static Environment & Disturbance Model

To prevent policies from memorizing static open-loop trajectories, the simulator supports **multi-scoop episodes** and **dynamic perturbations**:

1. **Progressive Depletion**:
   - An episode can run for $K$ consecutive scoops (e.g., $K = 5\text{–}15$) without resetting the source pan. The food level drops, craters form, and particles migrate toward pan corners, forcing the policy to adapt its target $(x, y, z)$ and entry angle.
2. **Mid-Episode Disturbances (Configurable Schedule / Event Hooks)**:
   - **Pile Reshuffling / Human Stir**: Randomly displace or tilt a subset of particles in the hotel pan between scoops, or remove a random chunk (simulating a human or second scoop taking from the pan).
   - **Container Pose Jitter**: Small random shifts/rotations ($\pm 10\text{ mm}, \pm 5^\circ$) of the hotel pan or bowl.
   - **Property Drift**: Gradual increase in cohesion/stickiness over episode time to simulate cooling/drying.
3. **Low-Cost Hardware Imperfections & 3D-Printer-Style Recalibration *(Phase 3)***:
   - **Low-precision actuators**: Arm servos are modeled via MuJoCo `position` actuators with realistic `forcerange` torque saturation, `kp`/`kv` compliance, and optional angular backlash/deadband when plunging into dense sticky rice.
   - **Drift vs. Idler Encoders & Visual Fiducials**: `X_Idler_Encoder` / `Y_Idler_Encoder` mitigate drive-wheel slip, so modeled gantry drift specifically represents **idler-wheel slip / missed ticks / uncalibrated zero offset** over consecutive scoops. A zero-cost printed fiducial (AprilTag / color marker) on the spoon wrist and pan/bowl rim gives `overhead_cam` **zero-cycle-time visual drift & container-nudge tracking**, reserving the mechanical **`recalibrate()` / endstop home action** (which carries a cycle-time cost) for gross slip recovery.

---

## 5. Control, Action Interfaces & `ScoopEnv` Contracts

All controllers run through one canonical `ScoopEnv(gymnasium.Env)` using **SI units internally** (`m, kg, s, rad`) and human-friendly units (`mm, g, deg`) in CLI/reports.

### 5.1 Action Tiers (MVP Consolidated)
| Tier | Mode Name | Action Space | Rollout Phase |
| :--- | :--- | :--- | :--- |
| **Tier 1 (MVP Primary)** | `parametric_scoop` | Fixed-length continuous vector for one full scoop cycle (see schema below), executed via internal Tier 2 IK. | **Phase 2 (MVP)** — manual baselines, sweeps, Hydrogen/VLM agents, fast RL. |
| **Tier 0 (Thin Wrapper)** | `image_delta` | Interactive CLI/agent wrapper over Tier 2 IK: receives latest `overhead_cam` PNG (with mm grid overlay) and accepts `move_delta(dx, dy, dz, dpitch, droll)`, `scoop_at(x, y)`, `pour()`, `recalibrate()`. | **Phase 2 (MVP)** — direct AI-agent experimentation & VLM prototyping. |
| **Tier 2 (Internal Engine)** | `task_space` | 6-DOF end-effector delta pose `(dx, dy, dz, droll, dpitch, dyaw)` at 20–50 Hz via singularity-damped least-squares IK. | **Phase 2 (Internal)** — trajectory executor for Tiers 0 & 1; optional mid-level RL. |
| **Tier 3 (Deferred)** | `joint_space` | 6-DOF target joint positions/velocities at 50–100 Hz. | **Phase 3+** — low-level RL & sim-to-real motor control. |

### 5.2 `parametric_scoop` Action Schema (MVP Contract)
| Parameter | Units (CLI / Internal) | Default Bounds | Description |
| :--- | :---: | :---: | :--- |
| `entry_x`, `entry_y` | `mm` / `m` | Pan interior `[-75, 75] × [-505, -260]` mm | Horizontal scoop start point in hotel pan |
| `entry_depth_z` | `mm` / `m` | `[98, 155]` mm | Target spoon-tip bottom height above worktable (`95 mm`) |
| `approach_pitch` | `deg` / `rad` | `[10°, 55°]` | Nose-down spoon entry angle into food bed |
| `drag_length` | `mm` / `m` | `[20, 120]` mm | Horizontal scoop stroke distance before leveling |
| `lift_pitch_rate` | `deg/s` | `[30, 180]` deg/s | Curl-up rate during lift-out to retain heap |
| `drop_x`, `drop_y`, `drop_z` | `mm` / `m` | Bowl center `±40 mm`, `z ∈ [175, 230]` mm | Pour position over `Table_Bowl` |
| `pour_angle` | `deg` / `rad` | `[90°, 175°]` | Spoon inversion angle during deposit |
| `shake_amp`, `shake_hz` | `deg`, `Hz` | `[0°, 20°]`, `[0, 6]` Hz | Optional flick/shake to detach sticky rice |

---

## 6. Observations, Metrics & Reward Formulation

### 6.1 Observation Channels (Low-Cost Hardware Realistic)
To stay faithful to an ultra-low-cost BOM, policy observations are strictly separated from oracle/debug state:
- **Primary External Sensor — Fixed Overhead RGB-D Camera (`overhead_cam`)**: Mounted on the gantry frame with a field of view spanning `Quarter_Hotel_Pan`, `Table_Bowl`, **and the surrounding `Worktable` surface**. Provides synchronized RGB and depth (RGB-D) sensing—in Phase 2 simulated via `RgbdBeliefAdapter` with realistic depth degradations including stainless-steel specular/multipath depth holes, dark-albedo / black-bean IR absorption dropouts (reflected in `pan_valid_mask` with `NaN` in `pan_heightmap_m`), Gaussian depth noise, lighting/exposure jitter, and camera extrinsic jitter. Supports:
  1. **Pile & Depletion Tracking**: Estimating remaining food height/distribution inside the hotel pan.
  2. **Container & Spoon Localization**: Visual verification of pan/bowl pose and drift relative to the gantry.
  3. **Worktable / Ground Waste & Spillage Detection**: Detecting dropped beans, rice grains, or clumps on the worktable surface (outside both containers) via background subtraction / ROI segmentation so policies and the Hydrogen agent can directly observe waste without relying on oracle state.
- **Low-Cost Proprioception**: Commanded servo targets (plus noisy/drifted encoder readouts from `X_Idler_Encoder` / `Y_Idler_Encoder` and simple endstop/homing switches). No expensive 6-axis wrist F/T sensor is assumed.
- **Optional Low-Cost Bowl Scale**: Configurable boolean (`enable_bowl_scale`) representing a cheap load cell under `Table_Bowl` (or disabled to train purely vision-based portion estimation).
- **Debug / Agent-Inspection Cameras & Oracle State (Eval & Debugging Only)**: Additional `side_cam` and `wrist_cam` views plus exact particle positions and per-particle region labels (`in_pan`, `on_spoon`, `in_bowl`, `spilled_table`, `spilled_floor`) used for ground-truth scoring and agent debugging—never leaked to deployable policies.

### 6.1a Lightweight Open-Source Perception & Segmentation Module (`perception/`)
Rather than requiring a heavy VLM on every control step, `overhead_cam` (`640 × 480` RGB, top-down over pan + bowl + surrounding worktable) feeds a clean `extract_scene_features(rgb)` interface:
1. **MVP Baseline (Phase 2 — OpenCV / MuJoCo Masks)**: Calibrated homography + static-background subtraction + HSV thresholding (and optional MuJoCo native segmentation masks for fast ablations) running at >60 FPS on CPU to emit `pan_food_mask`, `pan_peak_xy`, `bowl_fill_area`, `worktable_waste_blobs`, and `spoon_xy_est` + an optional mm-grid annotated PNG for agents.
2. **Neural Segmentation Plug-in *(Phase 3+ / Sim-to-Real)***: Swappable lightweight open-source models (**MobileSAM**, **FastSAM**, or **YOLOv8-nano-seg** ONNX CPU) once real-camera lighting and food-appearance robustness are needed.

### 6.2 Evaluation Scorecard, Region Bounds & Reward
- **Target Portion Unit**: Locked to **grams** (default `m_target = 50.0 g ± 5.0 g`) so simulation metrics match the physical 0.1 g kitchen scale in Section 3.3.
- **Post-Pour Settle Window & Region Classification**: Evaluated after a `0.5 s` post-pour settle window using particle COM bounds:
  - `in_pan`: inside `Quarter_Hotel_Pan` interior box (`x ∈ [-85, 85]`, `y ∈ [-518, -247]`, `z ∈ [95, 180]` mm).
  - `in_bowl`: inside `Table_Bowl` cylinder (`r ≤ 96 mm` around `(0, -115)` mm, `z ∈ [95, 190]` mm).
  - `on_spoon`: within 20 mm above the `Serving_Spoon` bowl frame.
  - `spilled_table` / `spilled_floor`: all remaining particles (`z ≥ 90 mm` on table vs. `z < 90 mm` off table).
- **Scorecard Metrics**:
  - **Portion Accuracy**: $\Delta m = |m_{\text{delivered}} - m_{\text{target}}|$ (grams & % error).
  - **Spillage / Waste**: Ground-truth $m_{\text{spilled}}$ + `spillage_ratio` $= m_{\text{spilled}} / \max(m_{\text{picked}}, \epsilon)$, paired with the `overhead_cam` worktable-ROI visual waste estimate ($\hat{A}_{\text{spill}}$).
  - **Cycle Time**: $t_{\text{cycle}}$ (seconds from start of approach to return-to-ready).
  - **Mechanical Safety**: Hard collision impulses with pan/bowl walls or worktable, joint limit violations.

**Composite RL Reward (initial default weights: $w_{\text{acc}}=2.0,\; w_{\text{spill}}=3.0,\; w_{\text{time}}=0.1,\; w_{\text{coll}}=0.5,\; R_{\text{bonus}}=+1.0$)**:
$$R = -w_{\text{acc}} \frac{|m_{\text{delivered}} - m_{\text{target}}|}{m_{\text{target}}} - w_{\text{spill}} \frac{m_{\text{spilled}}}{m_{\text{target}}} - w_{\text{time}} t_{\text{cycle}} - w_{\text{coll}} C_{\text{impulse}} + R_{\text{bonus}}(\text{within } \pm 10\% \text{ & zero spill})$$
*(For vision-only RL with `enable_bowl_scale=False`, use **asymmetric actor-critic**: privileged ground-truth mass in the critic, `overhead_cam` + proprioception only in the actor.)*

---

## 7. Agent-First Introspection & Iteration Architecture

To make it effortless for an AI agent (or human) to inspect, debug, and iterate on the simulator:

1. **Deterministic CLI Runner (`scoop_sim/cli.py`) & Trace-Replay Rendering**:
   - Run any policy or parameter JSON with a fixed seed: `uv run scoop-sim run --policy ... --food sticky_rice --seed 42 --out runs/exp01/`
   - **Zero-Overhead Headless RL + On-Demand Rendering**: During sweeps and RL training, rendering is disabled and each episode saves only a ~1 KB deterministic seed + action trace (`trace.json`) plus `summary.json` (scorecard metrics, food preset, failure tags like `UNDER_SCOOP`, `RIM_SPILL`, `SPOON_STICKING`, `PAN_COLLISION`).
   - On demand, `uv run scoop-sim render --trace runs/exp01/trace.json` deterministically replays *only* selected episodes to emit `telemetry.jsonl`, a multi-angle keyframe `contact_sheet.png` (`approach`, `entry`, `scoop_bottom`, `lift`, `transit`, `pour`, `post_drop` from `overhead_cam` and `side_cam`), and optional `rollout.gif` / `rollout.mp4`.
2. **State Checkpointing & Branching**:
   - `env.save_snapshot(path)` / `env.load_snapshot(path)` serializes full MuJoCo `qpos`, `qvel`, particle states, and RNG state. An agent can pause right before a tricky depleted-pan scoop and test 10 different scoop trajectories from the exact same pile state.
3. **Interactive Inspection & Parameter Sweeps**:
   - Built-in batch sweep command (`scoop-sim sweep`) to run parallel CPU rollouts across food presets and disturbance levels and emit a comparison table.

### 7.1 Two-Stage Closed-Loop Simulator Realism & Self-Improvement Feedback Layer
Rather than endlessly tuning physics in a vacuum before the robot can scoop, simulator refinement runs in **two explicit stages** powered by a **fresh-eyes Realism Critic Subagent → Patch → Verify loop**:

- **Stage 1 — Working Policy First**: Get a working scooping policy (Tier 0 `image_delta` or Tier 1 `parametric_scoop`) running end-to-end in the initial baseline simulator so we have realistic, contact-rich scooping motions rather than synthetic toy motions.
- **Stage 2 — Policy-Driven Simulator Critique & Refinement**: Execute that working policy through the simulator and invoke a **Realism Critic subagent** specifically to judge *whether the simulator itself behaves realistically relative to the robot's actions* (e.g., how beans cascade, how rice shears/clings/releases from the spoon, whether particles tunnel or explode, and whether gantry/servo motion looks physically plausible). Patch the simulator, re-run the *same* policy via `scoop-sim diff`, and iterate until realism defects clear (then re-adapt the policy to the upgraded sim).

```text
  [Stage 1: Working Policy] ──► [Stage 2a: Run Policy & Probes] ──► Contact Sheets / MP4s + Physics Health JSON
                                       ▲                                                │
                                       │                                                ▼
                                [2c: Patch & Diff] ◄── [2b: Critique] Realism Critic Subagent
                                Builder patches sim    (judges sim realism relative to robot behavior;
                                + `scoop-sim diff`      outputs ranked defects & parameter/code fixes)
```

1. **Automated Realism Probe Suite (`diagnostics/probes.py`)**:
   - Standardized, deterministic test routines run after any simulator change:
     - *Virtual Bench Tests*: Simulated cylinder-lift AoR/slump, inclined-plane slide, and spoon-inversion adhesion tests mirroring Section 3.3.
     - *Canonical Robot Scoop Codes*: Fixed, repeatable scoop-and-pour trajectories (slow/fast, shallow/deep) to expose edge cases like particle tunneling, jitter/explosions, unnatural bouncing, or unrealistic clumping.
2. **Physics Health & Visual Diagnostic Packet**:
   - Every probe emits both **visual artifacts** (synchronized overhead/side/close-up keyframe contact sheets + short MP4/GIF) and **numerical sanity checks** (mass conservation, max penetration depth, contact solver convergence, kinetic energy decay after settling, measured AoR, spoon cling fraction).
3. **Dedicated Realism Critic Subagent Workflow**:
   - **Fresh-Eyes Separation**: Rather than having the same agent blindly grade its own physics tweaks, a dedicated **Realism Critic subagent** is invoked at the end of each iteration with *only* the probe contact sheets/videos, physics health JSON, food-physics reference targets (`docs/food_physics_research.md`), and any real-world reference clips in `calibration_data/`.
   - **Structured Critique Output**: The critic produces a machine-readable + markdown `critique.json` listing severity-ranked realism defects (e.g., `BOUNCY_BEANS`, `ZERO_SPOON_CLING`, `SPOON_RIM_TUNNELING`, `UNREALISTIC_CLUMP_SHEAR`), the exact frames/metrics demonstrating each defect, and ranked root-cause hypotheses pointing to specific levers (`food_presets.yaml`, `cohesion.py`, solver timestep/iterations, or convex hull margin).
   - **Patch → Re-Run → Convergence Gate**: The builder agent applies a targeted fix, re-runs the exact same seeded policy/probes to generate a new `summary.json` + `contact_sheet.png` for direct side-by-side comparison by the critic, and loops until all high-severity defects clear. *(Automated `scoop-sim diff` and real-to-sim camera twin matching against `calibration_data/` are layered in Phase 3 once physical bench-test clips are collected.)*

### 7.2 Human-in-the-Loop (HITL) Visual Review Fast-Track
Because a human can immediately eyeball bad scoop trajectories, rim collisions, or unrealistic food behavior without knowing MuJoCo internals, the simulator prioritizes a fast **`Run → Eyeball Clip → Update`** loop:
- **Milestone 1 (First Watchable Clip)**: Convert the CAD to MJCF, run the reachability check, drop ~400 baseline cooked-black-bean particles into the hotel pan, execute one scripted scoop-and-pour trajectory, and render a **5-second side-by-side `overhead_cam` + `side_cam` MP4/GIF** (with a live HUD for spoon/bowl/spilled grams) plus a keyframe `contact_sheet.png`.
- **Milestone 2 (HITL + Realism Critic Tandem)**: Translate plain-English eyeball feedback into concrete trajectory/physics patches, add the MuJoCo `margin`/`gap` cohesion kernel for cooked rice, and return before/after clips alongside the Realism Critic subagent's numerical checks.

---

## 8. Proposed Repository Layout & Phased Roadmap

```text
Pedro2/
├── data/
│   └── Gantry_Scoop_Friction_Gantry.sc   # Source CAD (read-only)
├── docs/
│   ├── simulator_design.md               # This design doc
│   ├── food_physics_research.md          # Cooked bean & rice DEM parameters
│   └── egm_review_report.md              # Elephant Goldfish Model review
├── tools/
│   └── sc_to_mjcf.py                     # Direct .sc -> STL + coacd + MJCF compiler
├── assets/                               # Generated meshes, MJCF XML & cached settled snapshots
├── calibration_data/                     # Physical bench-test photos/logs (Phase 3+)
├── scoop_sim/
│   ├── env.py                            # Gymnasium ScoopEnv (Tier 1 primary + Tier 0/2 wrappers)
│   ├── cohesion.py                       # MuJoCo margin/gap + 1-bit hysteresis Numba/Cython kernel
│   ├── food_presets.py                   # Cooked black beans & cooked rice presets + scaling law
│   ├── disturbances.py                   # Depletion, reshuffle, drift hooks (Phase 3)
│   ├── perception/                       # OpenCV/MuJoCo mask baseline (Phase 2); neural plug-in (Phase 3+)
│   ├── diagnostics/                      # Virtual bench tests (AoR, slide, spoon inversion) & physics health
│   ├── controllers/
│   │   ├── ik.py                         # Singularity-damped least-squares IK
│   │   └── parametric.py                 # Tier 1 parametric scoop controller
│   ├── rendering.py                      # Headless multi-cam trace-replay & contact sheets
│   └── cli.py                            # Agent-friendly CLI (run, render, sweep, probe)
└── tests/                                # Reachability, physics sanity, mass conservation, IK tests
```

### Implementation Phases
- **Phase 0 — CAD Compiler & Kinematic Reachability Gate**: Build `tools/sc_to_mjcf.py`, verify convex hulls of pan/bowl/spoon (`coacd` concavity check), run the **workspace reachability audit** (spoon tip to all 4 pan corners at `z = 95 mm` + bowl center), and render a verification contact sheet.
- **Phase 1 — Granular Physics, Cohesive DEM & Virtual Bench Tests**: Implement partitioned active bed (`400–600` particles at `6–8 mm` diameter), pre-settled snapshot caching, and MuJoCo `margin`/`gap` + 1-bit hysteresis cohesion; benchmark CPU speed and run the 3 virtual bench tests (AoR, pan slide, spoon inversion) for cooked black beans and cooked rice.
- **Phase 2 — Stage 1 Working Policy + Stage 2 Realism Critic Loop**: Implement singularity-damped IK, Tier 1 `parametric_scoop` + Tier 0 `image_delta` wrapper, OpenCV perception baseline, and trace-replay `contact_sheet.png`. Get a working scooping policy end-to-end, then run the **Realism Critic subagent loop** to refine simulator physics relative to the robot's actions.
- **Phase 3 — Non-Static Conditions, Hardware Drift & Learning Loops**: Add full-pan multi-scoop depletion with particle sleeping, random disturbances, container jitter, servo torque saturation / idler drift + fiducial visual tracking, real-to-sim calibration matching, Tier 3 `joint_space` RL, and the Hydrogen/VLM agent loop.

---

## 9. Remaining Open Decisions & Risks

1. **Kinematic Pan-Bottom Reachability**: Phase 0's reachability audit may reveal that the current CAD's `Serving_Spoon` length or `Shoulder_Pitch` geometry cannot scrape the far corners of `Quarter_Hotel_Pan` horizontally at `z = 95 mm` without a slight CAD adjustment (e.g., raising the pan on a 25 mm riser or lengthening the arm tube).
2. **Low-Cost Servo & Drift Calibration**: Servo torque/speed curves (`forcerange`, `kp`/`kv`) and drift rates will be parameterized in `hardware.yaml` and calibrated once physical servos and endstops are tested.
3. **Bowl Scale vs. Vision-Only Portioning**: Keeping `enable_bowl_scale` configurable lets us test whether `overhead_cam` + asymmetric actor-critic achieves target accuracy (`±5 g`), or if a cheap load cell under `Table_Bowl` is worth adding to the BOM.
