# Simplified Scooping & Grasping Simulation Plan (Tier A → B → C)

## Purpose
Learn two core manipulation capabilities for **Pedro One** cleanly and quickly in MuJoCo, without fighting 6-DOF arm IK coupling or heavy agentic evaluation infrastructure up front:
1. **Scooping food with minimal force** (Tier A — this folder)
2. **Grabbing and holding a spoon securely** under realistic scooping loads (Tier B)
3. **Integrating onto the full 6-DOF `pedro_one` gantry-arm** (Tier C)

---

## Tier A: Floating Differential-Wrist Scooping Sandbox (`simulation/simplified/`)

### Goal
Isolate **minimal-force food scooping** (entry angle, front vs. side slicing, floor clearance, compliance, pouring) and measure the **peak force/torque wrench `(F_max, τ_max)`** at the spoon neck — completely decoupled from 6-DOF arm IK bugs, handle collisions, and gripper slip.

### Architecture
- **Floating arm stand-in (`mocap` + `weld`) + upper `arm_twist`:** An invisible `arm_target` mocap body coupled to `arm_mount` via a tunable soft 6-DOF spring-damper (`<weld solref="..."/>`), with an explicit `arm_twist` (`+Z` hinge, `±180°`, higher reflected inertia) mounted above the differential wrist housing just like `Gantry_Scoop_Motion_Study.json`.
- **2-DOF Pitch/Yaw Bevel Differential Wrist + Claw:** `wrist_pitch` (`+X` hinge, `±105°`) and `wrist_yaw` (`+Z` differential output shaft, continuous) coupled via MuJoCo's native `<tendon><fixed>` differential (`diff_L = pitch + yaw`, `diff_R = pitch - yaw`) and actuated by `motor_L` and `motor_R` with realistic torque caps (`forcerange`), producing the true diamond-shaped differential torque envelope ($|\tau_{\text{pitch}}| + |\tau_{\text{yaw}}| \le 2\tau_{\max}$). A parallel claw extends straight down (`-Z`) from `Output_Base` and grips the spoon handle horizontally along `-Y` (perpendicular to the `+Z` output shaft), so the two low-inertia differential axes act as **Pitch** (vertical contact) and **Yaw** (lateral contact) with full spoon-length lever arm.
- **Stainless-Steel Serving Spoon:** Smooth 15 mm concave oval-teardrop depression (`66 × 90 mm`) built from vertex-sharing inline convex `<mesh>` wedges with a gooseneck handle and thin `1.4 mm` flared edges all 360° around (zero vertical walls, zero jagged corners), supporting both front (`-Y`) and side (`±X`) slicing.
- **Workspace & Cohesive Food:** GN 1/6 hotel pan (`176 × 162 × 75 mm`), Ø150 mm serving bowl, and cohesive granular food via `scoop_sim.cohesion.CohesiveDEMKernel` and `simulation/configs/food_presets.yaml` (`dry_beans`, `cooked_black_beans`, `sticky_black_beans`, `cooked_jasmine_rice`).
- **Direct Force/Torque Sensing:**
  - Low-inertia differential motor torques (`motor_L`, `motor_R` → `diff_pitch_torque_nm`, `diff_yaw_torque_nm`) for proprioceptive pan-floor and side-wall edge detection without fighting arm reflected inertia.
  - 6-axis `<force>` + `<torque>` sensor (`spoon_ft_site`) at the spoon neck plus separated per-step logging of `spoon ↔ food` and `spoon ↔ pan` contact forces for ground-truth validation.

---

## Execution Steps & Status

### Step 1 — Local Mac Setup (`Done`)
- [x] Sync Python 3.13 virtual environment in `simulation/.venv` (`mujoco 4.1.0`, `numpy`, `scipy`, `pyyaml`, `pillow`, `imageio-ffmpeg`, `mjpython`).
- [x] Verify macOS headless rendering (`cgl`) and interactive viewing (`mjpython` / `mujoco-studio --gfx web`).

### Step 2 — Minimal Tier A Scene & Component Visualization (`Done`)
- [x] Implement [scene.py](scene.py) (`TierAConfig`, `TierAEnv`, `build_tier_a_xml`) and [visualize.py](visualize.py).
- [x] Align wrist kinematics with `cad/pedro_one/studies/Gantry_Scoop_Motion_Study.json`: upper `arm_twist` (`+Z`, higher reflected inertia) above the differential housing, 2-DOF bevel differential (`wrist_pitch` `+X` & `wrist_yaw` `+Z`), and downward (`-Z`) claw gripping the spoon handle horizontally along `-Y` (perpendicular to the output shaft).
- [x] Model thin-edged smooth concave stainless serving spoon (`15 mm` depression, flush convex `<mesh>` wedges tapering to `1.4 mm` rim all 360° around) and backport the spoon geometry to `simulation/tools/mit_cad_to_mjcf.py`.
- [x] Verify physics settling, differential hold torques, neck F/T readout, and multi-angle 4-panel component visualization (`simulation/runs/tier_a_components.png`).

### Step 3 — Food-Free 6-DOF Spoon-in-Pan Movement Manifold & Explorer (`Done`)
- [x] **Isolate intrinsic spoon-in-pan geometry (`n_particles = 0`, full 6-DOF `SE(3)`):**
  - Keep wrist-housing collisions disabled (robot-specific collisions and arm IK constraints are layered in later) and run without food particles for high-throughput kinematic collision checks in MuJoCo.
  - Sample diverse valid starting poses inside the GN 1/6 hotel pan (floor, walls, corners, varied `(x, y, z, roll, pitch, yaw)`).
- [x] **Reversible inside-out tree search (`simulation/simplified/manifold_search.py`):**
  - Run 6-DOF sampling-based tree search (e.g., RRT-Connect / bidirectional tree) from each interior pose to clear free space above the pan; without food, every valid exit path reverses directly into a valid entry path.
  - **Allow floor/wall sliding & unconstrained orientation:** Accept grazing/sliding contact with the pan floor and inner walls up to a tight penetration tolerance (`<= 0.5 mm`, with dense edge interpolation to prevent tunneling through `4 mm` walls), while keeping orientation unconstrained during search.
  - Passively log per-waypoint attributes (contact mode: free / floor-slide / wall-slide, minimum clearance, spoon cup-up tilt) and optionally run a fast dynamic replay pass for pan contact force sanity checks.
- [x] **Cluster & save the movement manifold:**
  - Group successful trajectories into families of similar maneuvers (e.g., floor-slide lifts, wall/corner twist-outs, front/side extractions) and persist the dataset (`simulation/runs/spoon_manifold.*`) for downstream food-loaded scooping in Step 4.
- [x] **Browser manifold explorer with one-click MuJoCo launch (`simulation/simplified/explore_manifold.py` & `replay_manifold.py`):**
  - Serve a lightweight local Python web explorer (`http.server`) displaying 3D bundles of clustered trajectories inside the hotel pan with cluster/contact/tilt/region filters and a time scrubber.
  - Provide **"Open in MuJoCo"** buttons on every cluster and trajectory that spawn native `mjpython` showing the cluster's 3D trajectory ribbons (`viewer.user_scn`) overlaid on the hotel pan with live spoon replay.

### Step 4 — Learn & Optimize Minimal-Force Scooping (`Next`)
- [ ] **Proprioceptive differential edge sensing (`wrist_pitch` + `wrist_yaw`):**
  - Because the proximal arm/gantry has high reflected inertia, sense pan/food contact strictly through the two low-inertia differential axes (`motor_L`, `motor_R` → `diff_pitch_torque_nm`, `diff_yaw_torque_nm`) rather than arm joint torques or full 6-axis force/moment decoupling.
  - Use `diff_pitch_torque_nm` (full spoon-length lever arm) to detect pan floor / vertical digging resistance and `diff_yaw_torque_nm` (full spoon-length lever arm, eliminating the lateral blind spot of a collinear twist mount) to detect side-wall / lateral sweeping contact.
  - Keep a non-zero pitch or yaw incidence angle (`15°–30°`) during approach/scoop to avoid the remaining dead-on axial (`-Y`) blind spot.
  - Use the simulated 6-axis `spoon_ft_site` sensor as ground truth only to calibrate and validate differential torque edge-detection thresholds.
- [ ] **Stiff vs. compliant comparison & admittance loop:** Sweep weld/wrist stiffness (`solref`, `motor_kp`) and add a 50–500 Hz differential-torque admittance inner loop (yield upward in `Z` / ease pitch when `diff_pitch_torque_nm` exceeds threshold; yield laterally / ease yaw when `diff_yaw_torque_nm` exceeds threshold).
- [ ] **Trajectory & policy optimization:** Sweep/optimize entry angle, slicing depth, sweep speed, curl profile, and `arm_twist` + `wrist_pitch` pour/dump motion for **high bowl delivery at minimal peak force/torque** across food presets (`dry_beans` → `cooked_black_beans` → `sticky_black_beans` → `cooked_jasmine_rice`).
- [ ] **Record Tier B/C handoff specs:** Capture the winning low-force trajectories, differential torque edge-detection thresholds, and ground-truth peak scooping wrench `(F_max, τ_max)`.

---

## Upcoming Tiers (After Tier A)

- **Tier B — Floating Parallel-Jaw Spoon-Grasping Sandbox:** Actuated parallel jaws on a floating carrier + `<freejoint/>` spoon on a rest (zero food particles, 500+ FPS). Tune grasp approach, pad friction (`condim="4"/"6"`), clamping force, and jaw geometry (flat pads vs. V-groove/form-closure), and verify the grasp holds under Tier A's measured peak scooping wrench `(F_max, τ_max)`.
- **Tier C — Full 6-DOF `pedro_one` Arm Integration:** Re-attach the full gantry + shoulder + differential wrist with realistic hardware torque limits (`forcerange`) and verify collision-free execution of the verified Tier A & Tier B maneuvers.

---

## Quick Commands (from repo root)

```bash
# Render 4-panel component inspection PNG + save MJCF XML
PYTHONPATH=simulation simulation/.venv/bin/python -m simplified.visualize \
  --out simulation/runs/tier_a_components.png \
  --save-xml simulation/runs/tier_a_scene.xml

# Open interactive 3D viewer (macOS)
PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.visualize --viewer

# Uncluttered robot-only inspection (0 beans, great with Left Panel -> Rendering -> Label -> Body)
PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.visualize --viewer --n-particles 0

# Open saved XML in MuJoCo Studio Web Viewer (browser)
simulation/.venv/bin/mujoco-studio --gfx web --private simulation/runs/tier_a_scene.xml

# Build & cluster a 6-DOF food-free spoon-in-pan movement manifold
PYTHONPATH=simulation simulation/.venv/bin/python -m simplified.manifold_search \
  --n-starts 80 --n-clusters 8 --verify-dynamics --out simulation/runs/spoon_manifold

# Launch local browser manifold explorer (with one-click "Open in MuJoCo" buttons)
PYTHONPATH=simulation simulation/.venv/bin/python -m simplified.explore_manifold \
  --manifold simulation/runs/spoon_manifold --port 8765

# Directly replay a trajectory cluster in native 3D MuJoCo (add --reverse for entry move)
PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.replay_manifold \
  --manifold simulation/runs/spoon_manifold --cluster 0
```
