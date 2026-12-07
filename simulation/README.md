# Gantry Scoop Robot Simulator

MuJoCo-based granular scooping simulator for the Gantry Scoop Robot, supporting cohesive cooked foods (cooked black beans, cooked jasmine rice) with tunable JKR cohesion, spoon adhesion, and live visual/interactive tuning.

## Setup

```bash
cd simulation
bash scripts/setup.sh
```

## Compile CAD to MuJoCo MJCF

Place `Gantry_Scoop_Friction_Gantry.sc` in `simulation/data/` (ignored by git) or pass `--sc <path>`:

```bash
MUJOCO_GL=egl uv run python tools/sc_to_mjcf.py --sc data/Gantry_Scoop_Friction_Gantry.sc
uv run pytest -v
```

## Run Scoop Simulation

```bash
# Default clumping cooked black beans
MUJOCO_GL=egl uv run scoop-sim run --food cooked_black_beans --out runs/cooked_beans

# Override cohesion / adhesion / friction from the CLI
MUJOCO_GL=egl uv run scoop-sim run \
  --food cooked_black_beans \
  --cohesion 0.70 \
  --spoon-adhesion 0.08 \
  --out runs/custom_beans
```

Outputs `scoop_preview.mp4`, `scoop_preview.gif`, `contact_sheet.png`, and `summary.json` into `--out`.

## Live Parameter Tuning

Presets live in `configs/food_presets.yaml` (`dry_beans`, `cooked_black_beans`, `sticky_black_beans`, `cooked_jasmine_rice`).

- **Browser slider UI (works headless / over SSH):**
  ```bash
  MUJOCO_GL=egl uv run scoop-sim tune --port 8765
  ```
- **Real-time 3D MuJoCo viewer (desktop display, hot-reloads `configs/food_presets.yaml` on save):**
  ```bash
  uv run scoop-sim viewer --food cooked_black_beans
  ```

## Documentation
- `docs/simulator_design.md` — Architecture, kinematic specs, action tiers, and HITL/Critic iteration loop
- `docs/food_physics_research.md` — Literature-backed cooked black bean & cooked rice DEM parameters and 5-test bench calibration protocol
- `docs/egm_review_report.md` — Elephant Goldfish Model design review report
