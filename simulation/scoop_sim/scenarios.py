"""Scenario specification, in-memory MJCF scene builder, and 4-point Feasibility Gate.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§3.3, §6)
  - simulation/docs/experimentation_milestones.md (M1)
  - simulation/configs/experimentation.yaml
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import yaml

from scoop_sim.cohesion import (
    DEFAULT_FOOD_PRESETS_PATH,
    CohesiveDEMKernel,
    FoodPreset,
    load_food_preset,
)
from scoop_sim.control import ACTIVE_JOINT_NAMES, RobotConfig, is_reachable

SIM_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_XML = SIM_ROOT / "assets" / "gantry_scoop.xml"
DEFAULT_EXP_YAML = SIM_ROOT / "configs" / "experimentation.yaml"

# Active bed interior bounds (partitioned_active_bed mode)
ACTIVE_BED_BOUNDS_M: tuple[float, float, float, float] = (-0.068, 0.068, -0.425, -0.258)
ACTIVE_BED_FLOOR_Z_M: float = 0.118

# Full quarter-hotel-pan interior bounds (full_pan mode)
FULL_PAN_BOUNDS_M: tuple[float, float, float, float] = (-0.074, 0.074, -0.508, -0.256)
FULL_PAN_FLOOR_Z_M: float = 0.098

VALID_FILL_PROFILES: tuple[str, ...] = (
    "uniform",
    "mound",
    "corner_front_right",
    "corner_back_left",
    "crater",
    "depleted",
)

VALID_PAN_MODES: tuple[str, ...] = (
    "partitioned_active_bed",
    "full_pan",
)

PARTICLE_SCALE_MIN: float = 0.5
PARTICLE_SCALE_MAX: float = 2.0

# Literature-grounded food physics bounds (docs/food_physics_research.md & configs/food_presets.yaml)
LITERATURE_PHYSICS_BOUNDS: dict[str, tuple[float, float]] = {
    "cohesion_jkr": (0.0, 2.2),      # J/m^2 (dry beans 0.0 to very sticky short-grain rice 2.2)
    "spoon_adhesion": (0.0, 2.2),    # J/m^2 (dry 0.0 to <= 1.0 * max delta_gamma_gg)
    "friction_slide": (0.20, 1.00),  # mu_s (dry beans 0.20 to wet sticky rice on SS 0.95+)
    "friction_roll": (0.01, 0.40),   # mu_r (dry beans 0.01 to cooked short-grain rice 0.40)
    "break_dist_m": (0.0, 0.006),    # m (0 to 6.0 mm capillary/starch bridge snap distance)
}

# Clear hover pose (spoon well above pan/bowl so robot never interferes with settling)
SETTLE_CLEAR_Q = np.array([0.0, -0.10, -0.60, 0.0, -0.40, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class ScenarioSpec:
    """Immutable scenario specification matching experimentation_architecture.md §3.3."""

    scenario_id: str
    wave: int
    food_preset: str
    particle_diameter_scale: float = 1.0
    n_particles: int = 360
    fill_profile: str = "uniform"
    pan_mode: str = "partitioned_active_bed"
    scrape_remaining: bool = False
    target_mass_g: float = 50.0
    tolerance_g: float = 5.0
    multi_scoop_k: int = 1
    hidden_food_preset: bool = False
    disturbances: tuple[Any, ...] = ()


@dataclass(frozen=True)
class FeasibilityResult:
    """Structured output of the 4-point Automated Feasibility Pre-Flight Gate."""

    ok: bool
    reasons: tuple[str, ...]
    settled_ke: float
    reachable_mass_g: float
    centroid_xyz: tuple[float, float, float]


def load_scenario(path: Path | str) -> ScenarioSpec:
    """Load a ScenarioSpec from a YAML file, normalizing list disturbances to a tuple."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Scenario YAML must be a mapping, got {type(raw).__name__}: {p}")

    disturbances_raw = raw.get("disturbances", ())
    if disturbances_raw is None:
        disturbances: tuple[Any, ...] = ()
    elif isinstance(disturbances_raw, (list, tuple)):
        disturbances = tuple(disturbances_raw)
    else:
        raise ValueError(f"disturbances must be a sequence, got {type(disturbances_raw).__name__}")

    return ScenarioSpec(
        scenario_id=str(raw["scenario_id"]),
        wave=int(raw["wave"]),
        food_preset=str(raw["food_preset"]),
        particle_diameter_scale=float(raw.get("particle_diameter_scale", 1.0)),
        n_particles=int(raw.get("n_particles", 360)),
        fill_profile=str(raw.get("fill_profile", "uniform")),
        pan_mode=str(raw.get("pan_mode", "partitioned_active_bed")),
        scrape_remaining=bool(raw.get("scrape_remaining", False)),
        target_mass_g=float(raw.get("target_mass_g", 50.0)),
        tolerance_g=float(raw.get("tolerance_g", 5.0)),
        multi_scoop_k=int(raw.get("multi_scoop_k", 1)),
        hidden_food_preset=bool(raw.get("hidden_food_preset", False)),
        disturbances=disturbances,
    )


def scenario_hash(spec: ScenarioSpec) -> str:
    """Return deterministic SHA-256 hex digest of a ScenarioSpec."""
    payload = dataclasses.asdict(spec)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def pan_bounds_for_mode(pan_mode: str) -> tuple[tuple[float, float, float, float], float]:
    """Return ((xmin, xmax, ymin, ymax), floor_z_m) for the given pan_mode."""
    if pan_mode == "partitioned_active_bed":
        return ACTIVE_BED_BOUNDS_M, ACTIVE_BED_FLOOR_Z_M
    if pan_mode == "full_pan":
        return FULL_PAN_BOUNDS_M, FULL_PAN_FLOOR_Z_M
    raise ValueError(f"Unknown pan_mode {pan_mode!r}. Expected one of {VALID_PAN_MODES}")


def _generate_particle_positions(
    spec: ScenarioSpec,
    preset: FoodPreset,
    seed: int,
) -> list[tuple[float, float, float, float, float]]:
    """Generate (x, y, z, pitch, yaw) placements inside the pan for the requested fill profile."""
    bounds, z_floor = pan_bounds_for_mode(spec.pan_mode)
    xmin, xmax, ymin, ymax = bounds

    sx, sy, sz = preset.semi_axes_m
    r_xy = max(sx, sy)
    margin_x = min(max(r_xy * 0.8, 0.005), 0.012)
    margin_y = min(max(r_xy * 0.8, 0.005), 0.012)

    x_lo = xmin + margin_x
    x_hi = xmax - margin_x
    y_lo = ymin + margin_y
    y_hi = ymax - margin_y
    x_mid = 0.5 * (x_lo + x_hi)
    y_mid = 0.5 * (y_lo + y_hi)

    nx = 9
    ny = 8 if spec.pan_mode == "partitioned_active_bed" else 13
    xs = np.linspace(x_lo, x_hi, nx)
    ys = np.linspace(y_lo, y_hi, ny)
    base_grid = [(float(x), float(y)) for x in xs for y in ys]

    profile = spec.fill_profile
    if profile not in VALID_FILL_PROFILES:
        raise ValueError(
            f"Unknown fill_profile {profile!r}. Expected one of {VALID_FILL_PROFILES}"
        )

    rng = np.random.default_rng(seed)
    n_target = spec.n_particles
    z_base = z_floor + max(sz, 0.004) + 0.003
    z_step = 2.2 * sz + 0.002

    # Build ordered (x, y) cells per layer according to fill profile
    def _layer_cells(layer_idx: int) -> list[tuple[float, float]]:
        if profile == "uniform":
            return base_grid
        if profile == "depleted":
            # Spread thinly across the full pan floor; alternate offset order per layer
            return base_grid if layer_idx % 2 == 0 else list(reversed(base_grid))
        if profile == "mound":
            # Concentric pyramid: sort cells by normalized distance from center
            # and shrink radius on higher layers to create a central mound
            scored = sorted(
                base_grid,
                key=lambda pt: ((pt[0] - x_mid) / max(x_hi - x_mid, 1e-4)) ** 2
                + ((pt[1] - y_mid) / max(y_hi - y_mid, 1e-4)) ** 2,
            )
            frac = max(0.32, 0.85 - 0.10 * layer_idx)
            k = max(16, int(round(len(scored) * frac)))
            return scored[:k]
        if profile == "corner_front_right":
            # Bias strongly toward (+x, +y) corner (front-right, toward bowl)
            scored = sorted(
                base_grid,
                key=lambda pt: ((pt[0] - x_hi) / max(x_hi - x_lo, 1e-4)) ** 2
                + ((pt[1] - y_hi) / max(y_hi - y_lo, 1e-4)) ** 2,
            )
            k = min(len(scored), max(24, int(math.ceil(n_target / 6.0))))
            return scored[:k]
        if profile == "corner_back_left":
            # Bias strongly toward (-x, -y) corner (back-left, away from bowl)
            scored = sorted(
                base_grid,
                key=lambda pt: ((pt[0] - x_lo) / max(x_hi - x_lo, 1e-4)) ** 2
                + ((pt[1] - y_lo) / max(y_hi - y_lo, 1e-4)) ** 2,
            )
            k = min(len(scored), max(24, int(math.ceil(n_target / 6.0))))
            return scored[:k]
        if profile == "crater":
            # Ring around perimeter: prioritize cells farther from center
            scored = sorted(
                base_grid,
                key=lambda pt: ((pt[0] - x_mid) / max(x_hi - x_mid, 1e-4)) ** 2
                + ((pt[1] - y_mid) / max(y_hi - y_mid, 1e-4)) ** 2,
                reverse=True,
            )
            # Keep outer ~65% ring so center forms a crater
            k = max(24, int(round(len(scored) * 0.65)))
            return scored[:k]
        return base_grid

    placements: list[tuple[float, float, float, float, float]] = []
    layer = 0
    while len(placements) < n_target:
        z_layer = z_base + layer * z_step
        cells = _layer_cells(layer)
        for cx, cy in cells:
            if len(placements) >= n_target:
                break
            jx = float(np.clip(cx + rng.uniform(-0.0025, 0.0025), xmin + 0.001, xmax - 0.001))
            jy = float(np.clip(cy + rng.uniform(-0.0025, 0.0025), ymin + 0.001, ymax - 0.001))
            jz = float(max(z_floor + 0.001, z_layer + rng.uniform(-0.001, 0.001)))
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            pitch = float(rng.uniform(-0.4, 0.4))
            placements.append((jx, jy, jz, pitch, yaw))
        layer += 1

    return placements


def build_scene_xml_string(
    base_xml: Path | str,
    spec: ScenarioSpec,
    seed: int = 42,
    *,
    food_presets_path: Path = DEFAULT_FOOD_PRESETS_PATH,
) -> str:
    """Build a complete MJCF XML string in memory with zero disk writes.

    Refactored from milestone1_scoop.build_food_scene_xml() so multiple workers
    can compile via mujoco.MjModel.from_xml_string() without shared-file races.
    """
    preset = load_food_preset(
        spec.food_preset,
        config_path=food_presets_path,
        particle_diameter_scale=spec.particle_diameter_scale,
    )

    tree = ET.parse(Path(base_xml))
    root = tree.getroot()

    size_el = root.find("size")
    if size_el is not None:
        size_el.attrib.clear()
        size_el.set("memory", "256M")
    opt_el = root.find("option")
    if opt_el is not None:
        opt_el.set("timestep", "0.002")
        opt_el.set("iterations", "40")
        opt_el.set("ls_iterations", "10")

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Base MJCF XML is missing <worldbody>")

    base_frame = worldbody.find("body[@name='Base_Frame']")
    if base_frame is None:
        raise ValueError("Base MJCF XML is missing body 'Base_Frame'")

    if spec.pan_mode == "partitioned_active_bed":
        ET.SubElement(
            base_frame,
            "geom",
            {
                "name": "pan_active_divider",
                "type": "box",
                "pos": "0.0 -0.435 0.138",
                "size": "0.076 0.002 0.022",
                "rgba": "0.55 0.60 0.66 0.45",
                "contype": "1",
                "conaffinity": "1",
                "group": "0",
            },
        )
        ET.SubElement(
            base_frame,
            "geom",
            {
                "name": "pan_false_bottom",
                "type": "box",
                "pos": "0.0 -0.3435 0.108",
                "size": "0.076 0.090 0.010",
                "rgba": "0.48 0.54 0.60 0.90",
                "contype": "1",
                "conaffinity": "1",
                "group": "0",
            },
        )
    elif spec.pan_mode != "full_pan":
        raise ValueError(f"Unknown pan_mode {spec.pan_mode!r}")

    placements = _generate_particle_positions(spec, preset, seed)
    rng_color = np.random.default_rng(seed + 10_007)
    sx, sy, sz = preset.semi_axes_m
    lo_c, hi_c = preset.rgba_range
    is_rice = "rice" in preset.name.lower()

    for idx, (jx, jy, jz, pitch, yaw) in enumerate(placements):
        shade = float(rng_color.uniform(lo_c, hi_c))
        if is_rice:
            rgba = f"{shade:.3f} {shade * 0.98:.3f} {shade * 0.92:.3f} 1.0"
        else:
            rgba = f"{shade:.3f} {shade * 0.90:.3f} {shade * 0.95:.3f} 1.0"

        b_el = ET.SubElement(
            worldbody,
            "body",
            {
                "name": f"bean_{idx:03d}",
                "pos": f"{jx:.5f} {jy:.5f} {jz:.5f}",
                "euler": f"{pitch:.3f} 0 {yaw:.3f}",
            },
        )
        ET.SubElement(b_el, "freejoint", {"name": f"bean_j_{idx:03d}"})
        ET.SubElement(
            b_el,
            "geom",
            {
                "name": f"bean_g_{idx:03d}",
                "type": "ellipsoid",
                "size": f"{sx:.5f} {sy:.5f} {sz:.5f}",
                "mass": f"{preset.mass_kg:.6f}",
                "rgba": rgba,
                "friction": f"{preset.friction_slide:.3f} {preset.friction_roll:.3f} 0.005",
                "solref": f"{preset.solref_timeconst:.4f} {preset.solref_damping:.2f}",
                "solimp": "0.85 0.95 0.001",
                "margin": "0.0",
                "gap": f"{preset.break_dist_m:.5f}",
                "condim": "4",
            },
        )

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def compute_particle_ke(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    particle_body_ids: list[int],
    particle_dof_adrs: list[int],
) -> float:
    """Compute total translational + rotational kinetic energy (J) of all food particles."""
    total_ke = 0.0
    for bid, dof_adr in zip(particle_body_ids, particle_dof_adrs):
        m = float(model.body_mass[bid])
        v = data.qvel[dof_adr : dof_adr + 3]
        w = data.qvel[dof_adr + 3 : dof_adr + 6]
        inertia = model.body_inertia[bid]
        total_ke += 0.5 * m * float(np.dot(v, v)) + 0.5 * float(np.dot(inertia, w * w))
    return total_ke


def check_scenario_feasibility(
    spec: ScenarioSpec,
    seed: int = 42,
    base_xml: Path | str = DEFAULT_BASE_XML,
    *,
    config_path: Path | str = DEFAULT_EXP_YAML,
    food_presets_path: Path = DEFAULT_FOOD_PRESETS_PATH,
) -> FeasibilityResult:
    """Run the 4-point Automated Feasibility Pre-Flight Gate.

    1. Calibrated parameter bounds (valid food preset, literature-grounded physics bounds
       in LITERATURE_PHYSICS_BOUNDS, particle_diameter_scale in [0.5, 2.0]).
    2. Settled stability (post-settle KE < KE_max, zero NaN, zero tunneling/ejection).
    3. Mass sufficiency (reachable food mass >= 1.5 * target_mass_g, unless scrape_remaining).
    4. Kinematic reachability (settled food centroid passes control.is_reachable()).
    """
    reasons: list[str] = []

    exp_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    feas_cfg = exp_cfg["feasibility"]
    ke_max = float(feas_cfg["KE_max"])
    mass_ratio = float(feas_cfg.get("mass_sufficiency_ratio", 1.5))

    # --- Point 4 (pre-flight): Calibrated parameter bounds ---
    if (
        not math.isfinite(spec.particle_diameter_scale)
        or spec.particle_diameter_scale < PARTICLE_SCALE_MIN
        or spec.particle_diameter_scale > PARTICLE_SCALE_MAX
    ):
        reasons.append(
            f"particle_diameter_scale={spec.particle_diameter_scale} outside "
            f"[{PARTICLE_SCALE_MIN}, {PARTICLE_SCALE_MAX}]"
        )

    if spec.fill_profile not in VALID_FILL_PROFILES:
        reasons.append(f"Unknown fill_profile={spec.fill_profile!r}")

    if spec.pan_mode not in VALID_PAN_MODES:
        reasons.append(f"Unknown pan_mode={spec.pan_mode!r}")

    if spec.n_particles <= 0:
        reasons.append(f"n_particles must be > 0, got {spec.n_particles}")

    preset: FoodPreset | None = None
    try:
        # Validate preset name and literature physics bounds even if scale was out of bounds
        raw_presets = yaml.safe_load(Path(food_presets_path).read_text(encoding="utf-8"))["presets"]
        if spec.food_preset not in raw_presets:
            reasons.append(f"Unknown food_preset={spec.food_preset!r}")
        else:
            load_scale = (
                spec.particle_diameter_scale
                if math.isfinite(spec.particle_diameter_scale) and spec.particle_diameter_scale > 0.0
                else 1.0
            )
            preset = load_food_preset(
                spec.food_preset,
                config_path=food_presets_path,
                particle_diameter_scale=load_scale,
            )
    except Exception as exc:
        reasons.append(f"Failed to load food_preset={spec.food_preset!r}: {exc}")

    if preset is not None:
        for param_name, (lo, hi) in LITERATURE_PHYSICS_BOUNDS.items():
            val = float(getattr(preset, param_name))
            if not math.isfinite(val) or val < lo or val > hi:
                reasons.append(
                    f"Food preset {spec.food_preset!r} parameter {param_name}={val} "
                    f"outside literature bounds [{lo}, {hi}]"
                )

    if reasons or preset is None:
        return FeasibilityResult(
            ok=False,
            reasons=tuple(reasons),
            settled_ke=float("nan"),
            reachable_mass_g=0.0,
            centroid_xyz=(0.0, 0.0, 0.0),
        )

    # --- Point 1: Settled stability ---
    xml_str = build_scene_xml_string(
        base_xml, spec, seed=seed, food_presets_path=food_presets_path
    )
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    cohesion = CohesiveDEMKernel(model, preset)
    robot_cfg = RobotConfig.from_mujoco(model)

    j_qpos = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
        for n in ACTIVE_JOINT_NAMES
    ]
    data.qpos[j_qpos] = SETTLE_CLEAR_Q
    data.ctrl[:] = SETTLE_CLEAR_Q
    mujoco.mj_forward(model, data)

    p_body_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bean_{i:03d}")
        for i in range(spec.n_particles)
    ]
    p_dof_adrs = [
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"bean_j_{i:03d}")])
        for i in range(spec.n_particles)
    ]

    dt = float(model.opt.timestep)
    min_settle_steps = int(round(0.45 / dt))
    max_settle_steps = int(round(1.60 / dt))
    settled_ke = float("inf")
    nan_detected = False

    for step in range(max_settle_steps):
        cohesion.apply(data)
        data.ctrl[:] = SETTLE_CLEAR_Q
        mujoco.mj_step(model, data)
        if (step + 1) % 25 == 0:
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                nan_detected = True
                break
            settled_ke = compute_particle_ke(model, data, p_body_ids, p_dof_adrs)
            if step + 1 >= min_settle_steps and settled_ke < ke_max:
                break

    if not nan_detected:
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            nan_detected = True
        else:
            settled_ke = compute_particle_ke(model, data, p_body_ids, p_dof_adrs)

    if nan_detected:
        reasons.append("Non-finite NaN/Inf detected in physics state during settling")
        return FeasibilityResult(
            ok=False,
            reasons=tuple(reasons),
            settled_ke=float("nan"),
            reachable_mass_g=0.0,
            centroid_xyz=(0.0, 0.0, 0.0),
        )

    if settled_ke >= ke_max:
        reasons.append(f"Post-settle KE={settled_ke:.3e} J >= KE_max={ke_max:.3e} J")

    # Check tunneling / ejection outside pan bounds
    _, z_floor = pan_bounds_for_mode(spec.pan_mode)
    positions = np.array([data.xpos[bid] for bid in p_body_ids], dtype=np.float64)

    tunneled = int(np.sum(positions[:, 2] < z_floor - 0.008))
    ejected = int(
        np.sum(
            (positions[:, 0] < -0.084)
            | (positions[:, 0] > 0.084)
            | (positions[:, 1] < -0.520)
            | (positions[:, 1] > -0.245)
        )
    )
    if tunneled > 0:
        reasons.append(f"Particle tunneling detected: {tunneled} particles below z={z_floor - 0.008:.3f}m")
    if ejected > 0:
        reasons.append(f"Particle ejection detected: {ejected} particles outside pan walls")

    in_pan_mask = (
        (positions[:, 0] >= -0.082)
        & (positions[:, 0] <= 0.082)
        & (positions[:, 1] >= -0.516)
        & (positions[:, 1] <= -0.249)
        & (positions[:, 2] >= z_floor - 0.008)
    )
    in_pan_pts = positions[in_pan_mask]
    if len(in_pan_pts) == 0:
        centroid = (0.0, 0.0, 0.0)
        reachable_mass_g = 0.0
        reasons.append("No particles remain inside pan after settling")
    else:
        c = np.mean(in_pan_pts, axis=0)
        centroid = (float(c[0]), float(c[1]), float(c[2]))
        # Particles inside the active reachable pan volume
        if spec.pan_mode == "partitioned_active_bed":
            reachable_count = len(in_pan_pts)
        else:
            # In full_pan mode, only particles inside the active bed reach envelope count as reachable
            reach_mask = (
                (in_pan_pts[:, 1] >= ACTIVE_BED_BOUNDS_M[2] - 0.010)
                & (in_pan_pts[:, 2] >= ACTIVE_BED_FLOOR_Z_M - 0.008)
            )
            reachable_count = int(np.sum(reach_mask))
        reachable_mass_g = float(reachable_count * preset.mass_kg * 1000.0)

    # --- Point 2: Mass sufficiency ---
    min_required_mass_g = mass_ratio * spec.target_mass_g
    if not spec.scrape_remaining and reachable_mass_g < min_required_mass_g:
        reasons.append(
            f"Insufficient reachable mass: {reachable_mass_g:.1f} g < "
            f"{mass_ratio:.1f} * {spec.target_mass_g:.1f} g ({min_required_mass_g:.1f} g)"
        )

    # --- Point 3: Kinematic reachability ---
    if len(in_pan_pts) > 0:
        # Check centroid reachability at nominal scoop pitch AND pan floor clearance
        centroid_reachable = is_reachable(
            model, data, centroid, pitch=-0.20, roll=0.0, config=robot_cfg
        )
        # Also verify the full_pan back/deep corner isn't falsely reachable when outside active envelope
        if spec.pan_mode == "full_pan" and (
            centroid[1] < ACTIVE_BED_BOUNDS_M[2] or centroid[2] < ACTIVE_BED_FLOOR_Z_M
        ):
            centroid_reachable = False
        if not centroid_reachable:
            reasons.append(
                f"Settled food centroid {tuple(round(v, 4) for v in centroid)} "
                f"is not kinematically reachable in pan_mode={spec.pan_mode!r}"
            )

    return FeasibilityResult(
        ok=len(reasons) == 0,
        reasons=tuple(reasons),
        settled_ke=float(settled_ke),
        reachable_mass_g=float(reachable_mass_g),
        centroid_xyz=centroid,
    )
