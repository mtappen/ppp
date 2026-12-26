"""Minimal MuJoCo scene & environment for Tier A: floating arm-twist + 2-DOF pitch/yaw differential wrist.

Architecture (matching `cad/pedro_one/studies/Gantry_Scoop_Motion_Study.json`):
  - `arm_target` (mocap body): target frame standing in for the gantry + shoulder XYZ.
  - `arm_mount` (<freejoint/>, welded to `arm_target` via compliant <weld>): upper arm tube collar.
  - `wrist_base` (`arm_twist` hinge around +Z, ±180°, above the differential):
    Pedro One differential wrist housing (`UTopPlate` + yoke + dual NEMA 17 / SERVO42C).
  - `wrist_pitch_link` (`wrist_pitch` hinge around +X, ±105°): differential bevel carrier (spoon pitch).
  - `wrist_yaw_link` (`wrist_yaw` hinge around +Z, continuous): differential bevel output shaft + claw
    extending straight down (`-Z`) from the output plate (`Output_Base`) to grip the spoon handle.
  - `spoon` (child body of `wrist_yaw_link`, mounted horizontally along `-Y`, perpendicular to the `+Z`
    output shaft): 6-axis F/T sensor at neck + smooth thin-edged concave stainless serving spoon.
  - True bevel differential actuation via `<tendon><fixed>` (`diff_L = pitch + yaw`,
    `diff_R = pitch - yaw`) driven by `motor_L` and `motor_R`.
  - GN 1/6 hotel pan, Ø150 mm serving bowl, and cohesive granular food via `scoop_sim.cohesion`.

Coordinate convention (table top at z = 0):
  +X : right (`wrist_pitch` axis)
  -Y : forward toward hotel pan (spoon handle points horizontally along `-Y` at home pose)
  +Y : rear toward serving bowl
  +Z : up (`arm_twist` and `wrist_yaw` axes; spoon concave dish opens straight up `+Z` at home pose)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from scoop_sim.cohesion import CohesiveDEMKernel, FoodPreset, load_food_preset

# Workspace geometry constants (SI meters, table top at z = 0)
PAN_CENTER_XY: tuple[float, float] = (0.0, -0.320)
PAN_OUTER_X_M: float = 0.176  # GN 1/6 hotel pan width (DESIGN_SPEC.md)
PAN_OUTER_Y_M: float = 0.162  # GN 1/6 hotel pan length (DESIGN_SPEC.md)
PAN_HEIGHT_M: float = 0.075   # Effective rim height for scooping
PAN_WALL_M: float = 0.004
PAN_FLOOR_Z_M: float = 0.004
PAN_INNER_BOUNDS_XY: tuple[float, float, float, float] = (
    PAN_CENTER_XY[0] - 0.5 * PAN_OUTER_X_M + PAN_WALL_M,
    PAN_CENTER_XY[0] + 0.5 * PAN_OUTER_X_M - PAN_WALL_M,
    PAN_CENTER_XY[1] - 0.5 * PAN_OUTER_Y_M + PAN_WALL_M,
    PAN_CENTER_XY[1] + 0.5 * PAN_OUTER_Y_M - PAN_WALL_M,
)

BOWL_CENTER_XY: tuple[float, float] = (0.0, -0.100)
BOWL_RADIUS_OUT_M: float = 0.075  # Ø150 mm bowl (DESIGN_SPEC.md)
BOWL_WALL_M: float = 0.005
BOWL_FLOOR_Z_M: float = 0.005
BOWL_HEIGHT_M: float = 0.070

# Spoon dimensions in `spoon` local frame (origin at Wrist_Output_Mount, z = -38 mm below pivot)
# Modeled after a real stainless-steel serving spoon (smooth concave depression with thin flared
# rim all 360° around so it can scoop cleanly from the front (-Y) OR from either side (±X)).
# Handle extends down -Z; concave dish opens toward -Y so at Pitch_YZ = -90°:
#   - handle points forward (-Y)
#   - concave dish opens straight up (+Z)
SPOON_DISH_RX_M: float = 0.033         # 66 mm bowl width (Prep Solutions serving spoon ~65-70 mm)
SPOON_DISH_RZ_M: float = 0.045         # 90 mm bowl length
SPOON_DISH_DEPTH_M: float = 0.015      # 15 mm smooth concave depression at center
SPOON_DISH_THICK_M: float = 0.0022     # 2.2 mm thin stainless-steel body (tapers to 1.6 mm at rim)
SPOON_DISH_Y_RIM_M: float = -0.002     # Rim plane Y (dish belly curves toward +Y = down when horizontal)
SPOON_DISH_Z_CENTER_M: float = -0.172  # Bowl center along -Z (back rim -0.127, front nose -0.217)


@dataclass
class TierAConfig:
    """Configuration for the Tier A floating differential-wrist scooping sandbox."""

    food_preset: str = "cooked_black_beans"
    n_particles: int = 160
    seed: int = 42
    # Compliant mocap-to-arm_mount weld spring-damper (timeconst_s, dampratio)
    weld_solref: tuple[float, float] = (0.015, 1.0)
    # Arm twist actuator above the wrist (higher reflected inertia than differential axes)
    arm_twist_kp: float = 40.0
    arm_twist_kv: float = 4.0
    arm_twist_torque_nm: float = 4.0
    arm_twist_armature: float = 0.015
    arm_twist_damping: float = 0.12
    # Differential motor actuator parameters (output-side per bevel motor; low reflected inertia)
    motor_kp: float = 25.0
    motor_kv: float = 2.5
    motor_torque_nm: float = 2.0
    joint_armature: float = 0.002
    joint_damping: float = 0.05
    # Initial wrist pivot world pose & joint angles (home = 0° => spoon horizontal along -Y, dish up +Z)
    init_wrist_pos: tuple[float, float, float] = (0.0, -0.140, 0.215)
    init_arm_twist_rad: float = 0.0
    init_pitch_rad: float = math.radians(10.0)
    init_yaw_rad: float = 0.0
    timestep: float = 0.002


def _fmt(vals: tuple[float, ...] | list[float] | np.ndarray) -> str:
    return " ".join(f"{float(v):.5f}" for v in vals)


def _camera_xyaxes(pos: tuple[float, float, float], target: tuple[float, float, float]) -> str:
    """Compute MuJoCo camera `xyaxes` looking directly from `pos` toward `target`."""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - p
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    up /= max(float(np.linalg.norm(up)), 1e-9)
    # In MuJoCo, camera looks along -Z = -(X x Y); with X=right, Y=up, right x up = -fwd => -Z = +fwd.
    return _fmt((*right, *up))


def _add_hotel_pan(worldbody: ET.Element) -> None:
    """Add hollow GN 1/6 hotel pan (visual + collision geoms)."""
    pan = ET.SubElement(worldbody, "body", {"name": "hotel_pan", "pos": _fmt((PAN_CENTER_XY[0], PAN_CENTER_XY[1], 0.0))})
    hx = 0.5 * PAN_OUTER_X_M
    hy = 0.5 * PAN_OUTER_Y_M
    hz = 0.5 * PAN_HEIGHT_M
    w = PAN_WALL_M
    f = PAN_FLOOR_Z_M

    boxes = [
        ("pan_floor", (0.0, 0.0, 0.5 * f), (hx, hy, 0.5 * f)),
        ("pan_wall_left", (-hx + 0.5 * w, 0.0, hz), (0.5 * w, hy, hz)),
        ("pan_wall_right", (hx - 0.5 * w, 0.0, hz), (0.5 * w, hy, hz)),
        ("pan_wall_front", (0.0, -hy + 0.5 * w, hz), (hx, 0.5 * w, hz)),
        ("pan_wall_back", (0.0, hy - 0.5 * w, hz), (hx, 0.5 * w, hz)),
    ]
    rgba = "0.72 0.75 0.79 1.0"
    for name, pos, size in boxes:
        ET.SubElement(
            pan,
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": _fmt(pos),
                "size": _fmt(size),
                "rgba": rgba,
                "friction": "0.45 0.02 0.005",
                "solref": "0.006 1.0",
                "solimp": "0.9 0.95 0.001",
            },
        )

    # Top rolled flange lip (visual only)
    flange = 0.008
    flange_z = PAN_HEIGHT_M - 0.0015
    flanges = [
        ("vis_pan_flange_l", (-hx - 0.5 * flange, 0.0, flange_z), (0.5 * flange, hy + flange, 0.0015)),
        ("vis_pan_flange_r", (hx + 0.5 * flange, 0.0, flange_z), (0.5 * flange, hy + flange, 0.0015)),
        ("vis_pan_flange_f", (0.0, -hy - 0.5 * flange, flange_z), (hx + flange, 0.5 * flange, 0.0015)),
        ("vis_pan_flange_b", (0.0, hy + 0.5 * flange, flange_z), (hx + flange, 0.5 * flange, 0.0015)),
    ]
    for name, pos, size in flanges:
        ET.SubElement(
            pan,
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": _fmt(pos),
                "size": _fmt(size),
                "rgba": "0.80 0.83 0.86 1.0",
                "contype": "0",
                "conaffinity": "0",
            },
        )


def _add_serving_bowl(worldbody: ET.Element) -> None:
    """Add hollow Ø150 mm serving bowl (floor cylinder + 24-segment wall ring)."""
    bowl = ET.SubElement(worldbody, "body", {"name": "serving_bowl", "pos": _fmt((BOWL_CENTER_XY[0], BOWL_CENTER_XY[1], 0.0))})
    r_out = BOWL_RADIUS_OUT_M
    w = BOWL_WALL_M
    f = BOWL_FLOOR_Z_M
    r_mid = r_out - 0.5 * w
    hz = 0.5 * BOWL_HEIGHT_M
    rgba = "0.92 0.90 0.85 1.0"

    ET.SubElement(
        bowl,
        "geom",
        {
            "name": "bowl_floor",
            "type": "cylinder",
            "pos": _fmt((0.0, 0.0, 0.5 * f)),
            "size": _fmt((r_out - 0.001, 0.5 * f)),
            "rgba": rgba,
            "friction": "0.45 0.02 0.005",
            "solref": "0.006 1.0",
        },
    )

    n_seg = 24
    seg_half_len = r_mid * math.pi / n_seg + 0.0008
    for i in range(n_seg):
        theta = 2.0 * math.pi * i / n_seg
        px = r_mid * math.cos(theta)
        py = r_mid * math.sin(theta)
        ET.SubElement(
            bowl,
            "geom",
            {
                "name": f"bowl_wall_{i:02d}",
                "type": "box",
                "pos": _fmt((px, py, hz)),
                "euler": f"0 0 {theta:.5f}",
                "size": _fmt((0.5 * w, seg_half_len, hz)),
                "rgba": rgba,
                "friction": "0.45 0.02 0.005",
                "solref": "0.006 1.0",
            },
        )


def _add_tapered_spoon_geoms(spoon_body: ET.Element, asset_el: ET.Element) -> None:
    """Build a smooth stainless-steel serving spoon using flush inline `<mesh>` wedges.

    Shape (inspired by Prep Solutions Stainless Steel Serving Spoon):
      - Sleek flat-oval handle with a gentle gooseneck drop from the wrist clamp into the
        back rim of the bowl.
      - Shallow, smoothly curved oval-teardrop dish (~66 mm wide x 90 mm long x 15 mm deep)
        built from vertex-sharing trapezoidal convex `<mesh>` wedges (zero gaps, zero
        jagged box corners, zero vertical walls), tapering from 2.2 mm at the belly to
        1.4 mm at the outer 360° slicing rim.
      - All dish geoms use the `spoon_cup_` prefix so `CohesiveDEMKernel` automatically
        applies spoon-food adhesion across the full dish.
    """
    # F/T sensor visual collar (non-colliding red ring at spoon neck)
    ET.SubElement(
        spoon_body,
        "geom",
        {
            "name": "vis_ft_sensor_collar",
            "type": "cylinder",
            "pos": "0 0 -0.010",
            "size": "0.014 0.008",
            "rgba": "0.92 0.16 0.16 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    # 6-axis force/torque sensor site at the spoon neck
    ET.SubElement(
        spoon_body,
        "site",
        {
            "name": "spoon_ft_site",
            "pos": "0 0 -0.010",
            "size": "0.006",
            "rgba": "1.0 0.1 0.1 0.9",
        },
    )

    # 1. Sleek stainless handle + gentle gooseneck transition into the back rim
    ET.SubElement(
        spoon_body,
        "geom",
        {
            "name": "spoon_handle_col",
            "type": "box",
            "pos": _fmt((0.0, -0.006, -0.060)),
            "size": _fmt((0.0085, 0.0022, 0.043)),
            "rgba": "0.84 0.87 0.91 1.0",
            "friction": "0.45 0.02 0.005",
            "solref": "0.006 1.0",
        },
    )
    neck_p0 = np.array([0.0, -0.006, -0.101], dtype=np.float64)
    neck_p1 = np.array([0.0, SPOON_DISH_Y_RIM_M + 0.001, SPOON_DISH_Z_CENTER_M + SPOON_DISH_RZ_M - 0.002], dtype=np.float64)
    neck_mid = 0.5 * (neck_p0 + neck_p1)
    neck_vec = neck_p1 - neck_p0
    neck_len = float(np.linalg.norm(neck_vec))
    neck_pitch_x = math.atan2(neck_vec[1], -neck_vec[2])
    ET.SubElement(
        spoon_body,
        "geom",
        {
            "name": "spoon_neck_col",
            "type": "box",
            "pos": _fmt(neck_mid),
            "euler": f"{neck_pitch_x:.5f} 0 0",
            "size": _fmt((0.0065, 0.0020, 0.5 * neck_len + 0.002)),
            "rgba": "0.84 0.87 0.91 1.0",
            "friction": "0.45 0.02 0.005",
            "solref": "0.006 1.0",
        },
    )

    # 2. Smooth shallow curved oval-teardrop dish from vertex-sharing convex wedges
    rx = SPOON_DISH_RX_M
    rz = SPOON_DISH_RZ_M
    depth = SPOON_DISH_DEPTH_M
    y_rim = SPOON_DISH_Y_RIM_M
    zc = SPOON_DISH_Z_CENTER_M

    def dish_point(r: float, theta: float) -> np.ndarray:
        taper = 1.0 - 0.14 * math.sin(theta)
        px = r * rx * taper * math.cos(theta)
        pz = zc + r * rz * math.sin(theta)
        rc = max(0.0, min(1.0, r))
        prof = 0.55 * (1.0 - rc * rc) + 0.45 * 0.5 * (1.0 + math.cos(math.pi * rc))
        py = y_rim + depth * prof
        return np.array([px, py, pz], dtype=np.float64)

    def dish_normal(r: float, theta: float) -> np.ndarray:
        """Unit surface normal pointing toward +Y (underside of dish)."""
        if r < 1e-4:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64)
        eps = 1e-4
        vr = dish_point(min(1.0, r + eps), theta) - dish_point(max(0.0, r - eps), theta)
        vt = dish_point(r, theta + eps) - dish_point(r, theta - eps)
        n = np.cross(vt, vr)
        norm = float(np.linalg.norm(n))
        if norm < 1e-12:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64)
        n /= norm
        if n[1] < 0.0:
            n = -n
        return n

    # Shared polar grid: all neighboring wedges share exact inner/outer vertices => 100% flush oval rim
    n_seg = 28
    r_levels = [0.28, 0.54, 0.78, 1.00]
    half_thicks = [0.0011, 0.0010, 0.0009, 0.0007]  # tapers smoothly from 2.2 mm belly to 1.4 mm outer edge
    ring_rgbas = [
        "0.72 0.76 0.81 1.0",  # inner curve
        "0.82 0.86 0.90 1.0",  # mid flare
        "0.92 0.94 0.97 1.0",  # polished outer slicing rim
    ]
    thetas = [2.0 * math.pi * i / n_seg for i in range(n_seg)]

    # Precompute inner (concave) & outer (convex) vertices at every (ring_idx, theta_idx)
    p_in_grid: list[list[np.ndarray]] = []
    p_out_grid: list[list[np.ndarray]] = []
    for r_val, ht in zip(r_levels, half_thicks):
        row_in: list[np.ndarray] = []
        row_out: list[np.ndarray] = []
        for th in thetas:
            p = dish_point(r_val, th)
            n = dish_normal(r_val, th)
            row_in.append(p - ht * n)
            row_out.append(p + ht * n)
        p_in_grid.append(row_in)
        p_out_grid.append(row_out)

    tile_idx = 0

    def emit_convex_mesh(verts: list[np.ndarray], rgba: str) -> None:
        nonlocal tile_idx
        arr = np.asarray(verts, dtype=np.float64)
        centroid = arr.mean(axis=0)
        rel = arr - centroid
        mesh_name = f"spoon_mesh_{tile_idx:02d}"
        ET.SubElement(
            asset_el,
            "mesh",
            {
                "name": mesh_name,
                "vertex": " ".join(f"{v:.5f}" for v in rel.reshape(-1)),
            },
        )
        ET.SubElement(
            spoon_body,
            "geom",
            {
                "name": f"spoon_cup_{tile_idx:02d}",
                "type": "mesh",
                "mesh": mesh_name,
                "pos": _fmt(centroid),
                "rgba": rgba,
                "friction": "0.48 0.03 0.005",
                "solref": "0.006 1.0",
                "solimp": "0.9 0.95 0.001",
            },
        )
        tile_idx += 1

    # Center oval bowl disk (convex polygon prism sharing exact vertices with ring 0)
    center_verts = list(p_in_grid[0]) + list(p_out_grid[0])
    # Include true bottom apex so the center cavity depth is preserved cleanly
    apex = dish_point(0.0, 0.0)
    apex_n = dish_normal(0.0, 0.0)
    center_verts.append(apex - half_thicks[0] * apex_n)
    center_verts.append(apex + half_thicks[0] * apex_n)
    emit_convex_mesh(center_verts, "0.66 0.70 0.76 1.0")

    # 3 concentric rings of 28 flush trapezoidal wedges each
    for k in range(len(r_levels) - 1):
        rgba = ring_rgbas[k]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            wedge_verts = [
                p_in_grid[k][j],
                p_in_grid[k + 1][j],
                p_in_grid[k + 1][jn],
                p_in_grid[k][jn],
                p_out_grid[k][j],
                p_out_grid[k + 1][j],
                p_out_grid[k + 1][jn],
                p_out_grid[k][jn],
            ]
            emit_convex_mesh(wedge_verts, rgba)

    # Spoon tip site at leading front edge (-Z)
    ET.SubElement(
        spoon_body,
        "site",
        {
            "name": "spoon_tip",
            "pos": _fmt((0.0, y_rim, zc - rz)),
            "size": "0.004",
            "rgba": "1.0 0.6 0.0 0.9",
        },
    )
    # Cup center site inside the shallow dish for mass-in-spoon bookkeeping
    ET.SubElement(
        spoon_body,
        "site",
        {
            "name": "spoon_cup_center",
            "pos": _fmt((0.0, y_rim + 0.35 * depth, zc)),
            "size": "0.004",
            "rgba": "0.2 0.9 0.4 0.7",
        },
    )


def _add_differential_wrist_and_spoon(worldbody: ET.Element, asset_el: ET.Element, cfg: TierAConfig) -> None:
    """Add `arm_target` mocap + `arm_twist` (+Z above wrist) + 2-DOF pitch/yaw differential + claw + horizontal spoon."""
    wx, wy, wz = cfg.init_wrist_pos

    # 1. Mocap target body (invisible physics, translucent cyan visual triad marker above arm_twist)
    mocap = ET.SubElement(
        worldbody,
        "body",
        {"name": "arm_target", "mocap": "true", "pos": _fmt((wx, wy, wz))},
    )
    ET.SubElement(
        mocap,
        "geom",
        {
            "name": "vis_mocap_hub",
            "type": "sphere",
            "pos": "0 0 0.098",
            "size": "0.011",
            "rgba": "0.10 0.88 0.95 0.55",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    # RGB coordinate triad at top of arm_mount showing mocap target pose
    for axis_name, pos, size, rgba in (
        ("vis_mocap_x", (0.025, 0.0, 0.098), (0.025, 0.0025, 0.0025), "0.95 0.25 0.25 0.75"),
        ("vis_mocap_y", (0.0, 0.025, 0.098), (0.0025, 0.025, 0.0025), "0.25 0.95 0.35 0.75"),
        ("vis_mocap_z", (0.0, 0.0, 0.123), (0.0025, 0.0025, 0.025), "0.20 0.75 1.00 0.75"),
    ):
        ET.SubElement(
            mocap,
            "geom",
            {
                "name": axis_name,
                "type": "box",
                "pos": _fmt(pos),
                "size": _fmt(size),
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
            },
        )

    # 2. Floating upper arm collar (`arm_mount`), welded to `arm_target`
    # Stands in for the lower end of the 30 mm aluminum arm tube above Arm_Twist.
    arm_mount = ET.SubElement(
        worldbody,
        "body",
        {"name": "arm_mount", "pos": _fmt((wx, wy, wz))},
    )
    ET.SubElement(arm_mount, "freejoint", {"name": "wrist_base_free"})
    ET.SubElement(
        arm_mount,
        "inertial",
        {"pos": "0 0 0.086", "mass": "0.35", "diaginertia": "0.0005 0.0005 0.0004"},
    )
    # Upper arm tube stub (aluminum_anodized) + Arm_Twist collar (filament_purple)
    ET.SubElement(
        arm_mount,
        "geom",
        {
            "name": "vis_arm_tube_stub",
            "type": "cylinder",
            "pos": "0 0 0.088",
            "size": "0.015 0.012",
            "rgba": "0.74 0.77 0.81 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        arm_mount,
        "geom",
        {
            "name": "vis_arm_twist_collar",
            "type": "cylinder",
            "pos": "0 0 0.075",
            "size": "0.022 0.005",
            "rgba": "0.56 0.30 0.78 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # 3. DOF 0 (above wrist): `wrist_base` rotated by `arm_twist` (+Z, ±180°, per DESIGN_SPEC.md)
    # Dimensions follow cad/pedro_one/DESIGN_SPEC.md:
    #   UTopPlate: 119x50x6 mm at z = +71 mm; dual pancake NEMA 17 + SERVO42C; pivot at z = 0
    wrist_base = ET.SubElement(
        arm_mount,
        "body",
        {"name": "wrist_base", "pos": "0 0 0"},
    )
    ET.SubElement(
        wrist_base,
        "joint",
        {
            "name": "arm_twist",
            "type": "hinge",
            "pos": "0 0 0.071",
            "axis": "0 0 1",
            "range": f"{math.radians(-180.0):.5f} {math.radians(180.0):.5f}",
            "armature": f"{cfg.arm_twist_armature:.5f}",
            "damping": f"{cfg.arm_twist_damping:.5f}",
        },
    )
    ET.SubElement(
        wrist_base,
        "inertial",
        {"pos": "0 0 0.045", "mass": "0.52", "diaginertia": "0.0006 0.0006 0.0005"},
    )
    # Visual-only housing geoms (non-colliding with food so we isolate wrist kinematics cleanly)
    # UTopPlate (filament_blue)
    ET.SubElement(
        wrist_base,
        "geom",
        {
            "name": "vis_wrist_top_plate",
            "type": "box",
            "pos": "0 0 0.068",
            "size": "0.0595 0.025 0.003",
            "rgba": "0.18 0.42 0.82 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    # Left & right structural yoke cheeks (filament_blue)
    for side, sx in (("l", -0.044), ("r", 0.044)):
        ET.SubElement(
            wrist_base,
            "geom",
            {
                "name": f"vis_wrist_yoke_{side}",
                "type": "box",
                "pos": _fmt((sx, 0.0, 0.032)),
                "size": "0.004 0.020 0.036",
                "rgba": "0.18 0.42 0.82 1.0",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        # Dual pancake NEMA 17 motor body (cast_iron) + SERVO42C back cap (paint_black)
        ET.SubElement(
            wrist_base,
            "geom",
            {
                "name": f"vis_diff_motor_{side}",
                "type": "box",
                "pos": _fmt((sx + (-0.015 if sx < 0 else 0.015), 0.0, 0.042)),
                "size": "0.0115 0.021 0.021",
                "rgba": "0.24 0.25 0.28 1.0",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        ET.SubElement(
            wrist_base,
            "geom",
            {
                "name": f"vis_diff_servo42_{side}",
                "type": "box",
                "pos": _fmt((sx + (-0.030 if sx < 0 else 0.030), 0.0, 0.042)),
                "size": "0.0045 0.020 0.020",
                "rgba": "0.09 0.09 0.11 1.0",
                "contype": "0",
                "conaffinity": "0",
            },
        )
    # Through_Shaft (steel_polished along X pivot axis at z = 0)
    ET.SubElement(
        wrist_base,
        "geom",
        {
            "name": "vis_pitch_shaft",
            "type": "cylinder",
            "pos": "0 0 0",
            "euler": "0 1.5708 0",
            "size": "0.005 0.052",
            "rgba": "0.78 0.80 0.84 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # 4. Differential DOF 1: `wrist_pitch_link` (Pitch around +X, ±105° per DESIGN_SPEC.md)
    # Tilts the horizontal (-Y) spoon up/down in the Y-Z plane.
    pitch_link = ET.SubElement(wrist_base, "body", {"name": "wrist_pitch_link", "pos": "0 0 0"})
    ET.SubElement(
        pitch_link,
        "inertial",
        {"pos": "0 0 -0.014", "mass": "0.09", "diaginertia": "0.00008 0.00008 0.00008"},
    )
    ET.SubElement(
        pitch_link,
        "joint",
        {
            "name": "wrist_pitch",
            "type": "hinge",
            "axis": "1 0 0",
            "range": f"{math.radians(-105.0):.5f} {math.radians(105.0):.5f}",
            "armature": f"{cfg.joint_armature:.5f}",
            "damping": f"{cfg.joint_damping:.5f}",
        },
    )
    # Orange bevel-gear carrier housing (filament_orange)
    ET.SubElement(
        pitch_link,
        "geom",
        {
            "name": "vis_pitch_carrier",
            "type": "box",
            "pos": "0 0 -0.010",
            "size": "0.032 0.022 0.018",
            "rgba": "0.94 0.48 0.12 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # 5. Differential DOF 2: `wrist_yaw_link` (bevel output shaft around +Z, continuous)
    # Because the claw extends down (-Z) and grips the spoon horizontally along -Y,
    # rotating the +Z output shaft sweeps the spoon side-to-side (Yaw)!
    yaw_link = ET.SubElement(pitch_link, "body", {"name": "wrist_yaw_link", "pos": "0 0 -0.035"})
    ET.SubElement(
        yaw_link,
        "inertial",
        {"pos": "0 0 -0.022", "mass": "0.09", "diaginertia": "0.00007 0.00007 0.00008"},
    )
    ET.SubElement(
        yaw_link,
        "joint",
        {
            "name": "wrist_yaw",
            "type": "hinge",
            "axis": "0 0 1",
            "range": f"{math.radians(-360.0):.5f} {math.radians(360.0):.5f}",
            "armature": f"{cfg.joint_armature:.5f}",
            "damping": f"{cfg.joint_damping:.5f}",
        },
    )
    # Green Output_Base rotor flange (60x60x6 mm at z = -38 mm below wrist pivot, filament_green)
    ET.SubElement(
        yaw_link,
        "geom",
        {
            "name": "vis_output_rotor",
            "type": "cylinder",
            "pos": "0 0 -0.003",
            "size": "0.028 0.004",
            "rgba": "0.20 0.74 0.34 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    # Directional index tab on rotor facing -Y (forward along spoon)
    ET.SubElement(
        yaw_link,
        "geom",
        {
            "name": "vis_output_index_tab",
            "type": "box",
            "pos": "0 -0.026 -0.003",
            "size": "0.006 0.006 0.005",
            "rgba": "0.98 0.92 0.20 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    # Claw coupler + palm bar + parallel jaws extending straight down (-Z) from Output_Base
    # (matches Gantry_Scoop_Motion_Study.json ClawCoupler / ClawPalmBar / ClawJawLeft / ClawJawRight)
    ET.SubElement(
        yaw_link,
        "geom",
        {
            "name": "vis_claw_coupler",
            "type": "cylinder",
            "pos": "0 0 -0.011",
            "size": "0.015 0.005",
            "rgba": "0.35 0.38 0.43 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        yaw_link,
        "geom",
        {
            "name": "vis_claw_palm_bar",
            "type": "box",
            "pos": "0 0 -0.022",
            "size": "0.032 0.012 0.008",
            "rgba": "0.35 0.38 0.43 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    for side, jx in (("l", -0.013), ("r", 0.013)):
        ET.SubElement(
            yaw_link,
            "geom",
            {
                "name": f"vis_claw_jaw_{side}",
                "type": "box",
                "pos": _fmt((jx, 0.0, -0.044)),
                "size": "0.0045 0.011 0.016",
                "rgba": "0.46 0.50 0.56 1.0",
                "contype": "0",
                "conaffinity": "0",
            },
        )

    # 6. Child body `spoon` clamped in claw jaws at z = -0.050 in yaw_link (-85 mm below wrist pivot)
    # Rotated -90° around +X so the spoon's local -Z handle extends horizontally along -Y
    # (perpendicular to the +Z output shaft) and its local -Y dish opening faces straight up (+Z).
    spoon = ET.SubElement(
        yaw_link,
        "body",
        {"name": "spoon", "pos": "0 0 -0.050", "euler": f"{-0.5 * math.pi:.7f} 0 0"},
    )
    ET.SubElement(
        spoon,
        "inertial",
        {"pos": "0 0 -0.115", "mass": "0.085", "diaginertia": "0.00030 0.00030 0.00004"},
    )
    # Non-colliding visual clamp tang seated cleanly between the claw jaws
    ET.SubElement(
        spoon,
        "geom",
        {
            "name": "vis_spoon_clamp_tang",
            "type": "box",
            "pos": "0 -0.003 -0.002",
            "size": "0.0082 0.0030 0.016",
            "rgba": "0.80 0.84 0.88 1.0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    _add_tapered_spoon_geoms(spoon, asset_el)


def _add_food_particles(worldbody: ET.Element, preset: FoodPreset, n_particles: int, seed: int) -> None:
    """Spawn food ellipsoid particles cleanly in layers inside the hotel pan."""
    if n_particles <= 0:
        return
    rng = np.random.default_rng(seed)
    xmin, xmax, ymin, ymax = PAN_INNER_BOUNDS_XY
    a, b, c = preset.semi_axes_m
    margin_xy = max(a, b) + 0.004
    sx_lo, sx_hi = xmin + margin_xy, xmax - margin_xy
    sy_lo, sy_hi = ymin + margin_xy, ymax - margin_xy

    # Pack particles in jittered horizontal grid layers so they drop & settle with zero initial overlap
    dx = 2.0 * max(a, b) * 1.18
    dy = dx
    dz = 2.0 * c * 1.35
    nx = max(1, int((sx_hi - sx_lo) / dx))
    ny = max(1, int((sy_hi - sy_lo) / dy))
    xs = np.linspace(sx_lo, sx_hi, nx)
    ys = np.linspace(sy_lo, sy_hi, ny)

    lo_c, hi_c = preset.rgba_range
    is_rice = "rice" in preset.name.lower()

    idx = 0
    layer = 0
    while idx < n_particles:
        z_layer = PAN_FLOOR_Z_M + c + 0.004 + layer * dz
        order = rng.permutation(nx * ny)
        for flat_i in order:
            if idx >= n_particles:
                break
            ix = int(flat_i % nx)
            iy = int(flat_i // nx)
            px = float(xs[ix] + rng.uniform(-0.18 * dx, 0.18 * dx))
            py = float(ys[iy] + rng.uniform(-0.18 * dy, 0.18 * dy))
            pz = float(z_layer + rng.uniform(0.0, 0.15 * dz))
            px = float(np.clip(px, sx_lo, sx_hi))
            py = float(np.clip(py, sy_lo, sy_hi))

            # Random unit quaternion
            q = rng.normal(size=4)
            q /= max(float(np.linalg.norm(q)), 1e-8)

            shade = float(rng.uniform(lo_c, hi_c))
            if is_rice:
                rgba = f"{shade:.3f} {shade * 0.98:.3f} {shade * 0.92:.3f} 1.0"
            else:
                rgba = f"{shade * 1.35:.3f} {shade * 1.05:.3f} {shade * 1.15:.3f} 1.0"

            p_body = ET.SubElement(
                worldbody,
                "body",
                {"name": f"food_b_{idx:03d}", "pos": _fmt((px, py, pz)), "quat": _fmt(q)},
            )
            ET.SubElement(p_body, "freejoint", {"name": f"food_j_{idx:03d}"})
            ET.SubElement(
                p_body,
                "geom",
                {
                    "name": f"food_g_{idx:03d}",
                    "type": "ellipsoid",
                    "size": _fmt((a, b, c)),
                    "mass": f"{preset.mass_kg:.6f}",
                    "rgba": rgba,
                    "friction": f"{preset.friction_slide:.3f} {preset.friction_roll:.3f} 0.005",
                    "solref": f"{preset.solref_timeconst:.4f} {preset.solref_damping:.3f}",
                    "solimp": "0.85 0.95 0.001",
                    "condim": "4",
                },
            )
            idx += 1
        layer += 1


def build_tier_a_xml(cfg: TierAConfig | None = None) -> str:
    """Generate the complete self-contained Tier A MJCF XML string."""
    cfg = cfg or TierAConfig()
    preset = load_food_preset(cfg.food_preset)

    root = ET.Element("mujoco", {"model": "tier_a_differential_scoop"})
    ET.SubElement(root, "compiler", {"angle": "radian", "coordinate": "local", "inertiafromgeom": "auto"})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": f"{cfg.timestep:.5f}",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "cone": "pyramidal",
            "noslip_iterations": "3",
        },
    )
    ET.SubElement(root, "size", {"njmax": "4000", "nconmax": "2000"})

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "960"})
    ET.SubElement(visual, "headlight", {"ambient": "0.38 0.38 0.40", "diffuse": "0.65 0.65 0.65", "specular": "0.2 0.2 0.2"})
    ET.SubElement(visual, "rgba", {"haze": "0.15 0.18 0.22 1"})

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.18 0.22 0.28",
            "rgb2": "0.08 0.10 0.14",
            "width": "256",
            "height": "256",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "grid_tex",
            "type": "2d",
            "builtin": "checker",
            "width": "512",
            "height": "512",
            "rgb1": "0.24 0.27 0.31",
            "rgb2": "0.28 0.31 0.36",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "table_mat", "texture": "grid_tex", "texrepeat": "14 14", "reflectance": "0.08"},
    )

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "0.35 -0.15 0.90", "dir": "-0.35 0.05 -0.93", "diffuse": "0.85 0.85 0.82"})
    ET.SubElement(worldbody, "light", {"pos": "-0.40 -0.45 0.70", "dir": "0.45 0.35 -0.82", "diffuse": "0.45 0.48 0.52"})

    # Worktable surface at z = 0
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "table_top",
            "type": "plane",
            "pos": "0 0 0",
            "size": "1.0 1.0 0.05",
            "material": "table_mat",
            "friction": "0.5 0.02 0.005",
        },
    )

    # Inspection cameras (computed from exact look-at targets)
    wx, wy, wz = cfg.init_wrist_pos
    cam_specs = [
        ("cam_iso", (0.44, 0.06, 0.36), (0.0, -0.22, 0.12), "42"),
        ("cam_side", (0.52, -0.22, 0.15), (0.0, -0.22, 0.13), "38"),
        ("cam_wrist", (wx + 0.21, wy - 0.14, wz + 0.07), (wx, wy - 0.02, wz + 0.005), "42"),
        ("cam_spoon", (0.14, -0.22, 0.22), (0.0, -0.32, 0.09), "36"),
    ]
    for cam_name, cpos, ctgt, fovy in cam_specs:
        ET.SubElement(
            worldbody,
            "camera",
            {
                "name": cam_name,
                "mode": "fixed",
                "pos": _fmt(cpos),
                "xyaxes": _camera_xyaxes(cpos, ctgt),
                "fovy": fovy,
            },
        )

    _add_hotel_pan(worldbody)
    _add_serving_bowl(worldbody)
    _add_differential_wrist_and_spoon(worldbody, asset, cfg)
    _add_food_particles(worldbody, preset, cfg.n_particles, cfg.seed)

    # Compliant 6-DOF mocap-to-arm_mount weld
    equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality,
        "weld",
        {
            "name": "arm_weld",
            "body1": "arm_target",
            "body2": "arm_mount",
            "solref": f"{cfg.weld_solref[0]:.4f} {cfg.weld_solref[1]:.3f}",
            "solimp": "0.90 0.95 0.001",
        },
    )

    # True 1:1 bevel differential coupling via fixed tendons
    # diff_L = pitch + yaw, diff_R = pitch - yaw
    # => tau_pitch = f_L + f_R, tau_yaw = f_L - f_R (diamond torque envelope)
    tendon = ET.SubElement(root, "tendon")
    diff_l = ET.SubElement(tendon, "fixed", {"name": "diff_L"})
    ET.SubElement(diff_l, "joint", {"joint": "wrist_pitch", "coef": "1.0"})
    ET.SubElement(diff_l, "joint", {"joint": "wrist_yaw", "coef": "1.0"})

    diff_r = ET.SubElement(tendon, "fixed", {"name": "diff_R"})
    ET.SubElement(diff_r, "joint", {"joint": "wrist_pitch", "coef": "1.0"})
    ET.SubElement(diff_r, "joint", {"joint": "wrist_yaw", "coef": "-1.0"})

    actuator = ET.SubElement(root, "actuator")
    twist_tmax = float(cfg.arm_twist_torque_nm)
    ET.SubElement(
        actuator,
        "position",
        {
            "name": "motor_arm_twist",
            "joint": "arm_twist",
            "kp": f"{cfg.arm_twist_kp:.3f}",
            "kv": f"{cfg.arm_twist_kv:.3f}",
            "forcerange": f"{-twist_tmax:.3f} {twist_tmax:.3f}",
        },
    )
    tmax = float(cfg.motor_torque_nm)
    for act_name, t_name in (("motor_L", "diff_L"), ("motor_R", "diff_R")):
        ET.SubElement(
            actuator,
            "position",
            {
                "name": act_name,
                "tendon": t_name,
                "kp": f"{cfg.motor_kp:.3f}",
                "kv": f"{cfg.motor_kv:.3f}",
                "forcerange": f"{-tmax:.3f} {tmax:.3f}",
            },
        )

    # 6-axis force/torque sensor at the spoon neck (measures total wrench transmitted into spoon)
    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "force", {"name": "spoon_force", "site": "spoon_ft_site"})
    ET.SubElement(sensor, "torque", {"name": "spoon_torque", "site": "spoon_ft_site"})

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


class TierAEnv:
    """Lightweight simulation wrapper for Tier A minimal-force scooping experiments."""

    def __init__(self, cfg: TierAConfig | None = None) -> None:
        self.cfg = cfg or TierAConfig()
        self.preset = load_food_preset(self.cfg.food_preset)
        self.xml_str = build_tier_a_xml(self.cfg)
        self.model = mujoco.MjModel.from_xml_string(self.xml_str)
        self.data = mujoco.MjData(self.model)
        self.cohesion = CohesiveDEMKernel(self.model, self.preset)

        # Resolve key IDs once
        self.mocap_id = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "arm_target")])
        self.arm_twist_jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "arm_twist"))
        self.pitch_jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_pitch"))
        self.yaw_jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_yaw"))
        self.arm_twist_qadr = int(self.model.jnt_qposadr[self.arm_twist_jid])
        self.pitch_qadr = int(self.model.jnt_qposadr[self.pitch_jid])
        self.yaw_qadr = int(self.model.jnt_qposadr[self.yaw_jid])
        self.wrist_free_jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_base_free"))
        self.wrist_qadr = int(self.model.jnt_qposadr[self.wrist_free_jid])

        self.act_twist_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_arm_twist"))
        self.act_l_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_L"))
        self.act_r_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_R"))
        self.force_sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "spoon_force"))
        self.torque_sid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "spoon_torque"))
        self.tip_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip"))
        self.cup_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "spoon_cup_center"))

        # Classify geom IDs for separated food vs. container contact force logging
        self.spoon_geoms: set[int] = set()
        self.food_geoms: set[int] = set()
        self.container_geoms: set[int] = set()
        self.food_body_ids: list[int] = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("spoon_cup_") or gname in ("spoon_handle_col", "spoon_neck_col"):
                self.spoon_geoms.add(gid)
            elif gname.startswith("food_g_"):
                self.food_geoms.add(gid)
                self.food_body_ids.append(int(self.model.geom_bodyid[gid]))
            elif gname.startswith("pan_") or gname.startswith("bowl_") or gname == "table_top":
                self.container_geoms.add(gid)

        self.reset()

    def reset(self, settle_s: float = 0.6) -> None:
        """Reset pose and optionally settle food particles inside the hotel pan."""
        mujoco.mj_resetData(self.model, self.data)
        self.cohesion.reset()

        # Place arm_mount & mocap target at initial pose, with initial arm_twist / pitch / yaw
        wx, wy, wz = self.cfg.init_wrist_pos
        self.data.qpos[self.wrist_qadr : self.wrist_qadr + 3] = (wx, wy, wz)
        self.data.qpos[self.wrist_qadr + 3 : self.wrist_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qpos[self.arm_twist_qadr] = self.cfg.init_arm_twist_rad
        self.data.qpos[self.pitch_qadr] = self.cfg.init_pitch_rad
        self.data.qpos[self.yaw_qadr] = self.cfg.init_yaw_rad
        self.set_target(
            (wx, wy, wz),
            pitch_rad=self.cfg.init_pitch_rad,
            yaw_rad=self.cfg.init_yaw_rad,
            arm_twist_rad=self.cfg.init_arm_twist_rad,
        )
        mujoco.mj_forward(self.model, self.data)

        if settle_s > 0.0 and self.cfg.n_particles > 0:
            n_steps = int(round(settle_s / self.model.opt.timestep))
            self.step(n_steps)

    def set_target(
        self,
        arm_pos: tuple[float, float, float] | np.ndarray,
        pitch_rad: float,
        yaw_rad: float = 0.0,
        arm_twist_rad: float = 0.0,
        arm_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        """Command floating wrist target pose, upper arm_twist (+Z), and differential (pitch, yaw) angles."""
        self.data.mocap_pos[self.mocap_id] = arm_pos
        self.data.mocap_quat[self.mocap_id] = arm_quat
        self.data.ctrl[self.act_twist_id] = float(arm_twist_rad)
        # Differential motor targets: diff_L = pitch + yaw, diff_R = pitch - yaw
        self.data.ctrl[self.act_l_id] = float(pitch_rad + yaw_rad)
        self.data.ctrl[self.act_r_id] = float(pitch_rad - yaw_rad)

    def step(self, n_substeps: int = 1) -> None:
        """Advance physics by `n_substeps` with cohesive granular DEM forces active."""
        for _ in range(n_substeps):
            self.cohesion.apply(self.data)
            mujoco.mj_step(self.model, self.data)

    def read_telemetry(self) -> dict[str, Any]:
        """Read wrist 6-axis F/T sensor, separated contact forces, motor torques, and mass stats."""
        f_adr = int(self.model.sensor_adr[self.force_sid])
        t_adr = int(self.model.sensor_adr[self.torque_sid])
        f_vec = self.data.sensordata[f_adr : f_adr + 3].copy()
        t_vec = self.data.sensordata[t_adr : t_adr + 3].copy()

        food_fn_sum = 0.0
        pan_fn_max = 0.0
        c_force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            other = g2 if g1 in self.spoon_geoms else (g1 if g2 in self.spoon_geoms else -1)
            if other < 0:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            fn = abs(float(c_force[0]))
            if other in self.food_geoms:
                food_fn_sum += fn
            elif other in self.container_geoms:
                pan_fn_max = max(pan_fn_max, fn)

        # Particle mass accounting
        n_pan = n_bowl = n_spoon = n_spill = 0
        xmin, xmax, ymin, ymax = PAN_INNER_BOUNDS_XY
        bx, by = BOWL_CENTER_XY
        cup_pos = self.data.site_xpos[self.cup_site_id]
        for bid in self.food_body_ids:
            p = self.data.xpos[bid]
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            if math.hypot(px - bx, py - by) <= (BOWL_RADIUS_OUT_M - BOWL_WALL_M) and pz <= BOWL_HEIGHT_M + 0.02:
                n_bowl += 1
            elif np.linalg.norm(p - cup_pos) <= 0.042 and pz >= PAN_HEIGHT_M:
                n_spoon += 1
            elif xmin <= px <= xmax and ymin <= py <= ymax and pz <= PAN_HEIGHT_M + 0.03:
                n_pan += 1
            else:
                n_spill += 1

        mg_g = self.preset.mass_kg * 1000.0
        tau_twist = float(self.data.actuator_force[self.act_twist_id])
        tau_l = float(self.data.actuator_force[self.act_l_id])
        tau_r = float(self.data.actuator_force[self.act_r_id])
        return {
            "t_s": float(self.data.time),
            "arm_twist_deg": math.degrees(float(self.data.qpos[self.arm_twist_qadr])),
            "pitch_deg": math.degrees(float(self.data.qpos[self.pitch_qadr])),
            "yaw_deg": math.degrees(float(self.data.qpos[self.yaw_qadr])),
            "spoon_tip_m": self.data.site_xpos[self.tip_site_id].copy(),
            "wrist_force_n": f_vec,
            "wrist_force_mag_n": float(np.linalg.norm(f_vec)),
            "wrist_torque_nm": t_vec,
            "wrist_torque_mag_nm": float(np.linalg.norm(t_vec)),
            "spoon_food_force_n": food_fn_sum,
            "spoon_pan_force_n": pan_fn_max,
            "motor_arm_twist_nm": tau_twist,
            "motor_L_nm": tau_l,
            "motor_R_nm": tau_r,
            "diff_pitch_torque_nm": tau_l + tau_r,
            "diff_yaw_torque_nm": tau_l - tau_r,
            "in_pan_g": n_pan * mg_g,
            "on_spoon_g": n_spoon * mg_g,
            "in_bowl_g": n_bowl * mg_g,
            "spilled_g": n_spill * mg_g,
        }

    def save_xml(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.xml_str, encoding="utf-8")
        return path
