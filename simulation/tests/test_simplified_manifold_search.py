"""TDD unit & integration tests for Tier A Step 3.1:
Food-Free 6-DOF (SE(3)) Spoon-in-Pan Manifold Search & Clustering.

Grounded in:
  - simulation/simplified/PLAN.md (Step 3)
  - simulation/simplified/scene.py (exact GN 1/6 pan & tapered serving spoon geometry)
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from simplified.manifold_search import (
    ContactMode,
    ManifoldDataset,
    ManifoldSearchConfig,
    PoseCheck,
    SpoonPanChecker,
    TrajectoryRecord,
    build_manifold,
    build_spoon_pan_xml,
    cluster_trajectories,
    cup_pose_to_spoon_pose,
    load_manifold,
    resample_path,
    sample_interior_poses,
    save_manifold,
    search_exit_path,
    shortcut_path,
    spoon_pose_to_cup_xyz,
    verify_path_dynamics,
)
from simplified.scene import (
    PAN_CENTER_XY,
    PAN_FLOOR_Z_M,
    PAN_HEIGHT_M,
    PAN_INNER_BOUNDS_XY,
    PAN_WALL_M,
    SPOON_DISH_DEPTH_M,
    SPOON_DISH_RX_M,
    SPOON_DISH_RZ_M,
    SPOON_DISH_Y_RIM_M,
    SPOON_DISH_Z_CENTER_M,
)

VALID_START_REGIONS = {
    "center",
    "wall_front",
    "wall_back",
    "wall_left",
    "wall_right",
    "corner",
}
VALID_NON_COLLISION_MODES = {
    "free",
    "floor_slide",
    "wall_slide",
    "floor_and_wall_slide",
}
SIM_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Quaternion & access helpers
# ---------------------------------------------------------------------------


def _quat_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Return unit quaternion (w, x, y, z) for right-handed rotation around `axis`."""
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    half = 0.5 * angle_rad
    return np.array([math.cos(half), *(math.sin(half) * ax)], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    """Shortest SO(3) geodesic angle in radians between two wxyz quaternions."""
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def _unpack_sampled_pose(item: Any) -> tuple[np.ndarray, str]:
    """Accept either (pose7, start_region) tuple or dataclass/dict with pose & start_region."""
    if isinstance(item, tuple) and len(item) == 2:
        return np.asarray(item[0], dtype=np.float64), str(item[1])
    if isinstance(item, dict):
        pose = item["pose"] if "pose" in item else item["pose7"]
        return np.asarray(pose, dtype=np.float64), str(item["start_region"])
    pose = getattr(item, "pose", None)
    if pose is None:
        pose = getattr(item, "pose7")
    return np.asarray(pose, dtype=np.float64), str(getattr(item, "start_region"))


def _get_field(obj: Any, key: str) -> Any:
    """Read `key` from either a dict or a dataclass/object."""
    if isinstance(obj, dict):
        return obj[key]
    return getattr(obj, key)


@pytest.fixture(scope="module")
def checker() -> SpoonPanChecker:
    return SpoonPanChecker(contact_margin_m=0.005)


# ---------------------------------------------------------------------------
# 1. Food-Free 6-DOF Spoon-in-Pan XML Scene
# ---------------------------------------------------------------------------


def test_build_spoon_pan_xml_structure_and_constants() -> None:
    xml_str = build_spoon_pan_xml(contact_margin_m=0.005, with_mocap_weld=False)
    root = ET.fromstring(xml_str)
    assert root.tag == "mujoco"

    model = mujoco.MjModel.from_xml_string(xml_str)
    # Only the 6-DOF spoon freejoint should exist (7 qpos, 6 qvel)
    assert model.nq == 7
    assert model.nv == 6
    assert model.nmocap == 0

    # hotel_pan is fixed directly in worldbody (no freejoint, parent == worldbody 0)
    pan_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hotel_pan")
    assert pan_bid > 0
    assert int(model.body_parentid[pan_bid]) == 0
    assert int(model.body_jntnum[pan_bid]) == 0
    assert np.allclose(model.body_pos[pan_bid], [PAN_CENTER_XY[0], PAN_CENTER_XY[1], 0.0], atol=1e-5)

    # table_top plane exists at z=0
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    assert table_gid >= 0
    assert int(model.geom_type[table_gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
    assert model.geom_pos[table_gid][2] == pytest.approx(0.0, abs=1e-6)

    # spoon body directly in worldbody with <freejoint name="spoon_free"/>
    spoon_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "spoon")
    assert spoon_bid > 0
    assert int(model.body_parentid[spoon_bid]) == 0
    free_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spoon_free")
    assert free_jid >= 0
    assert int(model.jnt_type[free_jid]) == int(mujoco.mjtJoint.mjJNT_FREE)
    assert int(model.jnt_bodyid[free_jid]) == spoon_bid

    # Required pan geoms, spoon geoms, and sites present; no food or wrist housing
    geom_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        for gid in range(model.ngeom)
    }
    body_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        for bid in range(model.nbody)
    }
    for req_pan in ("pan_floor", "pan_wall_left", "pan_wall_right", "pan_wall_front", "pan_wall_back"):
        assert req_pan in geom_names
    assert "spoon_handle_col" in geom_names
    assert "spoon_neck_col" in geom_names
    spoon_cup_geoms = [g for g in geom_names if g.startswith("spoon_cup_")]
    assert len(spoon_cup_geoms) == 85  # 1 center disk + 3 * 28 convex wedges from _add_tapered_spoon_geoms

    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_cup_center") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip") >= 0

    assert not any(g.startswith("food_") for g in geom_names)
    assert not any(b.startswith("wrist_") for b in body_names)

    # contact_margin_m applied so narrowphase reports signed distances within margin
    pan_floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pan_floor")
    pan_wall_r_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pan_wall_right")
    spoon_cup0_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "spoon_cup_00")
    assert float(model.geom_size[pan_floor_gid][2]) == pytest.approx(0.5 * PAN_FLOOR_Z_M, abs=1e-6)
    assert float(model.geom_size[pan_wall_r_gid][0]) == pytest.approx(0.5 * PAN_WALL_M, abs=1e-6)
    assert float(model.geom_size[pan_wall_r_gid][2]) == pytest.approx(0.5 * PAN_HEIGHT_M, abs=1e-6)
    effective_margin = max(float(model.geom_margin[pan_floor_gid]), float(model.geom_margin[spoon_cup0_gid]))
    assert effective_margin == pytest.approx(0.005, abs=1e-6)

    # Custom contact_margin_m propagates cleanly
    xml_custom = build_spoon_pan_xml(contact_margin_m=0.009, with_mocap_weld=False)
    model_custom = mujoco.MjModel.from_xml_string(xml_custom)
    pf_gid = mujoco.mj_name2id(model_custom, mujoco.mjtObj.mjOBJ_GEOM, "pan_floor")
    sc_gid = mujoco.mj_name2id(model_custom, mujoco.mjtObj.mjOBJ_GEOM, "spoon_cup_00")
    assert max(float(model_custom.geom_margin[pf_gid]), float(model_custom.geom_margin[sc_gid])) == pytest.approx(
        0.009, abs=1e-6
    )


def test_build_spoon_pan_xml_with_mocap_weld() -> None:
    xml_str = build_spoon_pan_xml(contact_margin_m=0.002, with_mocap_weld=True)
    model = mujoco.MjModel.from_xml_string(xml_str)
    assert model.nmocap >= 1
    assert model.neq >= 1
    assert any(int(model.eq_type[i]) == int(mujoco.mjtEq.mjEQ_WELD) for i in range(model.neq))

    # Ensure the weld targets the spoon body
    spoon_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "spoon")
    weld_involves_spoon = any(
        int(model.eq_type[i]) == int(mujoco.mjtEq.mjEQ_WELD)
        and spoon_bid in (int(model.eq_obj1id[i]), int(model.eq_obj2id[i]))
        for i in range(model.neq)
    )
    assert weld_involves_spoon


# ---------------------------------------------------------------------------
# 2. Pose Helpers, Tilt Calibration, Contact Classification & Edge Checker
# ---------------------------------------------------------------------------


def test_cup_and_spoon_pose_helpers_match_mujoco_site(checker: SpoonPanChecker) -> None:
    cup_site_id = mujoco.mj_name2id(checker.model, mujoco.mjtObj.mjOBJ_SITE, "spoon_cup_center")
    expected_local_cup = np.array(
        [0.0, SPOON_DISH_Y_RIM_M + 0.35 * SPOON_DISH_DEPTH_M, SPOON_DISH_Z_CENTER_M],
        dtype=np.float64,
    )
    assert np.allclose(checker.model.site_pos[cup_site_id], expected_local_cup, atol=1e-5)

    test_cases = [
        (np.array([0.0, -0.320, 0.120]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.array([0.025, -0.300, 0.060]), _quat_axis_angle((1.0, 0.0, 0.0), -0.5 * math.pi)),
        (np.array([-0.030, -0.350, 0.140]), _quat_axis_angle((1.0, 0.0, 0.0), 0.5 * math.pi)),
        # Arbitrary compound 3D orientation + unnormalized quaternion
        (
            np.array([0.015, -0.310, 0.095]),
            3.2 * _quat_mul(
                _quat_axis_angle((0.0, 0.0, 1.0), 0.73),
                _quat_mul(
                    _quat_axis_angle((1.0, 0.0, 0.0), -0.85),
                    _quat_axis_angle((0.0, 1.0, 0.0), 0.41),
                ),
            ),
        ),
    ]

    for cup_xyz, quat in test_cases:
        pose7 = cup_pose_to_spoon_pose(cup_xyz, quat)
        assert pose7.shape == (7,)
        assert np.linalg.norm(pose7[3:]) == pytest.approx(1.0, abs=1e-9)

        # Round-trip back to cup_xyz
        cup_back = spoon_pose_to_cup_xyz(pose7)
        assert cup_back.shape == (3,)
        assert np.allclose(cup_back, cup_xyz, atol=1e-9)

        # Must match MuJoCo forward kinematics site_xpos exactly
        checker.data.qpos[:7] = pose7
        mujoco.mj_kinematics(checker.model, checker.data)
        assert np.allclose(checker.data.site_xpos[cup_site_id], cup_xyz, atol=1e-6)


def test_cup_tilt_deg_calibration(checker: SpoonPanChecker) -> None:
    high_cup = np.array([0.0, -0.320, 0.280], dtype=np.float64)

    # Pitch_YZ = -90°: concave dish opens straight UP (+Z) => cup_tilt_deg == 0°
    q_up = _quat_axis_angle((1.0, 0.0, 0.0), -0.5 * math.pi)
    pc_up = checker.check_pose(cup_pose_to_spoon_pose(high_cup, q_up))
    assert isinstance(pc_up, PoseCheck)
    assert pc_up.valid is True
    assert pc_up.cup_tilt_deg == pytest.approx(0.0, abs=1e-3)

    # Pitch_YZ = -45° => cup_tilt_deg == 45°
    q_45 = _quat_axis_angle((1.0, 0.0, 0.0), -0.25 * math.pi)
    pc_45 = checker.check_pose(cup_pose_to_spoon_pose(high_cup, q_45))
    assert pc_45.cup_tilt_deg == pytest.approx(45.0, abs=1e-3)

    # Pitch_YZ = 0° (upright handle, dish opening horizontal toward -Y) => cup_tilt_deg == 90°
    q_upright = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    pc_upright = checker.check_pose(cup_pose_to_spoon_pose(high_cup, q_upright))
    assert pc_upright.cup_tilt_deg == pytest.approx(90.0, abs=1e-3)

    # Pitch_YZ = +90° (flipped upside down, dish opening toward -Z) => cup_tilt_deg == 180°
    q_down = _quat_axis_angle((1.0, 0.0, 0.0), +0.5 * math.pi)
    pc_down = checker.check_pose(cup_pose_to_spoon_pose(high_cup, q_down))
    assert pc_down.cup_tilt_deg == pytest.approx(180.0, abs=1e-3)

    # Pure world-Z yaw around cup-up preserves cup_tilt_deg == 0°
    q_yawed_up = _quat_mul(_quat_axis_angle((0.0, 0.0, 1.0), 1.1), q_up)
    pc_yawed = checker.check_pose(cup_pose_to_spoon_pose(high_cup, q_yawed_up))
    assert pc_yawed.cup_tilt_deg == pytest.approx(0.0, abs=1e-3)

    # Unnormalized quaternion passed directly to check_pose is normalized cleanly
    unnorm_pose = cup_pose_to_spoon_pose(high_cup, q_45).copy()
    unnorm_pose[3:] *= 4.5
    pc_unnorm = checker.check_pose(unnorm_pose)
    assert pc_unnorm.cup_tilt_deg == pytest.approx(45.0, abs=1e-3)
    assert np.allclose(pc_unnorm.cup_xyz, high_cup, atol=1e-5)


def test_check_pose_free_sliding_and_penetration_rejection(checker: SpoonPanChecker) -> None:
    assert ContactMode is not None
    q_upright = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cx, cy = PAN_CENTER_XY

    # 1. Free pose comfortably inside pan (tip at z ~ 0.015, 11 mm above floor, far from walls)
    pc_free = checker.check_pose(cup_pose_to_spoon_pose((cx, cy, 0.060), q_upright))
    assert pc_free.valid is True
    assert pc_free.contact_mode == "free"
    assert pc_free.min_clearance_m == pytest.approx(0.005, abs=1e-6)
    assert checker.is_inside_pan(pc_free) is True
    assert checker.is_clear_above_pan(pc_free) is False

    # 2. Exact narrowphase signed distance within 5 mm margin above pan floor
    z_probe = 0.052  # tip at ~0.007 m => ~2.7 mm above PAN_FLOOR_Z_M (0.004 m)
    pc_floor_probe = checker.check_pose(cup_pose_to_spoon_pose((cx, cy, z_probe), q_upright))
    assert pc_floor_probe.valid is True
    assert pc_floor_probe.contact_mode == "free"
    d_floor = pc_floor_probe.min_clearance_m
    assert 0.0016 < d_floor < 0.0048, f"Expected floor gap in (1.6, 4.8) mm, got {d_floor*1000:.2f} mm"

    # 2a. Zero-penetration grazing floor slide (+0.4 mm gap <= slide_tol_m=1.5 mm)
    z_floor_gap = z_probe - d_floor + 0.0004
    pose_floor_gap = cup_pose_to_spoon_pose((cx, cy, z_floor_gap), q_upright)
    pc_fslide_gap = checker.check_pose(pose_floor_gap)
    assert pc_fslide_gap.valid is True
    assert pc_fslide_gap.contact_mode == "floor_slide"
    assert 0.0 < pc_fslide_gap.min_clearance_m <= 0.0015

    # Custom slide_tol_m tighter than +0.4 mm gap classifies the same pose as "free"
    pc_fslide_tight_tol = checker.check_pose(pose_floor_gap, slide_tol_m=0.0001)
    assert pc_fslide_tight_tol.valid is True
    assert pc_fslide_tight_tol.contact_mode == "free"

    # 2b. Micro-penetration floor slide (0.25 mm <= max_penetration_m=0.5 mm) => STILL VALID
    z_floor_micro = z_probe - d_floor - 0.00025
    pose_floor_micro = cup_pose_to_spoon_pose((cx, cy, z_floor_micro), q_upright)
    pc_fslide_pen = checker.check_pose(pose_floor_micro)
    assert pc_fslide_pen.valid is True
    assert pc_fslide_pen.contact_mode == "floor_slide"
    assert -0.0005 <= pc_fslide_pen.min_clearance_m < 0.0

    # Custom max_penetration_m tighter than 0.25 mm rejects the same pose as "collision"
    pc_fslide_tight_pen = checker.check_pose(pose_floor_micro, max_penetration_m=0.0001)
    assert pc_fslide_tight_pen.valid is False
    assert pc_fslide_tight_pen.contact_mode == "collision"

    # 2c. Deep floor penetration (2.0 mm > max_penetration_m=0.5 mm) => REJECTED
    z_floor_deep = z_probe - d_floor - 0.0020
    pc_fdeep = checker.check_pose(cup_pose_to_spoon_pose((cx, cy, z_floor_deep), q_upright))
    assert pc_fdeep.valid is False
    assert pc_fdeep.contact_mode == "collision"
    assert pc_fdeep.min_clearance_m < -0.0005

    # 3. Wall sliding vs wall deep penetration (against pan_wall_right at xmax = +0.084)
    _xmin, xmax, _ymin, _ymax = PAN_INNER_BOUNDS_XY
    x_probe = xmax - SPOON_DISH_RX_M - 0.003  # ~2.3 mm from pan_wall_right
    pc_wall_probe = checker.check_pose(cup_pose_to_spoon_pose((x_probe, cy, 0.060), q_upright))
    assert pc_wall_probe.valid is True
    assert pc_wall_probe.contact_mode == "free"
    d_wall = pc_wall_probe.min_clearance_m
    assert 0.0015 < d_wall < 0.0048, f"Expected wall gap in (1.5, 4.8) mm, got {d_wall*1000:.2f} mm"

    # 3a. Grazing wall slide (+0.4 mm gap)
    x_wall_gap = x_probe + d_wall - 0.0004
    pc_wslide = checker.check_pose(cup_pose_to_spoon_pose((x_wall_gap, cy, 0.060), q_upright))
    assert pc_wslide.valid is True
    assert pc_wslide.contact_mode == "wall_slide"

    # 3b. Micro-penetration wall slide (0.25 mm <= 0.5 mm) => VALID
    x_wall_micro = x_probe + d_wall + 0.00025
    pc_wslide_pen = checker.check_pose(cup_pose_to_spoon_pose((x_wall_micro, cy, 0.060), q_upright))
    assert pc_wslide_pen.valid is True
    assert pc_wslide_pen.contact_mode == "wall_slide"

    # 3c. Deep wall penetration (3.0 mm > 0.5 mm) => REJECTED
    x_wall_deep = x_probe + d_wall + 0.0030
    pc_wdeep = checker.check_pose(cup_pose_to_spoon_pose((x_wall_deep, cy, 0.060), q_upright))
    assert pc_wdeep.valid is False
    assert pc_wdeep.contact_mode == "collision"

    # 4. Simultaneous floor + wall slide
    pc_both = checker.check_pose(cup_pose_to_spoon_pose((x_wall_gap, cy, z_floor_gap), q_upright))
    assert pc_both.valid is True
    assert pc_both.contact_mode == "floor_and_wall_slide"

    # 5. Table penetration / spoon keypoint below z = 0.0 outside the pan => REJECTED
    pc_below_table = checker.check_pose(cup_pose_to_spoon_pose((0.25, cy, 0.035), q_upright))
    assert pc_below_table.valid is False
    assert pc_below_table.contact_mode == "collision"

    # 5b. Isolate the `any spoon keypoint below z = 0.0` rule independent of max_penetration_m:
    # tip_z ~ -0.0002 m (below z = 0.0), while penetration (~0.0004 m) is well within max_penetration_m=0.005.
    pose_micro_below_zero = cup_pose_to_spoon_pose((0.25, cy, SPOON_DISH_RZ_M - 0.0002), q_upright)
    pc_micro_below_zero = checker.check_pose(pose_micro_below_zero, max_penetration_m=0.005)
    assert pc_micro_below_zero.tip_xyz[2] < 0.0
    assert pc_micro_below_zero.valid is False
    assert pc_micro_below_zero.contact_mode == "collision"


def test_min_spoon_z_and_inside_vs_clear_above_predicates(checker: SpoonPanChecker) -> None:
    q_upright = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cx, cy = PAN_CENTER_XY

    # Clear above pan: upright with tip at z = 0.145 - SPOON_DISH_RZ_M = 0.100 >= PAN_HEIGHT_M + 0.015 (0.090)
    pc_high = checker.check_pose(cup_pose_to_spoon_pose((cx, cy, 0.145), q_upright))
    assert pc_high.valid is True
    assert pc_high.tip_xyz[2] == pytest.approx(0.145 - SPOON_DISH_RZ_M, abs=1e-4)
    assert pc_high.min_spoon_z <= pc_high.tip_xyz[2] + 1e-4
    assert pc_high.min_spoon_z >= PAN_HEIGHT_M + 0.015
    assert checker.is_clear_above_pan(pc_high, z_margin_m=0.015) is True
    assert checker.is_inside_pan(pc_high) is False

    # Inverted spoon (180° around X): cup is HIGH (z=0.180), tip is EVEN HIGHER (z=0.225),
    # BUT handle top extends ~0.155 m DOWNWARD to z ~ 0.025 (< PAN_HEIGHT_M)!
    # min_spoon_z MUST track the handle top so is_clear_above_pan is False.
    q_inverted = _quat_axis_angle((1.0, 0.0, 0.0), math.pi)
    pc_inv = checker.check_pose(cup_pose_to_spoon_pose((cx, cy, 0.180), q_inverted))
    assert pc_inv.valid is True
    assert pc_inv.cup_xyz[2] == pytest.approx(0.180, abs=1e-4)
    assert pc_inv.tip_xyz[2] > 0.220
    assert pc_inv.min_spoon_z < 0.040, f"Expected handle top z < 0.040, got {pc_inv.min_spoon_z}"
    assert checker.is_clear_above_pan(pc_inv, z_margin_m=0.015) is False

    # Horizontal sideways-rolled spoon: R_x(-90°) @ R_z(+90°) maps local +X -> world -Z,
    # so cup_z == tip_z == 0.100 (>= PAN_HEIGHT_M + 0.015) and handle z >= 0.091,
    # YET the +X dish rim drops by SPOON_DISH_RX_M (33 mm) to z ~ 0.067 < PAN_HEIGHT_M!
    q_sideways = _quat_mul(
        _quat_axis_angle((1.0, 0.0, 0.0), -0.5 * math.pi),
        _quat_axis_angle((0.0, 0.0, 1.0), +0.5 * math.pi),
    )
    pc_rolled = checker.check_pose(cup_pose_to_spoon_pose((cx, cy, 0.100), q_sideways))
    assert pc_rolled.valid is True
    assert pc_rolled.cup_xyz[2] == pytest.approx(0.100, abs=1e-4)
    assert pc_rolled.tip_xyz[2] == pytest.approx(0.100, abs=1e-4)
    assert pc_rolled.min_spoon_z < 0.070, f"Expected dish rim z ~ 0.067 (< 0.070), got {pc_rolled.min_spoon_z}"
    assert checker.is_clear_above_pan(pc_rolled, z_margin_m=0.015) is False

    # is_inside_pan boundary checks
    xmin, xmax, ymin, ymax = PAN_INNER_BOUNDS_XY
    pc_near_rim_in = checker.check_pose(cup_pose_to_spoon_pose((cx, cy, PAN_HEIGHT_M - 0.010), q_upright))
    assert checker.is_inside_pan(pc_near_rim_in) is True

    pc_near_rim_out = checker.check_pose(cup_pose_to_spoon_pose((cx, cy, PAN_HEIGHT_M - 0.002), q_upright))
    assert checker.is_inside_pan(pc_near_rim_out) is False

    pc_outside_xy = checker.check_pose(cup_pose_to_spoon_pose((xmax + 0.060, cy, 0.055), q_upright))
    assert pc_outside_xy.valid is True
    assert checker.is_inside_pan(pc_outside_xy) is False


def test_check_edge_prevents_wall_tunneling_and_is_reversible(checker: SpoonPanChecker) -> None:
    q_upright = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cx, cy = PAN_CENTER_XY

    # 1. Translational tunneling across the 4 mm pan_wall_right (x in [0.084, 0.088])
    # Asymmetric endpoints: midpoint x = 0.160 is outside the pan and valid, so midpoint-only checking fails!
    pose_inside = cup_pose_to_spoon_pose((0.040, cy, 0.055), q_upright)
    pose_outside = cup_pose_to_spoon_pose((0.280, cy, 0.055), q_upright)
    pose_trans_mid = cup_pose_to_spoon_pose((0.160, cy, 0.055), q_upright)
    assert checker.check_pose(pose_inside).valid is True
    assert checker.check_pose(pose_outside).valid is True
    assert checker.check_pose(pose_trans_mid).valid is True
    assert checker.check_edge(pose_inside, pose_outside) is False
    assert checker.check_edge(pose_outside, pose_inside) is False

    # 2. Pure rotational lever-arm tunneling across pan_wall_right (dp == 0, dtheta == 96°)
    # Asymmetric endpoints around +Y at pivot (0.086, cy, 0.230):
    #   +18° => spoon bowl hangs cleanly inside the pan (valid)
    #   -78° => spoon bowl hangs cleanly outside the pan (valid)
    #   -30° (midpoint t = 0.5) => spoon bowl is outside the pan (valid!)
    #     0° (t = 18/96 = 0.1875) => spoon bowl & tip slice straight through pan_wall_right!
    pivot = np.array([0.086, cy, 0.230], dtype=np.float64)
    pose_rot_in = np.concatenate([pivot, _quat_axis_angle((0.0, 1.0, 0.0), math.radians(+18.0))])
    pose_rot_out = np.concatenate([pivot, _quat_axis_angle((0.0, 1.0, 0.0), math.radians(-78.0))])
    pose_rot_mid = np.concatenate([pivot, _quat_axis_angle((0.0, 1.0, 0.0), math.radians(-30.0))])
    assert checker.check_pose(pose_rot_in).valid is True
    assert checker.check_pose(pose_rot_out).valid is True
    assert checker.check_pose(pose_rot_mid).valid is True
    assert checker.check_edge(pose_rot_in, pose_rot_out) is False
    assert checker.check_edge(pose_rot_out, pose_rot_in) is False

    # 3. Valid vertical lift & strict symmetry
    pose_low = cup_pose_to_spoon_pose((cx, cy, 0.055), q_upright)
    pose_high = cup_pose_to_spoon_pose((cx, cy, 0.160), q_upright)
    assert checker.check_edge(pose_low, pose_high) is True
    assert checker.check_edge(pose_high, pose_low) is True

    # 4. Invalid endpoint rejection in both directions
    pose_bad = cup_pose_to_spoon_pose((0.086, cy, 0.045), q_upright)  # embedded in pan_wall_right
    assert checker.check_pose(pose_bad).valid is False
    assert checker.check_edge(pose_bad, pose_high) is False
    assert checker.check_edge(pose_high, pose_bad) is False

    # 5. Non-tautological antipodal quaternion (-q) shortest-arc SLERP test:
    # At cup_z = 0.110, R_x(-90°) -> -R_x(-85°) has a 5° shortest arc staying horizontal above z ~ 0.095 (valid),
    # whereas a broken 355° long arc rotates through 0° and plunges the tip below z = 0 through the table (invalid)!
    q_m90 = _quat_axis_angle((1.0, 0.0, 0.0), math.radians(-90.0))
    q_m85 = _quat_axis_angle((1.0, 0.0, 0.0), math.radians(-85.0))
    pose_a = cup_pose_to_spoon_pose((cx, cy, 0.110), q_m90)
    pose_b_antipodal = cup_pose_to_spoon_pose((cx, cy, 0.110), -q_m85)
    assert checker.check_pose(pose_a).valid is True
    assert checker.check_pose(pose_b_antipodal).valid is True
    assert checker.check_edge(pose_a, pose_b_antipodal) is True
    assert checker.check_edge(pose_b_antipodal, pose_a) is True


# ---------------------------------------------------------------------------
# 3. Interior Pose Sampling, Path Smoothing/Resampling & Reversible Search
# ---------------------------------------------------------------------------


def test_sample_interior_poses_valid_diverse_and_deterministic(checker: SpoonPanChecker) -> None:
    samples_a = sample_interior_poses(checker, n_poses=24, seed=42, max_penetration_m=0.0005)
    samples_b = sample_interior_poses(checker, n_poses=24, seed=42, max_penetration_m=0.0005)

    assert len(samples_a) == 24
    assert len(samples_b) == 24

    regions: list[str] = []
    tilts: list[float] = []
    min_zs: list[float] = []
    quats: list[np.ndarray] = []

    for item_a, item_b in zip(samples_a, samples_b):
        pose_a, region_a = _unpack_sampled_pose(item_a)
        pose_b, region_b = _unpack_sampled_pose(item_b)

        # Deterministic for identical seed
        assert region_a == region_b
        assert np.allclose(pose_a, pose_b, atol=1e-9)

        assert pose_a.shape == (7,)
        assert np.all(np.isfinite(pose_a))
        assert region_a in VALID_START_REGIONS

        pc = checker.check_pose(pose_a, max_penetration_m=0.0005)
        assert pc.valid is True, f"Sampled pose invalid: {pc}"
        assert checker.is_inside_pan(pc) is True, f"Sampled pose not inside pan: cup={pc.cup_xyz}"

        # Geometric consistency of start_region tags relative to PAN_CENTER_XY
        cx, cy = PAN_CENTER_XY
        if region_a == "wall_left":
            assert pc.cup_xyz[0] < cx
        elif region_a == "wall_right":
            assert pc.cup_xyz[0] > cx
        elif region_a == "wall_front":
            assert pc.cup_xyz[1] < cy
        elif region_a == "wall_back":
            assert pc.cup_xyz[1] > cy
        elif region_a == "corner":
            assert abs(pc.cup_xyz[0] - cx) > 0.015 and abs(pc.cup_xyz[1] - cy) > 0.015

        regions.append(region_a)
        tilts.append(pc.cup_tilt_deg)
        min_zs.append(pc.min_spoon_z)
        quats.append(pose_a[3:])

    # Spatial & orientational diversity across strata
    assert len(set(regions)) >= 3, f"Expected >= 3 start regions, got {set(regions)}"
    assert (max(tilts) - min(tilts)) >= 25.0, f"Expected diverse tilt spread, got {min(tilts):.1f}..{max(tilts):.1f}"
    assert min(min_zs) <= PAN_FLOOR_Z_M + 0.020, f"Expected floor-near pose, min_spoon_z={min(min_zs):.4f}"

    # Verify genuine 3D orientation variation (not all identical orientations)
    max_pair_rot = max(_quat_angle_rad(quats[0], q) for q in quats[1:])
    assert math.degrees(max_pair_rot) >= 35.0


def test_resample_path_and_shortcut_path_invariants(checker: SpoonPanChecker) -> None:
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q1 = _quat_axis_angle((0.0, 0.0, 1.0), math.radians(40.0))
    cx, cy = PAN_CENTER_XY

    # 1. Constant-orientation uneven polyline => verify uniform arc-length spacing & default n_waypoints == 32
    uneven_const_rot = [
        cup_pose_to_spoon_pose((cx - 0.040, cy, 0.150), q0),
        cup_pose_to_spoon_pose((cx - 0.035, cy, 0.150), q0),  # 5 mm segment
        cup_pose_to_spoon_pose((cx + 0.025, cy, 0.150), q0),  # 60 mm segment
        cup_pose_to_spoon_pose((cx + 0.035, cy, 0.150), q0),  # 10 mm segment
    ]
    resampled_const = resample_path(uneven_const_rot)
    assert len(resampled_const) == 32
    seg_lengths = [
        float(np.linalg.norm(resampled_const[i + 1][:3] - resampled_const[i][:3]))
        for i in range(len(resampled_const) - 1)
    ]
    assert min(seg_lengths) > 0.0
    assert (max(seg_lengths) / min(seg_lengths)) < 1.05, f"Non-uniform arc-length spacing: {seg_lengths[:5]}"

    # 2. Uneven 4-waypoint SE(3) path with rotation => preserves endpoints & unit quaternions
    raw = [
        cup_pose_to_spoon_pose((cx - 0.04, cy, 0.150), q0),
        cup_pose_to_spoon_pose((cx - 0.03, cy, 0.155), q0),
        cup_pose_to_spoon_pose((cx + 0.03, cy, 0.180), q1),
        cup_pose_to_spoon_pose((cx + 0.04, cy, 0.210), q1),
    ]
    resampled = resample_path(raw, n_waypoints=32)
    assert len(resampled) == 32
    assert np.allclose(resampled[0][:3], raw[0][:3], atol=1e-6)
    assert np.allclose(resampled[-1][:3], raw[-1][:3], atol=1e-6)
    assert _quat_angle_rad(resampled[0][3:], raw[0][3:]) < 1e-5
    assert _quat_angle_rad(resampled[-1][3:], raw[-1][3:]) < 1e-5
    for p in resampled:
        assert p.shape == (7,)
        assert np.linalg.norm(p[3:]) == pytest.approx(1.0, abs=1e-6)

    # Shortcut reduces redundant zigzag in free space while keeping endpoints & validity
    zigzag = [
        cup_pose_to_spoon_pose((cx, cy, 0.150), q0),
        cup_pose_to_spoon_pose((cx - 0.04, cy, 0.165), q0),
        cup_pose_to_spoon_pose((cx + 0.04, cy, 0.180), q0),
        cup_pose_to_spoon_pose((cx - 0.03, cy, 0.195), q0),
        cup_pose_to_spoon_pose((cx + 0.03, cy, 0.210), q0),
        cup_pose_to_spoon_pose((cx, cy, 0.225), q0),
    ]
    short = shortcut_path(checker, zigzag, rng=np.random.default_rng(0))
    assert len(short) < len(zigzag)
    assert np.allclose(short[0][:3], zigzag[0][:3], atol=1e-6)
    assert np.allclose(short[-1][:3], zigzag[-1][:3], atol=1e-6)
    for a, b in zip(short[:-1], short[1:]):
        assert checker.check_edge(a, b) is True

    # Shortcut MUST NOT cut through pan_wall_right on an over-the-wall path
    over_wall = [
        cup_pose_to_spoon_pose((0.040, cy, 0.055), q0),   # inside pan
        cup_pose_to_spoon_pose((0.040, cy, 0.155), q0),   # above pan
        cup_pose_to_spoon_pose((0.135, cy, 0.155), q0),   # above outside
        cup_pose_to_spoon_pose((0.135, cy, 0.055), q0),   # outside pan
    ]
    for a, b in zip(over_wall[:-1], over_wall[1:]):
        assert checker.check_edge(a, b) is True
    assert checker.check_edge(over_wall[0], over_wall[-1]) is False

    short_wall = shortcut_path(checker, over_wall, rng=np.random.default_rng(1))
    assert len(short_wall) >= 3
    for a, b in zip(short_wall[:-1], short_wall[1:]):
        assert checker.check_edge(a, b) is True


def test_search_exit_path_valid_and_reversible(checker: SpoonPanChecker) -> None:
    assert ManifoldSearchConfig().n_waypoints == 32
    cfg = ManifoldSearchConfig(n_waypoints=32, max_penetration_m=0.0005, slide_tol_m=0.0015, seed=17)
    samples = sample_interior_poses(checker, n_poses=6, seed=17, max_penetration_m=cfg.max_penetration_m)
    rng = np.random.default_rng(17)

    # Deeply colliding start pose must return None cleanly
    bad_start = cup_pose_to_spoon_pose((0.086, PAN_CENTER_XY[1], 0.040), np.array([1.0, 0.0, 0.0, 0.0]))
    assert checker.check_pose(bad_start, max_penetration_m=cfg.max_penetration_m).valid is False
    assert search_exit_path(checker, bad_start, rng, cfg) is None

    # Test exit search from 3 diverse sampled interior starts
    found = 0
    for item in samples[:3]:
        start_pose, _region = _unpack_sampled_pose(item)
        path = search_exit_path(checker, start_pose, rng, cfg)
        assert path is not None, "Expected bidirectional RRT-Connect to find an exit path"
        assert len(path) == 32

        # Exact start & clear-above-pan goal
        assert np.allclose(path[0][:3], start_pose[:3], atol=1e-5)
        assert _quat_angle_rad(path[0][3:], start_pose[3:]) < 1e-4
        pc_end = checker.check_pose(path[-1], max_penetration_m=cfg.max_penetration_m)
        assert checker.is_clear_above_pan(pc_end) is True

        # Every waypoint valid & every forward edge valid
        for p in path:
            assert checker.check_pose(p, max_penetration_m=cfg.max_penetration_m).valid is True
        for a, b in zip(path[:-1], path[1:]):
            assert checker.check_edge(a, b, max_penetration_m=cfg.max_penetration_m) is True

        # Exact reversibility guarantee: path[::-1] is a valid entry path!
        rev = list(reversed(path))
        for a, b in zip(rev[:-1], rev[1:]):
            assert checker.check_edge(a, b, max_penetration_m=cfg.max_penetration_m) is True
        found += 1

    assert found == 3


def test_verify_path_dynamics() -> None:
    q_upright = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cx, cy = PAN_CENTER_XY

    # Free-space path completely above the pan => ~0 N pan contact force (also tests max_step_s kwarg)
    free_poses = [
        cup_pose_to_spoon_pose((cx, cy, z), q_upright)
        for z in np.linspace(0.160, 0.210, 8)
    ]
    free_peak_n = verify_path_dynamics(free_poses, max_step_s=0.05)
    assert isinstance(free_peak_n, float)
    assert math.isfinite(free_peak_n)
    assert 0.0 <= free_peak_n < 0.1

    # Path deliberately driving into pan_wall_right => measurable pan contact force (> 1 N)
    collide_poses = [
        cup_pose_to_spoon_pose((x, cy, 0.055), q_upright)
        for x in np.linspace(0.035, 0.095, 10)
    ]
    collide_peak_n = verify_path_dynamics(collide_poses)
    assert isinstance(collide_peak_n, float)
    assert math.isfinite(collide_peak_n)
    assert collide_peak_n > 1.0


# ---------------------------------------------------------------------------
# 4. Clustering, Build Manifold, Persistence & CLI
# ---------------------------------------------------------------------------


def _make_synthetic_record(
    traj_id: int,
    start_region: str,
    cup_x0: float,
    tilt_deg: float,
    sliding: bool,
    n_waypoints: int = 16,
) -> TrajectoryRecord:
    q = _quat_axis_angle((1.0, 0.0, 0.0), math.radians(tilt_deg - 90.0))
    zs = np.linspace(0.025, 0.160, n_waypoints)
    poses = np.stack([cup_pose_to_spoon_pose((cup_x0, PAN_CENTER_XY[1], z), q) for z in zs], axis=0)
    cup_xyz = np.stack([np.array([cup_x0, PAN_CENTER_XY[1], z]) for z in zs], axis=0)
    tip_xyz = cup_xyz + np.array([0.0, 0.0, -0.045])
    if sliding:
        modes = ["floor_slide"] * (n_waypoints // 2) + ["free"] * (n_waypoints - n_waypoints // 2)
        clearances = np.array([0.0003] * (n_waypoints // 2) + [0.005] * (n_waypoints - n_waypoints // 2))
    else:
        modes = ["free"] * n_waypoints
        clearances = np.full(n_waypoints, 0.005)
    tilts = np.full(n_waypoints, float(tilt_deg))
    return TrajectoryRecord(
        traj_id=traj_id,
        start_region=start_region,
        poses=poses,
        cup_xyz=cup_xyz,
        tip_xyz=tip_xyz,
        contact_modes=modes,
        min_clearances_m=clearances,
        cup_tilt_deg=tilts,
        cluster_id=-1,
        peak_pan_force_n=None,
    )


def test_cluster_trajectories_ward_separation_and_small_n_edge_cases() -> None:
    # Edge case 1: N == 1 with n_clusters > 1
    single = [_make_synthetic_record(0, "center", 0.0, 45.0, sliding=False)]
    labels_1, summaries_1 = cluster_trajectories(single, n_clusters=5)
    assert len(labels_1) == 1
    assert len(summaries_1) == 1
    assert _get_field(summaries_1[0], "count") == 1
    assert _get_field(summaries_1[0], "representative_idx") == 0

    # Edge case 2: N < requested n_clusters (N == 3, requested 8)
    small = [
        _make_synthetic_record(0, "wall_left", -0.050, 15.0, sliding=True),
        _make_synthetic_record(1, "center", 0.000, 50.0, sliding=False),
        _make_synthetic_record(2, "wall_right", +0.050, 85.0, sliding=False),
    ]
    labels_3, summaries_3 = cluster_trajectories(small, n_clusters=8)
    assert len(labels_3) == 3
    assert 1 <= len(summaries_3) <= 3
    assert sum(_get_field(s, "count") for s in summaries_3) == 3

    # Well-separated families (N == 6, n_clusters == 2):
    # Family A (0,1,2): wall_left, floor sliding, low cup tilt (~15°)
    # Family B (3,4,5): wall_right, free lift, high cup tilt (~85°)
    trajs = [
        _make_synthetic_record(0, "wall_left", -0.052, 14.0, sliding=True),
        _make_synthetic_record(1, "wall_left", -0.048, 16.0, sliding=True),
        _make_synthetic_record(2, "wall_left", -0.050, 15.0, sliding=True),
        _make_synthetic_record(3, "wall_right", +0.052, 84.0, sliding=False),
        _make_synthetic_record(4, "wall_right", +0.048, 86.0, sliding=False),
        _make_synthetic_record(5, "wall_right", +0.050, 85.0, sliding=False),
    ]
    labels, summaries = cluster_trajectories(trajs, n_clusters=2)
    assert len(labels) == 6
    assert len(summaries) == 2

    # Clean family separation
    assert len({labels[0], labels[1], labels[2]}) == 1
    assert len({labels[3], labels[4], labels[5]}) == 1
    assert labels[0] != labels[3]

    # Validate human-readable cluster summaries
    by_region = {_get_field(s, "dominant_start_region"): s for s in summaries}
    assert set(by_region.keys()) == {"wall_left", "wall_right"}

    left_s = by_region["wall_left"]
    right_s = by_region["wall_right"]

    for s in (left_s, right_s):
        assert isinstance(_get_field(s, "label"), str) and len(_get_field(s, "label").strip()) > 0
        assert _get_field(s, "count") == 3
        rep_idx = int(_get_field(s, "representative_idx"))
        assert 0 <= rep_idx < len(trajs)
        assert labels[rep_idx] == _get_field(s, "cluster_id")
        avg_t = float(_get_field(s, "avg_cup_tilt_deg"))
        max_t = float(_get_field(s, "max_cup_tilt_deg"))
        assert 0.0 <= avg_t <= max_t <= 180.0

    assert float(_get_field(left_s, "sliding_fraction")) > 0.3
    assert float(_get_field(right_s, "sliding_fraction")) == pytest.approx(0.0, abs=1e-6)
    assert float(_get_field(left_s, "avg_cup_tilt_deg")) < 25.0
    assert float(_get_field(right_s, "avg_cup_tilt_deg")) > 75.0


def test_build_manifold_and_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = ManifoldSearchConfig(
        n_starts=6,
        n_clusters=3,
        n_waypoints=16,
        seed=11,
        max_penetration_m=0.0005,
        slide_tol_m=0.0015,
        verify_dynamics=True,
    )
    dataset = build_manifold(cfg)
    assert isinstance(dataset, ManifoldDataset)
    assert len(dataset.trajectories) >= 4
    assert 1 <= len(dataset.cluster_summaries) <= min(cfg.n_clusters, len(dataset.trajectories))

    summary_ids = {int(_get_field(s, "cluster_id")) for s in dataset.cluster_summaries}
    for rec in dataset.trajectories:
        assert isinstance(rec, TrajectoryRecord)
        assert rec.poses.shape == (16, 7)
        assert rec.cup_xyz.shape == (16, 3)
        assert rec.tip_xyz.shape == (16, 3)
        assert rec.min_clearances_m.shape == (16,)
        assert rec.cup_tilt_deg.shape == (16,)
        assert len(rec.contact_modes) == 16
        assert all(m in VALID_NON_COLLISION_MODES for m in rec.contact_modes)
        assert np.all((rec.cup_tilt_deg >= 0.0) & (rec.cup_tilt_deg <= 180.0))
        assert rec.start_region in VALID_START_REGIONS
        assert int(rec.cluster_id) in summary_ids
        assert rec.peak_pan_force_n is not None
        assert math.isfinite(rec.peak_pan_force_n) and rec.peak_pan_force_n >= 0.0

    # Save & load round-trip (<prefix>.npz + <prefix>_meta.json)
    out_prefix = tmp_path / "spoon_manifold"
    save_manifold(dataset, out_prefix)

    npz_path = Path(f"{out_prefix}.npz")
    meta_path = Path(f"{out_prefix}_meta.json")
    assert npz_path.is_file()
    assert meta_path.is_file()
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    assert isinstance(meta_json, dict)

    loaded = load_manifold(out_prefix)
    assert isinstance(loaded, ManifoldDataset)
    assert len(loaded.trajectories) == len(dataset.trajectories)
    assert len(loaded.cluster_summaries) == len(dataset.cluster_summaries)

    for orig, rec in zip(dataset.trajectories, loaded.trajectories):
        assert rec.traj_id == orig.traj_id
        assert rec.start_region == orig.start_region
        assert int(rec.cluster_id) == int(orig.cluster_id)
        assert list(rec.contact_modes) == list(orig.contact_modes)
        assert np.allclose(rec.poses, orig.poses, atol=1e-7)
        assert np.allclose(rec.cup_xyz, orig.cup_xyz, atol=1e-7)
        assert np.allclose(rec.tip_xyz, orig.tip_xyz, atol=1e-7)
        assert np.allclose(rec.min_clearances_m, orig.min_clearances_m, atol=1e-7)
        assert np.allclose(rec.cup_tilt_deg, orig.cup_tilt_deg, atol=1e-6)
        assert rec.peak_pan_force_n == pytest.approx(orig.peak_pan_force_n, abs=1e-6)

    for s_orig, s_load in zip(dataset.cluster_summaries, loaded.cluster_summaries):
        assert int(_get_field(s_load, "cluster_id")) == int(_get_field(s_orig, "cluster_id"))
        assert _get_field(s_load, "label") == _get_field(s_orig, "label")
        assert int(_get_field(s_load, "count")) == int(_get_field(s_orig, "count"))
        assert _get_field(s_load, "dominant_start_region") == _get_field(s_orig, "dominant_start_region")
        assert int(_get_field(s_load, "representative_idx")) == int(_get_field(s_orig, "representative_idx"))
        assert float(_get_field(s_load, "sliding_fraction")) == pytest.approx(
            float(_get_field(s_orig, "sliding_fraction")), abs=1e-6
        )
        assert float(_get_field(s_load, "avg_cup_tilt_deg")) == pytest.approx(
            float(_get_field(s_orig, "avg_cup_tilt_deg")), abs=1e-6
        )
        assert float(_get_field(s_load, "max_cup_tilt_deg")) == pytest.approx(
            float(_get_field(s_orig, "max_cup_tilt_deg")), abs=1e-6
        )

    # Also verify verify_dynamics=False leaves peak_pan_force_n as None and round-trips None cleanly
    cfg_no_dyn = ManifoldSearchConfig(
        n_starts=4,
        n_clusters=2,
        n_waypoints=16,
        seed=13,
        max_penetration_m=0.0005,
        slide_tol_m=0.0015,
        verify_dynamics=False,
    )
    ds_no_dyn = build_manifold(cfg_no_dyn)
    assert len(ds_no_dyn.trajectories) >= 2
    assert all(rec.peak_pan_force_n is None for rec in ds_no_dyn.trajectories)
    out_no_dyn = tmp_path / "spoon_manifold_no_dyn"
    save_manifold(ds_no_dyn, out_no_dyn)
    loaded_no_dyn = load_manifold(out_no_dyn)
    assert len(loaded_no_dyn.trajectories) == len(ds_no_dyn.trajectories)
    assert all(rec.peak_pan_force_n is None for rec in loaded_no_dyn.trajectories)


def test_cli_entrypoint(tmp_path: Path) -> None:
    out_prefix = tmp_path / "cli_manifold"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SIM_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "simplified.manifold_search",
            "--n-starts",
            "4",
            "--n-clusters",
            "2",
            "--seed",
            "7",
            "--out",
            str(out_prefix),
        ],
        cwd=str(SIM_ROOT.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert Path(f"{out_prefix}.npz").is_file()
    assert Path(f"{out_prefix}_meta.json").is_file()

    loaded = load_manifold(out_prefix)
    assert len(loaded.trajectories) >= 2
    assert len(loaded.cluster_summaries) >= 1
