"""TDD unit & integration tests for Tier A Step 3.2:
MuJoCo 3D Trajectory-Bundle Replay & Local Browser Manifold Explorer.

Grounded in:
  - simulation/simplified/PLAN.md (Step 3)
  - simulation/simplified/manifold_search.py (ManifoldDataset, build_spoon_pan_xml, _interpolate_pose7)
  - simulation/simplified/scene.py (exact GN 1/6 hotel pan constants)
"""

from __future__ import annotations

import copy
import http.server
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest
from PIL import Image

import simplified.replay_manifold as replay_mod
from simplified.explore_manifold import (
    build_explorer_payload,
    build_launch_command,
    create_explorer_server,
    render_explorer_html,
)
from simplified.manifold_search import (
    ClusterSummary,
    ManifoldDataset,
    ManifoldSearchConfig,
    TrajectoryRecord,
    build_manifold,
    build_spoon_pan_xml,
    cup_pose_to_spoon_pose,
    save_manifold,
    spoon_pose_to_cup_xyz,
)
from simplified.replay_manifold import (
    interpolate_trajectory_pose,
    orient_trajectory,
    populate_ribbon_scene,
    render_replay_preview,
    run_mujoco_replay,
    select_trajectories,
)
from simplified.scene import (
    PAN_CENTER_XY,
    PAN_FLOOR_Z_M,
    PAN_HEIGHT_M,
    PAN_INNER_BOUNDS_XY,
    PAN_OUTER_X_M,
    PAN_OUTER_Y_M,
    PAN_WALL_M,
)

SIM_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = SIM_ROOT.parent


# ---------------------------------------------------------------------------
# Helpers & Shared Fixtures
# ---------------------------------------------------------------------------


def _quat_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    half = 0.5 * angle_rad
    return np.array([math.cos(half), *(math.sin(half) * ax)], dtype=np.float64)


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def _make_synthetic_trajectory(
    traj_id: int,
    cluster_id: int,
    start_region: str = "center",
    dx: float = 0.0,
    contact_modes: list[str] | None = None,
    cup_tilt_deg: list[float] | None = None,
    min_clearances_m: list[float] | None = None,
    peak_pan_force_n: float | None = 1.25,
) -> TrajectoryRecord:
    """Create a deterministic, geometrically valid 5-waypoint TrajectoryRecord."""
    modes = contact_modes or [
        "floor_slide",
        "wall_slide",
        "floor_and_wall_slide",
        "free",
        "free",
    ]
    n = len(modes)
    cx, cy = PAN_CENTER_XY
    q_up = _quat_axis_angle((1.0, 0.0, 0.0), math.radians(-80.0))

    cup_pts = np.zeros((n, 3), dtype=np.float64)
    tip_pts = np.zeros((n, 3), dtype=np.float64)
    poses = np.zeros((n, 7), dtype=np.float64)
    for i in range(n):
        frac = i / float(max(n - 1, 1))
        cup = np.array([cx + dx, cy - 0.02 + 0.04 * frac, 0.020 + 0.12 * frac], dtype=np.float64)
        cup_pts[i] = cup
        tip_pts[i] = cup + np.array([0.0, -0.045, 0.0], dtype=np.float64)
        poses[i] = cup_pose_to_spoon_pose(cup, q_up)

    tilts = np.asarray(
        cup_tilt_deg if cup_tilt_deg is not None else np.linspace(15.0, 45.0, n),
        dtype=np.float64,
    )
    clearances = np.asarray(
        min_clearances_m if min_clearances_m is not None else np.linspace(0.0002, 0.005, n),
        dtype=np.float64,
    )
    return TrajectoryRecord(
        traj_id=traj_id,
        start_region=start_region,
        poses=poses,
        cup_xyz=cup_pts,
        tip_xyz=tip_pts,
        contact_modes=list(modes),
        min_clearances_m=clearances,
        cup_tilt_deg=tilts,
        cluster_id=cluster_id,
        peak_pan_force_n=peak_pan_force_n,
    )


def _make_synthetic_dataset() -> ManifoldDataset:
    """Build a synthetic 4-trajectory, 2-cluster dataset where cluster 0's representative is NOT first."""
    t0 = _make_synthetic_trajectory(
        traj_id=0,
        cluster_id=0,
        start_region="center",
        dx=-0.02,
        contact_modes=["floor_slide", "floor_slide", "free", "free", "free"],
        cup_tilt_deg=[12.0, 18.0, 22.0, 25.0, 20.0],
        min_clearances_m=[0.0004, 0.0010, 0.0030, 0.0050, 0.0050],
        peak_pan_force_n=0.85,
    )
    t1 = _make_synthetic_trajectory(
        traj_id=1,
        cluster_id=1,
        start_region="corner",
        dx=0.03,
        contact_modes=["floor_and_wall_slide", "wall_slide", "free", "free", "free"],
        cup_tilt_deg=[55.0, 62.0, 70.0, 65.0, 50.0],
        min_clearances_m=[0.0001, 0.0008, 0.0025, 0.0050, 0.0050],
        peak_pan_force_n=2.10,
    )
    t2 = _make_synthetic_trajectory(
        traj_id=2,
        cluster_id=0,
        start_region="center",
        dx=0.00,
        contact_modes=["floor_slide", "free", "free", "free", "free"],
        cup_tilt_deg=[10.0, 15.0, 18.0, 20.0, 16.0],
        min_clearances_m=[0.0005, 0.0025, 0.0040, 0.0050, 0.0050],
        peak_pan_force_n=None,
    )
    t3 = _make_synthetic_trajectory(
        traj_id=3,
        cluster_id=0,
        start_region="wall_left",
        dx=0.02,
        contact_modes=["wall_slide", "free", "free", "free", "free"],
        cup_tilt_deg=[14.0, 20.0, 24.0, 22.0, 19.0],
        min_clearances_m=[0.0003, 0.0020, 0.0045, 0.0050, 0.0050],
        peak_pan_force_n=1.10,
    )

    summaries = [
        ClusterSummary(
            cluster_id=0,
            label="C0: center floor-slide (cup-up)",
            count=3,
            dominant_start_region="center",
            sliding_fraction=4.0 / 15.0,
            avg_cup_tilt_deg=18.6,
            max_cup_tilt_deg=25.0,
            representative_idx=2,  # Deliberately NOT index 0 so ordering is verified!
        ),
        ClusterSummary(
            cluster_id=1,
            label="C1: corner floor+wall-slide (tilted)",
            count=1,
            dominant_start_region="corner",
            sliding_fraction=2.0 / 5.0,
            avg_cup_tilt_deg=60.4,
            max_cup_tilt_deg=70.0,
            representative_idx=1,
        ),
    ]
    return ManifoldDataset(trajectories=[t0, t1, t2, t3], cluster_summaries=summaries, config=None)


@pytest.fixture(scope="module")
def real_manifold(tmp_path_factory: pytest.TempPathFactory) -> tuple[ManifoldDataset, Path]:
    """Build and persist a small real ManifoldDataset once per module for fast end-to-end tests."""
    cfg = ManifoldSearchConfig(
        n_starts=6,
        n_clusters=2,
        n_waypoints=12,
        seed=11,
        max_penetration_m=0.0005,
        slide_tol_m=0.0015,
        verify_dynamics=False,
    )
    ds = build_manifold(cfg)
    assert len(ds.trajectories) >= 2
    assert len(ds.cluster_summaries) >= 1
    out_dir = tmp_path_factory.mktemp("manifold_explorer_data")
    prefix = out_dir / "spoon_manifold"
    save_manifold(ds, prefix)
    return ds, prefix


@pytest.fixture(scope="module")
def spoon_pan_model() -> mujoco.MjModel:
    xml_str = build_spoon_pan_xml(contact_margin_m=0.0, with_mocap_weld=False)
    return mujoco.MjModel.from_xml_string(xml_str)


# ---------------------------------------------------------------------------
# 1. replay_manifold: select_trajectories
# ---------------------------------------------------------------------------


def test_select_trajectories_by_traj_id_cluster_id_and_all() -> None:
    ds = _make_synthetic_dataset()

    # Select single trajectory by traj_id
    by_traj = select_trajectories(ds, traj_id=1)
    assert len(by_traj) == 1
    assert by_traj[0].traj_id == 1

    # traj_id takes precedence when both cluster_id and traj_id are provided
    precedence = select_trajectories(ds, cluster_id=0, traj_id=1)
    assert len(precedence) == 1
    assert precedence[0].traj_id == 1

    # Select cluster: representative trajectory MUST come first
    by_cluster = select_trajectories(ds, cluster_id=0)
    assert len(by_cluster) == 3
    assert all(r.cluster_id == 0 for r in by_cluster)
    assert by_cluster[0].traj_id == 2  # representative_idx == 2 -> traj_id == 2
    assert {r.traj_id for r in by_cluster} == {0, 2, 3}

    # Select all when neither cluster_id nor traj_id is specified
    all_trajs = select_trajectories(ds)
    assert len(all_trajs) == 4
    assert [r.traj_id for r in all_trajs] == [0, 1, 2, 3]


def test_select_trajectories_raises_on_invalid_ids_or_empty_dataset() -> None:
    ds = _make_synthetic_dataset()

    with pytest.raises(ValueError):
        select_trajectories(ds, traj_id=999)

    with pytest.raises(ValueError):
        select_trajectories(ds, traj_id=-1)

    with pytest.raises(ValueError):
        select_trajectories(ds, cluster_id=99)

    empty_ds = ManifoldDataset(trajectories=[], cluster_summaries=[], config=None)
    with pytest.raises(ValueError):
        select_trajectories(empty_ds)


# ---------------------------------------------------------------------------
# 2. replay_manifold: orient_trajectory
# ---------------------------------------------------------------------------


def test_orient_trajectory_exit_and_reversed_entry_no_mutation() -> None:
    rec = _make_synthetic_trajectory(
        traj_id=7,
        cluster_id=0,
        contact_modes=["floor_slide", "wall_slide", "floor_and_wall_slide", "free", "free"],
        cup_tilt_deg=[10.0, 20.0, 30.0, 40.0, 50.0],
    )
    orig_poses = rec.poses.copy()
    orig_cup = rec.cup_xyz.copy()
    orig_tip = rec.tip_xyz.copy()
    orig_modes = list(rec.contact_modes)
    orig_tilt = rec.cup_tilt_deg.copy()

    fwd = orient_trajectory(rec, reverse=False)
    for key in ("poses", "cup_xyz", "tip_xyz", "contact_modes", "cup_tilt_deg"):
        assert key in fwd
    assert np.allclose(fwd["poses"], orig_poses)
    assert np.allclose(fwd["cup_xyz"], orig_cup)
    assert np.allclose(fwd["tip_xyz"], orig_tip)
    assert list(fwd["contact_modes"]) == orig_modes
    assert np.allclose(fwd["cup_tilt_deg"], orig_tilt)

    rev = orient_trajectory(rec, reverse=True)
    assert np.allclose(rev["poses"], orig_poses[::-1])
    assert np.allclose(rev["cup_xyz"], orig_cup[::-1])
    assert np.allclose(rev["tip_xyz"], orig_tip[::-1])
    assert list(rev["contact_modes"]) == orig_modes[::-1]
    assert np.allclose(rev["cup_tilt_deg"], orig_tilt[::-1])

    # Mutating returned arrays/lists must NOT mutate the source TrajectoryRecord
    rev["poses"][0, 0] += 99.0
    rev["cup_xyz"][0, 0] += 99.0
    rev["contact_modes"][0] = "MUTATED"

    assert np.array_equal(rec.poses, orig_poses)
    assert np.array_equal(rec.cup_xyz, orig_cup)
    assert np.array_equal(rec.tip_xyz, orig_tip)
    assert rec.contact_modes == orig_modes
    assert np.array_equal(rec.cup_tilt_deg, orig_tilt)


# ---------------------------------------------------------------------------
# 3. replay_manifold: interpolate_trajectory_pose
# ---------------------------------------------------------------------------


def test_interpolate_trajectory_pose_endpoints_slerp_and_shortest_arc() -> None:
    p0 = np.concatenate([[0.0, -0.30, 0.05], _quat_axis_angle((0.0, 0.0, 1.0), 0.0)])
    q1 = _quat_axis_angle((0.0, 0.0, 1.0), math.radians(90.0))
    # Negate q1 to verify shortest-arc SLERP invariance to quaternion double cover (q vs -q)
    p1_neg = np.concatenate([[0.10, -0.20, 0.15], -q1])
    poses = np.stack([p0, p1_neg], axis=0)

    start = interpolate_trajectory_pose(poses, 0.0)
    end = interpolate_trajectory_pose(poses, 1.0)
    mid = interpolate_trajectory_pose(poses, 0.5)

    assert start.shape == (7,)
    assert np.allclose(start[:3], p0[:3], atol=1e-7)
    assert _quat_angle_rad(start[3:7], p0[3:7]) < 1e-6

    assert np.allclose(end[:3], p1_neg[:3], atol=1e-7)
    assert _quat_angle_rad(end[3:7], q1) < 1e-6

    assert np.allclose(mid[:3], [0.05, -0.25, 0.10], atol=1e-7)
    assert np.linalg.norm(mid[3:7]) == pytest.approx(1.0, abs=1e-6)
    expected_q_mid = _quat_axis_angle((0.0, 0.0, 1.0), math.radians(45.0))
    assert _quat_angle_rad(mid[3:7], expected_q_mid) < 1e-5

    # Clamping outside [0, 1]
    assert np.allclose(interpolate_trajectory_pose(poses, -0.5)[:3], p0[:3], atol=1e-7)
    assert np.allclose(interpolate_trajectory_pose(poses, 1.5)[:3], p1_neg[:3], atol=1e-7)

    # Single-waypoint trajectory
    single = interpolate_trajectory_pose(poses[:1], 0.42)
    assert np.allclose(single[:3], p0[:3], atol=1e-7)
    assert _quat_angle_rad(single[3:7], p0[3:7]) < 1e-6

    # Multi-segment trajectory (3 waypoints -> 2 segments): u=0.25 is midpoint of seg 0, u=0.75 of seg 1
    p2 = np.concatenate([[0.10, 0.00, 0.25], _quat_axis_angle((0.0, 0.0, 1.0), math.radians(180.0))])
    poses3 = np.stack([p0, p1_neg, p2], axis=0)
    q_quarter = interpolate_trajectory_pose(poses3, 0.25)
    q_three_quarter = interpolate_trajectory_pose(poses3, 0.75)
    assert np.allclose(q_quarter[:3], [0.05, -0.25, 0.10], atol=1e-7)
    assert _quat_angle_rad(q_quarter[3:7], _quat_axis_angle((0.0, 0.0, 1.0), math.radians(45.0))) < 1e-5
    assert np.allclose(q_three_quarter[:3], [0.10, -0.10, 0.20], atol=1e-7)
    assert _quat_angle_rad(q_three_quarter[3:7], _quat_axis_angle((0.0, 0.0, 1.0), math.radians(135.0))) < 1e-5


# ---------------------------------------------------------------------------
# 4. replay_manifold: populate_ribbon_scene
# ---------------------------------------------------------------------------


def test_populate_ribbon_scene_capsules_spheres_colors_and_active_emphasis(
    spoon_pan_model: mujoco.MjModel,
) -> None:
    # 1. Verify each contact mode gets its distinct semantic color
    mode_colors: dict[str, np.ndarray] = {}
    for mode in ("free", "floor_slide", "wall_slide", "floor_and_wall_slide"):
        scn = mujoco.MjvScene(spoon_pan_model, maxgeom=200)
        traj = _make_synthetic_trajectory(
            traj_id=0,
            cluster_id=0,
            contact_modes=[mode, mode],
            cup_tilt_deg=[20.0, 20.0],
            min_clearances_m=[0.001, 0.001],
        )
        added = populate_ribbon_scene(scn, [traj], active_idx=0, reverse=False)
        assert added > 0
        assert scn.ngeom == added

        capsules = [
            scn.geoms[i]
            for i in range(scn.ngeom)
            if int(scn.geoms[i].type) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        ]
        spheres = [
            scn.geoms[i]
            for i in range(scn.ngeom)
            if int(scn.geoms[i].type) == int(mujoco.mjtGeom.mjGEOM_SPHERE)
        ]
        assert len(capsules) >= 1
        assert len(spheres) >= 2  # start & end spheres
        mode_colors[mode] = np.array(capsules[0].rgba[:3], dtype=np.float64)

        # Verify capsule midpoint and sphere centers actually trace cup_xyz
        expected_mid = 0.5 * (traj.cup_xyz[0] + traj.cup_xyz[1])
        assert np.allclose(capsules[0].pos, expected_mid, atol=1e-4)
        sphere_positions = [np.asarray(s.pos, dtype=np.float64) for s in spheres]
        assert any(np.allclose(p, traj.cup_xyz[0], atol=1e-4) for p in sphere_positions)
        assert any(np.allclose(p, traj.cup_xyz[-1], atol=1e-4) for p in sphere_positions)

    # Semantic color sanity checks:
    # free=cyan (B,G > R), floor_slide=amber (R,G > B), wall_slide=coral/orange-red (R > G,B),
    # floor_and_wall_slide=green (G > R,B)
    r, g, b = mode_colors["free"]
    assert b > r and g > r
    r, g, b = mode_colors["floor_slide"]
    assert r > b and g > b
    r, g, b = mode_colors["wall_slide"]
    assert r > g and r > b
    r, g, b = mode_colors["floor_and_wall_slide"]
    assert g > r and g > b

    # All 4 modes are pairwise visually distinct
    mode_list = list(mode_colors.keys())
    for i in range(len(mode_list)):
        for j in range(i + 1, len(mode_list)):
            dist = float(np.linalg.norm(mode_colors[mode_list[i]] - mode_colors[mode_list[j]]))
            assert dist > 0.15, f"Modes {mode_list[i]} and {mode_list[j]} colors too similar"

    # 2. Verify active trajectory is thicker and higher alpha than sibling trajectories,
    #    identified by actual 3D coordinates (cx - 0.02 vs cx + 0.02), and that switching active_idx flips emphasis
    cx = float(PAN_CENTER_XY[0])
    t_left = _make_synthetic_trajectory(
        traj_id=0, cluster_id=0, dx=-0.02, contact_modes=["free", "free", "free"],
        cup_tilt_deg=[20.0, 20.0, 20.0], min_clearances_m=[0.005, 0.005, 0.005],
    )
    t_right = _make_synthetic_trajectory(
        traj_id=1, cluster_id=0, dx=0.02, contact_modes=["free", "free", "free"],
        cup_tilt_deg=[20.0, 20.0, 20.0], min_clearances_m=[0.005, 0.005, 0.005],
    )

    def _split_capsules_by_x(scene: mujoco.MjvScene) -> tuple[list[Any], list[Any]]:
        caps = [
            scene.geoms[i]
            for i in range(scene.ngeom)
            if int(scene.geoms[i].type) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        ]
        left = [g for g in caps if abs(float(g.pos[0]) - (cx - 0.02)) < 1e-3]
        right = [g for g in caps if abs(float(g.pos[0]) - (cx + 0.02)) < 1e-3]
        return left, right

    scn_bundle = mujoco.MjvScene(spoon_pan_model, maxgeom=200)
    added_bundle = populate_ribbon_scene(scn_bundle, [t_left, t_right], active_idx=0, reverse=False)
    assert added_bundle == scn_bundle.ngeom
    left_caps, right_caps = _split_capsules_by_x(scn_bundle)
    assert len(left_caps) == 2 and len(right_caps) == 2
    assert min(float(g.size[0]) for g in left_caps) > max(float(g.size[0]) for g in right_caps)
    assert min(float(g.rgba[3]) for g in left_caps) > max(float(g.rgba[3]) for g in right_caps)

    # Verify capsules trace exact segment midpoints of t_left & t_right
    for traj, caps in ((t_left, left_caps), (t_right, right_caps)):
        expected_mids = [0.5 * (traj.cup_xyz[k] + traj.cup_xyz[k + 1]) for k in range(len(traj.cup_xyz) - 1)]
        cap_positions = [np.asarray(g.pos, dtype=np.float64) for g in caps]
        for mid in expected_mids:
            assert any(np.allclose(p, mid, atol=1e-4) for p in cap_positions)

    # Switching active_idx=1 (with reverse=True) must flip emphasis to t_right
    scn_rev = mujoco.MjvScene(spoon_pan_model, maxgeom=200)
    added_rev = populate_ribbon_scene(scn_rev, [t_left, t_right], active_idx=1, reverse=True)
    assert added_rev == added_bundle
    left_rev, right_rev = _split_capsules_by_x(scn_rev)
    assert len(left_rev) == 2 and len(right_rev) == 2
    assert min(float(g.size[0]) for g in right_rev) > max(float(g.size[0]) for g in left_rev)
    assert min(float(g.rgba[3]) for g in right_rev) > max(float(g.rgba[3]) for g in left_rev)


def test_populate_ribbon_scene_respects_max_geoms_and_scene_capacity(
    spoon_pan_model: mujoco.MjModel,
) -> None:
    ds = _make_synthetic_dataset()

    # Explicit max_geoms cap must partially fill up to the budget (never silently return 0)
    scn = mujoco.MjvScene(spoon_pan_model, maxgeom=300)
    added = populate_ribbon_scene(scn, ds.trajectories, active_idx=0, max_geoms=5)
    assert 0 < added <= 5
    assert scn.ngeom == added

    # max_geoms=0 adds nothing
    scn_zero = mujoco.MjvScene(spoon_pan_model, maxgeom=100)
    assert populate_ribbon_scene(scn_zero, ds.trajectories, active_idx=0, max_geoms=0) == 0
    assert scn_zero.ngeom == 0

    # Tiny MjvScene.maxgeom cap must partially fill and NEVER overflow
    scn_tiny = mujoco.MjvScene(spoon_pan_model, maxgeom=7)
    added_tiny = populate_ribbon_scene(scn_tiny, ds.trajectories, active_idx=0)
    assert 0 < added_tiny <= 7
    assert scn_tiny.ngeom == added_tiny
    assert scn_tiny.ngeom <= 7

    # Pre-populated scene (e.g., pan + spoon geoms already in renderer.scene) must fill available slots without overflow
    data = mujoco.MjData(spoon_pan_model)
    mujoco.mj_forward(spoon_pan_model, data)
    scn_probe = mujoco.MjvScene(spoon_pan_model, maxgeom=500)
    mujoco.mjv_updateScene(
        spoon_pan_model,
        data,
        mujoco.MjvOption(),
        None,
        mujoco.MjvCamera(),
        mujoco.mjtCatBit.mjCAT_ALL,
        scn_probe,
    )
    n_existing = int(scn_probe.ngeom)
    assert n_existing > 0
    scn_tight = mujoco.MjvScene(spoon_pan_model, maxgeom=n_existing + 4)
    mujoco.mjv_updateScene(
        spoon_pan_model,
        data,
        mujoco.MjvOption(),
        None,
        mujoco.MjvCamera(),
        mujoco.mjtCatBit.mjCAT_ALL,
        scn_tight,
    )
    added_tight = populate_ribbon_scene(scn_tight, ds.trajectories, active_idx=0)
    assert 0 < added_tight <= 4
    assert scn_tight.ngeom == n_existing + added_tight
    assert scn_tight.ngeom <= scn_tight.maxgeom


# ---------------------------------------------------------------------------
# 5. replay_manifold: render_replay_preview & run_mujoco_replay
# ---------------------------------------------------------------------------


def test_render_replay_preview_writes_valid_png_forward_and_reverse(
    real_manifold: tuple[ManifoldDataset, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, _ = real_manifold
    w, h = 320, 240
    out_fwd = tmp_path / "preview_exit.png"
    out_rev = tmp_path / "preview_entry.png"

    # Spy on populate_ribbon_scene without mocking it out to prove ribbons are added to renderer.scene
    ribbon_calls: list[tuple[int, int, int]] = []
    real_populate = replay_mod.populate_ribbon_scene

    def spy_populate(scn: mujoco.MjvScene, *args: Any, **kwargs: Any) -> int:
        before = int(scn.ngeom)
        added = real_populate(scn, *args, **kwargs)
        ribbon_calls.append((before, added, int(scn.ngeom)))
        return added

    monkeypatch.setattr(replay_mod, "populate_ribbon_scene", spy_populate)

    ret_fwd = render_replay_preview(
        ds,
        out_png=out_fwd,
        cluster_id=ds.cluster_summaries[0].cluster_id,
        reverse=False,
        progress=0.10,
        width=w,
        height=h,
    )
    ret_rev = render_replay_preview(
        ds,
        out_png=out_rev,
        cluster_id=ds.cluster_summaries[0].cluster_id,
        reverse=True,
        progress=0.10,
        width=w,
        height=h,
    )

    assert len(ribbon_calls) == 2
    for before, added, after in ribbon_calls:
        assert added > 0
        assert after == before + added

    assert ret_fwd == out_fwd
    assert ret_rev == out_rev
    assert out_fwd.is_file() and out_fwd.stat().st_size > 1000
    assert out_rev.is_file() and out_rev.stat().st_size > 1000

    with Image.open(out_fwd) as img_fwd, Image.open(out_rev) as img_rev:
        assert img_fwd.format == "PNG"
        assert img_rev.format == "PNG"
        assert img_fwd.size == (w, h)
        assert img_rev.size == (w, h)
        arr_fwd = np.asarray(img_fwd.convert("RGB"), dtype=np.float32)
        arr_rev = np.asarray(img_rev.convert("RGB"), dtype=np.float32)

    assert float(np.std(arr_fwd)) > 5.0
    assert float(np.std(arr_rev)) > 5.0
    # At progress=0.10, exit (near pan interior) vs reversed entry (high above pan) must differ visually
    assert float(np.mean(np.abs(arr_fwd - arr_rev))) > 0.5


def test_run_mujoco_replay_populates_user_scn_and_animates_spoon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = _make_synthetic_dataset()
    cluster0_trajs = [t for t in ds.trajectories if t.cluster_id == 0]
    cluster0_cup_pts = np.concatenate([t.cup_xyz for t in cluster0_trajs], axis=0)
    captured: dict[str, Any] = {"qpos_history": [], "sync_calls": 0}

    class _FakePassiveViewer:
        def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
            self._model = model
            self._data = data
            self.cam = mujoco.MjvCamera()
            self.user_scn = mujoco.MjvScene(model, maxgeom=500)
            self._ticks = 0

        def __enter__(self) -> _FakePassiveViewer:
            captured["model"] = self._model
            captured["data"] = self._data
            captured["viewer"] = self
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def is_running(self) -> bool:
            self._ticks += 1
            return self._ticks <= 6

        def lock(self) -> Any:
            return threading.Lock()

        def sync(self) -> None:
            captured["sync_calls"] += 1
            captured["qpos_history"].append(self._data.qpos[:7].copy())
            time.sleep(0.015)

    import mujoco.viewer

    monkeypatch.setattr(
        mujoco.viewer,
        "launch_passive",
        lambda m, d, **kwargs: _FakePassiveViewer(m, d),
    )

    run_mujoco_replay(ds, cluster_id=0, reverse=False, speed=2.0, cycle_duration_s=0.15)

    assert captured["model"].nq == 7
    assert captured["model"].nmocap == 0
    assert captured["sync_calls"] >= 3
    assert captured["viewer"].user_scn.ngeom > 0

    # Camera must be configured looking at the hotel pan
    cam = captured["viewer"].cam
    assert float(cam.distance) > 0.0
    assert float(np.linalg.norm(np.asarray(cam.lookat[:2]) - np.asarray(PAN_CENTER_XY))) < 0.15

    # Every synced spoon pose must be a valid unit quaternion tracking cluster 0's trajectories (not stuck at origin)
    history = captured["qpos_history"]
    for qpos in history:
        assert np.linalg.norm(qpos[3:7]) == pytest.approx(1.0, abs=1e-5)
        cup_pos = spoon_pose_to_cup_xyz(qpos)
        min_dist_to_cluster = float(np.min(np.linalg.norm(cluster0_cup_pts - cup_pos, axis=1)))
        assert min_dist_to_cluster < 0.04, f"Spoon cup {cup_pos} not tracking cluster 0 trajectories"

    # Spoon must actually advance along the trajectory across ticks
    max_displacement = max(
        float(np.linalg.norm(p[:3] - history[0][:3])) for p in history[1:]
    )
    assert max_displacement > 1e-4, "Spoon qpos did not animate across replay ticks"


# ---------------------------------------------------------------------------
# 6. explore_manifold: build_explorer_payload
# ---------------------------------------------------------------------------


def test_build_explorer_payload_schema_roundtrip_and_values() -> None:
    ds = _make_synthetic_dataset()
    prefix = Path("/tmp/test_spoon_manifold")
    payload = build_explorer_payload(ds, prefix)

    # Strictly JSON-serializable round-trip
    raw_json = json.dumps(payload)
    roundtripped = json.loads(raw_json)
    assert isinstance(roundtripped, dict)

    assert isinstance(roundtripped["manifold_prefix"], str)
    assert "test_spoon_manifold" in roundtripped["manifold_prefix"]

    # Pan geometry matches simplified.scene constants
    pan = roundtripped["pan"]
    assert np.allclose(pan["center_xy"], PAN_CENTER_XY, atol=1e-7)
    assert pan["outer_x_m"] == pytest.approx(PAN_OUTER_X_M, abs=1e-7)
    assert pan["outer_y_m"] == pytest.approx(PAN_OUTER_Y_M, abs=1e-7)
    assert pan["height_m"] == pytest.approx(PAN_HEIGHT_M, abs=1e-7)
    assert pan["wall_m"] == pytest.approx(PAN_WALL_M, abs=1e-7)
    assert pan["floor_z_m"] == pytest.approx(PAN_FLOOR_Z_M, abs=1e-7)
    assert np.allclose(pan["inner_bounds_xy"], PAN_INNER_BOUNDS_XY, atol=1e-7)

    # Clusters carry summary metadata + assigned hex color
    clusters = roundtripped["clusters"]
    assert len(clusters) == len(ds.cluster_summaries)
    hex_re = re.compile(r"^#[0-9a-fA-F]{6}$")
    for c_dict, c_orig in zip(clusters, ds.cluster_summaries):
        assert c_dict["cluster_id"] == c_orig.cluster_id
        assert c_dict["label"] == c_orig.label
        assert c_dict["count"] == c_orig.count
        assert c_dict["dominant_start_region"] == c_orig.dominant_start_region
        assert c_dict["sliding_fraction"] == pytest.approx(c_orig.sliding_fraction, abs=1e-5)
        assert c_dict["avg_cup_tilt_deg"] == pytest.approx(c_orig.avg_cup_tilt_deg, abs=1e-5)
        assert c_dict["max_cup_tilt_deg"] == pytest.approx(c_orig.max_cup_tilt_deg, abs=1e-5)
        assert c_dict["representative_idx"] == c_orig.representative_idx
        assert hex_re.match(str(c_dict["color"]))
    assert len({str(c["color"]).lower() for c in clusters}) == len(clusters)

    # Trajectories carry all required fields and accurate per-trajectory metrics
    trajs = roundtripped["trajectories"]
    assert len(trajs) == len(ds.trajectories)
    required_traj_keys = {
        "traj_id",
        "cluster_id",
        "start_region",
        "cup_xyz",
        "tip_xyz",
        "poses",
        "contact_modes",
        "min_clearances_m",
        "cup_tilt_deg",
        "peak_pan_force_n",
        "sliding_fraction",
        "max_cup_tilt_deg",
        "min_clearance_m",
    }
    for t_dict, t_orig in zip(trajs, ds.trajectories):
        assert required_traj_keys.issubset(t_dict.keys())
        assert t_dict["traj_id"] == t_orig.traj_id
        assert t_dict["cluster_id"] == t_orig.cluster_id
        assert t_dict["start_region"] == t_orig.start_region
        assert len(t_dict["poses"]) == len(t_orig.poses)
        assert len(t_dict["poses"][0]) == 7
        assert len(t_dict["cup_xyz"]) == len(t_orig.cup_xyz)
        assert len(t_dict["tip_xyz"]) == len(t_orig.tip_xyz)
        assert t_dict["contact_modes"] == t_orig.contact_modes
        expected_slide_frac = sum(1 for m in t_orig.contact_modes if m != "free") / len(t_orig.contact_modes)
        assert t_dict["sliding_fraction"] == pytest.approx(expected_slide_frac, abs=1e-5)
        assert t_dict["max_cup_tilt_deg"] == pytest.approx(float(np.max(t_orig.cup_tilt_deg)), abs=1e-5)
        assert t_dict["min_clearance_m"] == pytest.approx(float(np.min(t_orig.min_clearances_m)), abs=1e-6)
        if t_orig.peak_pan_force_n is None:
            assert t_dict["peak_pan_force_n"] is None
        else:
            assert t_dict["peak_pan_force_n"] == pytest.approx(t_orig.peak_pan_force_n, abs=1e-5)

    # Launch command templates present
    assert "launch_commands" in roundtripped
    assert "simplified.replay_manifold" in json.dumps(roundtripped["launch_commands"])


# ---------------------------------------------------------------------------
# 7. explore_manifold: build_launch_command
# ---------------------------------------------------------------------------


def test_build_launch_command_safe_argv_and_mjpython_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "spoon_manifold"

    # Default resolves simulation/.venv/bin/mjpython when present
    cmd_default = build_launch_command(prefix, cluster_id=0, reverse=False)
    assert isinstance(cmd_default, list)
    assert all(isinstance(arg, str) for arg in cmd_default)
    expected_mjpython = SIM_ROOT / ".venv" / "bin" / "mjpython"
    if expected_mjpython.exists():
        assert Path(cmd_default[0]).resolve() == expected_mjpython.resolve()
    assert cmd_default[1:3] == ["-m", "simplified.replay_manifold"]
    assert "--manifold" in cmd_default
    assert cmd_default[cmd_default.index("--manifold") + 1] == str(prefix.resolve())
    assert "--cluster" in cmd_default
    assert cmd_default[cmd_default.index("--cluster") + 1] == "0"
    assert "--traj" not in cmd_default
    assert "--reverse" not in cmd_default

    # Explicit python_exe, traj_id, and reverse=True
    cmd_rev = build_launch_command(
        prefix,
        cluster_id=None,
        traj_id=3,
        reverse=True,
        python_exe="/usr/bin/python3",
    )
    assert cmd_rev[0] == "/usr/bin/python3"
    assert "--cluster" not in cmd_rev
    assert "--traj" in cmd_rev
    assert cmd_rev[cmd_rev.index("--traj") + 1] == "3"
    assert "--reverse" in cmd_rev

    # Fallback to sys.executable when mjpython is absent
    real_exists = Path.exists
    real_is_file = Path.is_file
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self, *a, **kw: False if self.name == "mjpython" else real_exists(self, *a, **kw),
    )
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda self, *a, **kw: False if self.name == "mjpython" else real_is_file(self, *a, **kw),
    )
    cmd_fallback = build_launch_command(prefix, cluster_id=0, reverse=False)
    assert Path(cmd_fallback[0]).resolve() == Path(sys.executable).resolve()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cluster_id": "1; rm -rf /"},
        {"cluster_id": "0"},
        {"cluster_id": True},
        {"cluster_id": False},
        {"cluster_id": -1},
        {"cluster_id": 1.5},
        {"traj_id": "2 && whoami"},
        {"traj_id": True},
        {"traj_id": False},
        {"traj_id": -5},
        {"traj_id": 2.0},
        {"reverse": "true"},
        {"reverse": 1},
    ],
)
def test_build_launch_command_rejects_invalid_or_malicious_inputs(
    tmp_path: Path,
    kwargs: dict[str, Any],
) -> None:
    prefix = tmp_path / "spoon_manifold"
    with pytest.raises((ValueError, TypeError)):
        build_launch_command(prefix, **kwargs)


# ---------------------------------------------------------------------------
# 8. explore_manifold: render_explorer_html
# ---------------------------------------------------------------------------


def test_render_explorer_html_self_contained_controls_and_xss_safe() -> None:
    ds = _make_synthetic_dataset()
    payload = build_explorer_payload(ds, "/tmp/safe_prefix")

    # Inject a classic </script> breakout attempt into embedded data
    evil_payload = copy.deepcopy(payload)
    evil_payload["manifold_prefix"] = "/tmp/p</script><script>alert('xss')</script>"
    evil_payload["clusters"][0]["label"] = "C0 </script><script>alert(1)</script>"

    html = render_explorer_html(evil_payload, live_server=True)
    assert "<!doctype html>" in html.lower()
    assert "<canvas" in html.lower()

    # Zero external CDN dependencies (offline-capable)
    lower_html = html.lower()
    assert not re.search(r"<script[^>]+src=['\"]https?://", lower_html)
    assert not re.search(r"<link[^>]+href=['\"]https?://", lower_html)

    # No unescaped </script> breakout from embedded JSON, AND verify the injected payload is actually embedded safely
    assert "</script><script>" not in lower_html
    assert ("<\\/script>" in lower_html) or ("\\u003c/script" in lower_html)
    assert "/tmp/p" in html
    assert html.lower().count("<script") == html.lower().count("</script>")

    # Interactive controls & live-server launch endpoint present
    assert "/api/launch" in html
    assert "Open in MuJoCo" in html
    assert "Open Entry" in html
    assert re.search(r"type=['\"]range['\"]", lower_html) is not None
    assert "sliding" in lower_html and "free" in lower_html
    assert "contact" in lower_html and "cluster" in lower_html
    assert "pan" in lower_html
    assert "tilt" in lower_html
    assert "reverse" in lower_html or "entry" in lower_html

    # live_server=True vs live_server=False must reflect mode in generated HTML
    live_html = render_explorer_html(payload, live_server=True)
    static_html = render_explorer_html(payload, live_server=False)
    assert "<!doctype html>" in static_html.lower()
    assert "<canvas" in static_html.lower()
    assert live_html != static_html


# ---------------------------------------------------------------------------
# 9. explore_manifold: Live ThreadingHTTPServer End-to-End
# ---------------------------------------------------------------------------


def _http_request(
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), {k.lower(): v for k, v in err.headers.items()}, err.read()


def test_explorer_http_server_routes_launch_validation_and_shutdown(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset()
    prefix = tmp_path / "server_manifold"
    launched: list[tuple[list[str], dict[str, str]]] = []

    def fake_launcher(argv: list[str], env: dict[str, str]) -> Any:
        launched.append((list(argv), dict(env)))
        return SimpleNamespace(pid=42424)

    server = create_explorer_server(
        ds,
        manifold_prefix=prefix,
        host="127.0.0.1",
        port=0,
        launcher=fake_launcher,
    )
    assert isinstance(server, http.server.ThreadingHTTPServer)
    host, port = server.server_address[:2]
    assert host == "127.0.0.1"
    assert port > 0

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://{host}:{port}"

    try:
        # GET / and GET /index.html
        for route in ("/", "/index.html"):
            status, hdrs, body = _http_request(f"{base}{route}")
            assert status == 200
            assert "text/html" in hdrs.get("content-type", "")
            assert b"<!doctype html>" in body.lower()

        # GET /api/data
        status, hdrs, body = _http_request(f"{base}/api/data")
        assert status == 200
        assert "application/json" in hdrs.get("content-type", "")
        data_json = json.loads(body.decode("utf-8"))
        assert len(data_json["clusters"]) == len(ds.cluster_summaries)
        assert len(data_json["trajectories"]) == len(ds.trajectories)

        # Valid POST /api/launch by cluster_id
        status, hdrs, body = _http_request(
            f"{base}/api/launch",
            method="POST",
            body=json.dumps({"cluster_id": 0, "reverse": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        assert "application/json" in hdrs.get("content-type", "")
        resp_json = json.loads(body.decode("utf-8"))
        assert resp_json["ok"] is True
        assert resp_json["pid"] == 42424
        assert len(launched) == 1
        argv, env = launched[0]
        expected_argv = build_launch_command(prefix, cluster_id=0, traj_id=None, reverse=False)
        assert argv == expected_argv
        assert resp_json["cmd"] == expected_argv
        assert str(SIM_ROOT) in env.get("PYTHONPATH", "")

        # Valid POST /api/launch by traj_id with reverse=True
        status, _, body = _http_request(
            f"{base}/api/launch",
            method="POST",
            body=json.dumps({"traj_id": 2, "reverse": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        resp_rev = json.loads(body.decode("utf-8"))
        assert resp_rev["ok"] is True
        assert len(launched) == 2
        assert launched[1][0] == build_launch_command(prefix, cluster_id=None, traj_id=2, reverse=True)

        # Malformed JSON & non-object JSON bodies -> 400 (never 500)
        calls_before = len(launched)
        for raw_bad_body in (b"{not valid json", b"[]", b"null", b"123", b'"hello"'):
            status, _, body = _http_request(
                f"{base}/api/launch",
                method="POST",
                body=raw_bad_body,
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, f"Expected 400 for body {raw_bad_body!r}, got {status}"
            assert isinstance(json.loads(body.decode("utf-8")), dict)
            assert len(launched) == calls_before

        # Invalid/malicious field types -> 400
        for bad_payload in (
            {"cluster_id": "0; rm -rf /"},
            {"cluster_id": True},
            {"cluster_id": -1},
            {"traj_id": "bad"},
            {"traj_id": False},
            {"cluster_id": 0, "reverse": "yes"},
        ):
            status, _, _ = _http_request(
                f"{base}/api/launch",
                method="POST",
                body=json.dumps(bad_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, f"Expected 400 for {bad_payload}, got {status}"
            assert len(launched) == calls_before

        # Nonexistent cluster_id / traj_id -> 404
        for missing_payload in ({"cluster_id": 9999}, {"traj_id": 9999}):
            status, _, body = _http_request(
                f"{base}/api/launch",
                method="POST",
                body=json.dumps(missing_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert status == 404, f"Expected 404 for {missing_payload}, got {status}"
            assert isinstance(json.loads(body.decode("utf-8")), dict)
            assert len(launched) == calls_before

        # Oversized body (> 4096 bytes) -> 400 or 413
        status, _, _ = _http_request(
            f"{base}/api/launch",
            method="POST",
            body=b" " * 8192,
            headers={"Content-Type": "application/json"},
        )
        assert status in (400, 413)
        assert len(launched) == calls_before

        # Unknown routes -> 404
        status_get_404, _, _ = _http_request(f"{base}/does-not-exist")
        assert status_get_404 == 404
        status_post_404, _, _ = _http_request(f"{base}/api/unknown", method="POST", body=b"{}")
        assert status_post_404 == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        assert not thread.is_alive()


# ---------------------------------------------------------------------------
# 10. CLI Entrypoints (replay_manifold --headless-png & explore_manifold --export-html)
# ---------------------------------------------------------------------------


def test_replay_manifold_cli_headless_png(
    real_manifold: tuple[ManifoldDataset, Path],
    tmp_path: Path,
) -> None:
    ds, prefix = real_manifold
    out_png = tmp_path / "cli_replay_preview.png"
    out_traj_png = tmp_path / "cli_replay_traj.png"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SIM_ROOT)

    # Verify all required CLI flags are exposed in --help
    help_proc = subprocess.run(
        [sys.executable, "-m", "simplified.replay_manifold", "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in ("--manifold", "--cluster", "--traj", "--reverse", "--speed", "--headless-png"):
        assert flag in help_proc.stdout

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "simplified.replay_manifold",
            "--manifold",
            str(prefix),
            "--cluster",
            str(ds.cluster_summaries[0].cluster_id),
            "--reverse",
            "--speed",
            "1.5",
            "--headless-png",
            str(out_png),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"replay_manifold CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert out_png.is_file() and out_png.stat().st_size > 1000
    with Image.open(out_png) as img:
        assert img.format == "PNG"
        assert img.size[0] >= 100 and img.size[1] >= 100

    # Also verify --traj selection via CLI
    proc_traj = subprocess.run(
        [
            sys.executable,
            "-m",
            "simplified.replay_manifold",
            "--manifold",
            str(prefix),
            "--traj",
            str(ds.trajectories[0].traj_id),
            "--headless-png",
            str(out_traj_png),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_traj.returncode == 0, (
        f"replay_manifold --traj CLI failed (rc={proc_traj.returncode}):\n"
        f"STDOUT:\n{proc_traj.stdout}\nSTDERR:\n{proc_traj.stderr}"
    )
    assert out_traj_png.is_file() and out_traj_png.stat().st_size > 1000


def test_explore_manifold_cli_export_html(
    real_manifold: tuple[ManifoldDataset, Path],
    tmp_path: Path,
) -> None:
    ds, prefix = real_manifold
    out_html = tmp_path / "exported_explorer.html"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SIM_ROOT)

    # Verify all required CLI flags are exposed in --help
    help_proc = subprocess.run(
        [sys.executable, "-m", "simplified.explore_manifold", "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in ("--manifold", "--port", "--host", "--no-open", "--export-html"):
        assert flag in help_proc.stdout

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "simplified.explore_manifold",
            "--manifold",
            str(prefix),
            "--export-html",
            str(out_html),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, (
        f"explore_manifold CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert out_html.is_file() and out_html.stat().st_size > 2000
    html_text = out_html.read_text(encoding="utf-8")
    assert "<!doctype html>" in html_text.lower()
    assert ds.cluster_summaries[0].label in html_text
