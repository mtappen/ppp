"""Native MuJoCo 3D trajectory-bundle replay viewer and headless PNG preview.

Implements Tier A Step 3.2 (MuJoCo replay side):
  - Loads a persisted `ManifoldDataset` via `simplified.manifold_search.load_manifold`.
  - Builds the food-free 6-DOF spoon-in-pan scene (`build_spoon_pan_xml`).
  - Overlays color-coded 3D trajectory ribbons (`mjGEOM_CAPSULE` segments + start/end
    `mjGEOM_SPHERE` markers) colored by contact mode (`free`, `floor_slide`, `wall_slide`,
    `floor_and_wall_slide`) with visual emphasis on the active trajectory.
  - Supports both exit order (`reverse=False`, pan -> air) and reversed entry order
    (`reverse=True`, air -> pan) via smooth linear + shortest-arc quaternion SLERP.
  - Provides both headless offscreen PNG preview (`render_replay_preview`) and live
    interactive MuJoCo replay (`run_mujoco_replay`).

Usage (from repo root):
  PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.replay_manifold \\
    --manifold simulation/runs/spoon_manifold --cluster 0

  PYTHONPATH=simulation simulation/.venv/bin/python -m simplified.replay_manifold \\
    --manifold simulation/runs/spoon_manifold --cluster 0 --headless-png out.png
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np
from PIL import Image

from simplified.manifold_search import (
    ManifoldDataset,
    TrajectoryRecord,
    _interpolate_pose7,
    _normalize_pose7,
    build_spoon_pan_xml,
    load_manifold,
)
from simplified.scene import PAN_CENTER_XY

CONTACT_MODE_RGB: dict[str, tuple[float, float, float]] = {
    "free": (0.15, 0.85, 0.95),                 # cyan
    "floor_slide": (0.96, 0.72, 0.14),          # amber
    "wall_slide": (0.96, 0.34, 0.24),           # coral / orange-red
    "floor_and_wall_slide": (0.22, 0.86, 0.42), # green
}
_DEFAULT_MODE_RGB: tuple[float, float, float] = (0.85, 0.30, 0.75)

_ACTIVE_CAPSULE_RADIUS_M: float = 0.0028
_SIBLING_CAPSULE_RADIUS_M: float = 0.0014
_ACTIVE_SPHERE_RADIUS_M: float = 0.0050
_SIBLING_SPHERE_RADIUS_M: float = 0.0028
_ACTIVE_ALPHA: float = 0.95
_SIBLING_ALPHA: float = 0.38

_IDENTITY_MAT9: np.ndarray = np.eye(3, dtype=np.float64).reshape(9)
_ZERO_VEC3: np.ndarray = np.zeros(3, dtype=np.float64)


def select_trajectories(
    dataset: ManifoldDataset,
    cluster_id: int | None = None,
    traj_id: int | None = None,
) -> list[TrajectoryRecord]:
    """Select trajectories by `traj_id`, `cluster_id` (representative first), or all."""
    if traj_id is not None:
        for rec in dataset.trajectories:
            if rec.traj_id == traj_id:
                return [rec]
        raise ValueError(f"Trajectory traj_id={traj_id} not found in manifold dataset.")

    if cluster_id is not None:
        members = [rec for rec in dataset.trajectories if rec.cluster_id == cluster_id]
        if not members:
            raise ValueError(f"Cluster cluster_id={cluster_id} has no trajectories in manifold dataset.")

        rep_rec: TrajectoryRecord | None = None
        for summary in dataset.cluster_summaries:
            if summary.cluster_id == cluster_id:
                rep_idx = summary.representative_idx
                if 0 <= rep_idx < len(dataset.trajectories):
                    candidate = dataset.trajectories[rep_idx]
                    if candidate.cluster_id == cluster_id:
                        rep_rec = candidate
                if rep_rec is None:
                    for m in members:
                        if m.traj_id == rep_idx:
                            rep_rec = m
                            break
                break

        if rep_rec is not None:
            ordered = [rep_rec] + [m for m in members if m is not rep_rec]
            return ordered
        return members

    if not dataset.trajectories:
        raise ValueError("Manifold dataset contains no trajectories.")
    return list(dataset.trajectories)


def orient_trajectory(rec: TrajectoryRecord, reverse: bool = False) -> dict[str, Any]:
    """Return trajectory arrays/lists in exit order (`reverse=False`) or entry order (`reverse=True`).

    Always returns fresh copies so mutating the returned dict never mutates `rec`.
    """
    if reverse:
        return {
            "poses": np.array(rec.poses[::-1], dtype=np.float64, copy=True),
            "cup_xyz": np.array(rec.cup_xyz[::-1], dtype=np.float64, copy=True),
            "tip_xyz": np.array(rec.tip_xyz[::-1], dtype=np.float64, copy=True),
            "contact_modes": list(reversed(rec.contact_modes)),
            "cup_tilt_deg": np.array(rec.cup_tilt_deg[::-1], dtype=np.float64, copy=True),
        }
    return {
        "poses": np.array(rec.poses, dtype=np.float64, copy=True),
        "cup_xyz": np.array(rec.cup_xyz, dtype=np.float64, copy=True),
        "tip_xyz": np.array(rec.tip_xyz, dtype=np.float64, copy=True),
        "contact_modes": list(rec.contact_modes),
        "cup_tilt_deg": np.array(rec.cup_tilt_deg, dtype=np.float64, copy=True),
    }


def interpolate_trajectory_pose(poses: np.ndarray, u: float) -> np.ndarray:
    """Smoothly interpolate `pose7` at normalized progress `u in [0, 1]` using linear + shortest-arc SLERP."""
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != 7:
        raise ValueError(f"Expected poses array of shape (N, 7) with N >= 1, got {arr.shape}.")
    if arr.shape[0] == 1:
        return _normalize_pose7(arr[0])

    u_clamped = float(np.clip(u, 0.0, 1.0))
    n_seg = arr.shape[0] - 1
    scaled = u_clamped * n_seg
    idx = min(int(math.floor(scaled)), n_seg - 1)
    local_t = scaled - idx
    return _interpolate_pose7(arr[idx], arr[idx + 1], local_t)


def populate_ribbon_scene(
    scn: mujoco.MjvScene,
    trajs: Sequence[TrajectoryRecord],
    active_idx: int = 0,
    reverse: bool = False,
    max_geoms: int | None = None,
) -> int:
    """Add 3D contact-colored trajectory ribbons and start/end spheres into `scn`.

    Safely caps additions to `min(scn.maxgeom - scn.ngeom, max_geoms)` so `scn.geoms`
    never overflows. Returns the number of geoms added.
    """
    available = max(0, int(scn.maxgeom) - int(scn.ngeom))
    if max_geoms is not None:
        budget = min(available, max(0, int(max_geoms)))
    else:
        budget = available

    if budget <= 0 or not trajs:
        return 0

    # Render active trajectory first so tight budgets always preserve the highlighted path.
    n_trajs = len(trajs)
    order: list[int] = []
    if 0 <= active_idx < n_trajs:
        order.append(active_idx)
    order.extend(i for i in range(n_trajs) if i != active_idx)

    added = 0

    def _add_capsule(p0: np.ndarray, p1: np.ndarray, radius: float, rgba: np.ndarray) -> bool:
        nonlocal added
        if added >= budget or int(scn.ngeom) >= int(scn.maxgeom):
            return False
        if float(np.linalg.norm(p1 - p0)) < 1e-8:
            return True
        geom = scn.geoms[int(scn.ngeom)]
        mujoco.mjv_initGeom(
            geom,
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            _ZERO_VEC3,
            _ZERO_VEC3,
            _IDENTITY_MAT9,
            rgba,
        )
        mujoco.mjv_connector(
            geom,
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            float(radius),
            np.asarray(p0, dtype=np.float64),
            np.asarray(p1, dtype=np.float64),
        )
        scn.ngeom += 1
        added += 1
        return True

    def _add_sphere(pos: np.ndarray, radius: float, rgba: np.ndarray) -> bool:
        nonlocal added
        if added >= budget or int(scn.ngeom) >= int(scn.maxgeom):
            return False
        geom = scn.geoms[int(scn.ngeom)]
        mujoco.mjv_initGeom(
            geom,
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            np.array([float(radius), 0.0, 0.0], dtype=np.float64),
            np.asarray(pos, dtype=np.float64),
            _IDENTITY_MAT9,
            rgba,
        )
        scn.ngeom += 1
        added += 1
        return True

    for idx in order:
        if added >= budget or int(scn.ngeom) >= int(scn.maxgeom):
            break

        is_active = idx == active_idx
        oriented = orient_trajectory(trajs[idx], reverse=reverse)
        cup_xyz: np.ndarray = oriented["cup_xyz"]
        modes: list[str] = oriented["contact_modes"]
        n_pts = int(cup_xyz.shape[0])
        if n_pts == 0:
            continue

        cap_radius = _ACTIVE_CAPSULE_RADIUS_M if is_active else _SIBLING_CAPSULE_RADIUS_M
        sph_radius = _ACTIVE_SPHERE_RADIUS_M if is_active else _SIBLING_SPHERE_RADIUS_M
        alpha = _ACTIVE_ALPHA if is_active else _SIBLING_ALPHA

        for k in range(n_pts - 1):
            mode = modes[k] if k < len(modes) else "free"
            rgb = CONTACT_MODE_RGB.get(mode, _DEFAULT_MODE_RGB)
            rgba = np.array([rgb[0], rgb[1], rgb[2], alpha], dtype=np.float32)
            if not _add_capsule(cup_xyz[k], cup_xyz[k + 1], cap_radius, rgba):
                return added

        # Start marker (emerald accent) & end marker (cool blue/white accent)
        start_rgba = np.array([0.20, 0.95, 0.45, alpha], dtype=np.float32)
        end_rgba = np.array([0.82, 0.92, 1.00, alpha], dtype=np.float32)
        if not _add_sphere(cup_xyz[0], sph_radius, start_rgba):
            return added
        if n_pts > 1:
            if not _add_sphere(cup_xyz[-1], sph_radius, end_rgba):
                return added

    return added


def render_replay_preview(
    dataset: ManifoldDataset,
    out_png: Path | str,
    cluster_id: int | None = None,
    traj_id: int | None = None,
    reverse: bool = False,
    progress: float = 0.35,
    width: int = 800,
    height: int = 600,
) -> Path:
    """Render a headless offscreen MuJoCo preview PNG with spoon pose and 3D trajectory ribbons."""
    trajs = select_trajectories(dataset, cluster_id=cluster_id, traj_id=traj_id)
    xml_str = build_spoon_pan_xml(contact_margin_m=0.0, with_mocap_weld=False)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)

    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))

    oriented_active = orient_trajectory(trajs[0], reverse=reverse)
    pose7 = interpolate_trajectory_pose(oriented_active["poses"], progress)
    data.qpos[:7] = pose7
    mujoco.mj_forward(model, data)

    with mujoco.Renderer(model, height=int(height), width=int(width)) as renderer:
        renderer.update_scene(data, camera="cam_iso")
        populate_ribbon_scene(renderer.scene, trajs, active_idx=0, reverse=reverse)
        rgb = renderer.render()

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path, format="PNG")
    return out_path


def run_mujoco_replay(
    dataset: ManifoldDataset,
    cluster_id: int | None = None,
    traj_id: int | None = None,
    reverse: bool = False,
    speed: float = 1.0,
    cycle_duration_s: float = 2.8,
) -> None:
    """Launch native interactive MuJoCo viewer with 3D trajectory ribbons and live spoon animation."""
    import mujoco.viewer

    trajs = select_trajectories(dataset, cluster_id=cluster_id, traj_id=traj_id)
    oriented_list = [orient_trajectory(t, reverse=reverse) for t in trajs]

    xml_str = build_spoon_pan_xml(contact_margin_m=0.0, with_mocap_weld=False)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)

    data.qpos[:7] = interpolate_trajectory_pose(oriented_list[0]["poses"], 0.0)
    mujoco.mj_forward(model, data)

    eff_cycle_s = max(0.05, float(cycle_duration_s) / max(float(speed), 1e-3))

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.azimuth = 128.0
        viewer.cam.elevation = -28.0
        viewer.cam.distance = 0.45
        viewer.cam.lookat[:] = [float(PAN_CENTER_XY[0]), float(PAN_CENTER_XY[1]), 0.06]

        current_active_idx = -1
        t_start = time.perf_counter()

        while viewer.is_running():
            t_frame = time.perf_counter()
            elapsed = t_frame - t_start
            cycle_pos = elapsed / eff_cycle_s
            active_idx = int(cycle_pos) % len(trajs)
            u = cycle_pos - math.floor(cycle_pos)

            with viewer.lock():
                if active_idx != current_active_idx:
                    viewer.user_scn.ngeom = 0
                    populate_ribbon_scene(
                        viewer.user_scn,
                        trajs,
                        active_idx=active_idx,
                        reverse=reverse,
                    )
                    current_active_idx = active_idx

                data.qpos[:7] = interpolate_trajectory_pose(oriented_list[active_idx]["poses"], u)
                mujoco.mj_forward(model, data)

            viewer.sync()
            sleep_s = (1.0 / 60.0) - (time.perf_counter() - t_frame)
            if sleep_s > 0.0:
                time.sleep(sleep_s)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay 6-DOF spoon-in-pan manifold trajectories in MuJoCo (live viewer or headless PNG).",
    )
    parser.add_argument(
        "--manifold",
        type=Path,
        default=Path("simulation/runs/spoon_manifold"),
        help="Manifold prefix (<prefix>.npz and <prefix>_meta.json).",
    )
    parser.add_argument("--cluster", type=int, default=None, help="Cluster ID to replay.")
    parser.add_argument("--traj", type=int, default=None, help="Single trajectory ID to replay.")
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Play reversed entry direction (air -> pan) instead of exit direction (pan -> air).",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument(
        "--headless-png",
        type=Path,
        default=None,
        help="Render an offscreen PNG preview to this path and exit instead of opening a window.",
    )
    args = parser.parse_args(argv)

    dataset = load_manifold(args.manifold)
    if args.headless_png is not None:
        out = render_replay_preview(
            dataset,
            out_png=args.headless_png,
            cluster_id=args.cluster,
            traj_id=args.traj,
            reverse=args.reverse,
        )
        print(f"Rendered replay preview -> {out}")
    else:
        run_mujoco_replay(
            dataset,
            cluster_id=args.cluster,
            traj_id=args.traj,
            reverse=args.reverse,
            speed=args.speed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
