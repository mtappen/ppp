"""Food-free 6-DOF (SE(3)) spoon-in-pan kinematic manifold search, clustering, and persistence.

Implements Tier A Step 3.1:
  - Food-free MJCF scene with fixed GN 1/6 hotel pan, table top, and 6-DOF freejoint spoon
    reusing exact geometry helpers and constants from `simplified.scene`.
  - Fast MuJoCo kinematic pose & symmetric tunneling-proof SE(3) edge collision checker
    allowing grazing/sliding contact with pan floor & walls within penetration tolerance.
  - Stratified interior pose sampler and reversible bidirectional RRT-Connect search from
    inside-pan poses to clear free space above the pan, with shortcut smoothing and
    uniform arc-length resampling.
  - Optional compliant dynamic verification pass returning peak pan contact force.
  - Ward hierarchical clustering into interpretable maneuver families and `.npz` + JSON
    persistence + CLI entrypoint.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import ConvexHull

from simplified.scene import (
    PAN_CENTER_XY,
    PAN_FLOOR_Z_M,
    PAN_HEIGHT_M,
    PAN_INNER_BOUNDS_XY,
    SPOON_DISH_DEPTH_M,
    SPOON_DISH_Y_RIM_M,
    SPOON_DISH_Z_CENTER_M,
    _add_hotel_pan,
    _add_tapered_spoon_geoms,
    _camera_xyaxes,
    _fmt,
)

ContactMode = Literal[
    "free",
    "floor_slide",
    "wall_slide",
    "floor_and_wall_slide",
    "collision",
]

SPOON_CUP_CENTER_LOCAL: np.ndarray = np.array(
    [0.0, SPOON_DISH_Y_RIM_M + 0.35 * SPOON_DISH_DEPTH_M, SPOON_DISH_Z_CENTER_M],
    dtype=np.float64,
)
SPOON_OPENING_LOCAL: np.ndarray = np.array([0.0, -1.0, 0.0], dtype=np.float64)

_DYNAMICS_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Quaternion & SE(3) helpers (MuJoCo wxyz convention)
# ---------------------------------------------------------------------------


def _normalize_quat(quat_wxyz: np.ndarray | Sequence[float]) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12 or not math.isfinite(n):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _canonical_quat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Return unit quaternion with canonical sign (first non-zero component positive)."""
    q = _normalize_quat(quat_wxyz)
    for c in q:
        if abs(float(c)) > 1e-12:
            return -q if c < 0.0 else q
    return q


def _normalize_pose7(pose7: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(pose7, dtype=np.float64).reshape(7).copy()
    arr[3:7] = _normalize_quat(arr[3:7])
    return arr


def _quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = _normalize_quat(quat_wxyz)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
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


def _quat_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    half = 0.5 * angle_rad
    return np.array([math.cos(half), *(math.sin(half) * ax)], dtype=np.float64)


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    a = _normalize_quat(q1)
    b = _normalize_quat(q2)
    dot = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def _quat_slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    a = _normalize_quat(q1)
    b = _normalize_quat(q2)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(1.0, dot)
    if dot > 0.999999:
        out = (1.0 - t) * a + t * b
        return _normalize_quat(out)
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    wa = math.sin((1.0 - t) * theta) / sin_theta
    wb = math.sin(t * theta) / sin_theta
    return _normalize_quat(wa * a + wb * b)


def _interpolate_pose7(pose_a: np.ndarray, pose_b: np.ndarray, t: float) -> np.ndarray:
    p = (1.0 - t) * pose_a[:3] + t * pose_b[:3]
    q = _quat_slerp(pose_a[3:7], pose_b[3:7], t)
    return np.concatenate([p, q])


def _se3_distance(pose_a: np.ndarray, pose_b: np.ndarray, w_rot: float = 0.18) -> float:
    dp = float(np.linalg.norm(pose_b[:3] - pose_a[:3]))
    dtheta = _quat_angle_rad(pose_a[3:7], pose_b[3:7])
    return math.hypot(dp, w_rot * dtheta)


def cup_pose_to_spoon_pose(
    cup_xyz: np.ndarray | Sequence[float],
    quat_wxyz: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Convert desired `(spoon_cup_center world xyz, spoon quat_wxyz)` to body `pose7`."""
    cup = np.asarray(cup_xyz, dtype=np.float64).reshape(3)
    q = _normalize_quat(quat_wxyz)
    rot = _quat_to_rotmat(q)
    spoon_pos = cup - rot @ SPOON_CUP_CENTER_LOCAL
    return np.concatenate([spoon_pos, q])


def spoon_pose_to_cup_xyz(pose7: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute world-frame `spoon_cup_center` position from spoon body `pose7`."""
    p7 = _normalize_pose7(pose7)
    rot = _quat_to_rotmat(p7[3:7])
    return p7[:3] + rot @ SPOON_CUP_CENTER_LOCAL


def _binary_subdivision_indices(n_steps: int) -> list[int]:
    """Return interior indices `1..n_steps-1` in coarse-to-fine bisection order for fast rejection."""
    if n_steps <= 1:
        return []
    order: list[int] = []
    seen: set[int] = set()
    queue: list[tuple[int, int]] = [(0, n_steps)]
    head = 0
    while head < len(queue):
        lo, hi = queue[head]
        head += 1
        mid = (lo + hi) // 2
        if lo < mid < hi and mid not in seen:
            seen.add(mid)
            order.append(mid)
            queue.append((lo, mid))
            queue.append((mid, hi))
    return order


# ---------------------------------------------------------------------------
# 1. Food-Free 6-DOF Spoon-in-Pan MJCF Scene
# ---------------------------------------------------------------------------


def build_spoon_pan_xml(
    contact_margin_m: float = 0.005,
    with_mocap_weld: bool = False,
) -> str:
    """Build food-free MJCF XML with fixed GN 1/6 hotel pan, table top, and 6-DOF spoon."""
    root = ET.Element("mujoco", {"model": "spoon_pan_manifold"})
    ET.SubElement(
        root,
        "compiler",
        {"angle": "radian", "coordinate": "local", "inertiafromgeom": "auto"},
    )
    ET.SubElement(
        root,
        "option",
        {
            "timestep": "0.00200",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "cone": "pyramidal",
        },
    )
    ET.SubElement(root, "size", {"njmax": "2000", "nconmax": "1000"})

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "960"})
    ET.SubElement(
        visual,
        "headlight",
        {"ambient": "0.38 0.38 0.40", "diffuse": "0.65 0.65 0.65", "specular": "0.2 0.2 0.2"},
    )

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
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "0.35 -0.15 0.90", "dir": "-0.35 0.05 -0.93", "diffuse": "0.85 0.85 0.82"},
    )
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "-0.40 -0.45 0.70", "dir": "0.45 0.35 -0.82", "diffuse": "0.45 0.48 0.52"},
    )

    margin_str = f"{max(0.0, float(contact_margin_m)):.6f}"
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
            "margin": margin_str,
        },
    )

    cam_specs = [
        ("cam_iso", (0.36, -0.02, 0.28), (PAN_CENTER_XY[0], PAN_CENTER_XY[1], 0.06), "40"),
        ("cam_side", (0.40, PAN_CENTER_XY[1], 0.12), (PAN_CENTER_XY[0], PAN_CENTER_XY[1], 0.06), "36"),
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

    # Fixed hotel pan directly in worldbody (no freejoint)
    _add_hotel_pan(worldbody)
    for body_el in worldbody.findall("body"):
        if body_el.get("name") == "hotel_pan":
            for geom_el in body_el.findall("geom"):
                gname = geom_el.get("name", "")
                if gname.startswith("pan_"):
                    geom_el.set("margin", margin_str)

    # Optional mocap body for fast compliant dynamic path verification
    if with_mocap_weld:
        ET.SubElement(
            worldbody,
            "body",
            {"name": "spoon_target", "mocap": "true", "pos": "0 0 0"},
        )

    # 6-DOF free-floating spoon directly in worldbody
    spoon = ET.SubElement(worldbody, "body", {"name": "spoon", "pos": "0 0 0"})
    ET.SubElement(spoon, "freejoint", {"name": "spoon_free"})
    ET.SubElement(
        spoon,
        "inertial",
        {"pos": "0 0 -0.115", "mass": "0.085", "diaginertia": "0.00030 0.00030 0.00004"},
    )
    _add_tapered_spoon_geoms(spoon, asset)

    if with_mocap_weld:
        equality = ET.SubElement(root, "equality")
        ET.SubElement(
            equality,
            "weld",
            {
                "name": "spoon_weld",
                "body1": "spoon_target",
                "body2": "spoon",
                "relpose": "0 0 0 1 0 0 0",
                "solref": "0.0100 1.000",
                "solimp": "0.90 0.95 0.001",
            },
        )

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


# ---------------------------------------------------------------------------
# 2. Data Structures & Kinematic Collision Checker
# ---------------------------------------------------------------------------


@dataclass
class PoseCheck:
    """Result of a single 6-DOF kinematic pose check against the pan and table."""

    valid: bool
    contact_mode: ContactMode
    min_clearance_m: float
    cup_tilt_deg: float
    cup_xyz: np.ndarray
    tip_xyz: np.ndarray
    min_spoon_z: float


@dataclass
class ManifoldSearchConfig:
    """Configuration for 6-DOF spoon-in-pan manifold search & clustering."""

    n_starts: int = 60
    n_clusters: int = 8
    n_waypoints: int = 32
    seed: int = 42
    contact_margin_m: float = 0.005
    max_penetration_m: float = 0.0005
    slide_tol_m: float = 0.0015
    max_arc_step_m: float = 0.002
    z_clear_margin_m: float = 0.015
    w_rot: float = 0.18
    rrt_max_iters: int = 800
    rrt_step_m: float = 0.030
    rrt_goal_samples: int = 12
    shortcut_iters: int = 40
    verify_dynamics: bool = False
    dynamics_max_step_s: float = 0.03


@dataclass
class TrajectoryRecord:
    """Single resampled SE(3) exit trajectory with per-waypoint geometric & contact telemetry."""

    traj_id: int
    start_region: str
    poses: np.ndarray
    cup_xyz: np.ndarray
    tip_xyz: np.ndarray
    contact_modes: list[str]
    min_clearances_m: np.ndarray
    cup_tilt_deg: np.ndarray
    cluster_id: int = -1
    peak_pan_force_n: float | None = None


@dataclass
class ClusterSummary:
    """Human-readable summary of a clustered family of spoon trajectories."""

    cluster_id: int
    label: str
    count: int
    dominant_start_region: str
    sliding_fraction: float
    avg_cup_tilt_deg: float
    max_cup_tilt_deg: float
    representative_idx: int


@dataclass
class ManifoldDataset:
    """Persisted collection of clustered 6-DOF spoon-in-pan trajectories."""

    trajectories: list[TrajectoryRecord]
    cluster_summaries: list[ClusterSummary]
    config: ManifoldSearchConfig | None = None


class SpoonPanChecker:
    """High-throughput MuJoCo kinematic pose & symmetric SE(3) edge collision checker."""

    def __init__(self, contact_margin_m: float = 0.005) -> None:
        self.contact_margin_m = float(contact_margin_m)
        self.xml_str = build_spoon_pan_xml(contact_margin_m=self.contact_margin_m, with_mocap_weld=False)
        self.model = mujoco.MjModel.from_xml_string(self.xml_str)
        self.data = mujoco.MjData(self.model)

        self.cup_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "spoon_cup_center"))
        self.tip_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip"))
        self.spoon_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "spoon"))

        self.spoon_geoms: set[int] = set()
        self.floor_geoms: set[int] = set()
        self.wall_geoms: set[int] = set()
        self.table_geoms: set[int] = set()
        self.env_geoms: set[int] = set()

        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("spoon_cup_") or gname in ("spoon_handle_col", "spoon_neck_col"):
                self.spoon_geoms.add(gid)
            elif gname == "pan_floor":
                self.floor_geoms.add(gid)
                self.env_geoms.add(gid)
            elif gname.startswith("pan_wall_"):
                self.wall_geoms.add(gid)
                self.env_geoms.add(gid)
            elif gname == "table_top":
                self.table_geoms.add(gid)
                self.env_geoms.add(gid)

        self._spoon_extreme_pts = self._extract_spoon_extreme_points()
        self._max_lever_arm_m = max(
            0.22,
            float(np.max(np.linalg.norm(self._spoon_extreme_pts, axis=1))),
        )

    def _extract_spoon_extreme_points(self) -> np.ndarray:
        """Collect convex-hull extreme vertices across all spoon collision geoms & sites in local frame."""
        pts: list[np.ndarray] = [
            self.model.site_pos[self.cup_site_id].copy(),
            self.model.site_pos[self.tip_site_id].copy(),
        ]
        box_signs = np.array(
            [
                [-1.0, -1.0, -1.0],
                [-1.0, -1.0, +1.0],
                [-1.0, +1.0, -1.0],
                [-1.0, +1.0, +1.0],
                [+1.0, -1.0, -1.0],
                [+1.0, -1.0, +1.0],
                [+1.0, +1.0, -1.0],
                [+1.0, +1.0, +1.0],
            ],
            dtype=np.float64,
        )

        for gid in sorted(self.spoon_geoms):
            gtype = int(self.model.geom_type[gid])
            gpos = self.model.geom_pos[gid].astype(np.float64)
            grot = _quat_to_rotmat(self.model.geom_quat[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                gsize = self.model.geom_size[gid].astype(np.float64)
                corners = gpos + (box_signs * gsize) @ grot.T
                pts.extend(corners)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(self.model.geom_dataid[gid])
                vadr = int(self.model.mesh_vertadr[mid])
                vnum = int(self.model.mesh_vertnum[mid])
                verts = self.model.mesh_vert[vadr : vadr + vnum].astype(np.float64)
                world_local = gpos + verts @ grot.T
                pts.extend(world_local)

        all_pts = np.asarray(pts, dtype=np.float64)
        hull = ConvexHull(all_pts)
        return all_pts[hull.vertices].copy()

    def min_spoon_z_for_pose(self, pose7: np.ndarray) -> float:
        """Exact lowest world Z across the entire spoon geometry for `pose7`."""
        p7 = _normalize_pose7(pose7)
        rot = _quat_to_rotmat(p7[3:7])
        return float(p7[2] + np.min(self._spoon_extreme_pts @ rot[2, :]))

    def lowest_offset_below_cup(self, quat_wxyz: np.ndarray) -> float:
        """Return `cup_z - min_spoon_z` (>= 0) for a given spoon orientation."""
        rot = _quat_to_rotmat(quat_wxyz)
        cup_dz = float(rot[2, :] @ SPOON_CUP_CENTER_LOCAL)
        min_dz = float(np.min(self._spoon_extreme_pts @ rot[2, :]))
        return cup_dz - min_dz

    def check_pose(
        self,
        pose7: np.ndarray | Sequence[float],
        max_penetration_m: float = 0.0005,
        slide_tol_m: float = 0.0015,
    ) -> PoseCheck:
        """Evaluate kinematic validity, contact classification, clearance, and geometry at `pose7`."""
        p7 = _normalize_pose7(pose7)
        self.data.qpos[:7] = p7
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)

        rot = _quat_to_rotmat(p7[3:7])
        min_spoon_z = float(p7[2] + np.min(self._spoon_extreme_pts @ rot[2, :]))

        open_world = rot @ SPOON_OPENING_LOCAL
        cos_tilt = float(np.clip(open_world[2], -1.0, 1.0))
        cup_tilt_deg = math.degrees(math.acos(cos_tilt))

        cup_xyz = self.data.site_xpos[self.cup_site_id].copy()
        tip_xyz = self.data.site_xpos[self.tip_site_id].copy()

        min_clearance = float(self.contact_margin_m)
        max_pen = 0.0
        has_floor_slide = False
        has_wall_slide = False

        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            if g1 in self.spoon_geoms and g2 in self.env_geoms:
                other = g2
            elif g2 in self.spoon_geoms and g1 in self.env_geoms:
                other = g1
            else:
                continue

            dist = float(con.dist)
            if dist < min_clearance:
                min_clearance = dist
            if dist < 0.0 and -dist > max_pen:
                max_pen = -dist

            if dist <= slide_tol_m:
                if other in self.floor_geoms:
                    has_floor_slide = True
                elif other in self.wall_geoms:
                    has_wall_slide = True

        valid = (max_pen <= max_penetration_m) and (min_spoon_z >= 0.0)
        if not valid:
            mode: ContactMode = "collision"
        elif has_floor_slide and has_wall_slide:
            mode = "floor_and_wall_slide"
        elif has_floor_slide:
            mode = "floor_slide"
        elif has_wall_slide:
            mode = "wall_slide"
        else:
            mode = "free"

        return PoseCheck(
            valid=valid,
            contact_mode=mode,
            min_clearance_m=min(min_clearance, float(self.contact_margin_m)),
            cup_tilt_deg=cup_tilt_deg,
            cup_xyz=cup_xyz,
            tip_xyz=tip_xyz,
            min_spoon_z=min_spoon_z,
        )

    def is_inside_pan(self, pose_check: PoseCheck) -> bool:
        """True if cup center XY is inside inner pan bounds and below `PAN_HEIGHT_M - 0.005`."""
        xmin, xmax, ymin, ymax = PAN_INNER_BOUNDS_XY
        cx, cy, cz = pose_check.cup_xyz
        return bool(xmin <= cx <= xmax and ymin <= cy <= ymax and cz < PAN_HEIGHT_M - 0.005)

    def is_clear_above_pan(self, pose_check: PoseCheck, z_margin_m: float = 0.015) -> bool:
        """True if pose is valid and the entire spoon is above `PAN_HEIGHT_M + z_margin_m`."""
        return bool(pose_check.valid and pose_check.min_spoon_z >= PAN_HEIGHT_M + z_margin_m)

    def check_edge(
        self,
        pose_a: np.ndarray | Sequence[float],
        pose_b: np.ndarray | Sequence[float],
        max_arc_step_m: float = 0.002,
        max_penetration_m: float = 0.0005,
    ) -> bool:
        """Symmetric, tunneling-proof SE(3) edge check using linear + shortest-arc SLERP."""
        pa = _normalize_pose7(pose_a)
        pb = _normalize_pose7(pose_b)

        # Validate both endpoints first
        if not self.check_pose(pa, max_penetration_m=max_penetration_m).valid:
            return False
        if not self.check_pose(pb, max_penetration_m=max_penetration_m).valid:
            return False

        qa_canon = _canonical_quat(pa[3:7])
        qb_canon = _canonical_quat(pb[3:7])

        # Canonical endpoint ordering guarantees exact bitwise symmetry check_edge(a, b) == check_edge(b, a)
        p0, p1 = pa[:3], pb[:3]
        q0, q1 = qa_canon, qb_canon
        key_a = (tuple(p0.tolist()), tuple(q0.tolist()))
        key_b = (tuple(p1.tolist()), tuple(q1.tolist()))
        if key_b < key_a:
            p0, p1 = p1, p0
            q0, q1 = q1, q0

        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1

        dp = float(np.linalg.norm(p1 - p0))
        dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
        dtheta = 2.0 * math.acos(min(1.0, abs(dot)))
        total_arc = dp + self._max_lever_arm_m * dtheta
        n_steps = max(1, int(math.ceil(total_arc / max(float(max_arc_step_m), 1e-6))))

        if n_steps <= 1:
            return True

        inv_n = 1.0 / n_steps
        for k in _binary_subdivision_indices(n_steps):
            t = k * inv_n
            pos = (1.0 - t) * p0 + t * p1
            quat = _quat_slerp(q0, q1, t)
            if not self.check_pose(np.concatenate([pos, quat]), max_penetration_m=max_penetration_m).valid:
                return False
        return True


# ---------------------------------------------------------------------------
# 3. Stratified Interior Sampler, Smoothing, Resampling, RRT-Connect & Dynamics
# ---------------------------------------------------------------------------


def _classify_start_region(cup_xyz: np.ndarray) -> str:
    """Tag an interior cup position by its pan region."""
    cx, cy = PAN_CENTER_XY
    dx = float(cup_xyz[0] - cx)
    dy = float(cup_xyz[1] - cy)
    thresh_x = 0.020
    thresh_y = 0.020
    near_x = abs(dx) >= thresh_x
    near_y = abs(dy) >= thresh_y
    if near_x and near_y:
        return "corner"
    if near_x:
        return "wall_left" if dx < 0.0 else "wall_right"
    if near_y:
        return "wall_front" if dy < 0.0 else "wall_back"
    return "center"


def _sample_orientation_for_stratum(rng: np.random.Generator, slot_idx: int) -> np.ndarray:
    """Sample diverse 3D orientations covering flat cup-up, tilted, upright, rolled, and yawed poses."""
    orient_kind = slot_idx % 4
    yaw = float(rng.uniform(-math.pi, math.pi))
    if orient_kind == 0:
        # Flat / cup-up scooping posture (cup_tilt ~ 0°..35°)
        pitch = float(rng.uniform(math.radians(-98.0), math.radians(-58.0)))
        roll = float(rng.uniform(math.radians(-25.0), math.radians(25.0)))
    elif orient_kind == 1:
        # Angled entry / slicing posture (cup_tilt ~ 30°..70°)
        pitch = float(rng.uniform(math.radians(-62.0), math.radians(-22.0)))
        roll = float(rng.uniform(math.radians(-45.0), math.radians(45.0)))
    elif orient_kind == 2:
        # Upright / steep wall-scooping posture (cup_tilt ~ 65°..105°)
        pitch = float(rng.uniform(math.radians(-25.0), math.radians(15.0)))
        roll = float(rng.uniform(math.radians(-45.0), math.radians(45.0)))
    else:
        # Broad 3D orientation (side-rolled / wide tilt)
        pitch = float(rng.uniform(math.radians(-100.0), math.radians(25.0)))
        roll = float(rng.uniform(math.radians(-70.0), math.radians(70.0)))

    q_yaw = _quat_axis_angle((0.0, 0.0, 1.0), yaw)
    q_pitch = _quat_axis_angle((1.0, 0.0, 0.0), pitch)
    q_roll = _quat_axis_angle((0.0, 0.0, 1.0), roll)
    return _normalize_quat(_quat_mul(q_yaw, _quat_mul(q_pitch, q_roll)))


def sample_interior_poses(
    checker: SpoonPanChecker,
    n_poses: int,
    seed: int = 42,
    max_penetration_m: float = 0.0005,
) -> list[tuple[np.ndarray, str]]:
    """Sample diverse valid interior starting poses across pan regions, depths, and 3D orientations."""
    if n_poses <= 0:
        return []

    rng = np.random.default_rng(seed)
    xmin, xmax, ymin, ymax = PAN_INNER_BOUNDS_XY
    cx, cy = PAN_CENTER_XY
    region_cycle = ["center", "wall_left", "wall_right", "wall_front", "wall_back", "corner"]

    results: list[tuple[np.ndarray, str]] = []
    for i in range(n_poses):
        target_region = region_cycle[i % len(region_cycle)]
        floor_near = (i % 2 == 0)
        accepted: tuple[np.ndarray, str] | None = None

        for attempt in range(400):
            # Relax exact region requirement only after many attempts so sampling never stalls
            enforce_region = attempt < 260
            q = _sample_orientation_for_stratum(rng, i + (attempt // 40))
            dz_below = checker.lowest_offset_below_cup(q)
            z_floor_cup = PAN_FLOOR_Z_M + dz_below
            z_max_cup = PAN_HEIGHT_M - 0.0065
            if z_floor_cup > z_max_cup:
                continue

            if floor_near:
                if i % 4 == 0:
                    # Grazing floor-contact stratum (0.0 .. 1.3 mm above floor)
                    z_hi = min(z_max_cup, z_floor_cup + 0.0013)
                    z_lo = max(z_floor_cup - 0.0002, PAN_FLOOR_Z_M + 0.002)
                else:
                    z_hi = min(z_max_cup, z_floor_cup + 0.012)
                    z_lo = max(z_floor_cup - 0.0002, PAN_FLOOR_Z_M + 0.002)
                cz = float(rng.uniform(min(z_lo, z_hi), z_hi))
            else:
                z_lo = min(z_max_cup, z_floor_cup + 0.002)
                cz = float(rng.uniform(z_lo, z_max_cup))

            if target_region == "center":
                px = float(cx + rng.uniform(-0.019, 0.019))
                py = float(cy + rng.uniform(-0.019, 0.019))
            elif target_region == "wall_left":
                px = float(cx + rng.uniform(-(cx - xmin - 0.005), -0.022))
                py = float(cy + rng.uniform(-0.019, 0.019))
            elif target_region == "wall_right":
                px = float(cx + rng.uniform(0.022, xmax - cx - 0.005))
                py = float(cy + rng.uniform(-0.019, 0.019))
            elif target_region == "wall_front":
                px = float(cx + rng.uniform(-0.019, 0.019))
                py = float(cy + rng.uniform(-(cy - ymin - 0.005), -0.022))
            elif target_region == "wall_back":
                px = float(cx + rng.uniform(-0.019, 0.019))
                py = float(cy + rng.uniform(0.022, ymax - cy - 0.005))
            else:  # corner
                sx = -1.0 if rng.random() < 0.5 else 1.0
                sy = -1.0 if rng.random() < 0.5 else 1.0
                px = float(cx + sx * rng.uniform(0.022, (xmax - cx) - 0.010))
                py = float(cy + sy * rng.uniform(0.022, (ymax - cy) - 0.010))

            if not enforce_region:
                px = float(rng.uniform(xmin + 0.010, xmax - 0.010))
                py = float(rng.uniform(ymin + 0.010, ymax - 0.010))

            pose7 = cup_pose_to_spoon_pose((px, py, cz), q)
            pc = checker.check_pose(pose7, max_penetration_m=max_penetration_m)
            if not pc.valid or not checker.is_inside_pan(pc):
                continue

            actual_region = _classify_start_region(pc.cup_xyz)
            if enforce_region and actual_region != target_region:
                continue

            accepted = (pose7, actual_region)
            break

        if accepted is None:
            # Guaranteed valid upright fallback in pan center
            q_fb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            pose_fb = cup_pose_to_spoon_pose((cx, cy, 0.055), q_fb)
            accepted = (pose_fb, "center")
        results.append(accepted)

    return results


def resample_path(
    poses: Sequence[np.ndarray],
    n_waypoints: int = 32,
    w_rot: float = 0.18,
) -> list[np.ndarray]:
    """Uniformly resample an SE(3) polyline to `n_waypoints` by SE(3) arc length."""
    if len(poses) == 0:
        return []
    normed = [_normalize_pose7(p) for p in poses]
    if n_waypoints <= 1:
        return [normed[0].copy()]
    if len(normed) == 1:
        return [normed[0].copy() for _ in range(n_waypoints)]

    cum = np.zeros(len(normed), dtype=np.float64)
    for i in range(len(normed) - 1):
        cum[i + 1] = cum[i] + _se3_distance(normed[i], normed[i + 1], w_rot=w_rot)

    total = float(cum[-1])
    if total <= 1e-12:
        return [normed[0].copy() for _ in range(n_waypoints)]

    targets = np.linspace(0.0, total, n_waypoints)
    out: list[np.ndarray] = [normed[0].copy()]
    seg = 0
    for s in targets[1:-1]:
        while seg < len(normed) - 2 and cum[seg + 1] < s:
            seg += 1
        seg_len = float(cum[seg + 1] - cum[seg])
        t = 0.0 if seg_len <= 1e-12 else float(np.clip((s - cum[seg]) / seg_len, 0.0, 1.0))
        out.append(_interpolate_pose7(normed[seg], normed[seg + 1], t))
    out.append(normed[-1].copy())
    return out


def _resample_preserving_vertices(
    poses: list[np.ndarray],
    n_waypoints: int,
    w_rot: float,
) -> list[np.ndarray]:
    """Resample `poses` to `n_waypoints` while preserving every intermediate vertex (zero corner cutting)."""
    m = len(poses)
    if m == 0:
        return []
    if m == 1:
        return [poses[0].copy() for _ in range(n_waypoints)]
    if m >= n_waypoints:
        return resample_path(poses, n_waypoints=n_waypoints, w_rot=w_rot)

    seg_lens = np.array(
        [max(_se3_distance(poses[i], poses[i + 1], w_rot=w_rot), 1e-9) for i in range(m - 1)],
        dtype=np.float64,
    )
    total_steps = n_waypoints - 1
    # Allocate at least 1 step per segment, remaining proportionally by length
    counts = np.ones(m - 1, dtype=int)
    rem = total_steps - (m - 1)
    if rem > 0:
        raw = seg_lens / float(np.sum(seg_lens)) * rem
        floors = np.floor(raw).astype(int)
        counts += floors
        leftover = rem - int(np.sum(floors))
        if leftover > 0:
            order = np.argsort(-(raw - floors))
            for idx in order[:leftover]:
                counts[int(idx)] += 1

    out: list[np.ndarray] = [poses[0].copy()]
    for seg_idx, n_sub in enumerate(counts):
        p0, p1 = poses[seg_idx], poses[seg_idx + 1]
        for k in range(1, int(n_sub) + 1):
            out.append(_interpolate_pose7(p0, p1, k / float(n_sub)))
    return out


def shortcut_path(
    checker: SpoonPanChecker,
    poses: Sequence[np.ndarray],
    rng: np.random.Generator | None = None,
    n_iters: int = 40,
    max_penetration_m: float = 0.0005,
    max_arc_step_m: float = 0.002,
) -> list[np.ndarray]:
    """Collision-checked greedy + randomized shortcut smoothing preserving exact endpoints."""
    path = [_normalize_pose7(p) for p in poses]
    if len(path) <= 2:
        return path

    # Greedy forward pruning first
    pruned: list[np.ndarray] = [path[0]]
    i = 0
    while i < len(path) - 1:
        best_j = i + 1
        for j in range(len(path) - 1, i + 1, -1):
            if checker.check_edge(
                path[i],
                path[j],
                max_arc_step_m=max_arc_step_m,
                max_penetration_m=max_penetration_m,
            ):
                best_j = j
                break
        pruned.append(path[best_j])
        i = best_j

    path = pruned
    if len(path) <= 2 or n_iters <= 0:
        return path

    gen = rng if rng is not None else np.random.default_rng(0)
    for _ in range(n_iters):
        if len(path) <= 2:
            break
        n_seg = len(path) - 1
        seg_a = int(gen.integers(0, n_seg))
        seg_b = int(gen.integers(0, n_seg))
        if seg_a == seg_b:
            continue
        if seg_a > seg_b:
            seg_a, seg_b = seg_b, seg_a

        ta = float(gen.uniform(0.0, 1.0)) if seg_a > 0 else 0.0
        tb = float(gen.uniform(0.0, 1.0)) if seg_b < n_seg - 1 else 1.0
        pa = _interpolate_pose7(path[seg_a], path[seg_a + 1], ta)
        pb = _interpolate_pose7(path[seg_b], path[seg_b + 1], tb)

        if checker.check_edge(
            pa,
            pb,
            max_arc_step_m=max_arc_step_m,
            max_penetration_m=max_penetration_m,
        ):
            sub_ok = True
            if ta > 1e-6 and not checker.check_edge(
                path[seg_a],
                pa,
                max_arc_step_m=max_arc_step_m,
                max_penetration_m=max_penetration_m,
            ):
                sub_ok = False
            if sub_ok and tb < 1.0 - 1e-6 and not checker.check_edge(
                pb,
                path[seg_b + 1],
                max_arc_step_m=max_arc_step_m,
                max_penetration_m=max_penetration_m,
            ):
                sub_ok = False
            if not sub_ok:
                continue

            new_path = path[: seg_a + 1]
            if ta > 1e-6:
                new_path.append(pa)
            if tb < 1.0 - 1e-6:
                new_path.append(pb)
            new_path.extend(path[seg_b + 1 :])
            if len(new_path) <= len(path):
                path = new_path

    return path


def _sample_clear_goal_poses(
    checker: SpoonPanChecker,
    start_pose: np.ndarray,
    rng: np.random.Generator,
    cfg: ManifoldSearchConfig,
) -> list[np.ndarray]:
    """Sample valid clear-above-pan goal poses for the RRT-Connect goal forest."""
    goals: list[np.ndarray] = []
    start_cup = spoon_pose_to_cup_xyz(start_pose)
    cx, cy = PAN_CENTER_XY
    xmin, xmax, ymin, ymax = PAN_INNER_BOUNDS_XY
    target_min_z = PAN_HEIGHT_M + cfg.z_clear_margin_m + 0.012

    # 1. Direct vertical lift preserving start orientation (if valid)
    q_start = start_pose[3:7]
    z_lift = target_min_z + checker.lowest_offset_below_cup(q_start)
    p_direct = cup_pose_to_spoon_pose((start_cup[0], start_cup[1], z_lift), q_start)
    pc_direct = checker.check_pose(p_direct, max_penetration_m=cfg.max_penetration_m)
    if checker.is_clear_above_pan(pc_direct, z_margin_m=cfg.z_clear_margin_m):
        goals.append(p_direct)

    # 2. Canonical clear orientations above pan center (cup-up, 45°, upright)
    canonical_quats = [
        _quat_axis_angle((1.0, 0.0, 0.0), math.radians(-90.0)),
        _quat_axis_angle((1.0, 0.0, 0.0), math.radians(-45.0)),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    ]
    for q in canonical_quats:
        z_g = target_min_z + checker.lowest_offset_below_cup(q)
        p_g = cup_pose_to_spoon_pose((cx, cy, z_g), q)
        if checker.is_clear_above_pan(
            checker.check_pose(p_g, max_penetration_m=cfg.max_penetration_m),
            z_margin_m=cfg.z_clear_margin_m,
        ):
            goals.append(p_g)

    # 3. Random clear-above-pan poses with diverse 3D orientations
    for _ in range(cfg.rrt_goal_samples * 3):
        if len(goals) >= cfg.rrt_goal_samples:
            break
        q_rand = _normalize_quat(rng.normal(size=4))
        gx = float(rng.uniform(xmin, xmax))
        gy = float(rng.uniform(ymin, ymax))
        gz = target_min_z + checker.lowest_offset_below_cup(q_rand) + float(rng.uniform(0.0, 0.045))
        p_g = cup_pose_to_spoon_pose((gx, gy, gz), q_rand)
        if checker.is_clear_above_pan(
            checker.check_pose(p_g, max_penetration_m=cfg.max_penetration_m),
            z_margin_m=cfg.z_clear_margin_m,
        ):
            goals.append(p_g)

    return goals


def _sample_rrt_pose(
    checker: SpoonPanChecker,
    start_pose: np.ndarray,
    rng: np.random.Generator,
    cfg: ManifoldSearchConfig,
) -> np.ndarray:
    """Sample a 6-DOF SE(3) target pose in the workspace around & above the pan."""
    xmin, xmax, ymin, ymax = PAN_INNER_BOUNDS_XY
    px = float(rng.uniform(xmin - 0.025, xmax + 0.025))
    py = float(rng.uniform(ymin - 0.025, ymax + 0.025))
    pz = float(rng.uniform(PAN_FLOOR_Z_M + 0.008, PAN_HEIGHT_M + 0.165))

    if rng.random() < 0.45:
        # Perturb around start orientation for smooth twisting/unwedging
        axis = rng.normal(size=3)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        angle = float(rng.uniform(-1.2, 1.2))
        q = _normalize_quat(_quat_mul(_quat_axis_angle(tuple(axis), angle), start_pose[3:7]))
    else:
        q = _normalize_quat(rng.normal(size=4))

    return cup_pose_to_spoon_pose((px, py, pz), q)


def search_exit_path(
    checker: SpoonPanChecker,
    start_pose: np.ndarray | Sequence[float],
    rng: np.random.Generator,
    cfg: ManifoldSearchConfig | None = None,
) -> list[np.ndarray] | None:
    """Bidirectional RRT-Connect in SE(3) from an interior pose to clear space above the pan."""
    cfg = cfg or ManifoldSearchConfig()
    p_start = _normalize_pose7(start_pose)

    pc_start = checker.check_pose(p_start, max_penetration_m=cfg.max_penetration_m, slide_tol_m=cfg.slide_tol_m)
    if not pc_start.valid:
        return None
    if checker.is_clear_above_pan(pc_start, z_margin_m=cfg.z_clear_margin_m):
        return resample_path([p_start, p_start], n_waypoints=cfg.n_waypoints, w_rot=cfg.w_rot)

    goals = _sample_clear_goal_poses(checker, p_start, rng, cfg)
    if not goals:
        return None

    # Trees store (pose7, parent_idx)
    tree_a: list[tuple[np.ndarray, int]] = [(p_start, -1)]
    tree_b: list[tuple[np.ndarray, int]] = [(g, -1) for g in goals]

    def nearest_index(tree: list[tuple[np.ndarray, int]], target: np.ndarray) -> int:
        best_i = 0
        best_d = float("inf")
        for idx, (node_p, _) in enumerate(tree):
            d = _se3_distance(node_p, target, w_rot=cfg.w_rot)
            if d < best_d:
                best_d = d
                best_i = idx
        return best_i

    def steer(p_from: np.ndarray, p_to: np.ndarray) -> tuple[np.ndarray, bool]:
        d = _se3_distance(p_from, p_to, w_rot=cfg.w_rot)
        if d <= cfg.rrt_step_m:
            return p_to.copy(), True
        return _interpolate_pose7(p_from, p_to, cfg.rrt_step_m / d), False

    def extend(tree: list[tuple[np.ndarray, int]], target: np.ndarray) -> tuple[str, int]:
        idx_near = nearest_index(tree, target)
        p_near = tree[idx_near][0]
        p_new, reached = steer(p_near, target)
        if checker.check_edge(
            p_near,
            p_new,
            max_arc_step_m=cfg.max_arc_step_m,
            max_penetration_m=cfg.max_penetration_m,
        ):
            tree.append((p_new, idx_near))
            return ("reached" if reached else "advanced"), len(tree) - 1
        return "trapped", -1

    def connect(tree: list[tuple[np.ndarray, int]], target: np.ndarray) -> tuple[str, int]:
        last_idx = -1
        for _ in range(64):
            status, idx = extend(tree, target)
            if status == "trapped":
                return "trapped", last_idx
            last_idx = idx
            if status == "reached":
                return "reached", last_idx
        return "advanced", last_idx

    def trace_to_root(tree: list[tuple[np.ndarray, int]], idx: int) -> list[np.ndarray]:
        chain: list[np.ndarray] = []
        cur = idx
        while cur >= 0:
            chain.append(tree[cur][0])
            cur = tree[cur][1]
        return chain

    raw_path: list[np.ndarray] | None = None
    swapped = False

    # Fast check: try connecting start directly to the closest goal first
    for goal_idx in range(min(3, len(goals))):
        if checker.check_edge(
            p_start,
            goals[goal_idx],
            max_arc_step_m=cfg.max_arc_step_m,
            max_penetration_m=cfg.max_penetration_m,
        ):
            raw_path = [p_start, goals[goal_idx]]
            break

    if raw_path is None:
        for _ in range(cfg.rrt_max_iters):
            if rng.random() < 0.15:
                q_rand = tree_b[int(rng.integers(0, len(tree_b)))][0]
            else:
                q_rand = _sample_rrt_pose(checker, p_start, rng, cfg)

            status_a, idx_a = extend(tree_a, q_rand)
            if status_a != "trapped":
                status_b, idx_b = connect(tree_b, tree_a[idx_a][0])
                if status_b == "reached":
                    chain_a = list(reversed(trace_to_root(tree_a, idx_a)))
                    chain_b = trace_to_root(tree_b, idx_b)[1:]  # skip duplicate meeting node
                    full = chain_a + chain_b
                    raw_path = list(reversed(full)) if swapped else full
                    break

            tree_a, tree_b = tree_b, tree_a
            swapped = not swapped

    if raw_path is None:
        return None

    short = shortcut_path(
        checker,
        raw_path,
        rng=rng,
        n_iters=cfg.shortcut_iters,
        max_penetration_m=cfg.max_penetration_m,
        max_arc_step_m=cfg.max_arc_step_m,
    )
    resampled = resample_path(short, n_waypoints=cfg.n_waypoints, w_rot=cfg.w_rot)

    # Verify no corner-cutting occurred during uniform resampling; fallback to vertex-preserving resampling if so
    edges_ok = all(
        checker.check_edge(
            a,
            b,
            max_arc_step_m=cfg.max_arc_step_m,
            max_penetration_m=cfg.max_penetration_m,
        )
        for a, b in zip(resampled[:-1], resampled[1:])
    )
    if not edges_ok:
        resampled = _resample_preserving_vertices(short, n_waypoints=cfg.n_waypoints, w_rot=cfg.w_rot)
        edges_ok = all(
            checker.check_edge(
                a,
                b,
                max_arc_step_m=cfg.max_arc_step_m,
                max_penetration_m=cfg.max_penetration_m,
            )
            for a, b in zip(resampled[:-1], resampled[1:])
        )
        if not edges_ok:
            return None

    return resampled


def _get_dynamics_context() -> dict[str, Any]:
    """Lazily compile & cache the dynamic mocap-weld MuJoCo model for path force verification."""
    if not _DYNAMICS_CACHE:
        xml = build_spoon_pan_xml(contact_margin_m=0.0, with_mocap_weld=True)
        model = mujoco.MjModel.from_xml_string(xml)
        mocap_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "spoon_target"))
        mocap_id = int(model.body_mocapid[mocap_bid])
        spoon_geoms: set[int] = set()
        env_geoms: set[int] = set()
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("spoon_cup_") or gname in ("spoon_handle_col", "spoon_neck_col"):
                spoon_geoms.add(gid)
            elif gname.startswith("pan_") or gname == "table_top":
                env_geoms.add(gid)
        _DYNAMICS_CACHE.update(
            model=model,
            mocap_id=mocap_id,
            spoon_geoms=spoon_geoms,
            env_geoms=env_geoms,
        )
    return _DYNAMICS_CACHE


def verify_path_dynamics(
    poses: Sequence[np.ndarray],
    max_step_s: float = 0.03,
) -> float:
    """Replay `poses` via compliant mocap weld in MuJoCo and return peak spoon-pan contact force (N)."""
    if len(poses) == 0:
        return 0.0

    ctx = _get_dynamics_context()
    model: mujoco.MjModel = ctx["model"]
    mocap_id: int = ctx["mocap_id"]
    spoon_geoms: set[int] = ctx["spoon_geoms"]
    env_geoms: set[int] = ctx["env_geoms"]

    data = mujoco.MjData(model)
    normed = [_normalize_pose7(p) for p in poses]
    p0 = normed[0]
    data.qpos[:7] = p0
    data.mocap_pos[mocap_id] = p0[:3]
    data.mocap_quat[mocap_id] = p0[3:7]
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    n_sub = max(1, int(round(max(float(max_step_s), dt) / dt)))
    c_force = np.zeros(6, dtype=np.float64)
    peak_force_n = 0.0

    def sample_contact_force() -> None:
        nonlocal peak_force_n
        for i in range(int(data.ncon)):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in spoon_geoms and g2 in env_geoms) or (g2 in spoon_geoms and g1 in env_geoms):
                mujoco.mj_contactForce(model, data, i, c_force)
                fmag = float(np.linalg.norm(c_force[:3]))
                if fmag > peak_force_n:
                    peak_force_n = fmag

    sample_contact_force()
    for seg_i in range(len(normed) - 1):
        pa = normed[seg_i]
        pb = normed[seg_i + 1]
        for sub in range(1, n_sub + 1):
            t = sub / float(n_sub)
            pt = _interpolate_pose7(pa, pb, t)
            data.mocap_pos[mocap_id] = pt[:3]
            data.mocap_quat[mocap_id] = pt[3:7]
            mujoco.mj_step(model, data)
            sample_contact_force()

    return float(peak_force_n)


# ---------------------------------------------------------------------------
# 4. Clustering, Manifold Builder, Persistence & CLI
# ---------------------------------------------------------------------------


def _trajectory_feature_vector(rec: TrajectoryRecord) -> np.ndarray:
    """Compute fixed-length geometric + orientation + contact feature vector for clustering."""
    t_len = len(rec.poses)
    idx_8 = np.round(np.linspace(0, max(t_len - 1, 0), 8)).astype(int)
    idx_3 = np.round(np.linspace(0, max(t_len - 1, 0), 3)).astype(int)

    # Pan-relative cup XY/Z trajectory normalized by characteristic pan half-width (~0.08 m)
    pan_origin = np.array([PAN_CENTER_XY[0], PAN_CENTER_XY[1], 0.0], dtype=np.float64)
    rel_cup = (rec.cup_xyz[idx_8] - pan_origin) / 0.08

    # Dish opening normal vectors at start, mid, end (sign-invariant to q vs -q)
    normals = np.array(
        [_quat_to_rotmat(rec.poses[i, 3:7]) @ SPOON_OPENING_LOCAL for i in idx_3],
        dtype=np.float64,
    )

    # Tilt profile & summary
    tilt_profile = rec.cup_tilt_deg[idx_8] / 90.0
    tilt_stats = np.array(
        [float(np.mean(rec.cup_tilt_deg)) / 90.0, float(np.max(rec.cup_tilt_deg)) / 90.0],
        dtype=np.float64,
    )

    # Sliding/contact mode fractions
    modes = rec.contact_modes
    n_m = max(len(modes), 1)
    frac_floor = sum(1 for m in modes if m in ("floor_slide", "floor_and_wall_slide")) / n_m
    frac_wall = sum(1 for m in modes if m in ("wall_slide", "floor_and_wall_slide")) / n_m
    frac_slide = sum(1 for m in modes if m != "free") / n_m
    contact_feats = np.array([1.5 * frac_floor, 1.5 * frac_wall, 1.5 * frac_slide], dtype=np.float64)

    return np.concatenate(
        [
            rel_cup.reshape(-1),
            normals.reshape(-1),
            tilt_profile.reshape(-1),
            tilt_stats,
            contact_feats,
        ]
    )


def _format_cluster_label(
    cluster_id: int,
    dominant_region: str,
    sliding_fraction: float,
    floor_fraction: float,
    wall_fraction: float,
    avg_tilt_deg: float,
) -> str:
    region_nice = dominant_region.replace("_", "-")
    if sliding_fraction < 0.05:
        contact_nice = "free-lift"
    elif floor_fraction >= 0.05 and wall_fraction >= 0.05:
        contact_nice = "floor+wall-slide"
    elif floor_fraction >= wall_fraction:
        contact_nice = "floor-slide"
    else:
        contact_nice = "wall-slide"

    if avg_tilt_deg < 35.0:
        tilt_nice = "cup-up"
    elif avg_tilt_deg < 75.0:
        tilt_nice = "tilted"
    else:
        tilt_nice = "steep"

    return f"C{cluster_id}: {region_nice} {contact_nice} ({tilt_nice})"


def cluster_trajectories(
    trajectories: Sequence[TrajectoryRecord],
    n_clusters: int = 8,
) -> tuple[list[int], list[ClusterSummary]]:
    """Cluster trajectories with Ward hierarchical clustering and build human-readable summaries."""
    n = len(trajectories)
    if n == 0:
        return [], []

    feats = np.stack([_trajectory_feature_vector(rec) for rec in trajectories], axis=0)
    k = max(1, min(int(n_clusters), n))

    if n == 1 or k == 1:
        raw_labels = np.ones(n, dtype=int)
    else:
        z_mat = linkage(feats, method="ward")
        raw_labels = fcluster(z_mat, t=k, criterion="maxclust")

    # Remap to contiguous 0-based cluster IDs ordered by first appearance
    unique_raw: list[int] = []
    for rl in raw_labels:
        rli = int(rl)
        if rli not in unique_raw:
            unique_raw.append(rli)
    remap = {old_id: new_id for new_id, old_id in enumerate(unique_raw)}
    labels = [remap[int(rl)] for rl in raw_labels]

    for rec, lbl in zip(trajectories, labels):
        rec.cluster_id = int(lbl)

    summaries: list[ClusterSummary] = []
    for cid in range(len(unique_raw)):
        members = [i for i, lbl in enumerate(labels) if lbl == cid]
        count = len(members)

        region_counts = Counter(trajectories[i].start_region for i in members)
        dominant_region = sorted(region_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

        all_modes = [m for i in members for m in trajectories[i].contact_modes]
        n_m = max(len(all_modes), 1)
        sliding_frac = sum(1 for m in all_modes if m != "free") / n_m
        floor_frac = sum(1 for m in all_modes if m in ("floor_slide", "floor_and_wall_slide")) / n_m
        wall_frac = sum(1 for m in all_modes if m in ("wall_slide", "floor_and_wall_slide")) / n_m

        all_tilts = np.concatenate([trajectories[i].cup_tilt_deg for i in members])
        avg_tilt = float(np.mean(all_tilts))
        max_tilt = float(np.max(all_tilts))

        centroid = np.mean(feats[members], axis=0)
        dists = [float(np.linalg.norm(feats[i] - centroid)) for i in members]
        rep_idx = members[int(np.argmin(dists))]

        label = _format_cluster_label(
            cluster_id=cid,
            dominant_region=dominant_region,
            sliding_fraction=sliding_frac,
            floor_fraction=floor_frac,
            wall_fraction=wall_frac,
            avg_tilt_deg=avg_tilt,
        )
        summaries.append(
            ClusterSummary(
                cluster_id=cid,
                label=label,
                count=count,
                dominant_start_region=dominant_region,
                sliding_fraction=float(sliding_frac),
                avg_cup_tilt_deg=avg_tilt,
                max_cup_tilt_deg=max_tilt,
                representative_idx=int(rep_idx),
            )
        )

    return labels, summaries


def build_manifold(cfg: ManifoldSearchConfig | None = None) -> ManifoldDataset:
    """Run full inside-out 6-DOF manifold search, telemetry logging, and Ward clustering."""
    cfg = cfg or ManifoldSearchConfig()
    checker = SpoonPanChecker(contact_margin_m=cfg.contact_margin_m)
    starts = sample_interior_poses(
        checker,
        n_poses=cfg.n_starts,
        seed=cfg.seed,
        max_penetration_m=cfg.max_penetration_m,
    )

    rng = np.random.default_rng(cfg.seed + 1009)
    records: list[TrajectoryRecord] = []

    for start_pose, start_region in starts:
        path = search_exit_path(checker, start_pose, rng, cfg)
        if path is None:
            continue

        poses_arr = np.stack(path, axis=0)
        cup_list: list[np.ndarray] = []
        tip_list: list[np.ndarray] = []
        modes_list: list[str] = []
        clear_list: list[float] = []
        tilt_list: list[float] = []

        for p in path:
            pc = checker.check_pose(
                p,
                max_penetration_m=cfg.max_penetration_m,
                slide_tol_m=cfg.slide_tol_m,
            )
            cup_list.append(pc.cup_xyz)
            tip_list.append(pc.tip_xyz)
            modes_list.append(str(pc.contact_mode))
            clear_list.append(float(pc.min_clearance_m))
            tilt_list.append(float(pc.cup_tilt_deg))

        peak_force: float | None = None
        if cfg.verify_dynamics:
            peak_force = verify_path_dynamics(path, max_step_s=cfg.dynamics_max_step_s)

        records.append(
            TrajectoryRecord(
                traj_id=len(records),
                start_region=start_region,
                poses=poses_arr,
                cup_xyz=np.stack(cup_list, axis=0),
                tip_xyz=np.stack(tip_list, axis=0),
                contact_modes=modes_list,
                min_clearances_m=np.asarray(clear_list, dtype=np.float64),
                cup_tilt_deg=np.asarray(tilt_list, dtype=np.float64),
                cluster_id=-1,
                peak_pan_force_n=peak_force,
            )
        )

    _labels, summaries = cluster_trajectories(records, n_clusters=cfg.n_clusters)
    return ManifoldDataset(trajectories=records, cluster_summaries=summaries, config=cfg)


def save_manifold(dataset: ManifoldDataset, out_prefix: Path | str) -> tuple[Path, Path]:
    """Persist `ManifoldDataset` to `<out_prefix>.npz` and `<out_prefix>_meta.json`."""
    prefix = str(out_prefix)
    npz_path = Path(f"{prefix}.npz")
    meta_path = Path(f"{prefix}_meta.json")
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(dataset.trajectories)
    if n > 0:
        poses = np.stack([r.poses for r in dataset.trajectories], axis=0)
        cup_xyz = np.stack([r.cup_xyz for r in dataset.trajectories], axis=0)
        tip_xyz = np.stack([r.tip_xyz for r in dataset.trajectories], axis=0)
        min_clearances_m = np.stack([r.min_clearances_m for r in dataset.trajectories], axis=0)
        cup_tilt_deg = np.stack([r.cup_tilt_deg for r in dataset.trajectories], axis=0)
    else:
        poses = np.zeros((0, 0, 7), dtype=np.float64)
        cup_xyz = np.zeros((0, 0, 3), dtype=np.float64)
        tip_xyz = np.zeros((0, 0, 3), dtype=np.float64)
        min_clearances_m = np.zeros((0, 0), dtype=np.float64)
        cup_tilt_deg = np.zeros((0, 0), dtype=np.float64)

    np.savez_compressed(
        npz_path,
        poses=poses,
        cup_xyz=cup_xyz,
        tip_xyz=tip_xyz,
        min_clearances_m=min_clearances_m,
        cup_tilt_deg=cup_tilt_deg,
    )

    cfg_dict: dict[str, Any] | None = None
    if dataset.config is not None:
        cfg_dict = asdict(dataset.config) if isinstance(dataset.config, ManifoldSearchConfig) else dict(dataset.config)

    meta = {
        "version": 1,
        "n_trajectories": n,
        "config": cfg_dict,
        "cluster_summaries": [
            asdict(s) if isinstance(s, ClusterSummary) else dict(s)
            for s in dataset.cluster_summaries
        ],
        "trajectories": [
            {
                "traj_id": int(r.traj_id),
                "start_region": str(r.start_region),
                "cluster_id": int(r.cluster_id),
                "contact_modes": [str(m) for m in r.contact_modes],
                "peak_pan_force_n": None if r.peak_pan_force_n is None else float(r.peak_pan_force_n),
            }
            for r in dataset.trajectories
        ],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, meta_path


def load_manifold(out_prefix: Path | str) -> ManifoldDataset:
    """Load `ManifoldDataset` from `<out_prefix>.npz` and `<out_prefix>_meta.json`."""
    prefix = str(out_prefix)
    npz_path = Path(f"{prefix}.npz")
    meta_path = Path(f"{prefix}_meta.json")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as arrs:
        poses = arrs["poses"].astype(np.float64)
        cup_xyz = arrs["cup_xyz"].astype(np.float64)
        tip_xyz = arrs["tip_xyz"].astype(np.float64)
        min_clearances_m = arrs["min_clearances_m"].astype(np.float64)
        cup_tilt_deg = arrs["cup_tilt_deg"].astype(np.float64)

    records: list[TrajectoryRecord] = []
    for idx, tmeta in enumerate(meta.get("trajectories", [])):
        pf = tmeta.get("peak_pan_force_n", None)
        records.append(
            TrajectoryRecord(
                traj_id=int(tmeta["traj_id"]),
                start_region=str(tmeta["start_region"]),
                poses=poses[idx].copy(),
                cup_xyz=cup_xyz[idx].copy(),
                tip_xyz=tip_xyz[idx].copy(),
                contact_modes=[str(m) for m in tmeta["contact_modes"]],
                min_clearances_m=min_clearances_m[idx].copy(),
                cup_tilt_deg=cup_tilt_deg[idx].copy(),
                cluster_id=int(tmeta["cluster_id"]),
                peak_pan_force_n=None if pf is None else float(pf),
            )
        )

    summaries = [
        ClusterSummary(
            cluster_id=int(s["cluster_id"]),
            label=str(s["label"]),
            count=int(s["count"]),
            dominant_start_region=str(s["dominant_start_region"]),
            sliding_fraction=float(s["sliding_fraction"]),
            avg_cup_tilt_deg=float(s["avg_cup_tilt_deg"]),
            max_cup_tilt_deg=float(s["max_cup_tilt_deg"]),
            representative_idx=int(s["representative_idx"]),
        )
        for s in meta.get("cluster_summaries", [])
    ]

    cfg_raw = meta.get("config")
    cfg = ManifoldSearchConfig(**cfg_raw) if isinstance(cfg_raw, dict) else None
    return ManifoldDataset(trajectories=records, cluster_summaries=summaries, config=cfg)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and save a clustered 6-DOF spoon-in-pan movement manifold.",
    )
    parser.add_argument("--n-starts", type=int, default=60, help="Number of interior starting poses to sample.")
    parser.add_argument("--n-clusters", type=int, default=8, help="Target number of Ward trajectory clusters.")
    parser.add_argument("--n-waypoints", type=int, default=32, help="Resampled waypoints per trajectory.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--max-penetration-m", type=float, default=0.0005, help="Max allowed pan penetration (m).")
    parser.add_argument("--slide-tol-m", type=float, default=0.0015, help="Sliding contact classification threshold (m).")
    parser.add_argument("--verify-dynamics", action="store_true", help="Run compliant MuJoCo force check per path.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("simulation/runs/spoon_manifold"),
        help="Output prefix (writes <out>.npz and <out>_meta.json).",
    )
    args = parser.parse_args(argv)

    cfg = ManifoldSearchConfig(
        n_starts=args.n_starts,
        n_clusters=args.n_clusters,
        n_waypoints=args.n_waypoints,
        seed=args.seed,
        max_penetration_m=args.max_penetration_m,
        slide_tol_m=args.slide_tol_m,
        verify_dynamics=args.verify_dynamics,
    )
    dataset = build_manifold(cfg)
    npz_path, meta_path = save_manifold(dataset, args.out)

    print(
        f"Saved {len(dataset.trajectories)}/{cfg.n_starts} trajectories "
        f"in {len(dataset.cluster_summaries)} clusters -> {npz_path}, {meta_path}"
    )
    for s in dataset.cluster_summaries:
        print(
            f"  [{s.cluster_id}] {s.label} | n={s.count} | slide={s.sliding_fraction:.2f} | "
            f"tilt={s.avg_cup_tilt_deg:.1f}° (max {s.max_cup_tilt_deg:.1f}°) | rep={s.representative_idx}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
