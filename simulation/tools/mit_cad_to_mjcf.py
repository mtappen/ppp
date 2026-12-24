#!/usr/bin/env python3
"""Direct MitCAD JSON v2 (.mitcad) to MuJoCo MJCF compiler.

Compiles a checked-in MitCAD v2 JSON document directly into a MuJoCo MJCF XML
file using SI-unit primitive geoms (box, cylinder), kinematic as-built joints,
and exact hollow collision decompositions for the hotel pan, table bowl, and
concave serving spoon.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

MM_TO_M = 0.001

# Fallback joint limits in SI units (meters for prismatic, radians for revolute)
DEFAULT_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "Gantry_X": (-0.135, 0.175),
    "Gantry_Y": (-0.425, 0.345),
    "Shoulder_Pitch": (math.radians(-75.0), math.radians(75.0)),
    "Arm_Twist": (math.radians(-180.0), math.radians(180.0)),
    "Wrist_Pitch": (math.radians(-105.0), math.radians(105.0)),
    "Wrist_Roll": (math.radians(-180.0), math.radians(180.0)),
    "Claw_Open_L": (0.0, 0.025),
    "Claw_Open_R": (0.0, 0.025),
}

# Actuator gains (kp, kv, forcerange) for the 6 active DOFs (matches sc_to_mjcf.py)
ACTUATOR_SPECS: dict[str, tuple[float, float, float]] = {
    "Gantry_X": (400.0, 40.0, 80.0),
    "Gantry_Y": (400.0, 40.0, 80.0),
    "Shoulder_Pitch": (120.0, 12.0, 40.0),
    "Arm_Twist": (60.0, 6.0, 20.0),
    "Wrist_Pitch": (40.0, 4.0, 15.0),
    "Wrist_Roll": (30.0, 3.0, 12.0),
}

LINK_MASS_MAP: dict[str, float] = {
    "Gantry_X_Stage": 3.5,
    "Gantry_Y_Stage": 2.0,
    "Shoulder_Link": 1.2,
    "Arm_Twist_Link": 0.6,
    "Wrist_Pitch_Link": 0.35,
    "Claw_Roll_Link": 0.25,
    "Claw_Jaw_L": 0.05,
    "Claw_Jaw_R": 0.05,
    "Spoon_Assembly": 0.12,
}

DEFAULT_RGBA: tuple[float, float, float, float] = (0.70, 0.70, 0.70, 1.0)
_LEADING_NUM_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")


@dataclass
class PrimitiveGeomSpec:
    name: str
    geom_type: str  # "box" or "cylinder"
    pos_m: np.ndarray  # (3,) world position in meters
    x_axis: np.ndarray  # (3,) unit vector
    y_axis: np.ndarray  # (3,) unit vector
    size_m: tuple[float, ...]  # (hx, hy, hz) for box; (radius, half_height) for cylinder
    rgba: tuple[float, float, float, float]
    feature_name: str = ""
    operation: str = "new_body"


@dataclass
class JointSpec:
    name: str
    kind: str  # "slider", "revolute", "rigid"
    parent_comp: str
    child_comp: str
    origin_m: np.ndarray | None  # (3,) world frame in meters (None for rigid without frame_override)
    axis: np.ndarray  # (3,) unit vector
    limits: tuple[float, float] | None = None


@dataclass
class LinkSpec:
    uid: str
    name: str
    origin_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    geoms: list[PrimitiveGeomSpec] = field(default_factory=list)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError(f"Cannot normalize zero vector: {v}")
    return v / n


def _orthonormal_axes(x_raw: list[float], z_raw: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal (x_axis, y_axis, z_axis) from plane x_axis and normal (z_axis)."""
    z_axis = _normalize(np.array(z_raw, dtype=np.float64))
    x_axis = np.array(x_raw, dtype=np.float64)
    x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
    x_axis = _normalize(x_axis)
    y_axis = _normalize(np.cross(z_axis, x_axis))
    return x_axis, y_axis, z_axis


def _resolve_param_value_si(param: dict[str, Any]) -> float:
    """Convert a MitCAD parameter entry to SI units (meters or radians).

    Note: MitCAD v2 stores angle parameters with unit='deg' while `value` is
    already in radians (e.g. expression='-90 deg', value=-1.5707963...). We
    detect whether `value` is already converted by checking against `expression`
    so we never double-convert radians.
    """
    val = float(param["value"])
    unit = str(param.get("unit", "")).strip().lower()
    if unit == "mm":
        return val * MM_TO_M
    if unit == "m":
        return val
    if unit == "deg":
        expr = str(param.get("expression", ""))
        m = _LEADING_NUM_RE.match(expr)
        if m is not None:
            expr_deg = float(m.group(1))
            if abs(val - math.radians(expr_deg)) <= 1e-4:
                return val
            if abs(val - expr_deg) <= 1e-4:
                return math.radians(val)
        return val if abs(val) <= 2.0 * math.pi + 1e-3 else math.radians(val)
    return val


def resolve_parameters(doc: dict[str, Any]) -> dict[str, float]:
    """Resolve all MitCAD parameters into a {name: float_si} mapping."""
    return {str(p["name"]): _resolve_param_value_si(p) for p in doc.get("parameters", [])}


def _resolve_length(val_or_ref: str | int | float, params_si: dict[str, float]) -> float:
    if isinstance(val_or_ref, str):
        if val_or_ref in params_si:
            return params_si[val_or_ref]
        return float(val_or_ref) * MM_TO_M
    return float(val_or_ref) * MM_TO_M


def _resolve_scalar(val_or_ref: str | int | float, params_si: dict[str, float]) -> float:
    if isinstance(val_or_ref, str):
        if val_or_ref in params_si:
            return params_si[val_or_ref]
        return float(val_or_ref)
    return float(val_or_ref)


def _format_vec(v: np.ndarray | tuple[float, ...], precision: int = 5) -> str:
    fmt = f"{{:.{precision}f}}"
    return " ".join(fmt.format(float(x)) for x in v)


def _extract_feature_box_bounds_m(
    feat: dict[str, Any], params_si: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return axis-aligned world (min_xyz, max_xyz) in meters for a box feature."""
    plane = feat["plane"]
    x_axis, y_axis, z_axis = _orthonormal_axes(plane["x_axis"], plane["normal"])
    origin = np.array(plane["origin"], dtype=np.float64) * MM_TO_M
    corner = np.array(feat.get("corner", [0.0, 0.0]), dtype=np.float64) * MM_TO_M
    length = _resolve_length(feat["length"], params_si)
    width = _resolve_length(feat["width"], params_si)
    height = _resolve_length(feat["height"], params_si)

    corners = []
    for dx in (corner[0], corner[0] + length):
        for dy in (corner[1], corner[1] + width):
            for dz in (0.0, height):
                corners.append(origin + dx * x_axis + dy * y_axis + dz * z_axis)
    pts = np.array(corners, dtype=np.float64)
    return pts.min(axis=0), pts.max(axis=0)


def _extract_spoon_bowl_specs(
    features_by_uid: dict[str, dict[str, Any]], params_si: dict[str, float]
) -> dict[str, float] | None:
    """Extract stadium bowl dimensions (in world meters) from SpoonBowlOuter/InnerCut features."""
    outer_ext = next((f for f in features_by_uid.values() if f.get("name") == "SpoonBowlOuter"), None)
    inner_ext = next((f for f in features_by_uid.values() if f.get("name") == "SpoonBowlInnerCut"), None)
    if outer_ext is None or inner_ext is None:
        return None

    def _parse_slot(ext_feat: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
        sketch_uid = ext_feat["profiles"][0]["sketch"]
        sketch = features_by_uid[sketch_uid]
        plane = features_by_uid[sketch["plane"]]["definition"]
        z0 = float(plane["origin"][2]) * MM_TO_M
        dist = _resolve_length(ext_feat["extent"]["distance"], params_si)
        pts = {e["id"]: np.array(e["at"], dtype=np.float64) * MM_TO_M for e in sketch["entities"] if e["type"] == "point"}
        arcs = [e for e in sketch["entities"] if e["type"] == "arc"]
        centers = [pts[a["center"]] for a in arcs]
        radius = float(np.linalg.norm(pts[arcs[0]["start"]] - pts[arcs[0]["center"]]))
        ys = sorted(float(c[1]) for c in centers)
        cx = float(centers[0][0])
        return cx, ys[0], ys[-1], radius, z0, z0 + dist

    cx_out, y1_out, y2_out, r_out, z_bot, z_top = _parse_slot(outer_ext)
    _cx_in, _y1_in, _y2_in, r_in, z_in_bot, _z_in_top = _parse_slot(inner_ext)
    return {
        "cx": cx_out,
        "y1": y1_out,
        "y2": y2_out,
        "r_out": r_out,
        "r_in": r_in,
        "z_bot": z_bot,
        "z_floor_top": z_in_bot,
        "z_rim_top": z_top,
    }


def load_mitcad(
    mitcad_path: Path,
) -> tuple[
    dict[str, LinkSpec],
    list[JointSpec],
    str,
    dict[str, dict[str, Any]],
    dict[str, float],
    dict[str, tuple[float, float, float, float]],
]:
    """Parse a MitCAD v2 JSON file into links, joints, and geometry metadata."""
    doc = json.loads(mitcad_path.read_text(encoding="utf-8"))
    if doc.get("format") != "mitcad":
        raise ValueError(f"Unsupported file format {doc.get('format')!r} in {mitcad_path}; expected 'mitcad'")

    params_si = resolve_parameters(doc)

    # Appearances: id -> (r, g, b, a)
    appearances: dict[str, tuple[float, float, float, float]] = {}
    for app in doc.get("appearances", []):
        rgb = app.get("base_color", [0.7, 0.7, 0.7])
        opacity = float(app.get("opacity", 1.0))
        appearances[str(app["id"])] = (float(rgb[0]), float(rgb[1]), float(rgb[2]), opacity)

    # Body uid -> appearance id
    body_appearance: dict[str, str] = {}
    for b in doc.get("bodies", []):
        if "appearance" in b:
            body_appearance[str(b["uid"])] = str(b["appearance"])

    # Components & occurrences
    comp_uid_to_name: dict[str, str] = {str(c["uid"]): str(c["name"]) for c in doc.get("components", [])}
    links: dict[str, LinkSpec] = {
        name: LinkSpec(uid=uid, name=name) for uid, name in comp_uid_to_name.items()
    }
    occ_to_comp: dict[str, str] = {
        str(o["uid"]): comp_uid_to_name[str(o["component"])] for o in doc.get("occurrences", [])
    }
    root_comp = next(
        (comp_uid_to_name[str(o["component"])] for o in doc.get("occurrences", []) if o.get("grounded")),
        "Base_Frame",
    )

    features = doc.get("features", [])
    features_by_uid: dict[str, dict[str, Any]] = {str(f["uid"]): f for f in features if "uid" in f}

    # Parse primitive features (box, cylinder) per component
    last_rgba_by_comp: dict[str, tuple[float, float, float, float]] = {}
    for feat in features:
        ftype = feat.get("type")
        if ftype not in ("box", "cylinder"):
            continue
        op = str(feat.get("operation", "new_body"))
        if op == "cut":
            continue
        comp_uid = str(feat.get("component", ""))
        if comp_uid not in comp_uid_to_name:
            continue
        comp_name = comp_uid_to_name[comp_uid]
        fuid = str(feat["uid"])
        fname = str(feat.get("name", fuid))

        # Resolve appearance
        app_id = body_appearance.get(f"{fuid}.b0")
        if app_id is None:
            for part in feat.get("participants", []) or []:
                if str(part) in body_appearance:
                    app_id = body_appearance[str(part)]
                    break
        if app_id is not None and app_id in appearances:
            rgba = appearances[app_id]
            last_rgba_by_comp[comp_uid] = rgba
        else:
            rgba = last_rgba_by_comp.get(comp_uid, DEFAULT_RGBA)

        plane = feat["plane"]
        x_axis, y_axis, z_axis = _orthonormal_axes(plane["x_axis"], plane["normal"])
        origin = np.array(plane["origin"], dtype=np.float64) * MM_TO_M

        if ftype == "box":
            corner = np.array(feat.get("corner", [0.0, 0.0]), dtype=np.float64) * MM_TO_M
            length = _resolve_length(feat["length"], params_si)
            width = _resolve_length(feat["width"], params_si)
            height = _resolve_length(feat["height"], params_si)
            center = (
                origin
                + (corner[0] + 0.5 * length) * x_axis
                + (corner[1] + 0.5 * width) * y_axis
                + (0.5 * height) * z_axis
            )
            size_m = (max(0.5 * abs(length), 1e-4), max(0.5 * abs(width), 1e-4), max(0.5 * abs(height), 1e-4))
            links[comp_name].geoms.append(
                PrimitiveGeomSpec(
                    name=f"vis_{fname}",
                    geom_type="box",
                    pos_m=center,
                    x_axis=x_axis,
                    y_axis=y_axis,
                    size_m=size_m,
                    rgba=rgba,
                    feature_name=fname,
                    operation=op,
                )
            )
        else:  # cylinder
            c2 = np.array(feat.get("center", [0.0, 0.0]), dtype=np.float64) * MM_TO_M
            diameter = _resolve_length(feat["diameter"], params_si)
            height = _resolve_length(feat["height"], params_si)
            center = origin + c2[0] * x_axis + c2[1] * y_axis + (0.5 * height) * z_axis
            size_m = (max(0.5 * abs(diameter), 1e-4), max(0.5 * abs(height), 1e-4))
            links[comp_name].geoms.append(
                PrimitiveGeomSpec(
                    name=f"vis_{fname}",
                    geom_type="cylinder",
                    pos_m=center,
                    x_axis=x_axis,
                    y_axis=y_axis,
                    size_m=size_m,
                    rgba=rgba,
                    feature_name=fname,
                    operation=op,
                )
            )

    # Parse as_built_joint features
    joints: list[JointSpec] = []
    for feat in features:
        if feat.get("type") != "as_built_joint":
            continue
        jname = str(feat["name"])
        kind = str(feat["kind"])
        child_comp = occ_to_comp[str(feat["a"])]
        parent_comp = occ_to_comp[str(feat["b"])]

        frame_override = (feat.get("origin") or {}).get("frame_override")
        origin_m: np.ndarray | None = None
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if frame_override is not None:
            origin_m = np.array(frame_override["origin"], dtype=np.float64) * MM_TO_M
            x_ax, y_ax, z_ax = _orthonormal_axes(frame_override["x_axis"], frame_override["z_axis"])
            if kind == "slider":
                slide_axis = str(feat.get("slide_axis", "")).lower()
                if not slide_axis:
                    lim_keys = list((feat.get("limits") or {}).keys())
                    if lim_keys and lim_keys[0] in ("tx", "ty", "tz"):
                        slide_axis = lim_keys[0][1]
                    else:
                        slide_axis = "z"
                axis = {"x": x_ax, "y": y_ax, "z": z_ax}[slide_axis]
            elif kind == "revolute":
                lim_keys = list((feat.get("limits") or {}).keys())
                rot_axis = lim_keys[0][1] if (lim_keys and lim_keys[0] in ("rx", "ry", "rz")) else "z"
                axis = {"x": x_ax, "y": y_ax, "z": z_ax}[rot_axis]

        # Resolve joint limits from MitCAD parameters, falling back to DEFAULT_JOINT_LIMITS
        limits: tuple[float, float] | None = None
        raw_limits = feat.get("limits") or {}
        if raw_limits:
            first_dof = next(iter(raw_limits.values()))
            if isinstance(first_dof, dict) and "min" in first_dof and "max" in first_dof:
                lo = _resolve_scalar(first_dof["min"], params_si)
                hi = _resolve_scalar(first_dof["max"], params_si)
                limits = (lo, hi)
        if limits is None and kind != "rigid":
            limits = DEFAULT_JOINT_LIMITS.get(jname)

        joints.append(
            JointSpec(
                name=jname,
                kind=kind,
                parent_comp=parent_comp,
                child_comp=child_comp,
                origin_m=origin_m,
                axis=axis,
                limits=limits,
            )
        )

    # Propagate link origins down the kinematic tree
    children_of: dict[str, list[JointSpec]] = {name: [] for name in links}
    for j in joints:
        children_of[j.parent_comp].append(j)

    def _assign_origins(comp_name: str, origin: np.ndarray) -> None:
        links[comp_name].origin_m = origin.copy()
        for cj in children_of.get(comp_name, []):
            child_origin = cj.origin_m if cj.origin_m is not None else origin
            _assign_origins(cj.child_comp, child_origin)

    _assign_origins(root_comp, np.zeros(3, dtype=np.float64))

    return links, joints, root_comp, features_by_uid, params_si, appearances


def _add_worktable_collision(
    parent_el: ET.Element,
    worktable_feat: dict[str, Any],
    params_si: dict[str, float],
    link_origin: np.ndarray,
) -> None:
    pmin, pmax = _extract_feature_box_bounds_m(worktable_feat, params_si)
    pos = 0.5 * (pmin + pmax) - link_origin
    size = 0.5 * (pmax - pmin)
    ET.SubElement(
        parent_el,
        "geom",
        {
            "name": "worktable_col",
            "type": "box",
            "pos": _format_vec(pos),
            "size": _format_vec(size),
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "friction": "0.5 0.02 0.005",
        },
    )


def _add_hotel_pan_geoms(
    parent_el: ET.Element,
    pan_feat: dict[str, Any],
    cavity_feat: dict[str, Any] | None,
    lip_feat: dict[str, Any] | None,
    params_si: dict[str, float],
    link_origin: np.ndarray,
    rgba: tuple[float, float, float, float],
) -> None:
    """Emit hollow visual and collision geometry for Quarter_Hotel_Pan."""
    pmin, pmax = _extract_feature_box_bounds_m(pan_feat, params_si)
    wx_min, wy_min, z_min = float(pmin[0]), float(pmin[1]), float(pmin[2])
    wx_max, wy_max, z_max = float(pmax[0]), float(pmax[1]), float(pmax[2])

    floor_thick = 0.003
    wall = 0.004  # 4 mm collision wall prevents tunneling
    if cavity_feat is not None:
        cmin, _cmax = _extract_feature_box_bounds_m(cavity_feat, params_si)
        floor_thick = max(float(cmin[2]) - z_min, 0.002)

    cx = 0.5 * (wx_min + wx_max) - float(link_origin[0])
    cy = 0.5 * (wy_min + wy_max) - float(link_origin[1])
    cz = 0.5 * (z_min + z_max) - float(link_origin[2])
    hx = 0.5 * (wx_max - wx_min)
    hy = 0.5 * (wy_max - wy_min)
    hz = 0.5 * (z_max - z_min)

    boxes = [
        ("pan_floor", (cx, cy, z_min - float(link_origin[2]) + 0.5 * floor_thick), (hx, hy, 0.5 * floor_thick)),
        ("pan_wall_left", (wx_min - float(link_origin[0]) + 0.5 * wall, cy, cz), (0.5 * wall, hy, hz)),
        ("pan_wall_right", (wx_max - float(link_origin[0]) - 0.5 * wall, cy, cz), (0.5 * wall, hy, hz)),
        ("pan_wall_front", (cx, wy_min - float(link_origin[1]) + 0.5 * wall, cz), (hx, 0.5 * wall, hz)),
        ("pan_wall_back", (cx, wy_max - float(link_origin[1]) - 0.5 * wall, cz), (hx, 0.5 * wall, hz)),
    ]
    rgba_str = f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}"
    for name, pos, size in boxes:
        # Hollow visual geom
        ET.SubElement(
            parent_el,
            "geom",
            {
                "name": f"vis_{name}",
                "type": "box",
                "pos": _format_vec(pos),
                "size": _format_vec(size),
                "rgba": rgba_str,
                "group": "0",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        # Collision geom
        ET.SubElement(
            parent_el,
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": _format_vec(pos),
                "size": _format_vec(size),
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.45 0.02 0.005",
                "solref": "0.006 1.0",
                "solimp": "0.9 0.95 0.001",
            },
        )

    # Visual hollow flange lip around top rim if present
    if lip_feat is not None:
        lmin, lmax = _extract_feature_box_bounds_m(lip_feat, params_si)
        lx_min, ly_min, lz_min = float(lmin[0]), float(lmin[1]), float(lmin[2])
        lx_max, ly_max, lz_max = float(lmax[0]), float(lmax[1]), float(lmax[2])
        lcz = 0.5 * (lz_min + lz_max) - float(link_origin[2])
        lhz = max(0.5 * (lz_max - lz_min), 0.001)
        flange_x = max(wx_min - lx_min, 0.002)
        flange_y = max(wy_min - ly_min, 0.002)
        lip_boxes = [
            ("vis_pan_lip_left", (lx_min + 0.5 * flange_x - float(link_origin[0]), cy, lcz), (0.5 * flange_x, 0.5 * (ly_max - ly_min), lhz)),
            ("vis_pan_lip_right", (lx_max - 0.5 * flange_x - float(link_origin[0]), cy, lcz), (0.5 * flange_x, 0.5 * (ly_max - ly_min), lhz)),
            ("vis_pan_lip_front", (cx, ly_min + 0.5 * flange_y - float(link_origin[1]), lcz), (0.5 * (lx_max - lx_min), 0.5 * flange_y, lhz)),
            ("vis_pan_lip_back", (cx, ly_max - 0.5 * flange_y - float(link_origin[1]), lcz), (0.5 * (lx_max - lx_min), 0.5 * flange_y, lhz)),
        ]
        for name, pos, size in lip_boxes:
            ET.SubElement(
                parent_el,
                "geom",
                {
                    "name": name,
                    "type": "box",
                    "pos": _format_vec(pos),
                    "size": _format_vec(size),
                    "rgba": rgba_str,
                    "group": "0",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )


def _add_table_bowl_geoms(
    parent_el: ET.Element,
    bowl_feat: dict[str, Any],
    cavity_feat: dict[str, Any] | None,
    params_si: dict[str, float],
    link_origin: np.ndarray,
    rgba: tuple[float, float, float, float],
) -> None:
    """Emit hollow cylindrical visual and collision geometry (floor + 24-segment ring) for Table_Bowl."""
    origin = np.array(bowl_feat["plane"]["origin"], dtype=np.float64) * MM_TO_M
    c2 = np.array(bowl_feat.get("center", [0.0, 0.0]), dtype=np.float64) * MM_TO_M
    cx = float(origin[0] + c2[0] - link_origin[0])
    cy = float(origin[1] + c2[1] - link_origin[1])
    z_min = float(origin[2] - link_origin[2])
    height = _resolve_length(bowl_feat["height"], params_si)
    z_max = z_min + height
    r_outer = 0.5 * _resolve_length(bowl_feat["diameter"], params_si)

    wall = 0.005
    floor_thick = 0.005
    if cavity_feat is not None:
        r_inner = 0.5 * _resolve_length(cavity_feat["diameter"], params_si)
        wall = max(r_outer - r_inner, 0.004)
        cav_z = float(cavity_feat["plane"]["origin"][2]) * MM_TO_M - float(link_origin[2])
        floor_thick = max(cav_z - z_min, 0.003)

    r_mid = r_outer - 0.5 * wall
    hz = 0.5 * (z_max - z_min)
    cz = 0.5 * (z_min + z_max)
    rgba_str = f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}"

    # Bottom cylinder (visual + collision)
    floor_pos = f"{cx:.5f} {cy:.5f} {z_min + 0.5 * floor_thick:.5f}"
    floor_size = f"{r_outer - 0.002:.5f} {0.5 * floor_thick:.5f}"
    ET.SubElement(
        parent_el,
        "geom",
        {
            "name": "vis_bowl_floor",
            "type": "cylinder",
            "pos": floor_pos,
            "size": floor_size,
            "rgba": rgba_str,
            "group": "0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        parent_el,
        "geom",
        {
            "name": "bowl_floor",
            "type": "cylinder",
            "pos": floor_pos,
            "size": floor_size,
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "friction": "0.45 0.02 0.005",
            "solref": "0.006 1.0",
        },
    )

    # 24-segment cylindrical wall ring (visual + collision)
    n_seg = 24
    seg_half_len = r_mid * math.pi / n_seg + 0.001
    for i in range(n_seg):
        theta = 2.0 * math.pi * i / n_seg
        px = cx + r_mid * math.cos(theta)
        py = cy + r_mid * math.sin(theta)
        seg_pos = f"{px:.5f} {py:.5f} {cz:.5f}"
        seg_euler = f"0 0 {theta:.5f}"
        seg_size = f"{0.5 * wall:.5f} {seg_half_len:.5f} {hz:.5f}"
        ET.SubElement(
            parent_el,
            "geom",
            {
                "name": f"vis_bowl_wall_{i:02d}",
                "type": "box",
                "pos": seg_pos,
                "euler": seg_euler,
                "size": seg_size,
                "rgba": rgba_str,
                "group": "0",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        ET.SubElement(
            parent_el,
            "geom",
            {
                "name": f"bowl_wall_{i:02d}",
                "type": "box",
                "pos": seg_pos,
                "euler": seg_euler,
                "size": seg_size,
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.45 0.02 0.005",
                "solref": "0.006 1.0",
            },
        )


def _rotmat_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 right-handed rotation matrix into a unit quaternion (w, x, y, z)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (float(R[2, 1]) - float(R[1, 2])) / s
        y = (float(R[0, 2]) - float(R[2, 0])) / s
        z = (float(R[1, 0]) - float(R[0, 1])) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + float(R[0, 0]) - float(R[1, 1]) - float(R[2, 2]))
        w = (float(R[2, 1]) - float(R[1, 2])) / s
        x = 0.25 * s
        y = (float(R[0, 1]) + float(R[1, 0])) / s
        z = (float(R[0, 2]) + float(R[2, 0])) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + float(R[1, 1]) - float(R[0, 0]) - float(R[2, 2]))
        w = (float(R[0, 2]) - float(R[2, 0])) / s
        x = (float(R[0, 1]) + float(R[1, 0])) / s
        y = 0.25 * s
        z = (float(R[1, 2]) + float(R[2, 1])) / s
    else:
        s = 2.0 * math.sqrt(1.0 + float(R[2, 2]) - float(R[0, 0]) - float(R[1, 1]))
        w = (float(R[1, 0]) - float(R[0, 1])) / s
        x = (float(R[0, 2]) + float(R[2, 0])) / s
        y = (float(R[1, 2]) + float(R[2, 1])) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / norm, x / norm, y / norm, z / norm)


def _add_serving_spoon_geoms(
    parent_el: ET.Element,
    handle_feat: dict[str, Any] | None,
    bowl_spec: dict[str, float] | None,
    params_si: dict[str, float],
    link_origin: np.ndarray,
    rgba: tuple[float, float, float, float],
) -> None:
    """Emit collision handle (`spoon_handle_col`) and smooth concave dish (`spoon_cup_*`) geoms.

    Models a stamped stainless-steel serving spoon with a smooth concave depression and
    thin (~1.6 mm) flared edges all 360° around (no vertical side walls), enabling low-force
    slicing from both the front (-Y) and either side (±X).
    """
    if handle_feat is not None:
        hmin, hmax = _extract_feature_box_bounds_m(handle_feat, params_si)
        hpos = 0.5 * (hmin + hmax) - link_origin
        hsize = np.maximum(0.5 * (hmax - hmin), 0.002)
        ET.SubElement(
            parent_el,
            "geom",
            {
                "name": "spoon_handle_col",
                "type": "box",
                "pos": _format_vec(hpos),
                "size": _format_vec(hsize),
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.45 0.02 0.005",
            },
        )

    if bowl_spec is None:
        return

    cx_w = bowl_spec["cx"]
    y1_w = bowl_spec["y1"]  # front arc center (-0.198)
    y2_w = bowl_spec["y2"]  # back arc center (-0.167)
    r_out = bowl_spec["r_out"]  # 0.027
    z_bot = bowl_spec["z_bot"]  # 0.128
    z_rim_top = bowl_spec["z_rim_top"]  # 0.142

    ox, oy, oz = float(link_origin[0]), float(link_origin[1]), float(link_origin[2])
    cx = cx_w - ox
    cy = 0.5 * (y1_w + y2_w) - oy

    rx = float(r_out)
    ry = 0.5 * abs(y2_w - y1_w) + float(r_out)
    body_hz = 0.0011  # 2.2 mm thin stainless-steel body
    rim_hz = 0.0008   # 1.6 mm thin flared slicing rim all 360° around
    z_rim_mid = (z_rim_top - oz) - rim_hz
    z_center_mid = (z_bot - oz) + body_hz
    depth = max(z_rim_mid - z_center_mid, 0.010)

    def dish_point(r: float, theta: float) -> np.ndarray:
        # Teardrop oval: slightly slimmer near handle (+Y, sin>0), fuller toward front nose (-Y, sin<0)
        taper = 1.0 - 0.12 * math.sin(theta)
        px = cx + r * rx * taper * math.cos(theta)
        py = cy + r * ry * math.sin(theta)
        # Smooth stamped-spoon concavity: clear bowl depression in center, flaring smoothly to thin edge
        rc = max(0.0, min(1.0, r))
        prof = 0.55 * (1.0 - rc * rc) + 0.45 * 0.5 * (1.0 + math.cos(math.pi * rc))
        pz = z_rim_mid - depth * prof
        return np.array([px, py, pz], dtype=np.float64)

    # Tiles: (pos, size, quat_or_None, visual_rgba)
    cup_tiles: list[
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float] | None, str]
    ] = []

    base_r, base_g, base_b, base_a = rgba

    def shaded_rgba(scale: float) -> str:
        return (
            f"{min(1.0, base_r * scale):.3f} "
            f"{min(1.0, base_g * scale):.3f} "
            f"{min(1.0, base_b * scale):.3f} "
            f"{base_a:.3f}"
        )

    # 1. Center oval depression floor plate (r in [0, 0.31])
    cup_tiles.append(
        (
            (cx, cy, z_rim_mid - depth * 0.97),
            (0.31 * rx, 0.31 * ry, body_hz),
            None,
            shaded_rgba(0.80),
        )
    )

    # 2. Three concentric rings of thin surface-tangent plates (zero vertical side walls)
    rings = [
        (0.24, 0.54, 16, body_hz, shaded_rgba(0.88), False),
        (0.50, 0.78, 24, 0.0010, shaded_rgba(0.95), False),
        (0.74, 1.00, 32, rim_hz, shaded_rgba(1.04), True),
    ]
    eps_r = 1e-4
    eps_t = 1e-4
    for r0, r1, n_seg, tile_hz, tile_rgba, is_rim in rings:
        rm = 0.5 * (r0 + r1)
        dtheta = 2.0 * math.pi / n_seg
        for i in range(n_seg):
            tm = (i + 0.5) * dtheta
            p_mid = dish_point(rm, tm)
            p_in = dish_point(r0, tm)
            p_out = dish_point(r1, tm)
            p_prev = dish_point(rm, tm - 0.5 * dtheta)
            p_next = dish_point(rm, tm + 0.5 * dtheta)

            vr = dish_point(rm + eps_r, tm) - dish_point(rm - eps_r, tm)
            vt = dish_point(rm, tm + eps_t) - dish_point(rm, tm - eps_t)
            ex = _normalize(vr)
            ey = _normalize(vt - np.dot(vt, ex) * ex)
            ez = _normalize(np.cross(ex, ey))
            R = np.column_stack([ex, ey, ez])

            half_rad = 0.5 * float(np.linalg.norm(p_out - p_in)) + 0.0008
            half_tan = 0.5 * float(np.linalg.norm(p_next - p_prev)) + (0.0001 if is_rim else 0.0008)
            cup_tiles.append(
                (
                    (float(p_mid[0]), float(p_mid[1]), float(p_mid[2])),
                    (half_rad, half_tan, tile_hz),
                    _rotmat_to_quat(R),
                    tile_rgba,
                )
            )

    for idx, (pos, size, quat, tile_rgba) in enumerate(cup_tiles):
        base_attrs: dict[str, str] = {
            "type": "box",
            "pos": _format_vec(pos),
            "size": _format_vec(size),
        }
        if quat is not None:
            base_attrs["quat"] = f"{quat[0]:.5f} {quat[1]:.5f} {quat[2]:.5f} {quat[3]:.5f}"

        # Visual copy
        ET.SubElement(
            parent_el,
            "geom",
            {
                **base_attrs,
                "name": f"vis_spoon_cup_{idx:02d}",
                "rgba": tile_rgba,
                "group": "0",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        # Collision tile (discovered by CohesiveDEMKernel via `spoon_cup_` prefix)
        ET.SubElement(
            parent_el,
            "geom",
            {
                **base_attrs,
                "name": f"spoon_cup_{idx:02d}",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.50 0.03 0.005",
                "solref": "0.006 1.0",
                "solimp": "0.9 0.95 0.001",
            },
        )


def build_mjcf(mitcad_path: Path, out_xml: Path) -> Path:
    """Compile MitCAD JSON v2 (.mitcad) directly into a MuJoCo MJCF XML file."""
    links, joints, root_comp, features_by_uid, params_si, appearances = load_mitcad(mitcad_path)

    children_of: dict[str, list[JointSpec]] = {name: [] for name in links}
    joint_by_name: dict[str, JointSpec] = {}
    for j in joints:
        children_of[j.parent_comp].append(j)
        joint_by_name[j.name] = j

    features_by_name: dict[str, dict[str, Any]] = {
        str(f.get("name", "")): f for f in features_by_uid.values() if f.get("name")
    }
    spoon_bowl_spec = _extract_spoon_bowl_specs(features_by_uid, params_si)

    root = ET.Element("mujoco", {"model": "gantry_scoop_robot"})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(
        root,
        "option",
        {"timestep": "0.002", "gravity": "0 0 -9.81", "integrator": "implicitfast", "cone": "pyramidal"},
    )
    ET.SubElement(root, "size", {"memory": "256M"})

    visual = ET.SubElement(root, "visual")
    ET.SubElement(
        visual,
        "headlight",
        {"diffuse": "0.45 0.45 0.45", "ambient": "0.28 0.28 0.28", "specular": "0.08 0.08 0.08"},
    )
    ET.SubElement(visual, "rgba", {"haze": "0.15 0.25 0.35 1"})
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "960"})

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.92 0.94 0.97",
            "rgb2": "0.75 0.80 0.86",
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
            "rgb1": "0.85 0.87 0.90",
            "rgb2": "0.78 0.81 0.85",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "floor_mat", "texture": "grid_tex", "texrepeat": "6 6", "reflectance": "0.1"},
    )

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "0.3 -0.2 1.4", "dir": "-0.2 0.1 -1", "diffuse": "0.55 0.55 0.55", "castshadow": "false"},
    )
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "-0.4 -0.5 1.1", "dir": "0.3 0.2 -1", "diffuse": "0.30 0.30 0.30", "castshadow": "false"},
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "ground_floor",
            "type": "plane",
            "size": "2 2 0.05",
            "pos": "0 0 0",
            "material": "floor_mat",
            "contype": "1",
            "conaffinity": "1",
        },
    )

    # Cameras matching sc_to_mjcf.py and milestone1_scoop.py
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "overhead_cam",
            "pos": "0.24 -0.28 0.64",
            "xyaxes": "0 1 0 -0.92 0 0.39",
            "fovy": "56",
        },
    )
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "side_cam",
            "pos": "0.74 -0.26 0.32",
            "xyaxes": "0 1 0 -0.24 0 0.97",
            "fovy": "46",
        },
    )
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "iso_cam",
            "pos": "0.72 -0.82 0.68",
            "xyaxes": "0.75 0.66 0 -0.35 0.40 0.85",
            "fovy": "45",
        },
    )

    hollow_replaced_features = {"Quarter_Hotel_Pan", "HotelPanLipOuter", "Table_Bowl"}

    def add_link_subtree(
        parent_el: ET.Element,
        comp_name: str,
        parent_origin_m: np.ndarray,
        incoming_joint: JointSpec | None,
    ) -> None:
        link = links[comp_name]
        rel_pos = link.origin_m - parent_origin_m
        body_el = ET.SubElement(
            parent_el,
            "body",
            {"name": comp_name, "pos": _format_vec(rel_pos, precision=6)},
        )

        # Add joint for non-root, non-rigid links
        if incoming_joint is not None and incoming_joint.kind != "rigid":
            jtype = "slide" if incoming_joint.kind == "slider" else "hinge"
            j_attrs: dict[str, str] = {
                "name": incoming_joint.name,
                "type": jtype,
                "pos": "0 0 0",
                "axis": _format_vec(incoming_joint.axis, precision=6),
                "damping": "2.0" if jtype == "slide" else "0.5",
                "armature": "0.05" if jtype == "slide" else "0.01",
            }
            if incoming_joint.limits is not None:
                j_attrs["limited"] = "true"
                j_attrs["range"] = f"{incoming_joint.limits[0]:.5f} {incoming_joint.limits[1]:.5f}"
            ET.SubElement(body_el, "joint", j_attrs)

        # Inertials for dynamic links
        if comp_name != root_comp:
            m_val = LINK_MASS_MAP.get(comp_name, 0.2)
            inert = m_val * 0.005
            ET.SubElement(
                body_el,
                "inertial",
                {
                    "pos": "0 0 0",
                    "mass": f"{m_val:.3f}",
                    "diaginertia": f"{inert:.6f} {inert:.6f} {inert:.6f}",
                },
            )

        # Visual primitive geoms extracted from MitCAD features
        for g in link.geoms:
            if g.feature_name in hollow_replaced_features:
                continue
            local_pos = g.pos_m - link.origin_m
            xyaxes = f"{_format_vec(g.x_axis, precision=6)} {_format_vec(g.y_axis, precision=6)}"
            r, gr, b, a = g.rgba
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": g.name,
                    "type": g.geom_type,
                    "pos": _format_vec(local_pos),
                    "xyaxes": xyaxes,
                    "size": _format_vec(g.size_m),
                    "rgba": f"{r:.3f} {gr:.3f} {b:.3f} {a:.3f}",
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "0",
                },
            )

        # Targeted collision + hollow container geoms
        if comp_name == root_comp:
            if "Worktable" in features_by_name:
                _add_worktable_collision(body_el, features_by_name["Worktable"], params_si, link.origin_m)
            if "Quarter_Hotel_Pan" in features_by_name:
                _add_hotel_pan_geoms(
                    body_el,
                    features_by_name["Quarter_Hotel_Pan"],
                    features_by_name.get("HotelPanCavityCut"),
                    features_by_name.get("HotelPanLipOuter"),
                    params_si,
                    link.origin_m,
                    appearances.get("pan_steel", (0.58, 0.64, 0.72, 1.0)),
                )
            if "Table_Bowl" in features_by_name:
                _add_table_bowl_geoms(
                    body_el,
                    features_by_name["Table_Bowl"],
                    features_by_name.get("TableBowlCavityCut"),
                    params_si,
                    link.origin_m,
                    appearances.get("bowl_teal", (0.08, 0.72, 0.65, 1.0)),
                )

        if comp_name == "Spoon_Assembly":
            _add_serving_spoon_geoms(
                body_el,
                features_by_name.get("Serving_Spoon"),
                spoon_bowl_spec,
                params_si,
                link.origin_m,
                appearances.get("spoon_silver", (0.89, 0.91, 0.94, 1.0)),
            )
            # World center of scoop cup is approx (0.0, -0.185, 0.132) m
            tip_world = np.array([0.0, -0.185, 0.132], dtype=np.float64)
            if spoon_bowl_spec is not None:
                tip_world = np.array(
                    [
                        spoon_bowl_spec["cx"],
                        0.5 * (spoon_bowl_spec["y1"] + spoon_bowl_spec["y2"]) - 0.0025,
                        spoon_bowl_spec["z_floor_top"] + 0.001,
                    ],
                    dtype=np.float64,
                )
            tip_local = tip_world - link.origin_m
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": "spoon_tip",
                    "pos": _format_vec(tip_local),
                    "size": "0.006",
                    "rgba": "1 0.1 0.1 0.8",
                    "group": "2",
                },
            )

        for child_joint in children_of.get(comp_name, []):
            add_link_subtree(body_el, child_joint.child_comp, link.origin_m, child_joint)

    add_link_subtree(worldbody, root_comp, np.zeros(3, dtype=np.float64), None)

    # 6 active position actuators matching sc_to_mjcf.py specs
    actuator = ET.SubElement(root, "actuator")
    for jname, (kp, kv, fr) in ACTUATOR_SPECS.items():
        j = joint_by_name.get(jname)
        lo, hi = j.limits if (j is not None and j.limits is not None) else DEFAULT_JOINT_LIMITS[jname]
        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "kp": f"{kp:.1f}",
                "kv": f"{kv:.1f}",
                "ctrlrange": f"{lo:.5f} {hi:.5f}",
                "forcerange": f"{-fr:.1f} {fr:.1f}",
            },
        )

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile MitCAD JSON v2 (.mitcad) to MuJoCo MJCF",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mitcad",
        type=Path,
        default=Path("../cad/pedro_one/studies/Gantry_Scoop_Friction_Gantry.mitcad"),
        help="Path to input MitCAD v2 JSON file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/gantry_scoop.xml"),
        help="Path to output MuJoCo MJCF XML file",
    )
    args = parser.parse_args()

    xml_path = build_mjcf(args.mitcad, args.out)
    print(f"Compiled {args.mitcad} -> {xml_path}")


if __name__ == "__main__":
    main()
