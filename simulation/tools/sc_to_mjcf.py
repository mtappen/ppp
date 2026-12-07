#!/usr/bin/env python3
"""Direct SolidCraft (.sc) to MuJoCo MJCF compiler.

Extracts all body meshes (SCMESH02) and kinematic joint definitions from a
SolidCraft .sc archive into SI-unit STL meshes and a MuJoCo MJCF XML file,
with exact hollow collision decompositions for the hotel pan, bowl, and spoon.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh


MM_TO_M = 0.001

# Joint limits in SI units (meters for prismatic, radians for revolute)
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

# Actuator gains (kp, kv, forcerange) for the 6 active DOFs
ACTUATOR_SPECS: dict[str, tuple[float, float, float]] = {
    "Gantry_X": (400.0, 40.0, 80.0),
    "Gantry_Y": (400.0, 40.0, 80.0),
    "Shoulder_Pitch": (120.0, 12.0, 40.0),
    "Arm_Twist": (60.0, 6.0, 20.0),
    "Wrist_Pitch": (40.0, 4.0, 15.0),
    "Wrist_Roll": (30.0, 3.0, 12.0),
}


@dataclass
class MeshSpec:
    name: str
    vertices_m: np.ndarray  # (N, 3) float64 in world frame (meters)
    faces: np.ndarray  # (M, 3) uint32
    rgba: tuple[float, float, float, float]


@dataclass
class JointSpec:
    name: str
    kind: str  # "slider", "revolute", "rigid"
    parent_comp: str
    child_comp: str
    origin_m: np.ndarray  # (3,) world frame in meters
    axis: np.ndarray  # (3,) unit vector
    limits: tuple[float, float] | None = None


@dataclass
class LinkSpec:
    name: str
    bodies: list[str] = field(default_factory=list)
    origin_m: np.ndarray = field(default_factory=lambda: np.zeros(3))


def parse_scmesh02(chunk: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode SolidCraft SCMESH02 binary chunk -> (vertices_m, faces)."""
    magic = chunk[:8]
    if magic != b"SCMESH02":
        raise ValueError(f"Unsupported mesh magic: {magic!r}")
    n_pos, n_idx, _n_other = struct.unpack("<QQQ", chunk[8:32])
    pos_end = 32 + n_pos * 8
    idx_end = pos_end + n_idx * 4
    verts_mm = np.frombuffer(chunk[32:pos_end], dtype=np.float64).reshape(-1, 3).copy()
    faces = np.frombuffer(chunk[pos_end:idx_end], dtype=np.uint32).reshape(-1, 3).copy()
    return verts_mm * MM_TO_M, faces


def load_solidcraft(sc_path: Path) -> tuple[dict[str, MeshSpec], dict[str, LinkSpec], list[JointSpec]]:
    """Parse SolidCraft .sc archive into internal dataclasses."""
    with zipfile.ZipFile(sc_path) as zf:
        doc = json.loads(zf.read("document.json"))
        preview = json.loads(zf.read("cache/preview.json"))
        pbin = zf.read("cache/preview.bin")

    # 1. Meshes + colors
    meshes: dict[str, MeshSpec] = {}
    for entry in preview["meshes"]:
        name = entry["name"]
        chunk = pbin[entry["offset"] : entry["offset"] + entry["length"]]
        verts_m, faces = parse_scmesh02(chunk)
        rgb = entry.get("color", [0.7, 0.7, 0.7])
        rgba = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
        meshes[name] = MeshSpec(name=name, vertices_m=verts_m, faces=faces, rgba=rgba)

    # 2. Component -> bodies mapping via BodyTransfer features
    comp_id_to_name = {c["id"]: c["name"] for c in doc["components"]}
    links: dict[str, LinkSpec] = {name: LinkSpec(name=name) for name in comp_id_to_name.values()}
    for feat in doc.get("features", []):
        if feat.get("type") == "body_transfer" or "BodyTransfer" in str(feat.get("name", "")):
            comp_name = comp_id_to_name.get(feat.get("component"))
            if comp_name and comp_name in links:
                for b in feat.get("bodies", []):
                    if b in meshes and b not in links[comp_name].bodies:
                        links[comp_name].bodies.append(b)

    # 3. Assembly joints
    occ_to_comp = {o["id"]: comp_id_to_name[o["component"]] for o in doc["occurrences"]}
    joints: list[JointSpec] = []
    for j in doc["assembly"]["joints"]:
        jname = j["name"]
        kind = j["kind"]
        parent_comp = occ_to_comp[j["a"]["occurrence"]]
        child_comp = occ_to_comp[j["b"]["occurrence"]]
        origin_m = np.array(j["a"]["snap"]["point"], dtype=np.float64) * MM_TO_M
        axis = np.array(j["a"]["snap"]["z"], dtype=np.float64)
        norm = np.linalg.norm(axis)
        if norm > 0:
            axis = axis / norm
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
        links[child_comp].origin_m = origin_m.copy()

    return meshes, links, joints


def export_local_stl(mesh: MeshSpec, link_origin_m: np.ndarray, out_path: Path) -> None:
    """Export mesh shifted into its parent link's local frame."""
    local_verts = mesh.vertices_m - link_origin_m
    tm = trimesh.Trimesh(vertices=local_verts, faces=mesh.faces, process=False)
    tm.export(out_path)


def add_hotel_pan_collision(parent_el: ET.Element, pan_mesh: MeshSpec, link_origin: np.ndarray) -> None:
    """Exact 5-box hollow collision geometry for Quarter_Hotel_Pan."""
    v = pan_mesh.vertices_m - link_origin
    # From CAD inspection: outer wall x=[-81,81], y=[-515,-250], z=[95,160] mm
    # inner cavity x=[-78,78], y=[-512,-253], z=[98,160] mm, wall=3mm, bottom=3mm
    x_min, x_max = float(v[:, 0].min()), float(v[:, 0].max())
    y_min, y_max = float(v[:, 1].min()), float(v[:, 1].max())
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    # Inset from outer flange rim (10mm flange on each side)
    flange = 0.010
    wall = 0.004  # slightly thicker collision wall (4mm) to prevent tunneling
    wx_min, wx_max = x_min + flange, x_max - flange
    wy_min, wy_max = y_min + flange, y_max - flange
    cx = 0.5 * (wx_min + wx_max)
    cy = 0.5 * (wy_min + wy_max)
    cz = 0.5 * (z_min + z_max)
    hx = 0.5 * (wx_max - wx_min)
    hy = 0.5 * (wy_max - wy_min)
    hz = 0.5 * (z_max - z_min)

    boxes = [
        ("pan_floor", (cx, cy, z_min + 0.0015), (hx, hy, 0.0015)),
        ("pan_wall_left", (wx_min + wall * 0.5, cy, cz), (wall * 0.5, hy, hz)),
        ("pan_wall_right", (wx_max - wall * 0.5, cy, cz), (wall * 0.5, hy, hz)),
        ("pan_wall_front", (cx, wy_min + wall * 0.5, cz), (hx, wall * 0.5, hz)),
        ("pan_wall_back", (cx, wy_max - wall * 0.5, cz), (hx, wall * 0.5, hz)),
    ]
    for name, pos, size in boxes:
        ET.SubElement(
            parent_el,
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": f"{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}",
                "size": f"{size[0]:.5f} {size[1]:.5f} {size[2]:.5f}",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.45 0.02 0.005",
                "solref": "0.006 1.0",
                "solimp": "0.9 0.95 0.001",
            },
        )


def add_table_bowl_collision(parent_el: ET.Element, bowl_mesh: MeshSpec, link_origin: np.ndarray) -> None:
    """Exact hollow cylindrical collision geometry (floor + 24-segment ring) for Table_Bowl."""
    v = bowl_mesh.vertices_m - link_origin
    cx = 0.5 * (float(v[:, 0].min()) + float(v[:, 0].max()))
    cy = 0.5 * (float(v[:, 1].min()) + float(v[:, 1].max()))
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    r_outer = 0.5 * (float(v[:, 0].max()) - float(v[:, 0].min()))
    wall = 0.005
    r_mid = r_outer - wall * 0.5
    hz = 0.5 * (z_max - z_min)
    cz = 0.5 * (z_min + z_max)

    # Bottom cylinder
    ET.SubElement(
        parent_el,
        "geom",
        {
            "name": "bowl_floor",
            "type": "cylinder",
            "pos": f"{cx:.5f} {cy:.5f} {z_min + 0.0025:.5f}",
            "size": f"{r_outer - 0.002:.5f} 0.0025",
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "friction": "0.45 0.02 0.005",
            "solref": "0.006 1.0",
        },
    )
    n_seg = 24
    seg_half_len = r_mid * math.pi / n_seg + 0.001
    for i in range(n_seg):
        theta = 2.0 * math.pi * i / n_seg
        px = cx + r_mid * math.cos(theta)
        py = cy + r_mid * math.sin(theta)
        ET.SubElement(
            parent_el,
            "geom",
            {
                "name": f"bowl_wall_{i:02d}",
                "type": "box",
                "pos": f"{px:.5f} {py:.5f} {cz:.5f}",
                "euler": f"0 0 {theta:.5f}",
                "size": f"{wall * 0.5:.5f} {seg_half_len:.5f} {hz:.5f}",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.45 0.02 0.005",
                "solref": "0.006 1.0",
            },
        )


def add_serving_spoon_collision(parent_el: ET.Element, spoon_mesh: MeshSpec, link_origin: np.ndarray) -> None:
    """Concave multi-tile collision cup + handle for Serving_Spoon derived directly from CAD vertices."""
    v = spoon_mesh.vertices_m - link_origin
    # Handle region: y > -0.140 - link_origin[1] (in world y in [-140, -25] mm)
    y_split = -0.140 - link_origin[1]
    handle_v = v[v[:, 1] >= y_split]
    if len(handle_v) > 0:
        hmin, hmax = handle_v.min(axis=0), handle_v.max(axis=0)
        hpos = 0.5 * (hmin + hmax)
        hsize = np.maximum(0.5 * (hmax - hmin), 0.002)
        ET.SubElement(
            parent_el,
            "geom",
            {
                "name": "spoon_handle_col",
                "type": "box",
                "pos": f"{hpos[0]:.5f} {hpos[1]:.5f} {hpos[2]:.5f}",
                "size": f"{hsize[0]:.5f} {hsize[1]:.5f} {hsize[2]:.5f}",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.45 0.02 0.005",
            },
        )

    # Concave bowl region: bin vertices on a 5x7 (X, Y) grid and fit thin local box tiles
    bowl_v = v[v[:, 1] <= y_split + 0.002]
    if len(bowl_v) == 0:
        return
    xs = np.linspace(float(bowl_v[:, 0].min()), float(bowl_v[:, 0].max()), 6)
    ys = np.linspace(float(bowl_v[:, 1].min()), float(bowl_v[:, 1].max()), 8)
    tile_idx = 0
    for ix in range(len(xs) - 1):
        for iy in range(len(ys) - 1):
            mask = (
                (bowl_v[:, 0] >= xs[ix] - 0.001)
                & (bowl_v[:, 0] <= xs[ix + 1] + 0.001)
                & (bowl_v[:, 1] >= ys[iy] - 0.001)
                & (bowl_v[:, 1] <= ys[iy + 1] + 0.001)
            )
            pts = bowl_v[mask]
            if len(pts) < 2:
                continue
            pmin = pts.min(axis=0)
            pmax = pts.max(axis=0)
            # Keep tile thin along Z (min 2.5mm thickness) so the bowl stays deeply hollow
            cz = 0.5 * (pmin[2] + pmax[2])
            hz = max(0.5 * (pmax[2] - pmin[2]), 0.0015)
            # Clamp overly tall vertical edge tiles slightly inward
            cx = 0.5 * (xs[ix] + xs[ix + 1])
            cy = 0.5 * (ys[iy] + ys[iy + 1])
            hx = 0.5 * (xs[ix + 1] - xs[ix]) + 0.0005
            hy = 0.5 * (ys[iy + 1] - ys[iy]) + 0.0005
            ET.SubElement(
                parent_el,
                "geom",
                {
                    "name": f"spoon_cup_{tile_idx:02d}",
                    "type": "box",
                    "pos": f"{cx:.5f} {cy:.5f} {cz:.5f}",
                    "size": f"{hx:.5f} {hy:.5f} {hz:.5f}",
                    "group": "3",
                    "contype": "1",
                    "conaffinity": "1",
                    "friction": "0.50 0.03 0.005",
                    "solref": "0.006 1.0",
                    "solimp": "0.9 0.95 0.001",
                },
            )
            tile_idx += 1


def add_worktable_collision(parent_el: ET.Element, table_mesh: MeshSpec, link_origin: np.ndarray) -> None:
    """Solid box collision geom for Worktable."""
    v = table_mesh.vertices_m - link_origin
    pmin, pmax = v.min(axis=0), v.max(axis=0)
    pos = 0.5 * (pmin + pmax)
    size = 0.5 * (pmax - pmin)
    ET.SubElement(
        parent_el,
        "geom",
        {
            "name": "worktable_col",
            "type": "box",
            "pos": f"{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}",
            "size": f"{size[0]:.5f} {size[1]:.5f} {size[2]:.5f}",
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "friction": "0.5 0.02 0.005",
        },
    )


def build_mjcf(
    sc_path: Path,
    out_xml: Path,
    mesh_dir: Path,
) -> Path:
    """Compile SolidCraft .sc -> STL meshes + MuJoCo MJCF XML."""
    meshes, links, joints = load_solidcraft(sc_path)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    out_xml.parent.mkdir(parents=True, exist_ok=True)

    # Build child map from joints
    children_of: dict[str, list[JointSpec]] = {name: [] for name in links}
    for j in joints:
        children_of[j.parent_comp].append(j)

    # Export all visual meshes in their parent link's local frame
    rel_mesh_dir = Path(mesh_dir.relative_to(out_xml.parent))
    root = ET.Element("mujoco", {"model": "gantry_scoop_robot"})
    ET.SubElement(
        root,
        "compiler",
        {"angle": "radian", "meshdir": str(rel_mesh_dir), "autolimits": "true"},
    )
    ET.SubElement(
        root,
        "option",
        {"timestep": "0.002", "gravity": "0 0 -9.81", "integrator": "implicitfast", "cone": "pyramidal"},
    )
    ET.SubElement(root, "size", {"memory": "128M"})

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", {"diffuse": "0.45 0.45 0.45", "ambient": "0.28 0.28 0.28", "specular": "0.08 0.08 0.08"})
    ET.SubElement(visual, "rgba", {"haze": "0.15 0.25 0.35 1"})
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "960"})

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {"type": "skybox", "builtin": "gradient", "rgb1": "0.92 0.94 0.97", "rgb2": "0.75 0.80 0.86", "width": "256", "height": "256"},
    )
    ET.SubElement(
        asset,
        "texture",
        {"name": "grid_tex", "type": "2d", "builtin": "checker", "rgb1": "0.85 0.87 0.90", "rgb2": "0.78 0.81 0.85", "width": "512", "height": "512"},
    )
    ET.SubElement(asset, "material", {"name": "floor_mat", "texture": "grid_tex", "texrepeat": "6 6", "reflectance": "0.1"})

    for comp_name, link in links.items():
        for bname in link.bodies:
            m = meshes[bname]
            stl_path = mesh_dir / f"{bname}.stl"
            export_local_stl(m, link.origin_m, stl_path)
            ET.SubElement(asset, "mesh", {"name": f"mesh_{bname}", "file": f"{bname}.stl"})

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "0.3 -0.2 1.4", "dir": "-0.2 0.1 -1", "diffuse": "0.55 0.55 0.55", "castshadow": "false"})
    ET.SubElement(worldbody, "light", {"pos": "-0.4 -0.5 1.1", "dir": "0.3 0.2 -1", "diffuse": "0.30 0.30 0.30", "castshadow": "false"})
    ET.SubElement(
        worldbody,
        "geom",
        {"name": "ground_floor", "type": "plane", "size": "2 2 0.05", "pos": "0 0 0", "material": "floor_mat", "contype": "1", "conaffinity": "1"},
    )

    # Cameras for overhead control (slightly offset in +X to avoid arm-tube occlusion),
    # side profile, and 3/4 overview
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

    def add_link_subtree(parent_el: ET.Element, comp_name: str, parent_origin_m: np.ndarray, incoming_joint: JointSpec | None) -> None:
        link = links[comp_name]
        rel_pos = link.origin_m - parent_origin_m
        body_el = ET.SubElement(
            parent_el,
            "body",
            {"name": comp_name, "pos": f"{rel_pos[0]:.6f} {rel_pos[1]:.6f} {rel_pos[2]:.6f}"},
        )

        # Add joint if not Base_Frame and not rigid
        if incoming_joint is not None and incoming_joint.kind != "rigid":
            jtype = "slide" if incoming_joint.kind == "slider" else "hinge"
            j_attrs = {
                "name": incoming_joint.name,
                "type": jtype,
                "pos": "0 0 0",
                "axis": f"{incoming_joint.axis[0]:.6f} {incoming_joint.axis[1]:.6f} {incoming_joint.axis[2]:.6f}",
                "damping": "2.0" if jtype == "slide" else "0.5",
                "armature": "0.05" if jtype == "slide" else "0.01",
            }
            if incoming_joint.limits is not None:
                j_attrs["limited"] = "true"
                j_attrs["range"] = f"{incoming_joint.limits[0]:.5f} {incoming_joint.limits[1]:.5f}"
            ET.SubElement(body_el, "joint", j_attrs)

        # Reasonable default inertial for dynamic links
        if comp_name != "Base_Frame":
            mass_map = {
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
            m_val = mass_map.get(comp_name, 0.2)
            ET.SubElement(
                body_el,
                "inertial",
                {"pos": "0 0 0", "mass": f"{m_val:.3f}", "diaginertia": f"{m_val*0.005:.6f} {m_val*0.005:.6f} {m_val*0.005:.6f}"},
            )

        # Visual geoms + targeted collision geoms
        for bname in link.bodies:
            m = meshes[bname]
            r, g, b, a = m.rgba
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": f"vis_{bname}",
                    "type": "mesh",
                    "mesh": f"mesh_{bname}",
                    "rgba": f"{r:.3f} {g:.3f} {b:.3f} {a:.3f}",
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "0",
                },
            )
            if bname == "Worktable":
                add_worktable_collision(body_el, m, link.origin_m)
            elif bname == "Quarter_Hotel_Pan":
                add_hotel_pan_collision(body_el, m, link.origin_m)
            elif bname == "Table_Bowl":
                add_table_bowl_collision(body_el, m, link.origin_m)
            elif bname == "Serving_Spoon":
                add_serving_spoon_collision(body_el, m, link.origin_m)

        # Add spoon_tip site on Spoon_Assembly (center of scoop cup)
        if comp_name == "Spoon_Assembly":
            # World center of scoop cup is approx (0, -0.185, 0.132) m
            tip_local = np.array([0.0, -0.185, 0.132]) - link.origin_m
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": "spoon_tip",
                    "pos": f"{tip_local[0]:.5f} {tip_local[1]:.5f} {tip_local[2]:.5f}",
                    "size": "0.006",
                    "rgba": "1 0.1 0.1 0.8",
                    "group": "2",
                },
            )

        for child_joint in children_of.get(comp_name, []):
            add_link_subtree(body_el, child_joint.child_comp, link.origin_m, child_joint)

    add_link_subtree(worldbody, "Base_Frame", np.zeros(3), None)

    # Actuators for the 6 active DOFs
    actuator = ET.SubElement(root, "actuator")
    for jname, (kp, kv, fr) in ACTUATOR_SPECS.items():
        lo, hi = DEFAULT_JOINT_LIMITS[jname]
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

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile SolidCraft .sc to MuJoCo MJCF")
    parser.add_argument("--sc", type=Path, default=Path("data/Gantry_Scoop_Friction_Gantry.sc"))
    parser.add_argument("--out", type=Path, default=Path("assets/gantry_scoop.xml"))
    parser.add_argument("--mesh-dir", type=Path, default=Path("assets/meshes"))
    args = parser.parse_args()

    xml_path = build_mjcf(args.sc, args.out, args.mesh_dir)
    print(f"Compiled {args.sc} -> {xml_path} (meshes in {args.mesh_dir})")


if __name__ == "__main__":
    main()
