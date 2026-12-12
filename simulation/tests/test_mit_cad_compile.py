"""M0.1b tests: MitCAD-to-MJCF compiler (tools/mit_cad_to_mjcf.py) and generated gantry_scoop.xml."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from scoop_sim.cohesion import CohesiveDEMKernel, load_food_preset

SIM_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = SIM_ROOT.parent
MITCAD_PATH = REPO_ROOT / "cad" / "pedro_one" / "studies" / "Gantry_Scoop_Friction_Gantry.mitcad"
COMPILER_SCRIPT = SIM_ROOT / "tools" / "mit_cad_to_mjcf.py"
DEFAULT_OUT_XML = SIM_ROOT / "assets" / "gantry_scoop.xml"

EXPECTED_COMPONENTS_AND_PARENTS: dict[str, str] = {
    "Base_Frame": "world",
    "Gantry_X_Stage": "Base_Frame",
    "Gantry_Y_Stage": "Gantry_X_Stage",
    "Shoulder_Link": "Gantry_Y_Stage",
    "Arm_Twist_Link": "Shoulder_Link",
    "Wrist_Pitch_Link": "Arm_Twist_Link",
    "Claw_Roll_Link": "Wrist_Pitch_Link",
    "Claw_Jaw_L": "Claw_Roll_Link",
    "Claw_Jaw_R": "Claw_Roll_Link",
    "Spoon_Assembly": "Claw_Roll_Link",
}

# Ordered kinematic joints: 6 active DOFs + 2 gripper slide DOFs (matches test_cad_compile.py & test_cohesion.py)
EXPECTED_JOINTS: list[tuple[str, int, tuple[float, float, float], tuple[float, float, float]]] = [
    ("Gantry_X", int(mujoco.mjtJoint.mjJNT_SLIDE), (0.0, 0.0, 0.720), (1.0, 0.0, 0.0)),
    ("Gantry_Y", int(mujoco.mjtJoint.mjJNT_SLIDE), (0.0, 0.0, 0.720), (0.0, 1.0, 0.0)),
    ("Shoulder_Pitch", int(mujoco.mjtJoint.mjJNT_HINGE), (0.0, 0.0, 0.630), (1.0, 0.0, 0.0)),
    ("Arm_Twist", int(mujoco.mjtJoint.mjJNT_HINGE), (0.0, 0.0, 0.570), (0.0, 0.0, 1.0)),
    ("Wrist_Pitch", int(mujoco.mjtJoint.mjJNT_HINGE), (0.0, 0.0, 0.230), (1.0, 0.0, 0.0)),
    ("Wrist_Roll", int(mujoco.mjtJoint.mjJNT_HINGE), (0.0, 0.0, 0.195), (0.0, 0.0, 1.0)),
    ("Claw_Open_L", int(mujoco.mjtJoint.mjJNT_SLIDE), (-0.011, 0.0, 0.165), (-1.0, 0.0, 0.0)),
    ("Claw_Open_R", int(mujoco.mjtJoint.mjJNT_SLIDE), (0.011, 0.0, 0.165), (1.0, 0.0, 0.0)),
]

# Actuator specs from simulation/tools/sc_to_mjcf.py: (kp, kv, forcerange_abs)
EXPECTED_ACTUATOR_SPECS: dict[str, tuple[float, float, float]] = {
    "Gantry_X": (400.0, 40.0, 80.0),
    "Gantry_Y": (400.0, 40.0, 80.0),
    "Shoulder_Pitch": (120.0, 12.0, 40.0),
    "Arm_Twist": (60.0, 6.0, 20.0),
    "Wrist_Pitch": (40.0, 4.0, 15.0),
    "Wrist_Roll": (30.0, 3.0, 12.0),
}

# Per-joint SI limit envelopes: (lo_min, lo_max, hi_min, hi_max)
# Compatible with both MitCAD parameters and sc_to_mjcf.py DEFAULT_JOINT_LIMITS,
# while catching double-converted radians or collapsed/unconverted mm/deg limits.
EXPECTED_ACTIVE_JOINT_LIMIT_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "Gantry_X": (-0.20, -0.13, 0.17, 0.25),
    "Gantry_Y": (-0.45, -0.39, 0.31, 0.40),
    "Shoulder_Pitch": (-math.pi / 2 - 0.05, -1.25, 1.25, math.pi / 2 + 0.05),
    "Arm_Twist": (-math.pi - 0.05, -3.0, 3.0, math.pi + 0.05),
    "Wrist_Pitch": (-1.90, -1.75, 1.75, 1.90),
    "Wrist_Roll": (-math.pi - 0.05, -3.0, 3.0, math.pi + 0.05),
}


def _run_compiler(args: list[str], cwd: Path = SIM_ROOT) -> subprocess.CompletedProcess[str]:
    assert COMPILER_SCRIPT.is_file(), f"Missing MitCAD compiler script: {COMPILER_SCRIPT}"
    return subprocess.run(
        [sys.executable, str(COMPILER_SCRIPT), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def compiled_scene(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ET.Element, mujoco.MjModel]:
    """Compile the checked-in .mitcad file into an isolated temp XML and load it in MuJoCo."""
    assert MITCAD_PATH.is_file(), f"Missing checked-in MitCAD file: {MITCAD_PATH}"
    out_dir = tmp_path_factory.mktemp("mitcad_compiled")
    out_xml = out_dir / "gantry_scoop.xml"
    res = _run_compiler(["--mitcad", str(MITCAD_PATH), "--out", str(out_xml)])
    assert res.returncode == 0, f"mit_cad_to_mjcf.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert out_xml.is_file(), f"Compiler exited 0 but did not write {out_xml}"
    root = ET.parse(out_xml).getroot()
    model = mujoco.MjModel.from_xml_path(str(out_xml))
    return out_xml, root, model


def _drop_probe_sphere(
    base_xml: Path,
    work_dir: Path,
    pos: tuple[float, float, float],
    radius: float = 0.005,
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    steps: int = 250,
) -> np.ndarray:
    """Inject a free sphere into a copy of base_xml, step MuJoCo, and return final sphere XYZ."""
    tree = ET.parse(base_xml)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    assert worldbody is not None

    probe_body = ET.SubElement(
        worldbody,
        "body",
        {"name": "_probe_sphere", "pos": f"{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}"},
    )
    ET.SubElement(probe_body, "freejoint", {"name": "_probe_fj"})
    ET.SubElement(
        probe_body,
        "geom",
        {
            "name": "_probe_geom",
            "type": "sphere",
            "size": f"{radius:.5f}",
            "mass": "0.002",
            "contype": "1",
            "conaffinity": "1",
            "friction": "0.4 0.02 0.005",
        },
    )
    probe_xml = work_dir / "_probe_scene.xml"
    tree.write(probe_xml, encoding="utf-8", xml_declaration=True)

    model = mujoco.MjModel.from_xml_path(str(probe_xml))
    data = mujoco.MjData(model)
    probe_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "_probe_sphere")
    probe_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "_probe_fj")
    dof_adr = int(model.jnt_dofadr[probe_jid])
    data.qvel[dof_adr : dof_adr + 3] = vel
    mujoco.mj_forward(model, data)

    for _ in range(steps):
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)

    return data.xpos[probe_bid].copy()


# ---------------------------------------------------------------------------
# 1. CLI Contract & Error Handling
# ---------------------------------------------------------------------------


def test_cli_help_and_checked_in_asset_generated(tmp_path: Path) -> None:
    res = _run_compiler(["--help"])
    assert res.returncode == 0, f"--help failed: {res.stderr}"
    assert "--mitcad" in res.stdout
    assert "--out" in res.stdout
    assert "assets/gantry_scoop.xml" in res.stdout

    # Exercise default --mitcad input path from SIM_ROOT (omitting --mitcad)
    default_in_out = tmp_path / "default_in.xml"
    res_default = _run_compiler(["--out", str(default_in_out)], cwd=SIM_ROOT)
    assert res_default.returncode == 0, (
        f"Compiler failed using default --mitcad path:\nSTDOUT:\n{res_default.stdout}\nSTDERR:\n{res_default.stderr}"
    )
    assert default_in_out.is_file()
    model_default = mujoco.MjModel.from_xml_path(str(default_in_out))
    assert model_default.nu == 6

    assert DEFAULT_OUT_XML.is_file(), (
        f"Expected {DEFAULT_OUT_XML} to be generated by tools/mit_cad_to_mjcf.py"
    )
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_OUT_XML))
    assert model.nu == 6


def test_cli_rejects_invalid_mitcad_format(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.mitcad"
    bad_file.write_text(json.dumps({"format": "solidcraft", "version": 2}), encoding="utf-8")
    out_xml = tmp_path / "should_not_exist.xml"

    res = _run_compiler(["--mitcad", str(bad_file), "--out", str(out_xml)])
    assert res.returncode != 0, "Compiler must reject files where format != 'mitcad'"
    assert not out_xml.exists(), "Compiler must not emit output XML on invalid input format"


# ---------------------------------------------------------------------------
# 2. Component Hierarchy, 9 As-Built Joints, Origins, Axes, SI Limits
# ---------------------------------------------------------------------------


def test_kinematic_hierarchy_and_as_built_joints(
    compiled_scene: tuple[Path, ET.Element, mujoco.MjModel],
) -> None:
    _xml_path, _root, model = compiled_scene
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # All 10 MitCAD components must exist with exact parent-child hierarchy
    for comp_name, expected_parent in EXPECTED_COMPONENTS_AND_PARENTS.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, comp_name)
        assert bid >= 0, f"Missing component body {comp_name!r} in compiled MJCF"
        parent_bid = int(model.body_parentid[bid])
        actual_parent = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_bid)
        assert actual_parent == expected_parent, (
            f"Body {comp_name!r} has parent {actual_parent!r}, expected {expected_parent!r}"
        )

    # Rigid Spoon_Grasp: Spoon_Assembly must have 0 joints
    spoon_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Spoon_Assembly")
    assert int(model.body_jntnum[spoon_bid]) == 0, "Spoon_Assembly must be rigidly attached (0 joints)"

    # 8 non-rigid joints in canonical DOF order (matching test_cad_compile.py and test_cohesion.py qvel[8:])
    assert model.njnt == 8, f"Expected 8 non-rigid joints (6 active + 2 claw), got {model.njnt}"
    assert model.nv == 8, f"Expected 8 robot DOFs, got {model.nv}"
    assert model.nq == 8, f"Expected 8 qpos coordinates, got {model.nq}"

    for expected_idx, (jname, expected_type, expected_origin, expected_axis) in enumerate(EXPECTED_JOINTS):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        assert jid >= 0, f"Missing joint {jname!r}"
        assert jid == expected_idx, f"Joint {jname!r} has index {jid}, expected {expected_idx}"
        assert int(model.jnt_type[jid]) == expected_type, f"Joint {jname!r} has wrong MuJoCo joint type"

        actual_origin = data.xanchor[jid]
        np.testing.assert_allclose(
            actual_origin,
            expected_origin,
            atol=1e-4,
            err_msg=f"Joint {jname!r} world origin mismatch (expected SI meters)",
        )

        actual_axis = data.xaxis[jid]
        np.testing.assert_allclose(
            actual_axis,
            expected_axis,
            atol=1e-4,
            err_msg=f"Joint {jname!r} world axis mismatch",
        )

        # Limits must be enabled and in valid SI units (meters or radians, catching
        # unconverted mm/deg or double-converted radians like math.radians(-1.5708))
        assert int(model.jnt_limited[jid]) == 1, f"Joint {jname!r} must have limited='true'"
        lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
        assert lo <= hi, f"Joint {jname!r} has inverted range [{lo}, {hi}]"
        if jname in EXPECTED_ACTIVE_JOINT_LIMIT_BOUNDS:
            lo_min, lo_max, hi_min, hi_max = EXPECTED_ACTIVE_JOINT_LIMIT_BOUNDS[jname]
            assert lo_min <= lo <= lo_max, (
                f"Joint {jname!r} lower limit {lo:.5f} outside expected SI bounds [{lo_min:.3f}, {lo_max:.3f}]"
            )
            assert hi_min <= hi <= hi_max, (
                f"Joint {jname!r} upper limit {hi:.5f} outside expected SI bounds [{hi_min:.3f}, {hi_max:.3f}]"
            )
        else:
            assert jname.startswith("Claw_Open_")
            assert -1e-4 <= lo <= 0.0 and 0.0 <= hi <= 0.03, (
                f"Claw joint {jname!r} range [{lo}, {hi}] outside expected [0, <=0.03] m"
            )


# ---------------------------------------------------------------------------
# 3. Actuators, Simulation Options, Memory, Cameras & Visual Primitives
# ---------------------------------------------------------------------------


def test_actuators_match_sc_to_mjcf_specs(
    compiled_scene: tuple[Path, ET.Element, mujoco.MjModel],
) -> None:
    _xml_path, _root, model = compiled_scene
    assert model.nu == 6, f"Expected 6 active position actuators, got {model.nu}"

    seen_joints: set[str] = set()
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        assert jname in EXPECTED_ACTUATOR_SPECS, f"Unexpected actuated joint {jname!r}"
        seen_joints.add(jname)

        kp, kv, fr = EXPECTED_ACTUATOR_SPECS[jname]
        assert float(model.actuator_gainprm[aid, 0]) == pytest.approx(kp, rel=1e-4)
        assert float(model.actuator_biasprm[aid, 1]) == pytest.approx(-kp, rel=1e-4)
        assert float(model.actuator_biasprm[aid, 2]) == pytest.approx(-kv, rel=1e-4)
        assert float(model.actuator_forcerange[aid, 0]) == pytest.approx(-fr, rel=1e-4)
        assert float(model.actuator_forcerange[aid, 1]) == pytest.approx(fr, rel=1e-4)
        assert int(model.actuator_ctrllimited[aid]) == 1, f"Actuator for {jname!r} must have ctrlrange limited"
        np.testing.assert_allclose(
            model.actuator_ctrlrange[aid],
            model.jnt_range[jid],
            atol=1e-4,
            err_msg=f"Actuator ctrlrange for {jname!r} does not match joint jnt_range",
        )

    assert seen_joints == set(EXPECTED_ACTUATOR_SPECS.keys())


def test_options_memory_cameras_and_visual_primitives(
    compiled_scene: tuple[Path, ET.Element, mujoco.MjModel],
) -> None:
    _xml_path, root, model = compiled_scene

    # <option timestep="0.002"/> and <size memory="256M"/>
    assert float(model.opt.timestep) == pytest.approx(0.002)
    size_el = root.find("size")
    assert size_el is not None, "Missing <size> element"
    assert size_el.attrib.get("memory") == "256M", (
        f"Expected <size memory='256M'/>, got {size_el.attrib!r}"
    )

    # Required cameras for milestone1_scoop.py / overhead control
    for cam_name in ("overhead_cam", "side_cam"):
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        assert cid >= 0, f"Missing required camera {cam_name!r}"

    # Visual primitive geoms (box/cylinder) extracted from MitCAD features + appearances in SI meters
    primitive_types = {int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER)}
    vis_geoms_by_body: dict[str, int] = {}
    unique_rgbas: set[tuple[float, float, float]] = set()
    for gid in range(model.ngeom):
        gtype = int(model.geom_type[gid])
        if gtype in primitive_types:
            # No primitive half-size should exceed 5 m (catches unconverted mm)
            assert float(np.max(model.geom_size[gid])) < 5.0, (
                f"Geom {gid} has non-SI size {model.geom_size[gid]}"
            )
            if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
                bid = int(model.geom_bodyid[gid])
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
                vis_geoms_by_body[bname] = vis_geoms_by_body.get(bname, 0) + 1
                rgba = tuple(round(float(c), 2) for c in model.geom_rgba[gid, :3])
                unique_rgbas.add(rgba)

    assert len(vis_geoms_by_body) >= 8, (
        f"Expected visual primitive geoms across >= 8 robot components, got {vis_geoms_by_body}"
    )
    assert sum(vis_geoms_by_body.values()) >= 30, (
        f"Expected >= 30 visual primitive geoms from MitCAD features, got {sum(vis_geoms_by_body.values())}"
    )
    assert len(unique_rgbas) >= 4, (
        f"Expected MitCAD appearance colors to be applied (>= 4 distinct RGBs), got {unique_rgbas}"
    )


# ---------------------------------------------------------------------------
# 4. Hollow Container & Worktable Collision Physics
# ---------------------------------------------------------------------------


def test_hollow_hotel_pan_bowl_and_worktable_collision(
    compiled_scene: tuple[Path, ET.Element, mujoco.MjModel],
    tmp_path: Path,
) -> None:
    xml_path, _root, _model = compiled_scene
    r = 0.005

    # 1. Worktable surface at z = 0.095 m (probe dropped onto open table area outside pan/bowl)
    table_final = _drop_probe_sphere(xml_path, tmp_path, pos=(0.18, -0.35, 0.130), radius=r, steps=200)
    assert 0.095 <= table_final[2] <= 0.105, (
        f"Probe on Worktable settled at z={table_final[2]:.4f} m, expected ~0.100 m (0.095 + r)"
    )

    # 2. Quarter_Hotel_Pan is HOLLOW and all 4 walls (+X, -X, +Y, -Y) retain probes
    for vel in ((0.25, 0.35, 0.0), (-0.25, -0.35, 0.0)):
        pan_final = _drop_probe_sphere(
            xml_path, tmp_path, pos=(0.0, -0.380, 0.145), radius=r, vel=vel, steps=300
        )
        assert 0.095 <= pan_final[2] <= 0.112, (
            f"Probe inside Quarter_Hotel_Pan (vel={vel}) settled at z={pan_final[2]:.4f} m; "
            "pan may be sealed or missing floor"
        )
        assert -0.091 <= pan_final[0] <= 0.091 and -0.525 <= pan_final[1] <= -0.240, (
            f"Probe (vel={vel}) escaped Quarter_Hotel_Pan walls: final xy=({pan_final[0]:.4f}, {pan_final[1]:.4f})"
        )

    # 3. Table_Bowl is HOLLOW: sphere dropped inside falls to floor (~0.095 + r) and is retained by cylindrical rim
    bowl_final = _drop_probe_sphere(
        xml_path, tmp_path, pos=(0.0, -0.115, 0.155), radius=r, vel=(0.25, 0.0, 0.0), steps=300
    )
    assert 0.095 <= bowl_final[2] <= 0.112, (
        f"Probe inside Table_Bowl settled at z={bowl_final[2]:.4f} m; bowl may be sealed or missing floor"
    )
    radial_dist = math.hypot(bowl_final[0], bowl_final[1] + 0.115)
    assert radial_dist <= 0.102, (
        f"Probe escaped Table_Bowl cylindrical rim: r={radial_dist:.4f} m > 0.102 m"
    )


# ---------------------------------------------------------------------------
# 5. Concave Serving_Spoon Collision, Cohesion Names & Reachability
# ---------------------------------------------------------------------------


def test_serving_spoon_concave_cup_cohesion_names_and_reachability(
    compiled_scene: tuple[Path, ET.Element, mujoco.MjModel],
    tmp_path: Path,
) -> None:
    xml_path, _root, model = compiled_scene
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Cohesion naming contract (scoop_sim/cohesion.py): spoon_handle_col + spoon_cup_*
    handle_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "spoon_handle_col")
    assert handle_gid >= 0, "Missing collision geom 'spoon_handle_col' required by cohesion.py"

    cup_gids = [
        gid
        for gid in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("spoon_cup_")
    ]
    assert len(cup_gids) >= 5, f"Expected multiple 'spoon_cup_*' concave collision tiles, got {len(cup_gids)}"

    spoon_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Spoon_Assembly")
    assert int(model.geom_bodyid[handle_gid]) == spoon_bid
    assert int(model.geom_contype[handle_gid]) > 0 and int(model.geom_conaffinity[handle_gid]) > 0, (
        "'spoon_handle_col' must have active collision flags (contype > 0 and conaffinity > 0)"
    )
    for gid in cup_gids:
        assert int(model.geom_bodyid[gid]) == spoon_bid
        assert int(model.geom_contype[gid]) > 0 and int(model.geom_conaffinity[gid]) > 0

    # CohesiveDEMKernel must discover the spoon geoms automatically
    preset = load_food_preset("cooked_black_beans")
    kernel = CohesiveDEMKernel(model, preset)
    assert handle_gid in kernel.spoon_geom_ids
    assert set(cup_gids).issubset(kernel.spoon_geom_ids)

    # Spoon_tip site exists on Spoon_Assembly and passes kinematic reachability gates
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip")
    assert tip_id >= 0, "Missing 'spoon_tip' site"
    assert int(model.site_bodyid[tip_id]) == spoon_bid

    # Geometric concavity check: rim/outer spoon_cup_* geoms must extend higher in world Z
    # than inner floor geoms near spoon_tip by at least 4 mm (not a flat solid slab)
    tip_pos = data.site_xpos[tip_id].copy()
    cup_top_zs: list[tuple[float, float]] = []
    for gid in cup_gids:
        gpos = data.geom_xpos[gid]
        rot = data.geom_xmat[gid].reshape(3, 3)
        half_z_world = float(np.abs(rot[2]) @ model.geom_size[gid])
        top_z = float(gpos[2] + half_z_world)
        xy_dist = math.hypot(float(gpos[0] - tip_pos[0]), float(gpos[1] - tip_pos[1]))
        cup_top_zs.append((xy_dist, top_z))
    cup_top_zs.sort(key=lambda item: item[0])
    inner_min_top_z = min(z for _, z in cup_top_zs[: max(1, len(cup_top_zs) // 2)])
    outer_max_top_z = max(z for _, z in cup_top_zs[len(cup_top_zs) // 2 :])
    assert outer_max_top_z - inner_min_top_z >= 0.004, (
        f"spoon_cup_* geoms lack concave rim depth: outer_max_top_z={outer_max_top_z:.4f} m, "
        f"inner_min_top_z={inner_min_top_z:.4f} m"
    )

    # Physical concavity check: launch sphere with enough lateral velocity (0.18 m/s * 0.5 s = 0.09 m >> 0.025 m)
    # that it would roll off a flat block to the table, so retention proves concave rim walls catch it
    spoon_probe = _drop_probe_sphere(
        xml_path,
        tmp_path,
        pos=(float(tip_pos[0]), float(tip_pos[1]), float(tip_pos[2]) + 0.014),
        radius=0.004,
        vel=(0.18, 0.0, 0.0),
        steps=250,
    )
    assert spoon_probe[2] > 0.120, (
        f"Sphere fell through or rolled off Serving_Spoon cup (z={spoon_probe[2]:.4f} m)"
    )
    assert abs(spoon_probe[0] - tip_pos[0]) < 0.025 and abs(spoon_probe[1] - tip_pos[1]) < 0.045, (
        f"Sphere escaped Serving_Spoon cup (pos={spoon_probe}, tip={tip_pos}); cup may not be concave"
    )

    # Reachability sweep matching tests/test_cad_compile.py
    zs, ys = [], []
    for gy in np.linspace(-0.425, 0.345, 7):
        for sp in np.linspace(-1.2, 1.2, 11):
            for wp in np.linspace(-1.5, 1.5, 11):
                data.qpos[:] = 0.0
                data.qpos[1] = gy
                data.qpos[2] = sp
                data.qpos[4] = wp
                mujoco.mj_forward(model, data)
                p = data.site_xpos[tip_id]
                zs.append(float(p[2]))
                ys.append(float(p[1]))

    assert min(zs) <= 0.098, f"Spoon cannot reach pan floor (min z={min(zs):.3f}m)"
    assert max(zs) >= 0.250, f"Spoon cannot clear bowl rim (max z={max(zs):.3f}m)"
    assert min(ys) <= -0.512, f"Spoon cannot reach back of pan (min y={min(ys):.3f}m)"
    assert max(ys) >= -0.015, f"Spoon cannot reach front of bowl (max y={max(ys):.3f}m)"
