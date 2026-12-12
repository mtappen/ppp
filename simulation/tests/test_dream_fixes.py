"""TDD tests for Dream Part A+B — Control, Reflex, Shake, Session Summary & Core-Tools Fixes.

Grounded in:
  - simulation/runs/dream_report.md
  - simulation/scoop_sim/control.py
  - simulation/scoop_sim/env.py
  - simulation/scoop_sim/tools.py
  - simulation/policy/core_tools/baseline_scoop.py
  - simulation/policy/core_tools/reflex_recovery.py
  - simulation/policy/core_tools/router.py
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
import yaml

from scoop_sim.control import (
    AbortCause,
    RobotConfig,
    SafeRetractReflex,
    solve_ik,
)
from scoop_sim.env import ScoopEnv
from scoop_sim.scenarios import ScenarioSpec
from scoop_sim.tools import (
    ScoopToolkit,
    _summarize_belief_for_agent,
    session_start,
    session_step,
)

SIM_ROOT = Path(__file__).resolve().parent.parent
GANTRY_XML = SIM_ROOT / "assets" / "gantry_scoop.xml"
CORE_TOOLS_DIR = SIM_ROOT / "policy" / "core_tools"

ACTIVE_BOUNDS = (-0.068, 0.068, -0.425, -0.258)
PAN_FLOOR_Z = 0.118
BOWL_POSE = (0.0, -0.115, 0.094, 0.0)

FORBIDDEN_SCENARIO_LITERALS: tuple[str, ...] = (
    "scenario_id",
    "01_dry_beans_uniform",
    "02_cooked_beans_uniform",
    "03_cooked_beans_corner",
    "04_sticky_beans_mound",
    "05_jasmine_rice_uniform",
    "06_cooked_beans_depleted",
    "dry_beans",
    "cooked_black_beans",
    "sticky_black_beans",
    "cooked_jasmine_rice",
)


@pytest.fixture(scope="module")
def gantry_model() -> mujoco.MjModel:
    assert GANTRY_XML.is_file(), f"Missing compiled MJCF: {GANTRY_XML}"
    return mujoco.MjModel.from_xml_path(str(GANTRY_XML))


@pytest.fixture(scope="module")
def robot_config(gantry_model: mujoco.MjModel) -> RobotConfig:
    return RobotConfig.from_mujoco(gantry_model)


@pytest.fixture(scope="module")
def light_scenario_spec() -> ScenarioSpec:
    return ScenarioSpec(
        scenario_id="test_dream_fixes_60",
        wave=1,
        food_preset="dry_beans",
        n_particles=60,
        fill_profile="uniform",
        pan_mode="partitioned_active_bed",
        target_mass_g=25.0,
        tolerance_g=5.0,
        multi_scoop_k=1,
    )


def _make_belief(
    *,
    peak_row: int = 12,
    peak_col: int = 12,
    peak_h: float = 0.030,
    base_h: float = 0.006,
    bounds: tuple[float, float, float, float] = ACTIVE_BOUNDS,
    abort_cause: str = "NONE",
    bowl_mass_g: float | None = 0.0,
    target_mass_g: float = 50.0,
    valid_mask: list[list[bool]] | None = None,
) -> dict[str, Any]:
    rows, cols = 24, 24
    hm: list[list[float | None]] = [[base_h for _ in range(cols)] for _ in range(rows)]
    hm[peak_row][peak_col] = peak_h
    if valid_mask is None:
        valid_mask = [[True for _ in range(cols)] for _ in range(rows)]
    return {
        "pan_heightmap_m": hm,
        "pan_valid_mask": valid_mask,
        "pan_grid_bounds_m": list(bounds),
        "capture_arm_clear": True,
        "pan_pose_m": [0.0, -0.34, PAN_FLOOR_Z, 0.0],
        "bowl_pose_m": list(BOWL_POSE),
        "joint_q": [0.0, -0.10, -0.60, 0.0, -0.40, 0.0],
        "joint_q_err": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "target_mass_g": target_mass_g,
        "tolerance_g": 5.0,
        "target_scoop_index": 0,
        "multi_scoop_k": 1,
        "bowl_mass_g": bowl_mass_g,
        "last_scoop_delta_g": None,
        "stroke_index": 1 if abort_cause != "NONE" else 0,
        "elapsed_s": 2.0 if abort_cause != "NONE" else 0.0,
        "abort_cause": abort_cause,
    }


# ---------------------------------------------------------------------------
# 1. Control Stack & Reflex P0 Fixes
# ---------------------------------------------------------------------------


def test_robot_config_prismatic_soft_margin(gantry_model: mujoco.MjModel) -> None:
    """RobotConfig.from_mujoco applies 0.010 m default prismatic soft-limit margin."""
    cfg = RobotConfig.from_mujoco(gantry_model)

    # Gantry_X (idx 0) and Gantry_Y (idx 1) are prismatic slide joints
    for idx in (0, 1):
        hard_lo, hard_hi = cfg.hard_joint_limits[idx]
        soft_lo, soft_hi = cfg.soft_joint_limits[idx]
        assert soft_lo == pytest.approx(hard_lo + 0.010, abs=1e-4)
        assert soft_hi == pytest.approx(hard_hi - 0.010, abs=1e-4)

    # Specifically verify Gantry_Y keeps >= 10 mm headroom from +0.320 m hard stop
    assert cfg.soft_joint_limits[1, 1] <= 0.311

    # Custom slide_margin_m kwarg is respected
    cfg_custom = RobotConfig.from_mujoco(gantry_model, slide_margin_m=0.015)
    assert cfg_custom.soft_joint_limits[1, 1] == pytest.approx(
        cfg_custom.hard_joint_limits[1, 1] - 0.015, abs=1e-4
    )


def test_solve_ik_branch_continuity(
    gantry_model: mujoco.MjModel,
    robot_config: RobotConfig,
) -> None:
    """solve_ik prefers keeping Shoulder_Pitch sign / smaller ||q - q_init|| when q_init is given."""
    # (A) Pan lift pose -> bowl pour pose should preserve negative Shoulder_Pitch branch
    lift_ik = solve_ik(
        gantry_model,
        np.array([0.0, -0.35, 0.210], dtype=np.float64),
        target_pitch=0.0,
        target_roll=0.0,
        config=robot_config,
    )
    assert lift_ik.converged is True
    assert lift_ik.q[2] < 0.0

    pour_ik = solve_ik(
        gantry_model,
        np.array([0.0, -0.115, 0.210], dtype=np.float64),
        target_pitch=0.0,
        target_roll=0.0,
        q_init=lift_ik.q,
        config=robot_config,
    )
    assert pour_ik.converged is True
    assert pour_ik.q[2] < 0.0, (
        f"Expected negative Shoulder_Pitch branch continuity, got q[2]={pour_ik.q[2]:.4f}"
    )
    assert pour_ik.q[1] <= robot_config.soft_joint_limits[1, 1] + 1e-9

    # (B) Positive Shoulder_Pitch seed should prefer positive branch rather than jumping to -0.35
    target_mid = np.array([0.0, -0.32, 0.160], dtype=np.float64)
    q_pos_seed = np.array([0.0, -0.25, 0.45, 0.0, -0.45, 0.0], dtype=np.float64)
    pos_ik = solve_ik(
        gantry_model,
        target_mid,
        target_pitch=0.0,
        target_roll=0.0,
        q_init=q_pos_seed,
        config=robot_config,
    )
    assert pos_ik.converged is True
    assert pos_ik.q[2] > 0.0, (
        f"Expected positive Shoulder_Pitch branch continuity for positive q_init, got q[2]={pos_ik.q[2]:.4f}"
    )

    # (C) Far positive-Shoulder_Pitch q_init that falls back to analytical seeds must still
    # preserve the positive Shoulder_Pitch branch rather than flipping to the -0.35 seed
    q_far_pos = np.array([0.15, 0.30, 1.30, 3.0, 1.50, -3.0], dtype=np.float64)
    far_pos_ik = solve_ik(
        gantry_model,
        target_mid,
        target_pitch=0.0,
        target_roll=0.0,
        q_init=q_far_pos,
        config=robot_config,
        max_iters=10,
    )
    assert far_pos_ik.converged is True
    assert far_pos_ik.q[2] > 0.0, (
        f"Expected fallback analytical seed to preserve positive Shoulder_Pitch branch, got q[2]={far_pos_ik.q[2]:.4f}"
    )


def test_safe_retract_reflex_floor_scrape_exemption_and_debounce(
    gantry_model: mujoco.MjModel,
    robot_config: RobotConfig,
) -> None:
    """SafeRetractReflex exempts compliant floor scrapes (< F_floor_max, |vn| < v_scrape_normal_max)
    while still triggering FORCE_LIMIT on rim slams and high-speed floor slams after > 0.040 s."""
    reflex = SafeRetractReflex(gantry_model, config=robot_config)
    assert reflex.F_floor_max == pytest.approx(35.0, abs=1e-6)
    assert reflex.F_slam_duration_s == pytest.approx(0.040, abs=1e-6)

    reflex_override = SafeRetractReflex(gantry_model, config=robot_config, F_floor_max=25.0)
    assert reflex_override.F_floor_max == pytest.approx(25.0, abs=1e-6)

    in_pan_xyz = np.array([0.0, -0.35, 0.130], dtype=np.float64)
    ik_in_pan = solve_ik(
        gantry_model, in_pan_xyz, target_pitch=math.radians(-10.0), config=robot_config
    )
    assert ik_in_pan.converged
    q_in_pan = ik_in_pan.q
    zeros = np.zeros(6, dtype=np.float64)

    # (1) Compliant floor scrape: fn = 20.0 N (between F_slam_max=12 and F_floor_max=35), |vn| = 0.02 < 0.05
    for _ in range(5):  # 0.10 s > F_slam_duration_s (0.040 s)
        res = reflex.step(
            q_actual=q_in_pan,
            dq_actual=zeros,
            ddq_actual=zeros,
            q_cmd=q_in_pan,
            actuator_force=zeros,
            contact_normal_force_n=20.0,
            contact_normal_vel_mps=0.02,
            is_floor_contact=True,
            ik_cond=5.0,
            dt=0.02,
        )
        assert res.scrape_exempt is True
        assert res.triggered is False
        assert res.abort_cause == AbortCause.NONE

    # (2) Excessive floor force (>= F_floor_max = 35.0 N) must NOT be exempt
    reflex.reset()
    res_excess = None
    for _ in range(3):  # 0.06 s > 0.040 s
        res_excess = reflex.step(
            q_actual=q_in_pan,
            dq_actual=zeros,
            ddq_actual=zeros,
            q_cmd=q_in_pan,
            actuator_force=zeros,
            contact_normal_force_n=40.0,
            contact_normal_vel_mps=0.02,
            is_floor_contact=True,
            ik_cond=5.0,
            dt=0.02,
        )
    assert res_excess is not None
    assert res_excess.scrape_exempt is False
    assert res_excess.triggered is True
    assert res_excess.abort_cause == AbortCause.FORCE_LIMIT

    # (3) Rim/wall slam (is_floor_contact=False, fn=15.0 N): debounced for 2 ticks, triggers on 3rd
    reflex.reset()
    for tick in range(2):  # 0.02 s, 0.04 s <= 0.040 s
        r_deb = reflex.step(
            q_actual=q_in_pan,
            dq_actual=zeros,
            ddq_actual=zeros,
            q_cmd=q_in_pan,
            actuator_force=zeros,
            contact_normal_force_n=15.0,
            contact_normal_vel_mps=0.02,
            is_floor_contact=False,
            ik_cond=5.0,
            dt=0.02,
        )
        assert r_deb.scrape_exempt is False
        assert r_deb.triggered is False, f"Rim slam false-triggered early on tick {tick + 1}"

    r_rim = reflex.step(
        q_actual=q_in_pan,
        dq_actual=zeros,
        ddq_actual=zeros,
        q_cmd=q_in_pan,
        actuator_force=zeros,
        contact_normal_force_n=15.0,
        contact_normal_vel_mps=0.02,
        is_floor_contact=False,
        ik_cond=5.0,
        dt=0.02,
    )
    assert r_rim.scrape_exempt is False
    assert r_rim.triggered is True
    assert r_rim.abort_cause == AbortCause.FORCE_LIMIT

    # (4) High-speed floor slam (|vn| = 0.15 >= 0.05) triggers FORCE_LIMIT after > 0.040 s
    reflex.reset()
    r_fast = None
    for _ in range(3):
        r_fast = reflex.step(
            q_actual=q_in_pan,
            dq_actual=zeros,
            ddq_actual=zeros,
            q_cmd=q_in_pan,
            actuator_force=zeros,
            contact_normal_force_n=15.0,
            contact_normal_vel_mps=0.15,
            is_floor_contact=True,
            ik_cond=5.0,
            dt=0.02,
        )
    assert r_fast is not None
    assert r_fast.scrape_exempt is False
    assert r_fast.triggered is True
    assert r_fast.abort_cause == AbortCause.FORCE_LIMIT


# ---------------------------------------------------------------------------
# 2. Shake Orientation, Session Telemetry & Schema Cleanup
# ---------------------------------------------------------------------------


def test_execute_shake_retry_holds_tilted_wrist_roll(
    light_scenario_spec: ScenarioSpec,
    robot_config: RobotConfig,
) -> None:
    """execute_shake_retry holds tilted Arm_Twist pour roll (|q[3]| > 1.0) rather than upright 0.0."""
    env = ScoopEnv()
    env.reset(light_scenario_spec, seed=42)

    res = env.execute_shake_retry(shake_amp_rad=0.14, shake_hz=4.0, n_cycles=2)
    assert res.abort_cause == AbortCause.NONE
    assert res.reflex_triggered is False

    rec = env.get_rollout_recording()
    qpos_traj = np.asarray(rec["qpos"], dtype=np.float64)
    # Active joint 3 is Arm_Twist (the roll axis that tilts/inverts the spoon cup)
    arm_twist_traj = qpos_traj[:, 3]
    peak_abs_roll = float(np.max(np.abs(arm_twist_traj)))
    assert peak_abs_roll > 1.0, (
        f"Expected tilted Arm_Twist (|q[3]| > 1.0 rad) during shake retry, got max |q[3]|={peak_abs_roll:.3f}"
    )

    # Custom optional pour_roll & drop pose kwargs are accepted and clamped to soft limits
    res_custom = env.execute_shake_retry(
        shake_amp_rad=0.10,
        shake_hz=4.0,
        n_cycles=1,
        pour_roll=1.6,
        drop_x=0.01,
        drop_y=-0.115,
        drop_z=0.210,
    )
    assert res_custom.abort_cause == AbortCause.NONE

    res_clamped = env.execute_shake_retry(
        shake_amp_rad=0.10,
        shake_hz=4.0,
        n_cycles=1,
        pour_roll=10.0,
    )
    assert res_clamped.abort_cause == AbortCause.NONE
    rec_after = env.get_rollout_recording()
    hard_twist_hi = float(robot_config.hard_joint_limits[3, 1])
    assert float(np.max(np.abs(rec_after["qpos"][:, 3]))) <= hard_twist_hi + 0.05


def test_mcp_schema_drag_len_documents_minus_y(light_scenario_spec: ScenarioSpec) -> None:
    """MCP schema for execute_scoop_stroke.drag_len must document -Y (not +Y)."""
    env = ScoopEnv()
    env.reset(light_scenario_spec, seed=42)
    toolkit = ScoopToolkit(env)

    schemas = toolkit.get_mcp_tool_schemas()
    stroke_schema = next(s for s in schemas if s["name"] == "execute_scoop_stroke")
    drag_desc = stroke_schema["inputSchema"]["properties"]["drag_len"]["description"]
    assert "-Y" in drag_desc, f"Expected '-Y' in drag_len description, got: {drag_desc!r}"
    assert "+Y" not in drag_desc, f"Stale '+Y' still present in drag_len description: {drag_desc!r}"


def test_summarize_belief_for_agent_heightmap_4x4_and_joint_q() -> None:
    """_summarize_belief_for_agent includes 4x4 downsampled heightmap and rounded joint_q."""
    hm: list[list[float | None]] = [[0.0 for _ in range(24)] for _ in range(24)]
    mask: list[list[bool]] = [[True for _ in range(24)] for _ in range(24)]

    # Assign distinct constant values to each 6x6 block (br, bc)
    for br in range(4):
        for bc in range(4):
            val = round(0.005 * (br * 4 + bc + 1), 4)
            for r in range(br * 6, (br + 1) * 6):
                for c in range(bc * 6, (bc + 1) * 6):
                    hm[r][c] = val

    # Make block (3, 3) completely invalid (half mask=False, half None)
    for r in range(18, 24):
        for c in range(18, 24):
            if r < 21:
                mask[r][c] = False
            else:
                hm[r][c] = None

    belief_dict = _make_belief()
    belief_dict["pan_heightmap_m"] = hm
    belief_dict["pan_valid_mask"] = mask
    belief_dict["joint_q"] = [0.12345, -0.23456, -0.60123, 0.0, -0.40001, 1.56789]

    summary = _summarize_belief_for_agent(belief_dict)
    json.dumps(summary, allow_nan=False)

    assert "heightmap_4x4_m" in summary
    hm4 = summary["heightmap_4x4_m"]
    assert isinstance(hm4, list) and len(hm4) == 4
    for row in hm4:
        assert isinstance(row, list) and len(row) == 4

    for br in range(4):
        for bc in range(4):
            if br == 3 and bc == 3:
                assert hm4[br][bc] is None
            else:
                expected = round(0.005 * (br * 4 + bc + 1), 4)
                assert hm4[br][bc] == pytest.approx(expected, abs=1e-4)

    assert "joint_q" in summary
    assert summary["joint_q"] == [0.123, -0.235, -0.601, 0.0, -0.4, 1.568]


def test_session_step_does_not_append_cap_exceeded_command(
    light_scenario_spec: ScenarioSpec,
    tmp_path: Path,
) -> None:
    """session_step must NOT append commands to session.json when cap_exceeded is True."""
    spec_dict = dataclasses.asdict(light_scenario_spec)
    spec_dict["disturbances"] = list(spec_dict["disturbances"])
    scenario_yaml = tmp_path / "scenario_60.yaml"
    scenario_yaml.write_text(yaml.safe_dump(spec_dict, sort_keys=False), encoding="utf-8")

    session_dir = tmp_path / "cap_session"
    session_start(scenario_yaml, seed=42, session_dir=session_dir)

    shake_args = {"shake_amp_rad": 0.10, "shake_hz": 4.0, "n_cycles": 1}
    # Default max_shakes_per_stroke == 2
    out1 = session_step(session_dir, "execute_shake_retry", shake_args)
    out2 = session_step(session_dir, "execute_shake_retry", shake_args)
    out3 = session_step(session_dir, "execute_shake_retry", shake_args)

    assert out1["tool_meta"]["cap_exceeded"] is False
    assert out2["tool_meta"]["cap_exceeded"] is False
    assert out3["tool_meta"]["cap_exceeded"] is True

    saved_state = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    assert len(saved_state["commands"]) == 2, (
        f"Expected 2 recorded commands (cap-exceeded 3rd omitted), got {len(saved_state['commands'])}"
    )


# ---------------------------------------------------------------------------
# 3. Core-Tools -Y Alignment & Graduated reflex_recovery.py
# ---------------------------------------------------------------------------


def test_baseline_scoop_minus_y_drag_geometry() -> None:
    """baseline_scoop centers -Y drag on peak_y, respects front-rim clearance & back-divider headroom."""
    from policy.core_tools.baseline_scoop import plan_baseline_scoop

    xmin, xmax, ymin, ymax = ACTIVE_BOUNDS

    # Central peak: -Y drag interval [entry_y - drag_len, entry_y] strictly brackets peak_y
    peak_row, peak_col = 12, 12
    peak_y = ymin + (peak_row + 0.5) / 24.0 * (ymax - ymin)
    action = plan_baseline_scoop(_make_belief(peak_row=peak_row, peak_col=peak_col))
    assert action["tool"] == "execute_scoop_stroke"
    args = action["args"]

    assert args["entry_y"] > peak_y, (
        f"Expected entry_y ({args['entry_y']:.4f}) > peak_y ({peak_y:.4f}) for -Y drag"
    )
    assert args["entry_y"] - args["drag_len"] < peak_y, (
        f"Expected drag end ({args['entry_y'] - args['drag_len']:.4f}) < peak_y ({peak_y:.4f})"
    )

    # Front-rim peak (high row, near ymax): entry_y stays clear of front wall
    front_action = plan_baseline_scoop(_make_belief(peak_row=22, peak_col=12))
    front_args = front_action["args"]
    margin_y_front = min(0.055, 0.34 * (ymax - ymin))
    assert front_args["entry_y"] <= ymax - margin_y_front + 1e-6

    # Back-divider peak (low row, near ymin): drag_len respects back-divider headroom (>= 0.015)
    back_action = plan_baseline_scoop(_make_belief(peak_row=2, peak_col=12))
    back_args = back_action["args"]
    assert back_args["drag_len"] >= 0.015 - 1e-9
    assert back_args["entry_y"] - back_args["drag_len"] >= ymin + 0.035


def test_reflex_recovery_adapts_by_abort_cause() -> None:
    """reflex_recovery.plan_recovery_action adapts cleanly to FORCE_LIMIT, JOINT_LIMIT, IK_SINGULARITY."""
    from policy.core_tools.baseline_scoop import plan_baseline_scoop
    from policy.core_tools.reflex_recovery import plan_recovery_action

    xmin, xmax, ymin, ymax = ACTIVE_BOUNDS
    pan_cx = 0.5 * (xmin + xmax)
    pan_cy = 0.5 * (ymin + ymax)

    # Off-center peak so "toward pan center" shifts are observable
    base_belief = _make_belief(peak_row=18, peak_col=20, abort_cause="NONE")
    base_args = plan_baseline_scoop(base_belief)["args"]

    # (A) FORCE_LIMIT: raises entry_z (+4 mm), pulls entry_y toward pan center, steepens approach_pitch
    fl_belief = _make_belief(peak_row=18, peak_col=20, abort_cause="FORCE_LIMIT")
    fl_action = plan_recovery_action(fl_belief)
    assert fl_action["tool"] == "execute_scoop_stroke"
    json.dumps(fl_action, allow_nan=False)
    fl_args = fl_action["args"]

    assert fl_args["entry_z"] >= base_args["entry_z"] + 0.003, (
        f"Expected FORCE_LIMIT recovery to raise entry_z by ~4 mm: base={base_args['entry_z']:.4f}, rec={fl_args['entry_z']:.4f}"
    )
    assert abs(fl_args["entry_y"] - pan_cy) < abs(base_args["entry_y"] - pan_cy) - 1e-6, (
        f"Expected FORCE_LIMIT recovery to pull entry_y toward pan center {pan_cy:.4f}"
    )
    assert fl_args["approach_pitch"] < base_args["approach_pitch"], (
        f"Expected FORCE_LIMIT recovery to steepen approach_pitch: base={base_args['approach_pitch']}, rec={fl_args['approach_pitch']}"
    )

    # (B) JOINT_LIMIT & IK_SINGULARITY: move toward pan center, moderate pitch (-0.30), drop_z=0.210
    for cause in ("JOINT_LIMIT", "IK_SINGULARITY"):
        jl_belief = _make_belief(peak_row=18, peak_col=20, abort_cause=cause)
        jl_action = plan_recovery_action(jl_belief)
        assert jl_action["tool"] == "execute_scoop_stroke"
        json.dumps(jl_action, allow_nan=False)
        jl_args = jl_action["args"]

        dist_base = math.hypot(base_args["entry_x"] - pan_cx, base_args["entry_y"] - pan_cy)
        dist_rec = math.hypot(jl_args["entry_x"] - pan_cx, jl_args["entry_y"] - pan_cy)
        assert dist_rec < dist_base, (
            f"Expected {cause} recovery to move target toward pan center: base_dist={dist_base:.4f}, rec_dist={dist_rec:.4f}"
        )
        assert jl_args["approach_pitch"] == pytest.approx(-0.30, abs=0.05)
        assert jl_args["drop_z"] == pytest.approx(0.210, abs=0.005)

    # (C) Invalid heightmap returns safe_halt
    all_false = [[False for _ in range(24)] for _ in range(24)]
    halt_action = plan_recovery_action(_make_belief(valid_mask=all_false, abort_cause="FORCE_LIMIT"))
    assert halt_action["tool"] == "safe_halt"


def test_reflex_recovery_zero_scenario_id_branching_ast() -> None:
    """AST audit ensures reflex_recovery.py has zero scenario_id or food-preset branching."""
    src_path = CORE_TOOLS_DIR / "reflex_recovery.py"
    assert src_path.is_file(), f"Expected core tool file: {src_path}"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lower_val = node.value.lower()
            for forbidden in FORBIDDEN_SCENARIO_LITERALS:
                assert forbidden not in lower_val, (
                    f"Forbidden literal {forbidden!r} found in reflex_recovery.py: {node.value!r}"
                )
        elif isinstance(node, ast.Name):
            assert node.id != "scenario_id", "Forbidden identifier 'scenario_id' in reflex_recovery.py"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "scenario_id", "Forbidden attribute 'scenario_id' in reflex_recovery.py"


def test_router_delegates_non_none_abort_cause_to_reflex_recovery() -> None:
    """router.select_action routes abort_cause != NONE to plan_recovery_action, NONE to baseline."""
    from policy.core_tools.baseline_scoop import plan_baseline_scoop
    from policy.core_tools.reflex_recovery import plan_recovery_action
    from policy.core_tools.router import select_action

    b_none = _make_belief(peak_row=18, peak_col=20, abort_cause="NONE")
    assert select_action(b_none) == plan_baseline_scoop(b_none)

    for cause in ("FORCE_LIMIT", "JOINT_LIMIT", "IK_SINGULARITY"):
        b_err = _make_belief(peak_row=18, peak_col=20, abort_cause=cause)
        routed = select_action(b_err)
        expected = plan_recovery_action(b_err)
        assert routed == expected
        assert routed != plan_baseline_scoop(b_err)
