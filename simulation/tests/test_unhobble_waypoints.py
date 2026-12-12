"""TDD tests for Unhobble — execute_waypoints Primitive & JOINT_LIMIT Compliance Fix.

Grounded in:
  - .agents/skills/scoop-dream/references/unhobbling_playbook.md
  - simulation/scoop_sim/control.py
  - simulation/scoop_sim/env.py
  - simulation/scoop_sim/tools.py
  - simulation/scoop_sim/tracing.py
"""

from __future__ import annotations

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
    QuinticTrajectory,
    RobotConfig,
    SafeRetractReflex,
)
from scoop_sim.env import BeliefState, ScoopEnv, StrokeResult
from scoop_sim.scenarios import ScenarioSpec
from scoop_sim.tools import (
    ScoopToolkit,
    session_finish,
    session_start,
    session_step,
)
from scoop_sim.tracing import replay_trace

SIM_ROOT = Path(__file__).resolve().parent.parent
GANTRY_XML = SIM_ROOT / "assets" / "gantry_scoop.xml"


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
        scenario_id="test_unhobble_waypoints_60",
        wave=1,
        food_preset="dry_beans",
        n_particles=60,
        fill_profile="uniform",
        pan_mode="partitioned_active_bed",
        target_mass_g=25.0,
        tolerance_g=5.0,
        multi_scoop_k=1,
    )


def _sample_6_waypoints() -> list[dict[str, float]]:
    """6-waypoint scoop-lift-transit-roll-pour trajectory inside reachable workspace."""
    return [
        {"x": 0.0, "y": -0.32, "z": 0.210, "pitch": -0.35, "roll": 0.0, "duration_s": 0.40},
        {"x": 0.0, "y": -0.32, "z": 0.155, "pitch": -0.35, "roll": 0.0, "duration_s": 0.45},
        {"x": 0.0, "y": -0.38, "z": 0.155, "pitch": -0.18, "roll": 0.0, "duration_s": 0.60},
        {"x": 0.0, "y": -0.38, "z": 0.215, "pitch": 0.10, "roll": 0.0, "duration_s": 0.50},
        {"x": 0.0, "y": -0.115, "z": 0.215, "pitch": 0.08, "roll": 0.0, "duration_s": 0.60},
        {"x": 0.0, "y": -0.115, "z": 0.195, "pitch": -0.30, "roll": 1.75, "duration_s": 0.55},
    ]


# ---------------------------------------------------------------------------
# 1. JOINT_LIMIT Compliance Tolerance vs. Genuine Hard-Stop Violation
# ---------------------------------------------------------------------------


def test_joint_limit_compliance_tolerance_vs_real_violation(
    gantry_model: mujoco.MjModel,
    robot_config: RobotConfig,
) -> None:
    """Tiny physical compliance graze does NOT false-trigger JOINT_LIMIT,
    while genuine hard-stop violations (> tol) immediately trigger JOINT_LIMIT
    with joint_space_reverse."""
    reflex = SafeRetractReflex(gantry_model, config=robot_config)

    # Default compliance tolerances exposed on SafeRetractReflex
    assert reflex.joint_limit_tol_m == pytest.approx(0.004, abs=1e-6)
    assert reflex.joint_limit_tol_rad == pytest.approx(0.04, abs=1e-6)

    q_base = np.array([0.0, -0.25, -0.20, 0.0, -0.20, 0.0], dtype=np.float64)
    zeros = np.zeros(6, dtype=np.float64)
    hard_lo = robot_config.hard_joint_limits[:, 0]
    hard_hi = robot_config.hard_joint_limits[:, 1]

    # (A) Tiny compliance grazes (0.001 m on prismatic 0-1, 0.01 rad on revolute 2-5)
    # must NOT false-trigger JOINT_LIMIT on either lower or upper hard stops.
    graze_cases = [
        (0, hard_hi[0] + 0.001),
        (0, hard_lo[0] - 0.001),
        (1, hard_hi[1] + 0.001),
        (1, hard_lo[1] - 0.001),
        (2, hard_hi[2] + 0.01),
        (3, hard_hi[3] + 0.01),
        (3, hard_lo[3] - 0.01),
        (4, hard_hi[4] + 0.01),
        (5, hard_hi[5] + 0.01),
        (5, hard_lo[5] - 0.01),
    ]
    for j_idx, q_val in graze_cases:
        reflex.reset()
        q_graze = q_base.copy()
        q_graze[j_idx] = q_val
        res = reflex.step(
            q_actual=q_graze,
            dq_actual=zeros,
            ddq_actual=zeros,
            q_cmd=q_graze,
            actuator_force=zeros,
            ik_cond=5.0,
            dt=0.02,
        )
        assert res.triggered is False, (
            f"Compliance graze on joint {j_idx} (val={q_val:.5f}) falsely triggered {res.abort_cause}"
        )
        assert res.abort_cause == AbortCause.NONE
        assert res.retract_trajectory is None

    # (B) Genuine hard-stop violations (> tol: 0.01 m on prismatic, 0.06 rad on revolute)
    # MUST immediately trigger AbortCause.JOINT_LIMIT with joint_space_reverse.
    violation_cases = [
        (0, hard_hi[0] + 0.01),
        (0, hard_lo[0] - 0.01),
        (1, hard_hi[1] + 0.01),
        (3, hard_hi[3] + 0.06),
        (3, hard_lo[3] - 0.06),
        (5, hard_hi[5] + 0.06),
        (5, hard_lo[5] - 0.06),
    ]
    for j_idx, q_val in violation_cases:
        reflex.reset()
        # Seed ring buffer with a nominal pose so joint_space_reverse has history
        reflex.step(
            q_actual=q_base,
            dq_actual=zeros,
            ddq_actual=zeros,
            q_cmd=q_base,
            actuator_force=zeros,
            ik_cond=5.0,
            dt=0.02,
        )
        q_viol = q_base.copy()
        q_viol[j_idx] = q_val
        res = reflex.step(
            q_actual=q_viol,
            dq_actual=zeros,
            ddq_actual=zeros,
            q_cmd=q_viol,
            actuator_force=zeros,
            ik_cond=5.0,
            dt=0.02,
        )
        assert res.triggered is True, (
            f"Genuine hard-stop violation on joint {j_idx} (val={q_val:.5f}) failed to trigger"
        )
        assert res.abort_cause == AbortCause.JOINT_LIMIT
        assert res.strategy == "joint_space_reverse"
        assert isinstance(res.retract_trajectory, QuinticTrajectory)


# ---------------------------------------------------------------------------
# 2. execute_waypoints across ScoopEnv, ScoopToolkit, Session CLI & Replay
# ---------------------------------------------------------------------------


def test_execute_waypoints_env_toolkit_session_and_replay(
    light_scenario_spec: ScenarioSpec,
    robot_config: RobotConfig,
    tmp_path: Path,
) -> None:
    """Runs a 6-waypoint scoop-lift-transit-roll-pour trajectory through ScoopEnv,
    ScoopToolkit, session_start/session_step/session_finish, and verifies MCP schema,
    optional defaults, return_clear=False + Wrist_Roll clamping, and exact replay_trace()
    determinism."""
    waypoints = _sample_6_waypoints()
    seed = 42

    # --- (A) Direct ScoopEnv execution ---
    env = ScoopEnv()
    env.reset(light_scenario_spec, seed=seed)
    res = env.execute_waypoints(waypoints, return_clear=True)

    assert isinstance(res, StrokeResult)
    assert isinstance(res.belief, BeliefState)
    assert res.abort_cause == AbortCause.NONE
    assert res.abort_cause != AbortCause.JOINT_LIMIT
    assert res.reflex_triggered is False
    assert res.duration_s > 0.0
    assert res.n_substeps > 0
    assert res.belief.stroke_index == 1

    # Zero oracle leakage on returned BeliefState
    belief_json = res.belief.to_json_dict()
    assert "on_spoon_g" not in belief_json
    assert "food_preset" not in belief_json

    # Command log records execute_waypoints cleanly
    cmd_log = env.get_command_log()
    assert len(cmd_log) == 1
    assert cmd_log[0]["name"] == "execute_waypoints"
    assert cmd_log[0]["kwargs"]["return_clear"] is True
    assert len(cmd_log[0]["kwargs"]["waypoints"]) == len(waypoints)

    env_gt = env.get_ground_truth_metrics()

    # --- (A2) Optional defaults (omit roll & duration_s) + return_clear=False + roll clamping ---
    res_defaults = env.execute_waypoints(
        [{"x": 0.0, "y": -0.35, "z": 0.195, "pitch": -0.10}],
        return_clear=True,
    )
    assert res_defaults.abort_cause == AbortCause.NONE
    assert res_defaults.duration_s >= 0.50

    res_no_clear = env.execute_waypoints(
        [{"x": 0.0, "y": -0.115, "z": 0.195, "pitch": -0.25, "roll": 5.0}],
        return_clear=False,
    )
    assert res_no_clear.abort_cause == AbortCause.NONE
    soft_roll_hi = float(robot_config.soft_joint_limits[5, 1])
    assert res_no_clear.belief.joint_q[5] == pytest.approx(soft_roll_hi, abs=0.15)
    assert res_no_clear.belief.joint_q[5] <= soft_roll_hi + 0.05
    cmd_log_after = env.get_command_log()
    assert cmd_log_after[-1]["name"] == "execute_waypoints"
    assert cmd_log_after[-1]["kwargs"]["return_clear"] is False

    # --- (B) ScoopToolkit execution & MCP schema ---
    env_tk = ScoopEnv()
    env_tk.reset(light_scenario_spec, seed=seed)
    toolkit = ScoopToolkit(env_tk)

    schemas = toolkit.get_mcp_tool_schemas()
    schema_names = {s["name"] for s in schemas}
    assert "execute_waypoints" in schema_names
    wp_schema = next(s for s in schemas if s["name"] == "execute_waypoints")
    wp_props = wp_schema["inputSchema"]["properties"]
    assert "waypoints" in wp_props
    assert "return_clear" in wp_props
    assert "waypoints" in wp_schema["inputSchema"]["required"]

    tk_out = toolkit.execute_waypoints(waypoints, return_clear=True)
    json.dumps(tk_out, allow_nan=False)  # strict RFC 8259 JSON
    assert tk_out["ok"] is True
    assert tk_out["cap_exceeded"] is False
    assert tk_out["abort_cause"] == "NONE"
    assert toolkit.total_strokes == 1

    tk_gt = env_tk.get_ground_truth_metrics()
    assert tk_gt["in_bowl_g"] == pytest.approx(env_gt["in_bowl_g"], abs=1e-6)
    assert tk_gt["total_spilled_g"] == pytest.approx(env_gt["total_spilled_g"], abs=1e-6)

    # --- (C) Session CLI lifecycle (session_start / session_step / session_finish) ---
    spec_dict = dataclasses.asdict(light_scenario_spec)
    spec_dict["disturbances"] = list(spec_dict["disturbances"])
    scenario_yaml = tmp_path / "scenario_60.yaml"
    scenario_yaml.write_text(yaml.safe_dump(spec_dict, sort_keys=False), encoding="utf-8")

    session_dir = tmp_path / "session_run"
    start_out = session_start(scenario_yaml, seed=seed, session_dir=session_dir)
    assert start_out["status"] == "started"

    step_out = session_step(
        session_dir,
        "execute_waypoints",
        {"waypoints": waypoints, "return_clear": True},
    )
    assert step_out["status"] == "ok"
    assert step_out["tool"] == "execute_waypoints"
    assert step_out["tool_meta"]["ok"] is True
    assert step_out["tool_meta"]["abort_cause"] == "NONE"

    finish_out = session_finish(session_dir, save_archival=False)
    assert finish_out["status"] == "finished"
    assert finish_out["metrics"]["abort_cause"] == "NONE"
    assert finish_out["metrics"]["stroke_index"] == 1
    trace_path = Path(finish_out["trace_path"])
    assert trace_path.is_file()

    # --- (D) Deterministic replay_trace() ---
    replayed = replay_trace(trace_path)
    assert replayed["stroke_index"] == 1
    assert replayed["in_bowl_g"] == pytest.approx(finish_out["metrics"]["in_bowl_g"], abs=1e-6)
    assert replayed["total_spilled_g"] == pytest.approx(
        finish_out["metrics"]["total_spilled_g"], abs=1e-6
    )
    assert replayed["in_bowl_g"] == pytest.approx(env_gt["in_bowl_g"], abs=1e-6)
    assert replayed["total_spilled_g"] == pytest.approx(env_gt["total_spilled_g"], abs=1e-6)


# ---------------------------------------------------------------------------
# 3. execute_waypoints Input Validation & Shared Stroke Cap
# ---------------------------------------------------------------------------


class _CapTestStubEnv:
    """Minimal fast ScoopEnv double for verifying shared max_top_ups_per_scoop cap."""

    def __init__(self) -> None:
        self.waypoint_calls = 0
        self.stroke_calls = 0
        self._target_scoop_index = 0
        self._stroke_index = 0

    def _make_belief(self) -> BeliefState:
        return BeliefState(
            pan_heightmap_m=np.full((24, 24), 0.015, dtype=np.float32),
            pan_valid_mask=np.ones((24, 24), dtype=np.bool_),
            pan_grid_bounds_m=(-0.068, 0.068, -0.425, -0.258),
            capture_arm_clear=True,
            pan_pose_m=(0.0, -0.34, 0.118, 0.0),
            bowl_pose_m=(0.0, -0.115, 0.094, 0.0),
            joint_q=(0.0, -0.10, -0.60, 0.0, -0.40, 0.0),
            joint_q_err=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            target_mass_g=25.0,
            tolerance_g=5.0,
            target_scoop_index=self._target_scoop_index,
            multi_scoop_k=2,
            bowl_mass_g=0.0,
            last_scoop_delta_g=None,
            stroke_index=self._stroke_index,
            elapsed_s=float(self._stroke_index),
            abort_cause=AbortCause.NONE,
        )

    def get_belief_state(self, *, capture_arm_clear: bool = True) -> BeliefState:
        del capture_arm_clear
        return self._make_belief()

    def execute_waypoints(
        self,
        waypoints: list[dict[str, float]],
        return_clear: bool = True,
    ) -> StrokeResult:
        del waypoints, return_clear
        self.waypoint_calls += 1
        self._stroke_index += 1
        return StrokeResult(
            belief=self._make_belief(),
            abort_cause=AbortCause.NONE,
            reflex_triggered=False,
            reflex_strategy=None,
            duration_s=0.5,
            n_substeps=250,
            peak_contact_force_n=0.0,
            peak_non_scrape_impulse_ns=0.0,
            peak_joint_err=0.0,
            peak_ik_cond=5.0,
            mechanical_work_j=0.1,
            telemetry={"bowl_delta_g": 0.0},
        )

    def execute_scoop_stroke(self, **kwargs: Any) -> StrokeResult:
        del kwargs
        self.stroke_calls += 1
        self._stroke_index += 1
        return StrokeResult(
            belief=self._make_belief(),
            abort_cause=AbortCause.NONE,
            reflex_triggered=False,
            reflex_strategy=None,
            duration_s=1.0,
            n_substeps=500,
            peak_contact_force_n=0.0,
            peak_non_scrape_impulse_ns=0.0,
            peak_joint_err=0.0,
            peak_ik_cond=5.0,
            mechanical_work_j=0.1,
            telemetry={"bowl_delta_g": 0.0},
        )


def test_execute_waypoints_validation(light_scenario_spec: ScenarioSpec) -> None:
    """Rejects empty waypoint list, > 12 waypoints, non-finite values, out-of-range
    duration_s, and enforces shared max_top_ups_per_scoop cap on ScoopToolkit."""
    env = ScoopEnv()
    env.reset(light_scenario_spec, seed=42)

    valid_wp = {"x": 0.0, "y": -0.35, "z": 0.16, "pitch": -0.1, "roll": 0.0, "duration_s": 0.50}

    # 1. Empty waypoint list
    with pytest.raises(ValueError):
        env.execute_waypoints([])

    # 2. > 12 waypoints
    with pytest.raises(ValueError):
        env.execute_waypoints([dict(valid_wp) for _ in range(13)])

    # 3. Non-finite values (NaN / +Inf / -Inf) in required & optional numeric fields
    for field_name in ("x", "y", "z", "pitch", "roll", "duration_s"):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_wp = dict(valid_wp)
            bad_wp[field_name] = bad_val
            with pytest.raises(ValueError):
                env.execute_waypoints([bad_wp])

    # 4. Out-of-range duration_s (< 0.15 or > 3.0)
    for bad_dur in (0.05, 0.0, -0.5, 3.5):
        bad_wp = dict(valid_wp)
        bad_wp["duration_s"] = bad_dur
        with pytest.raises(ValueError):
            env.execute_waypoints([bad_wp])

    # 5. Missing required fields (x, y, z, pitch)
    for req_key in ("x", "y", "z", "pitch"):
        bad_wp = dict(valid_wp)
        del bad_wp[req_key]
        with pytest.raises((ValueError, KeyError)):
            env.execute_waypoints([bad_wp])

    # 6. Shared per-target-scoop max_top_ups_per_scoop cap on ScoopToolkit
    stub_env = _CapTestStubEnv()
    tk = ScoopToolkit(stub_env)  # type: ignore[arg-type]
    assert tk.max_strokes_per_scoop == 3  # 1 + max_top_ups_per_scoop(2)

    # 2 execute_waypoints + 1 execute_scoop_stroke = 3 strokes (all allowed)
    r1 = tk.execute_waypoints([dict(valid_wp)])
    r2 = tk.execute_waypoints([dict(valid_wp)])
    r3 = tk.execute_scoop_stroke(
        entry_x=0.0,
        entry_y=-0.35,
        entry_z=0.13,
        approach_pitch=-0.15,
        drag_len=0.06,
        lift_pitch_rate=0.4,
        drop_x=0.0,
        drop_y=-0.115,
        drop_z=0.195,
        pour_angle=0.8,
    )
    assert r1["ok"] is True and r1["cap_exceeded"] is False
    assert r2["ok"] is True and r2["cap_exceeded"] is False
    assert r3["ok"] is True and r3["cap_exceeded"] is False
    assert stub_env.waypoint_calls == 2
    assert stub_env.stroke_calls == 1

    # 4th stroke via execute_waypoints on same target_scoop_index must be blocked
    r4 = tk.execute_waypoints([dict(valid_wp)])
    json.dumps(r4, allow_nan=False)
    assert stub_env.waypoint_calls == 2, "4th stroke must be rejected before stepping env"
    assert r4["ok"] is False
    assert r4["cap_exceeded"] is True
    assert r4["abort_cause"] == AbortCause.TIMEOUT.value

    # Advancing target_scoop_index resets the per-scoop cap
    stub_env._target_scoop_index = 1
    r5 = tk.execute_waypoints([dict(valid_wp)])
    assert r5["ok"] is True and r5["cap_exceeded"] is False
    assert stub_env.waypoint_calls == 3
