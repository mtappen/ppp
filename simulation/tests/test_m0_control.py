"""M0.2 unit tests: Control Stack (AbortCause, RobotConfig, Singularity-Damped IK,
C2 Quintic Trajectories, and 50 Hz Scrape-Tolerant Safe-Retract Reflex).

Grounded in:
  - simulation/docs/experimentation_architecture.md (§3.2, §4)
  - simulation/docs/experimentation_milestones.md (M0)
  - simulation/configs/experimentation.yaml
  - simulation/assets/gantry_scoop.xml
"""

from __future__ import annotations

import dataclasses
import math
from enum import Enum
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from scoop_sim.control import (
    ACTIVE_JOINT_NAMES,
    AbortCause,
    IKResult,
    QuinticTrajectory,
    ReflexStepResult,
    RobotConfig,
    SafeRetractReflex,
    eval_quintic,
    is_reachable,
    quintic_coeffs,
    solve_ik,
)

SIM_ROOT = Path(__file__).resolve().parent.parent
GANTRY_XML = SIM_ROOT / "assets" / "gantry_scoop.xml"
EXP_YAML = SIM_ROOT / "configs" / "experimentation.yaml"


@pytest.fixture(scope="module")
def gantry_model() -> mujoco.MjModel:
    assert GANTRY_XML.is_file(), f"Missing compiled MJCF: {GANTRY_XML}"
    return mujoco.MjModel.from_xml_path(str(GANTRY_XML))


@pytest.fixture(scope="module")
def robot_config(gantry_model: mujoco.MjModel) -> RobotConfig:
    return RobotConfig.from_mujoco(gantry_model)


def _fk_tip(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q: np.ndarray,
    config: RobotConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spoon_tip world position and 3x3 rotation matrix for 6-DOF active q."""
    j_qpos = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in config.joint_names
    ]
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config.spoon_tip_site)
    data.qpos[:] = 0.0
    data.qpos[j_qpos] = q
    mujoco.mj_kinematics(model, data)
    return data.site_xpos[tip_id].copy(), data.site_xmat[tip_id].reshape(3, 3).copy()


def _spoon_pitch_rad(fk_mat: np.ndarray) -> float:
    """Nose-elevation pitch of spoon_tip in world frame (negative = nose down, positive = nose up).

    In gantry_scoop.xml, the spoon bowl extends along local -Y, so world nose direction is -fk_mat[:, 1].
    """
    return math.asin(float(np.clip(-fk_mat[2, 1], -1.0, 1.0)))


# ---------------------------------------------------------------------------
# 1. AbortCause & RobotConfig
# ---------------------------------------------------------------------------


def test_abort_cause_and_robot_config(gantry_model: mujoco.MjModel) -> None:
    # Exact 9 AbortCause members from experimentation_architecture.md §3.2
    assert issubclass(AbortCause, str)
    assert issubclass(AbortCause, Enum)

    expected_causes = [
        "NONE",
        "FORCE_LIMIT",
        "COLLISION_IMPULSE",
        "TORQUE_SATURATION",
        "IK_SINGULARITY",
        "JOINT_LIMIT",
        "STICKY_CLING_STALL",
        "SENSOR_INVALID",
        "TIMEOUT",
    ]
    assert [m.name for m in AbortCause] == expected_causes
    for name in expected_causes:
        member = AbortCause[name]
        assert member.value == name
        assert str(member.value) == name

    # Active joint names contract
    assert tuple(ACTIVE_JOINT_NAMES) == (
        "Gantry_X",
        "Gantry_Y",
        "Shoulder_Pitch",
        "Arm_Twist",
        "Wrist_Pitch",
        "Wrist_Roll",
    )

    # RobotConfig dataclass + from_mujoco factory
    assert dataclasses.is_dataclass(RobotConfig)
    cfg = RobotConfig.from_mujoco(gantry_model)
    assert tuple(cfg.joint_names) == tuple(ACTIVE_JOINT_NAMES)
    assert cfg.z_clear_m == pytest.approx(0.185)
    assert cfg.spoon_tip_site == "spoon_tip"

    # Forcerange read directly from model.actuator_forcerange: (80, 80, 40, 20, 15, 12)
    expected_max_forces = np.array([80.0, 80.0, 40.0, 20.0, 15.0, 12.0])
    assert cfg.forcerange.shape == (6, 2)
    np.testing.assert_allclose(cfg.forcerange[:, 0], -expected_max_forces, atol=1e-6)
    np.testing.assert_allclose(cfg.forcerange[:, 1], expected_max_forces, atol=1e-6)
    np.testing.assert_allclose(cfg.forcerange, gantry_model.actuator_forcerange[:6], atol=1e-9)

    # Joint limits: hard limits from model.jnt_range, soft limits apply 5 deg margin on revolute stops
    assert cfg.hard_joint_limits.shape == (6, 2)
    assert cfg.soft_joint_limits.shape == (6, 2)

    margin_5deg = math.radians(5.0)
    slide_margin_m = 0.010
    for idx, jname in enumerate(ACTIVE_JOINT_NAMES):
        jid = mujoco.mj_name2id(gantry_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        hard_lo, hard_hi = gantry_model.jnt_range[jid]
        assert cfg.hard_joint_limits[idx, 0] == pytest.approx(hard_lo, abs=1e-6)
        assert cfg.hard_joint_limits[idx, 1] == pytest.approx(hard_hi, abs=1e-6)

        soft_lo, soft_hi = cfg.soft_joint_limits[idx]
        assert soft_lo >= hard_lo - 1e-9
        assert soft_hi <= hard_hi + 1e-9

        if gantry_model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
            # 5 deg soft margin applied on revolute cable/mechanical stops
            assert soft_lo == pytest.approx(hard_lo + margin_5deg, abs=1e-4)
            assert soft_hi == pytest.approx(hard_hi - margin_5deg, abs=1e-4)
        else:
            # 10 mm soft margin applied on prismatic gantry stops
            assert soft_lo == pytest.approx(hard_lo + slide_margin_m, abs=1e-4)
            assert soft_hi == pytest.approx(hard_hi - slide_margin_m, abs=1e-4)

    # Specifically verify Arm_Twist (idx 3) and Wrist_Roll (idx 5) are clamped to +-175 deg
    deg175 = math.radians(175.0)
    assert cfg.soft_joint_limits[3, 0] == pytest.approx(-deg175, abs=1e-4)
    assert cfg.soft_joint_limits[3, 1] == pytest.approx(deg175, abs=1e-4)
    assert cfg.soft_joint_limits[5, 0] == pytest.approx(-deg175, abs=1e-4)
    assert cfg.soft_joint_limits[5, 1] == pytest.approx(deg175, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. Verified Singularity-Damped IK
# ---------------------------------------------------------------------------


def test_ik_partitioned_bed_reachability_and_orientation(
    gantry_model: mujoco.MjModel,
    robot_config: RobotConfig,
) -> None:
    data = mujoco.MjData(gantry_model)
    deg175 = math.radians(175.0)

    # Sweep a 3D grid across the partitioned active bed:
    # x in [-0.065, 0.065], y in [-0.435, -0.260], z in [0.118, 0.160]
    xs = np.linspace(-0.065, 0.065, 5)
    ys = np.linspace(-0.435, -0.260, 5)
    zs = np.linspace(0.118, 0.160, 3)

    target_pitch = math.radians(-10.0)
    target_roll = 0.0

    for x in xs:
        for y in ys:
            for z in zs:
                xyz = np.array([x, y, z], dtype=np.float64)
                res = solve_ik(
                    gantry_model,
                    xyz,
                    target_pitch,
                    target_roll,
                    config=robot_config,
                )
                assert isinstance(res, IKResult)
                q, pos_err_m, pitch_err_rad, cond_num, converged = res

                assert converged is True, f"IK did not converge at xyz={xyz}"
                assert q.shape == (6,)
                assert np.all(np.isfinite(q))
                assert pos_err_m < 1e-3, f"pos_err_m={pos_err_m:.6f} >= 1 mm at xyz={xyz}"
                assert abs(pitch_err_rad) < math.radians(2.0), (
                    f"pitch_err_rad={math.degrees(pitch_err_rad):.2f} deg at xyz={xyz}"
                )
                assert np.isfinite(cond_num) and 0.0 < cond_num < 50.0, (
                    f"cond_num={cond_num:.2f} out of safe range at xyz={xyz}"
                )

                # Strict soft joint-limit clamping (including +-175 deg on Arm_Twist & Wrist_Roll)
                assert np.all(q >= robot_config.soft_joint_limits[:, 0] - 1e-9), (
                    f"q below soft lo at xyz={xyz}: q={q}"
                )
                assert np.all(q <= robot_config.soft_joint_limits[:, 1] + 1e-9), (
                    f"q above soft hi at xyz={xyz}: q={q}"
                )
                assert abs(q[3]) <= deg175 + 1e-9, f"Arm_Twist={math.degrees(q[3]):.2f} deg exceeds +-175"
                assert abs(q[5]) <= deg175 + 1e-9, f"Wrist_Roll={math.degrees(q[5]):.2f} deg exceeds +-175"

                # Independent MuJoCo FK verification: position accuracy, pitch accuracy & upright cup
                fk_pos, fk_mat = _fk_tip(gantry_model, data, q, robot_config)
                actual_err = float(np.linalg.norm(fk_pos - xyz))
                assert actual_err < 1e-3, f"FK error {actual_err:.6f} m >= 1 mm at xyz={xyz}"
                assert pos_err_m == pytest.approx(actual_err, abs=1e-4)

                actual_pitch = _spoon_pitch_rad(fk_mat)
                actual_pitch_err = abs(actual_pitch - target_pitch)
                assert actual_pitch_err < math.radians(2.0), (
                    f"FK pitch={math.degrees(actual_pitch):.2f} deg vs target={math.degrees(target_pitch):.2f} deg at xyz={xyz}"
                )
                assert abs(pitch_err_rad) == pytest.approx(actual_pitch_err, abs=1e-3)

                # Local +Z of spoon_tip is the upward cup opening normal; must face upward (> 0.5)
                cup_up_z = float(fk_mat[2, 2])
                assert cup_up_z > 0.5, (
                    f"Spoon cup inverted or tipped sideways (cup_up_z={cup_up_z:.3f}) at xyz={xyz}"
                )

                # is_reachable agrees on interior bed points
                assert is_reachable(
                    gantry_model, data, xyz, target_pitch, roll=target_roll, config=robot_config
                ) is True

    # Out-of-workspace points must be rejected by both is_reachable() and solve_ik()
    unreachable_points = [
        np.array([0.0, -0.515, 0.095]),   # Full-pan far corner (beyond partitioned bed reach)
        np.array([0.45, -0.35, 0.130]),   # Beyond Gantry_X travel
        np.array([0.0, -0.85, 0.130]),    # Way beyond Gantry_Y travel
        np.array([0.0, -0.35, 0.650]),    # Way above arm reach
        np.array([0.0, -0.35, -0.100]),   # Below table
    ]
    for bad_xyz in unreachable_points:
        assert (
            is_reachable(
                gantry_model, data, bad_xyz, target_pitch, roll=0.0, config=robot_config
            )
            is False
        ), f"Expected is_reachable=False for out-of-workspace point {bad_xyz}"

    bad_ik = solve_ik(
        gantry_model,
        unreachable_points[1],
        target_pitch,
        target_roll=0.0,
        config=robot_config,
    )
    assert bad_ik.converged is False


def test_ik_singularity_damping_near_wrist_pitch_zero(
    gantry_model: mujoco.MjModel,
    robot_config: RobotConfig,
) -> None:
    """Near Wrist_Pitch = 0 (Arm_Twist / Wrist_Roll collinearity), adaptive damping
    keeps IK numerically stable without NaNs, blow-up, or cable-stop violation."""
    data = mujoco.MjData(gantry_model)
    q_singular_init = np.array([0.0, -0.20, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    target_xyz = np.array([0.02, -0.35, 0.135], dtype=np.float64)

    res = solve_ik(
        gantry_model,
        target_xyz,
        target_pitch=0.0,
        target_roll=0.0,
        q_init=q_singular_init,
        config=robot_config,
    )
    assert res.converged is True
    assert np.all(np.isfinite(res.q))
    assert np.isfinite(res.cond_num) and res.cond_num > 0.0
    assert res.pos_err_m < 1e-3
    assert abs(res.q[3]) <= math.radians(175.0) + 1e-9

    fk_pos, fk_mat = _fk_tip(gantry_model, data, res.q, robot_config)
    assert float(np.linalg.norm(fk_pos - target_xyz)) < 1e-3
    assert float(fk_mat[2, 2]) > 0.5


# ---------------------------------------------------------------------------
# 3. C2 Quintic Trajectory Blending & Mid-Flight Splice
# ---------------------------------------------------------------------------


def test_quintic_c2_continuity_and_splice() -> None:
    # 3a. Single-segment closed-form quintic boundary exactness & derivative consistency
    q0 = np.array([0.0, -0.35, -0.40, 0.05, -0.30, 0.0])
    dq0 = np.array([0.05, 0.10, -0.20, 0.0, 0.15, -0.05])
    ddq0 = np.array([-0.10, 0.25, 0.30, -0.05, -0.20, 0.10])
    q1 = np.array([0.04, -0.28, -0.25, -0.02, -0.50, 0.08])
    dq1 = np.array([-0.02, 0.05, 0.10, 0.01, -0.10, 0.02])
    ddq1 = np.array([0.05, -0.15, -0.20, 0.02, 0.12, -0.04])
    T = 0.80

    coeffs = quintic_coeffs(q0, dq0, ddq0, q1, dq1, ddq1, T)

    p0, v0, a0 = eval_quintic(coeffs, 0.0)
    p1, v1, a1 = eval_quintic(coeffs, T)
    np.testing.assert_allclose(p0, q0, atol=1e-10)
    np.testing.assert_allclose(v0, dq0, atol=1e-10)
    np.testing.assert_allclose(a0, ddq0, atol=1e-10)
    np.testing.assert_allclose(p1, q1, atol=1e-10)
    np.testing.assert_allclose(v1, dq1, atol=1e-10)
    np.testing.assert_allclose(a1, ddq1, atol=1e-10)

    # Numerical derivative verification at interior points
    h = 1e-6
    for frac in (0.25, 0.5, 0.75):
        t = frac * T
        _, v_an, a_an = eval_quintic(coeffs, t)
        p_plus, v_plus, _ = eval_quintic(coeffs, t + h)
        p_minus, v_minus, _ = eval_quintic(coeffs, t - h)
        np.testing.assert_allclose(v_an, (p_plus - p_minus) / (2.0 * h), atol=1e-6)
        np.testing.assert_allclose(a_an, (v_plus - v_minus) / (2.0 * h), atol=1e-5)

    with pytest.raises(ValueError):
        quintic_coeffs(q0, dq0, ddq0, q1, dq1, ddq1, 0.0)
    with pytest.raises(ValueError):
        quintic_coeffs(q0, dq0, ddq0, q1, dq1, ddq1, -0.5)

    # 3b. Multi-via-point QuinticTrajectory C2 continuity across all transitions
    waypoints = np.array([
        [0.00, -0.37, -0.35, 0.0, -0.25, 0.0],
        [0.02, -0.32, -0.22, 0.0, -0.10, 0.0],
        [0.01, -0.28, -0.30, 0.0, -0.45, 0.0],
        [0.00, -0.12, -0.40, 0.0, -0.55, 0.0],
    ])
    durations = [0.50, 0.60, 0.70]
    traj = QuinticTrajectory(waypoints, durations)
    assert traj.duration == pytest.approx(sum(durations))

    # Start & end rest boundaries
    q_s, dq_s, ddq_s = traj.evaluate(0.0)
    q_e, dq_e, ddq_e = traj.evaluate(traj.duration)
    np.testing.assert_allclose(q_s, waypoints[0], atol=1e-9)
    np.testing.assert_allclose(dq_s, 0.0, atol=1e-9)
    np.testing.assert_allclose(ddq_s, 0.0, atol=1e-9)
    np.testing.assert_allclose(q_e, waypoints[-1], atol=1e-9)
    np.testing.assert_allclose(dq_e, 0.0, atol=1e-9)
    np.testing.assert_allclose(ddq_e, 0.0, atol=1e-9)

    # Every internal via-point is hit accurately with C2 (pos, vel, acc) continuity
    t_cum = 0.0
    eps = 1e-6
    for seg_idx, dur in enumerate(durations[:-1]):
        t_cum += dur
        q_at, _, _ = traj.evaluate(t_cum)
        np.testing.assert_allclose(q_at, waypoints[seg_idx + 1], atol=1e-9)

        q_l, dq_l, ddq_l = traj.evaluate(t_cum - eps)
        q_r, dq_r, ddq_r = traj.evaluate(t_cum + eps)
        np.testing.assert_allclose(q_l, q_r, atol=1e-4)
        np.testing.assert_allclose(dq_l, dq_r, atol=1e-4)
        np.testing.assert_allclose(ddq_l, ddq_r, atol=1e-3)

    # 3c. Mid-flight C2 re-splice from arbitrary non-zero (q_cur, dq_cur, ddq_cur)
    t_splice = 0.75  # mid-second-segment where velocity & acceleration are non-zero
    q_cur, dq_cur, ddq_cur = traj.evaluate(t_splice)
    assert np.linalg.norm(dq_cur) > 1e-3, "Expected non-zero velocity at splice point"

    retract_target = np.array([0.01, -0.30, -0.45, 0.0, -0.60, 0.0])
    spliced = traj.resplice(t_splice, [retract_target], [0.40])
    assert spliced.duration == pytest.approx(0.40)

    qs0, dqs0, ddqs0 = spliced.evaluate(0.0)
    np.testing.assert_allclose(qs0, q_cur, atol=1e-9)
    np.testing.assert_allclose(dqs0, dq_cur, atol=1e-9)
    np.testing.assert_allclose(ddqs0, ddq_cur, atol=1e-9)

    qs1, dqs1, ddqs1 = spliced.evaluate(spliced.duration)
    np.testing.assert_allclose(qs1, retract_target, atol=1e-9)
    np.testing.assert_allclose(dqs1, 0.0, atol=1e-9)
    np.testing.assert_allclose(ddqs1, 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 4. 50 Hz Scrape-Tolerant Safe-Retract Reflex
# ---------------------------------------------------------------------------


def test_safe_retract_reflex_rim_slam_vs_floor_scrape(
    gantry_model: mujoco.MjModel,
    robot_config: RobotConfig,
) -> None:
    data = mujoco.MjData(gantry_model)
    yaml_cfg = yaml.safe_load(EXP_YAML.read_text(encoding="utf-8"))["reflex"]

    reflex = SafeRetractReflex(gantry_model, config=robot_config)

    # Verify default thresholds loaded from configs/experimentation.yaml
    assert reflex.F_slam_max == pytest.approx(yaml_cfg["F_slam_max"])
    assert reflex.F_slam_duration_s == pytest.approx(yaml_cfg["F_slam_duration_s"])
    assert reflex.F_scrape_max == pytest.approx(yaml_cfg["F_scrape_max"])
    assert reflex.v_scrape_normal_max == pytest.approx(yaml_cfg["v_scrape_normal_max"])
    assert reflex.e_max == pytest.approx(yaml_cfg["e_max"])
    assert reflex.stall_duration_s == pytest.approx(yaml_cfg["stall_duration_s"])
    assert reflex.forcerange_sat_ratio == pytest.approx(yaml_cfg["forcerange_sat_ratio"])
    assert reflex.ik_cond_max == pytest.approx(yaml_cfg["ik_cond_max"])
    assert reflex.z_clear_m == pytest.approx(yaml_cfg["z_clear_m"])
    assert reflex.buffer_maxlen == 10  # 0.2 s @ 50 Hz

    # Solve a valid pose inside the partitioned pan bed (z = 0.130 m < z_clear_m = 0.185 m)
    in_pan_xyz = np.array([0.0, -0.35, 0.130], dtype=np.float64)
    ik_in_pan = solve_ik(gantry_model, in_pan_xyz, target_pitch=math.radians(-10.0), config=robot_config)
    assert ik_in_pan.converged
    q_in_pan = ik_in_pan.q
    dq_moving = np.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0])
    ddq_zero = np.zeros(6)
    zero_force = np.zeros(6)

    # (A) Light controlled pan-floor scrape (< 4.0 N, |v_n| < 0.05 m/s) must NOT false-trigger
    for _ in range(20):  # 0.40 s @ 50 Hz
        res = reflex.step(
            q_actual=q_in_pan,
            dq_actual=dq_moving,
            ddq_actual=ddq_zero,
            q_cmd=q_in_pan,
            actuator_force=zero_force,
            contact_normal_force_n=3.5,
            contact_normal_vel_mps=0.03,
            is_floor_contact=True,
            ik_cond=5.0,
            dt=0.02,
        )
        assert isinstance(res, ReflexStepResult)
        assert res.triggered is False
        assert res.abort_cause == AbortCause.NONE
        assert res.retract_trajectory is None
        assert res.scrape_exempt is True

    # Ring buffer should be capped at 10 samples (0.2 s @ 50 Hz)
    assert len(reflex.joint_buffer) == 10

    # (B) Brief rim spike (<= F_slam_duration_s = 0.040 s) should NOT trigger FORCE_LIMIT
    brief_res = reflex.step(
        q_actual=q_in_pan,
        dq_actual=dq_moving,
        ddq_actual=ddq_zero,
        q_cmd=q_in_pan,
        actuator_force=zero_force,
        contact_normal_force_n=15.0,
        contact_normal_vel_mps=0.10,
        is_floor_contact=False,
        ik_cond=5.0,
        dt=0.02,
    )
    assert brief_res.triggered is False
    assert brief_res.abort_cause == AbortCause.NONE

    # (C) Sustained forced rim slam (> 12.0 N for > F_slam_duration_s = 0.040 s) triggers vertical-first C2 retract
    mid_res = reflex.step(
        q_actual=q_in_pan,
        dq_actual=dq_moving,
        ddq_actual=ddq_zero,
        q_cmd=q_in_pan,
        actuator_force=zero_force,
        contact_normal_force_n=15.0,
        contact_normal_vel_mps=0.12,
        is_floor_contact=False,
        ik_cond=5.0,
        dt=0.02,
    )
    assert mid_res.triggered is False
    slam_res = reflex.step(
        q_actual=q_in_pan,
        dq_actual=dq_moving,
        ddq_actual=ddq_zero,
        q_cmd=q_in_pan,
        actuator_force=zero_force,
        contact_normal_force_n=15.0,
        contact_normal_vel_mps=0.12,
        is_floor_contact=False,
        ik_cond=5.0,
        dt=0.02,
    )
    assert slam_res.triggered is True
    assert slam_res.abort_cause == AbortCause.FORCE_LIMIT
    assert slam_res.strategy == "vertical_first"
    assert isinstance(slam_res.retract_trajectory, QuinticTrajectory)

    retract = slam_res.retract_trajectory
    # Verify C2 splice starts smoothly from current state
    qr0, dqr0, ddqr0 = retract.evaluate(0.0)
    np.testing.assert_allclose(qr0, q_in_pan, atol=1e-7)
    np.testing.assert_allclose(dqr0, dq_moving, atol=1e-7)
    np.testing.assert_allclose(ddqr0, ddq_zero, atol=1e-7)

    # Verify vertical-first clearance (z >= 0.185 m before any X/Y transit) + upward curl (+10 deg)
    start_pos, start_mat = _fk_tip(gantry_model, data, q_in_pan, robot_config)
    start_pitch = _spoon_pitch_rad(start_mat)
    end_q, _, _ = retract.evaluate(retract.duration)
    end_pos, end_mat = _fk_tip(gantry_model, data, end_q, robot_config)
    end_pitch = _spoon_pitch_rad(end_mat)
    assert end_pos[2] >= robot_config.z_clear_m - 1e-3, (
        f"Retract end z={end_pos[2]:.4f} m < z_clear_m={robot_config.z_clear_m}"
    )
    assert end_mat[2, 2] > 0.5, "Spoon cup must remain upright during vertical-first retract"
    curl_delta_rad = end_pitch - start_pitch
    assert curl_delta_rad == pytest.approx(math.radians(10.0), abs=math.radians(3.0)), (
        f"Expected ~+10 deg upward curl during vertical-first retract, got {math.degrees(curl_delta_rad):.2f} deg"
    )

    # Check that X/Y stays near start_pos[:2] while lifting to z_clear_m
    for t in np.linspace(0.0, retract.duration, 25):
        qt, _, _ = retract.evaluate(float(t))
        pt, _ = _fk_tip(gantry_model, data, qt, robot_config)
        if pt[2] < robot_config.z_clear_m - 0.005:
            xy_drift = float(np.linalg.norm(pt[:2] - start_pos[:2]))
            assert xy_drift < 0.025, (
                f"Premature X/Y transit ({xy_drift:.4f} m) while z={pt[2]:.4f} m < z_clear_m"
            )

    # (C2) Hard pan-floor slam (is_floor_contact=True, but force > F_slam_max & |v_n| > v_scrape_normal_max)
    # must NOT be exempted by the floor-scrape exemption
    reflex.reset()
    floor_slam_res = None
    for _ in range(3):  # 3 * 0.02 s = 0.06 s > F_slam_duration_s (0.040 s)
        floor_slam_res = reflex.step(
            q_actual=q_in_pan,
            dq_actual=dq_moving,
            ddq_actual=ddq_zero,
            q_cmd=q_in_pan,
            actuator_force=zero_force,
            contact_normal_force_n=15.0,
            contact_normal_vel_mps=0.12,
            is_floor_contact=True,
            ik_cond=5.0,
            dt=0.02,
        )
    assert floor_slam_res is not None
    assert floor_slam_res.scrape_exempt is False
    assert floor_slam_res.triggered is True
    assert floor_slam_res.abort_cause == AbortCause.FORCE_LIMIT
    assert floor_slam_res.strategy == "vertical_first"
    assert isinstance(floor_slam_res.retract_trajectory, QuinticTrajectory)

    # (D) Forced IK_SINGULARITY triggers joint-space reverse fallback along the 0.2 s buffer
    reflex.reset()
    assert len(reflex.joint_buffer) == 0

    buffered_path = [
        q_in_pan + np.array([0.0, 0.004 * i, 0.01 * i, 0.0, -0.01 * i, 0.0])
        for i in range(12)
    ]
    for q_step in buffered_path:
        r_ok = reflex.step(
            q_actual=q_step,
            dq_actual=np.zeros(6),
            ddq_actual=np.zeros(6),
            q_cmd=q_step,
            actuator_force=zero_force,
            ik_cond=10.0,
            dt=0.02,
        )
        assert r_ok.triggered is False

    assert len(reflex.joint_buffer) == 10
    expected_oldest = buffered_path[-10]

    sing_res = reflex.step(
        q_actual=buffered_path[-1],
        dq_actual=np.zeros(6),
        ddq_actual=np.zeros(6),
        q_cmd=buffered_path[-1],
        actuator_force=zero_force,
        ik_cond=75.0,  # > ik_cond_max (50.0)
        dt=0.02,
    )
    assert sing_res.triggered is True
    assert sing_res.abort_cause == AbortCause.IK_SINGULARITY
    assert sing_res.strategy == "joint_space_reverse"
    assert isinstance(sing_res.retract_trajectory, QuinticTrajectory)

    rev_start, _, _ = sing_res.retract_trajectory.evaluate(0.0)
    rev_end, _, _ = sing_res.retract_trajectory.evaluate(sing_res.retract_trajectory.duration)
    np.testing.assert_allclose(rev_start, buffered_path[-1], atol=1e-7)
    # Reversing along the 0.2 s buffer returns toward the oldest buffered sample
    np.testing.assert_allclose(rev_end, expected_oldest, atol=1e-2)


def test_safe_retract_reflex_torque_saturation_and_joint_limit(
    gantry_model: mujoco.MjModel,
    robot_config: RobotConfig,
) -> None:
    reflex = SafeRetractReflex(gantry_model, config=robot_config)
    q_base = np.array([0.0, -0.25, -0.20, 0.0, -0.20, 0.0])

    # Populate buffer with a short nominal approach
    for i in range(10):
        q_i = q_base + np.array([0.0, -0.005 * i, 0.0, 0.0, 0.0, 0.0])
        res = reflex.step(
            q_actual=q_i,
            dq_actual=np.zeros(6),
            ddq_actual=np.zeros(6),
            q_cmd=q_i,
            actuator_force=np.zeros(6),
            ik_cond=5.0,
            dt=0.02,
        )
        assert res.triggered is False

    q_jam = q_base + np.array([0.0, -0.045, 0.0, 0.0, 0.0, 0.0])
    q_cmd_jam = q_jam.copy()
    q_cmd_jam[4] += 0.08  # |q_cmd - q_actual| = 0.08 > e_max (0.05) on Wrist_Pitch

    # High tracking error WITHOUT >= 95% forcerange saturation must NOT trigger TORQUE_SATURATION
    low_torque = np.array([0.0, 0.0, 0.0, 0.0, 5.0, 0.0])  # 5 / 15 = 33% < 95%
    for _ in range(10):  # 0.20 s > 0.150 s
        res = reflex.step(
            q_actual=q_jam,
            dq_actual=np.zeros(6),
            ddq_actual=np.zeros(6),
            q_cmd=q_cmd_jam,
            actuator_force=low_torque,
            ik_cond=5.0,
            dt=0.02,
        )
        assert res.triggered is False

    # Now apply >= 95% forcerange saturation on Wrist_Pitch (0.95 * 15.0 = 14.25 N*m)
    sat_torque = np.array([0.0, 0.0, 0.0, 0.0, 14.5, 0.0])
    # 7 steps * 0.02 s = 0.14 s <= 0.150 s -> must not trigger yet
    for _ in range(7):
        res = reflex.step(
            q_actual=q_jam,
            dq_actual=np.zeros(6),
            ddq_actual=np.zeros(6),
            q_cmd=q_cmd_jam,
            actuator_force=sat_torque,
            ik_cond=5.0,
            dt=0.02,
        )
        assert res.triggered is False

    # 8th step -> 0.16 s > 0.150 s -> triggers TORQUE_SATURATION with joint-space reverse fallback
    sat_res = reflex.step(
        q_actual=q_jam,
        dq_actual=np.zeros(6),
        ddq_actual=np.zeros(6),
        q_cmd=q_cmd_jam,
        actuator_force=sat_torque,
        ik_cond=5.0,
        dt=0.02,
    )
    assert sat_res.triggered is True
    assert sat_res.abort_cause == AbortCause.TORQUE_SATURATION
    assert sat_res.strategy == "joint_space_reverse"
    assert isinstance(sat_res.retract_trajectory, QuinticTrajectory)

    # Hard joint limit violation triggers JOINT_LIMIT with joint-space reverse fallback
    reflex.reset()
    for i in range(5):
        q_i = q_base + np.array([0.0, 0.0, 0.0, math.radians(160.0 + 2.0 * i), 0.0, 0.0])
        r = reflex.step(
            q_actual=q_i,
            dq_actual=np.zeros(6),
            ddq_actual=np.zeros(6),
            q_cmd=q_i,
            actuator_force=np.zeros(6),
            ik_cond=5.0,
            dt=0.02,
        )
        assert r.triggered is False

    q_over_limit = q_base.copy()
    q_over_limit[3] = math.radians(185.0)  # Beyond +-180 deg hard cable stop (+ compliance tol)
    jlim_res = reflex.step(
        q_actual=q_over_limit,
        dq_actual=np.zeros(6),
        ddq_actual=np.zeros(6),
        q_cmd=q_over_limit,
        actuator_force=np.zeros(6),
        ik_cond=5.0,
        dt=0.02,
    )
    assert jlim_res.triggered is True
    assert jlim_res.abort_cause == AbortCause.JOINT_LIMIT
    assert jlim_res.strategy == "joint_space_reverse"
    assert isinstance(jlim_res.retract_trajectory, QuinticTrajectory)


def test_safe_retract_reflex_collision_impulse_threshold(
    gantry_model: mujoco.MjModel,
    robot_config: RobotConfig,
) -> None:
    """SafeRetractReflex loads C_max_ns from class1.C_max_ns and triggers COLLISION_IMPULSE."""
    full_cfg = yaml.safe_load(EXP_YAML.read_text(encoding="utf-8"))
    reflex = SafeRetractReflex(gantry_model, config=robot_config)
    assert reflex.C_max_ns == pytest.approx(full_cfg["class1"]["C_max_ns"])

    reflex_override = SafeRetractReflex(gantry_model, config=robot_config, C_max_ns=1.25)
    assert reflex_override.C_max_ns == pytest.approx(1.25)

    in_pan_xyz = np.array([0.0, -0.35, 0.130], dtype=np.float64)
    ik_in_pan = solve_ik(
        gantry_model, in_pan_xyz, target_pitch=math.radians(-10.0), config=robot_config
    )
    assert ik_in_pan.converged
    q_in_pan = ik_in_pan.q

    # Below or at C_max_ns -> does not trigger
    ok_res = reflex_override.step(
        q_actual=q_in_pan,
        dq_actual=np.zeros(6),
        ddq_actual=np.zeros(6),
        q_cmd=q_in_pan,
        actuator_force=np.zeros(6),
        cumulative_impulse_ns=1.25,
        dt=0.02,
    )
    assert ok_res.triggered is False
    assert ok_res.abort_cause == AbortCause.NONE

    # Exceeding C_max_ns -> triggers vertical-first retract with COLLISION_IMPULSE
    imp_res = reflex_override.step(
        q_actual=q_in_pan,
        dq_actual=np.zeros(6),
        ddq_actual=np.zeros(6),
        q_cmd=q_in_pan,
        actuator_force=np.zeros(6),
        cumulative_impulse_ns=1.30,
        dt=0.02,
    )
    assert imp_res.triggered is True
    assert imp_res.abort_cause == AbortCause.COLLISION_IMPULSE
    assert imp_res.strategy == "vertical_first"
    assert isinstance(imp_res.retract_trajectory, QuinticTrajectory)
