"""M0.2 Control Stack: AbortCause, RobotConfig, Singularity-Damped IK,
C2 Quintic Trajectory Blending, and 50 Hz Scrape-Tolerant Safe-Retract Reflex.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§3.2, §4)
  - simulation/docs/experimentation_milestones.md (M0)
  - simulation/configs/experimentation.yaml
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np
import yaml

ACTIVE_JOINT_NAMES: tuple[str, ...] = (
    "Gantry_X",
    "Gantry_Y",
    "Shoulder_Pitch",
    "Arm_Twist",
    "Wrist_Pitch",
    "Wrist_Roll",
)

_DEFAULT_EXP_YAML = Path(__file__).resolve().parent.parent / "configs" / "experimentation.yaml"


class AbortCause(str, Enum):
    """Typed abort/fault causes from experimentation_architecture.md §3.2."""

    NONE = "NONE"
    FORCE_LIMIT = "FORCE_LIMIT"
    COLLISION_IMPULSE = "COLLISION_IMPULSE"
    TORQUE_SATURATION = "TORQUE_SATURATION"
    IK_SINGULARITY = "IK_SINGULARITY"
    JOINT_LIMIT = "JOINT_LIMIT"
    STICKY_CLING_STALL = "STICKY_CLING_STALL"
    SENSOR_INVALID = "SENSOR_INVALID"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class RobotConfig:
    """Robot kinematic and actuator configuration isolated from MJCF internals."""

    joint_names: tuple[str, ...]
    hard_joint_limits: np.ndarray
    soft_joint_limits: np.ndarray
    forcerange: np.ndarray
    z_clear_m: float = 0.185
    spoon_tip_site: str = "spoon_tip"

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        *,
        joint_names: Sequence[str] = ACTIVE_JOINT_NAMES,
        revolute_margin_deg: float = 5.0,
        slide_margin_m: float = 0.010,
        z_clear_m: float = 0.185,
        spoon_tip_site: str = "spoon_tip",
    ) -> RobotConfig:
        """Construct a RobotConfig directly from a compiled MuJoCo model."""
        names = tuple(joint_names)
        n = len(names)
        margin_rad = math.radians(revolute_margin_deg)

        hard_limits = np.zeros((n, 2), dtype=np.float64)
        soft_limits = np.zeros((n, 2), dtype=np.float64)
        forcerange = np.zeros((n, 2), dtype=np.float64)

        # Map joint id -> actuator index for joint-driven actuators
        jnt_to_act: dict[int, int] = {}
        for act_id in range(model.nu):
            if model.actuator_trntype[act_id] == mujoco.mjtTrn.mjTRN_JOINT:
                jnt_to_act[int(model.actuator_trnid[act_id, 0])] = act_id

        for i, jname in enumerate(names):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Joint '{jname}' not found in MuJoCo model")
            lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            hard_limits[i] = (lo, hi)

            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
                s_lo = lo + margin_rad
                s_hi = hi - margin_rad
            else:
                s_lo = lo + slide_margin_m
                s_hi = hi - slide_margin_m
            if s_lo > s_hi:
                mid = 0.5 * (lo + hi)
                s_lo = s_hi = mid
            soft_limits[i] = (s_lo, s_hi)

            if jid in jnt_to_act:
                act_id = jnt_to_act[jid]
                forcerange[i] = model.actuator_forcerange[act_id]
            elif i < model.nu:
                forcerange[i] = model.actuator_forcerange[i]

        return cls(
            joint_names=names,
            hard_joint_limits=hard_limits,
            soft_joint_limits=soft_limits,
            forcerange=forcerange,
            z_clear_m=z_clear_m,
            spoon_tip_site=spoon_tip_site,
        )


class IKResult(NamedTuple):
    """Structured output of singularity-damped inverse kinematics."""

    q: np.ndarray
    pos_err_m: float
    pitch_err_rad: float
    cond_num: float
    converged: bool


def _joint_indices(
    model: mujoco.MjModel,
    config: RobotConfig,
) -> tuple[list[int], list[int], int]:
    j_qpos: list[int] = []
    j_dof: list[int] = []
    for name in config.joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint '{name}' not found in MuJoCo model")
        j_qpos.append(int(model.jnt_qposadr[jid]))
        j_dof.append(int(model.jnt_dofadr[jid]))
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config.spoon_tip_site)
    if tip_id < 0:
        raise ValueError(f"Site '{config.spoon_tip_site}' not found in MuJoCo model")
    return j_qpos, j_dof, tip_id


def _spoon_pitch_rad(rot_mat: np.ndarray) -> float:
    """Nose-elevation pitch of spoon_tip in world frame (negative = nose down, positive = nose up)."""
    return math.asin(float(np.clip(-rot_mat[2, 1], -1.0, 1.0)))


def _build_task_jacobian(
    model: mujoco.MjModel,
    d_ik: mujoco.MjData,
    tip_id: int,
    j_dof: list[int],
    jacp: np.ndarray,
    jacr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute 6x6 task Jacobian (pos_xyz, spoon_pitch, Arm_Twist, Wrist_Roll)."""
    mujoco.mj_jacSite(model, d_ik, jacp, jacr, tip_id)
    Jp = jacp[:, j_dof]
    Jr = jacr[:, j_dof]

    rot_mat = d_ik.site_xmat[tip_id].reshape(3, 3)
    nose = -rot_mat[:, 1]
    sin_p = float(np.clip(nose[2], -1.0, 1.0))
    pitch = math.asin(sin_p)
    cos_p = max(math.sqrt(max(0.0, 1.0 - sin_p * sin_p)), 1e-4)

    # d(sin(pitch))/dq = (omega x nose)_z = [nose_y, -nose_x, 0] @ Jr
    j_pitch = (1.0 / cos_p) * (np.array([nose[1], -nose[0], 0.0], dtype=np.float64) @ Jr)

    J = np.zeros((6, 6), dtype=np.float64)
    J[0:3, :] = Jp
    J[3, :] = j_pitch
    J[4, 3] = 1.0  # Arm_Twist -> target_roll (tilts/inverts spoon cup for pouring)
    J[5, 5] = 1.0  # Wrist_Roll -> 0 (vertical Z-yaw joint; keep aligned)
    return J, d_ik.site_xpos[tip_id].copy(), pitch, float(rot_mat[2, 2])


def _run_ik_from_seed(
    model: mujoco.MjModel,
    d_ik: mujoco.MjData,
    target_pos: np.ndarray,
    target_pitch: float,
    target_roll: float,
    q_seed: np.ndarray,
    j_qpos: list[int],
    j_dof: list[int],
    tip_id: int,
    soft_lo: np.ndarray,
    soft_hi: np.ndarray,
    max_iters: int,
    pos_tol_m: float,
    pitch_tol_rad: float,
    lambda_0: float,
    lambda_s: float,
    eps: float,
    ik_cond_max: float,
) -> IKResult:
    q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), soft_lo, soft_hi)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)

    pos_err_m = float("inf")
    pitch_err_rad = float("inf")
    cond_num = float("inf")
    cup_up_z = 0.0

    for _ in range(max_iters):
        d_ik.qpos[:] = 0.0
        d_ik.qpos[j_qpos] = q
        mujoco.mj_kinematics(model, d_ik)
        mujoco.mj_comPos(model, d_ik)

        J, cur_pos, cur_pitch, cup_up_z = _build_task_jacobian(
            model, d_ik, tip_id, j_dof, jacp, jacr
        )
        pos_err = target_pos - cur_pos
        pos_err_m = float(np.linalg.norm(pos_err))
        pitch_err_rad = float(target_pitch - cur_pitch)
        twist_err = float(target_roll - q[3])
        roll_err = float(0.0 - q[5])

        sv = np.linalg.svd(J, compute_uv=False)
        sigma_max = float(sv[0])
        sigma_min = float(sv[-1])
        cond_num = sigma_max / max(sigma_min, 1e-12)

        if (
            pos_err_m < min(pos_tol_m * 0.1, 1e-4)
            and abs(pitch_err_rad) < min(pitch_tol_rad * 0.1, 1e-3)
            and abs(twist_err) < 1e-3
            and abs(roll_err) < 1e-3
        ):
            break

        # Adaptive singularity damping: lambda = lambda_0 + lambda_s / (sigma_min^2 + eps)
        # Active near singularities (cond_num > ik_cond_max); nominal lambda_0^2 when well-conditioned.
        if cond_num > ik_cond_max:
            lam_dls = lambda_0 + lambda_s / (sigma_min * sigma_min + eps)
        else:
            lam_dls = lambda_0
        err = np.array(
            [pos_err[0], pos_err[1], pos_err[2], pitch_err_rad, twist_err, roll_err],
            dtype=np.float64,
        )
        dq = J.T @ np.linalg.solve(J @ J.T + (lam_dls * lam_dls) * eye6, err)

        # Clamp step magnitude for numerical stability
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.35:
            dq = dq * (0.35 / step_norm)

        q = np.clip(q + dq, soft_lo, soft_hi)

    # Final evaluation at converged q
    d_ik.qpos[:] = 0.0
    d_ik.qpos[j_qpos] = q
    mujoco.mj_kinematics(model, d_ik)
    mujoco.mj_comPos(model, d_ik)
    J, cur_pos, cur_pitch, cup_up_z = _build_task_jacobian(
        model, d_ik, tip_id, j_dof, jacp, jacr
    )
    pos_err_m = float(np.linalg.norm(target_pos - cur_pos))
    pitch_err_rad = float(target_pitch - cur_pitch)
    sv = np.linalg.svd(J, compute_uv=False)
    cond_num = float(sv[0]) / max(float(sv[-1]), 1e-12)

    upright_ok = (
        cup_up_z > 0.5
        if (abs(target_roll) < math.radians(45.0) and abs(target_pitch) < math.radians(55.0))
        else True
    )
    converged = bool(
        np.all(np.isfinite(q))
        and pos_err_m < pos_tol_m
        and abs(pitch_err_rad) < pitch_tol_rad
        and math.isfinite(cond_num)
        and cond_num < ik_cond_max
        and upright_ok
    )
    return IKResult(
        q=q,
        pos_err_m=pos_err_m,
        pitch_err_rad=pitch_err_rad,
        cond_num=cond_num,
        converged=converged,
    )


def solve_ik(
    model: mujoco.MjModel,
    target_pos: np.ndarray | Sequence[float],
    target_pitch: float = 0.0,
    target_roll: float = 0.0,
    q_init: np.ndarray | None = None,
    config: RobotConfig | None = None,
    *,
    max_iters: int = 120,
    pos_tol_m: float = 1e-3,
    pitch_tol_rad: float = math.radians(2.0),
    lambda_0: float = 0.01,
    lambda_s: float = 0.05,
    eps: float = 1e-4,
    ik_cond_max: float = 50.0,
    lock_shoulder_sign: bool = False,
) -> IKResult:
    """Singularity-damped least-squares IK for the 6-DOF gantry scoop robot."""
    cfg = config if config is not None else RobotConfig.from_mujoco(model)
    target_xyz = np.asarray(target_pos, dtype=np.float64).reshape(3)
    j_qpos, j_dof, tip_id = _joint_indices(model, cfg)
    soft_lo = cfg.soft_joint_limits[:, 0].copy()
    soft_hi = cfg.soft_joint_limits[:, 1].copy()
    d_ik = mujoco.MjData(model)

    # Analytical warm-start seeds avoiding the Shoulder_Pitch == 0 singularity
    q_init_arr: np.ndarray | None = None
    seeds: list[np.ndarray] = []
    if q_init is not None:
        q_init_arr = np.asarray(q_init, dtype=np.float64).reshape(6)
        if lock_shoulder_sign and abs(float(q_init_arr[2])) > 0.05:
            if float(q_init_arr[2]) < 0.0:
                soft_hi[2] = min(float(soft_hi[2]), -0.05)
            else:
                soft_lo[2] = max(float(soft_lo[2]), 0.05)
        seeds.append(q_init_arr)

    gx_guess = float(np.clip(target_xyz[0], soft_lo[0], soft_hi[0]))
    if q_init_arr is not None and float(q_init_arr[2]) > 0.0:
        q2_guesses = (0.35, -0.35)
    else:
        q2_guesses = (-0.35, 0.35)
    for q2_guess in q2_guesses:
        q4_guess = float(np.clip(-target_pitch - q2_guess, soft_lo[4], soft_hi[4]))
        gy_guess = float(
            np.clip(target_xyz[1] + 0.185 - 0.400 * math.sin(q2_guess), soft_lo[1], soft_hi[1])
        )
        seeds.append(
            np.array([gx_guess, gy_guess, q2_guess, target_roll, q4_guess, 0.0], dtype=np.float64)
        )

    best_unconverged: IKResult | None = None
    converged_candidates: list[IKResult] = []
    prefer_sign = (
        0
        if q_init_arr is None or abs(float(q_init_arr[2])) < 1e-6
        else (1 if float(q_init_arr[2]) > 0.0 else -1)
    )

    for seed in seeds:
        res = _run_ik_from_seed(
            model=model,
            d_ik=d_ik,
            target_pos=target_xyz,
            target_pitch=target_pitch,
            target_roll=target_roll,
            q_seed=seed,
            j_qpos=j_qpos,
            j_dof=j_dof,
            tip_id=tip_id,
            soft_lo=soft_lo,
            soft_hi=soft_hi,
            max_iters=max_iters,
            pos_tol_m=pos_tol_m,
            pitch_tol_rad=pitch_tol_rad,
            lambda_0=lambda_0,
            lambda_s=lambda_s,
            eps=eps,
            ik_cond_max=ik_cond_max,
        )
        if res.converged:
            if prefer_sign == 0 or (float(res.q[2]) * prefer_sign > 0.0):
                return res
            converged_candidates.append(res)
        elif best_unconverged is None or res.pos_err_m < best_unconverged.pos_err_m:
            best_unconverged = res

    if converged_candidates:
        if q_init_arr is not None:
            return min(converged_candidates, key=lambda r: float(np.linalg.norm(r.q - q_init_arr)))
        return converged_candidates[0]

    assert best_unconverged is not None
    return best_unconverged


def is_reachable(
    model: mujoco.MjModel,
    data: mujoco.MjData | None,
    xyz: np.ndarray | Sequence[float],
    pitch: float = 0.0,
    roll: float = 0.0,
    config: RobotConfig | None = None,
    *,
    pos_tol_m: float = 1e-3,
    pitch_tol_rad: float = math.radians(2.0),
    ik_cond_max: float = 50.0,
) -> bool:
    """Check whether (xyz, pitch, roll) is kinematically reachable within soft limits."""
    del data  # solve_ik uses an isolated MjData to avoid mutating caller state
    res = solve_ik(
        model,
        xyz,
        target_pitch=pitch,
        target_roll=roll,
        config=config,
        pos_tol_m=pos_tol_m,
        pitch_tol_rad=pitch_tol_rad,
        ik_cond_max=ik_cond_max,
    )
    return bool(res.converged)


# ---------------------------------------------------------------------------
# Lightweight C2 Quintic Trajectory Blending
# ---------------------------------------------------------------------------


def quintic_coeffs(
    q0: np.ndarray | Sequence[float],
    dq0: np.ndarray | Sequence[float],
    ddq0: np.ndarray | Sequence[float],
    q1: np.ndarray | Sequence[float],
    dq1: np.ndarray | Sequence[float],
    ddq1: np.ndarray | Sequence[float],
    T: float,
) -> np.ndarray:
    """Closed-form C2 quintic polynomial coefficients for (q0, dq0, ddq0) -> (q1, dq1, ddq1, T)."""
    T_f = float(T)
    if not math.isfinite(T_f) or T_f <= 0.0:
        raise ValueError(f"Segment duration T must be positive and finite, got {T}")

    c0 = np.asarray(q0, dtype=np.float64)
    c1 = np.asarray(dq0, dtype=np.float64)
    c2 = 0.5 * np.asarray(ddq0, dtype=np.float64)

    q1_a = np.asarray(q1, dtype=np.float64)
    dq1_a = np.asarray(dq1, dtype=np.float64)
    ddq1_a = np.asarray(ddq1, dtype=np.float64)

    T2 = T_f * T_f
    T3 = T2 * T_f
    T4 = T3 * T_f
    T5 = T4 * T_f

    dq_rem = q1_a - (c0 + c1 * T_f + c2 * T2)
    dv_rem = dq1_a - (c1 + 2.0 * c2 * T_f)
    da_rem = ddq1_a - 2.0 * c2

    c3 = (20.0 * dq_rem - 8.0 * T_f * dv_rem + T2 * da_rem) / (2.0 * T3)
    c4 = (-30.0 * dq_rem + 14.0 * T_f * dv_rem - 2.0 * T2 * da_rem) / (2.0 * T4)
    c5 = (12.0 * dq_rem - 6.0 * T_f * dv_rem + T2 * da_rem) / (2.0 * T5)
    return np.stack([c0, c1, c2, c3, c4, c5], axis=0)


def eval_quintic(
    coeffs: np.ndarray,
    t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate quintic polynomial position, velocity, and acceleration at time t."""
    tf = float(t)
    c0, c1, c2, c3, c4, c5 = coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4], coeffs[5]
    q = c0 + tf * (c1 + tf * (c2 + tf * (c3 + tf * (c4 + tf * c5))))
    dq = c1 + tf * (2.0 * c2 + tf * (3.0 * c3 + tf * (4.0 * c4 + tf * 5.0 * c5)))
    ddq = 2.0 * c2 + tf * (6.0 * c3 + tf * (12.0 * c4 + tf * 20.0 * c5))
    return q, dq, ddq


class QuinticTrajectory:
    """Multi-via-point C2 quintic trajectory with mid-flight re-splicing."""

    def __init__(
        self,
        waypoints: np.ndarray | Sequence[Sequence[float]],
        durations: Sequence[float],
        *,
        dq0: np.ndarray | None = None,
        ddq0: np.ndarray | None = None,
        dq_end: np.ndarray | None = None,
        ddq_end: np.ndarray | None = None,
    ) -> None:
        pts = np.asarray(waypoints, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2:
            raise ValueError("waypoints must be a 2D array with at least 2 points")
        durs = np.asarray(durations, dtype=np.float64)
        if durs.ndim != 1 or durs.shape[0] != pts.shape[0] - 1:
            raise ValueError("durations must have length len(waypoints) - 1")
        if np.any(~np.isfinite(durs)) or np.any(durs <= 0.0):
            raise ValueError("All segment durations must be positive and finite")

        n_pts, n_dof = pts.shape
        vels = np.zeros((n_pts, n_dof), dtype=np.float64)
        accs = np.zeros((n_pts, n_dof), dtype=np.float64)

        if dq0 is not None:
            vels[0] = np.asarray(dq0, dtype=np.float64)
        if ddq0 is not None:
            accs[0] = np.asarray(ddq0, dtype=np.float64)
        if dq_end is not None:
            vels[-1] = np.asarray(dq_end, dtype=np.float64)
        if ddq_end is not None:
            accs[-1] = np.asarray(ddq_end, dtype=np.float64)

        # Monotone-clamped time-weighted tangents at internal knots (prevents Z-sag & stop overshoot)
        for k in range(1, n_pts - 1):
            t_prev, t_next = durs[k - 1], durs[k]
            v_prev = (pts[k] - pts[k - 1]) / t_prev
            v_next = (pts[k + 1] - pts[k]) / t_next
            same_sign = (v_prev * v_next) > 0.0
            v_blend = (t_next * v_prev + t_prev * v_next) / (t_prev + t_next)
            a_blend = 2.0 * (v_next - v_prev) / (t_prev + t_next)
            vels[k] = np.where(same_sign, v_blend, 0.0)
            accs[k] = np.where(same_sign, a_blend, 0.0)

        self.waypoints = pts
        self.durations = durs
        self._t_starts = np.concatenate([[0.0], np.cumsum(durs)])
        self._segments = [
            quintic_coeffs(pts[i], vels[i], accs[i], pts[i + 1], vels[i + 1], accs[i + 1], durs[i])
            for i in range(n_pts - 1)
        ]

    @property
    def duration(self) -> float:
        return float(self._t_starts[-1])

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (q, dq, ddq) at time t in [0, duration]."""
        tc = float(np.clip(t, 0.0, self.duration))
        seg_idx = int(np.searchsorted(self._t_starts, tc, side="right")) - 1
        seg_idx = max(0, min(seg_idx, len(self._segments) - 1))
        t_local = tc - float(self._t_starts[seg_idx])
        return eval_quintic(self._segments[seg_idx], t_local)

    def resplice(
        self,
        t_splice: float,
        new_waypoints: Sequence[Sequence[float] | np.ndarray],
        new_durations: Sequence[float],
        *,
        dq_end: np.ndarray | None = None,
        ddq_end: np.ndarray | None = None,
    ) -> QuinticTrajectory:
        """Create a C2-continuous re-spliced trajectory starting from evaluate(t_splice)."""
        q_cur, dq_cur, ddq_cur = self.evaluate(t_splice)
        tail = np.asarray(new_waypoints, dtype=np.float64)
        if tail.ndim == 1:
            tail = tail.reshape(1, -1)
        all_waypoints = np.vstack([q_cur.reshape(1, -1), tail])
        return QuinticTrajectory(
            all_waypoints,
            new_durations,
            dq0=dq_cur,
            ddq0=ddq_cur,
            dq_end=dq_end,
            ddq_end=ddq_end,
        )


# ---------------------------------------------------------------------------
# 50 Hz Scrape-Tolerant Safe-Retract Reflex
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReflexStepResult:
    """Output of a single 50 Hz Safe-Retract Reflex step."""

    triggered: bool
    abort_cause: AbortCause
    strategy: str | None
    retract_trajectory: QuinticTrajectory | None
    scrape_exempt: bool = False


class SafeRetractReflex:
    """50 Hz scrape-tolerant runtime safety monitor and retract planner."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: RobotConfig | None = None,
        *,
        config_path: Path | None = None,
        buffer_maxlen: int = 10,
        **overrides: float,
    ) -> None:
        self.model = model
        self.config = config if config is not None else RobotConfig.from_mujoco(model)
        self._j_qpos, _, self._tip_id = _joint_indices(model, self.config)
        self._fk_data = mujoco.MjData(model)

        yaml_path = config_path if config_path is not None else _DEFAULT_EXP_YAML
        full_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        reflex_cfg = full_cfg["reflex"]
        class1_cfg = full_cfg.get("class1", {}) or {}

        self.F_slam_max: float = float(overrides.get("F_slam_max", reflex_cfg["F_slam_max"]))
        self.F_slam_duration_s: float = float(
            overrides.get("F_slam_duration_s", reflex_cfg["F_slam_duration_s"])
        )
        self.F_floor_max: float = float(
            overrides.get("F_floor_max", reflex_cfg.get("F_floor_max", 35.0))
        )
        self.F_scrape_max: float = float(overrides.get("F_scrape_max", reflex_cfg["F_scrape_max"]))
        self.v_scrape_normal_max: float = float(
            overrides.get("v_scrape_normal_max", reflex_cfg["v_scrape_normal_max"])
        )
        self.e_max: float = float(overrides.get("e_max", reflex_cfg["e_max"]))
        self.stall_duration_s: float = float(
            overrides.get("stall_duration_s", reflex_cfg["stall_duration_s"])
        )
        self.forcerange_sat_ratio: float = float(
            overrides.get("forcerange_sat_ratio", reflex_cfg["forcerange_sat_ratio"])
        )
        self.ik_cond_max: float = float(overrides.get("ik_cond_max", reflex_cfg["ik_cond_max"]))
        self.z_clear_m: float = float(overrides.get("z_clear_m", reflex_cfg["z_clear_m"]))
        self.C_max_ns: float = float(
            overrides.get("C_max_ns", class1_cfg.get("C_max_ns", 2.5))
        )
        self.joint_limit_tol_m: float = float(
            overrides.get("joint_limit_tol_m", reflex_cfg.get("joint_limit_tol_m", 0.004))
        )
        self.joint_limit_tol_rad: float = float(
            overrides.get("joint_limit_tol_rad", reflex_cfg.get("joint_limit_tol_rad", 0.04))
        )
        self._joint_limit_tol: np.ndarray = np.array(
            [
                self.joint_limit_tol_rad
                if model.jnt_type[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)]
                == mujoco.mjtJoint.mjJNT_HINGE
                else self.joint_limit_tol_m
                for jname in self.config.joint_names
            ],
            dtype=np.float64,
        )

        self.buffer_maxlen: int = int(buffer_maxlen)
        self.joint_buffer: deque[np.ndarray] = deque(maxlen=self.buffer_maxlen)
        self._max_actuator_force = np.max(np.abs(self.config.forcerange), axis=1)
        self._slam_timer_s: float = 0.0
        self._stall_timer_s: float = 0.0

    def reset(self) -> None:
        """Clear ring buffer and fault duration timers."""
        self.joint_buffer.clear()
        self._slam_timer_s = 0.0
        self._stall_timer_s = 0.0

    def _fk_tip(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._fk_data.qpos[:] = 0.0
        self._fk_data.qpos[self._j_qpos] = q
        mujoco.mj_kinematics(self.model, self._fk_data)
        return (
            self._fk_data.site_xpos[self._tip_id].copy(),
            self._fk_data.site_xmat[self._tip_id].reshape(3, 3).copy(),
        )

    def _build_joint_space_reverse(
        self,
        q_actual: np.ndarray,
        dq_actual: np.ndarray,
        ddq_actual: np.ndarray,
    ) -> QuinticTrajectory:
        if len(self.joint_buffer) > 0:
            buf = list(self.joint_buffer)
            q_oldest = buf[0].copy()
            if len(buf) >= 4:
                q_mid = buf[len(buf) // 2].copy()
                waypoints = np.vstack([q_actual, q_mid, q_oldest])
                durations = [0.15, 0.20]
            else:
                waypoints = np.vstack([q_actual, q_oldest])
                durations = [0.25]
        else:
            q_safe = np.clip(
                q_actual,
                self.config.soft_joint_limits[:, 0],
                self.config.soft_joint_limits[:, 1],
            )
            waypoints = np.vstack([q_actual, q_safe])
            durations = [0.25]

        return QuinticTrajectory(waypoints, durations, dq0=dq_actual, ddq0=ddq_actual)

    def _build_vertical_first_retract(
        self,
        q_actual: np.ndarray,
        dq_actual: np.ndarray,
        ddq_actual: np.ndarray,
    ) -> tuple[str, QuinticTrajectory]:
        start_pos, start_mat = self._fk_tip(q_actual)
        start_pitch = _spoon_pitch_rad(start_mat)
        # Keep pitch <= min(start_pitch, 0.0) so the +Y handle does not swing down into rims,
        # and preserve current Arm_Twist roll during vertical extraction.
        safe_pitch = min(float(start_pitch), 0.0)
        cur_roll = float(q_actual[3])

        z_target = max(float(start_pos[2]) + 0.02, self.z_clear_m, 0.210)
        z_mid = 0.5 * (float(start_pos[2]) + z_target)

        mid_xyz = np.array([start_pos[0], start_pos[1], z_mid], dtype=np.float64)
        top_xyz = np.array([start_pos[0], start_pos[1], z_target], dtype=np.float64)

        ik_mid = solve_ik(
            self.model,
            mid_xyz,
            target_pitch=safe_pitch,
            target_roll=cur_roll,
            q_init=q_actual,
            config=self.config,
            lock_shoulder_sign=True,
        )
        ik_top = solve_ik(
            self.model,
            top_xyz,
            target_pitch=safe_pitch,
            target_roll=cur_roll,
            q_init=ik_mid.q if ik_mid.converged else q_actual,
            config=self.config,
            lock_shoulder_sign=True,
        )

        if ik_top.converged:
            if ik_mid.converged:
                waypoints = np.vstack([q_actual, ik_mid.q, ik_top.q])
                durations = [0.20, 0.20]
            else:
                waypoints = np.vstack([q_actual, ik_top.q])
                durations = [0.35]
            traj = QuinticTrajectory(waypoints, durations, dq0=dq_actual, ddq0=ddq_actual)
            return "vertical_first", traj

        return "joint_space_reverse", self._build_joint_space_reverse(
            q_actual, dq_actual, ddq_actual
        )

    def step(
        self,
        q_actual: np.ndarray,
        dq_actual: np.ndarray,
        ddq_actual: np.ndarray,
        q_cmd: np.ndarray,
        actuator_force: np.ndarray,
        *,
        contact_normal_force_n: float = 0.0,
        contact_normal_vel_mps: float = 0.0,
        is_floor_contact: bool = False,
        ik_cond: float = 1.0,
        cumulative_impulse_ns: float = 0.0,
        dt: float = 0.02,
    ) -> ReflexStepResult:
        """Evaluate one 50 Hz safety step and return retract trajectory if triggered."""
        q_act = np.asarray(q_actual, dtype=np.float64).reshape(6)
        dq_act = np.asarray(dq_actual, dtype=np.float64).reshape(6)
        ddq_act = np.asarray(ddq_actual, dtype=np.float64).reshape(6)
        q_c = np.asarray(q_cmd, dtype=np.float64).reshape(6)
        act_f = np.asarray(actuator_force, dtype=np.float64).reshape(6)

        scrape_exempt = bool(
            is_floor_contact
            and contact_normal_force_n < self.F_floor_max
            and abs(contact_normal_vel_mps) < self.v_scrape_normal_max
        )

        # 1. Hard joint limit violation (beyond physical compliance tolerance) -> joint-space reverse fallback
        if np.any(q_act < self.config.hard_joint_limits[:, 0] - self._joint_limit_tol) or np.any(
            q_act > self.config.hard_joint_limits[:, 1] + self._joint_limit_tol
        ):
            traj = self._build_joint_space_reverse(q_act, dq_act, ddq_act)
            return ReflexStepResult(
                triggered=True,
                abort_cause=AbortCause.JOINT_LIMIT,
                strategy="joint_space_reverse",
                retract_trajectory=traj,
                scrape_exempt=scrape_exempt,
            )

        # 2. IK singularity -> joint-space reverse fallback
        if not math.isfinite(ik_cond) or ik_cond > self.ik_cond_max:
            traj = self._build_joint_space_reverse(q_act, dq_act, ddq_act)
            return ReflexStepResult(
                triggered=True,
                abort_cause=AbortCause.IK_SINGULARITY,
                strategy="joint_space_reverse",
                retract_trajectory=traj,
                scrape_exempt=scrape_exempt,
            )

        # 3. Non-exempt pan-rim/wall slam (> F_slam_max for > F_slam_duration_s)
        if not scrape_exempt and contact_normal_force_n > self.F_slam_max:
            self._slam_timer_s += dt
        else:
            self._slam_timer_s = 0.0

        if self._slam_timer_s > self.F_slam_duration_s:
            strategy, traj = self._build_vertical_first_retract(q_act, dq_act, ddq_act)
            return ReflexStepResult(
                triggered=True,
                abort_cause=AbortCause.FORCE_LIMIT,
                strategy=strategy,
                retract_trajectory=traj,
                scrape_exempt=scrape_exempt,
            )

        # 3b. Cumulative non-scrape collision impulse (> C_max_ns) -> vertical-first retract
        if cumulative_impulse_ns > self.C_max_ns:
            strategy, traj = self._build_vertical_first_retract(q_act, dq_act, ddq_act)
            return ReflexStepResult(
                triggered=True,
                abort_cause=AbortCause.COLLISION_IMPULSE,
                strategy=strategy,
                retract_trajectory=traj,
                scrape_exempt=scrape_exempt,
            )

        # 4. Sustained actuator stall (|q_cmd - q_actual| > e_max at >= 95% forcerange for > 150 ms)
        track_err = np.abs(q_c - q_act)
        sat_thresh = self.forcerange_sat_ratio * self._max_actuator_force
        stalled = bool(np.any((track_err > self.e_max) & (np.abs(act_f) >= sat_thresh)))
        if stalled:
            self._stall_timer_s += dt
        else:
            self._stall_timer_s = 0.0

        if self._stall_timer_s > self.stall_duration_s:
            traj = self._build_joint_space_reverse(q_act, dq_act, ddq_act)
            return ReflexStepResult(
                triggered=True,
                abort_cause=AbortCause.TORQUE_SATURATION,
                strategy="joint_space_reverse",
                retract_trajectory=traj,
                scrape_exempt=scrape_exempt,
            )

        # Nominal step: record safe joint state into 0.2 s ring buffer
        self.joint_buffer.append(q_act.copy())
        return ReflexStepResult(
            triggered=False,
            abort_cause=AbortCause.NONE,
            strategy=None,
            retract_trajectory=None,
            scrape_exempt=scrape_exempt,
        )
