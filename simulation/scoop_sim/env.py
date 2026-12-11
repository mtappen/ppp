"""ScoopEnv, frozen BeliefState, ObservationAdapter, and OracleBeliefAdapter.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§3.1, §4, §6)
  - simulation/docs/experimentation_milestones.md (M1)
  - simulation/configs/experimentation.yaml
"""

from __future__ import annotations

import copy
import hashlib
import math
import subprocess
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import mujoco
import numpy as np
import yaml

from scoop_sim.cohesion import (
    DEFAULT_FOOD_PRESETS_PATH,
    CohesiveDEMKernel,
    FoodPreset,
    load_food_preset,
)
from scoop_sim.control import (
    ACTIVE_JOINT_NAMES,
    AbortCause,
    QuinticTrajectory,
    RobotConfig,
    SafeRetractReflex,
    solve_ik,
)
from scoop_sim.scenarios import (
    DEFAULT_BASE_XML,
    DEFAULT_EXP_YAML,
    SETTLE_CLEAR_Q,
    ScenarioSpec,
    build_scene_xml_string,
    compute_particle_ke,
    pan_bounds_for_mode,
    scenario_hash,
)

HEIGHTMAP_SHAPE: tuple[int, int] = (24, 24)
PAN_POSE_M: tuple[float, float, float, float] = (0.0, -0.34, 0.118, 0.0)
BOWL_POSE_M: tuple[float, float, float, float] = (0.0, -0.115, 0.094, 0.0)

_FLOOR_GEOM_NAMES: frozenset[str] = frozenset({"pan_floor", "pan_false_bottom"})
_PAN_BOWL_OBSTACLE_PREFIXES: tuple[str, ...] = (
    "pan_wall_",
    "pan_active_divider",
    "pan_floor",
    "pan_false_bottom",
    "bowl_wall_",
    "bowl_floor",
    "worktable_col",
)

_CACHED_GIT_SHA: str | None = None


def _get_sim_git_sha() -> str:
    global _CACHED_GIT_SHA
    if _CACHED_GIT_SHA is not None:
        return _CACHED_GIT_SHA
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        _CACHED_GIT_SHA = out or "unknown"
    except Exception:
        _CACHED_GIT_SHA = "unknown"
    return _CACHED_GIT_SHA


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sanitize_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


@dataclass(frozen=True)
class BeliefState:
    """Code-enforced policy observation contract (experimentation_architecture.md §3.1).

    Never exposes raw MuJoCo mjData, particle arrays, FoodPreset physics, or mid-lift
    on_spoon mass.
    """

    pan_heightmap_m: np.ndarray
    pan_valid_mask: np.ndarray
    pan_grid_bounds_m: tuple[float, float, float, float]
    capture_arm_clear: bool
    pan_pose_m: tuple[float, float, float, float]
    bowl_pose_m: tuple[float, float, float, float]
    joint_q: tuple[float, ...]
    joint_q_err: tuple[float, ...]
    target_mass_g: float
    tolerance_g: float
    target_scoop_index: int
    multi_scoop_k: int
    bowl_mass_g: float | None
    last_scoop_delta_g: float | None
    stroke_index: int
    elapsed_s: float
    abort_cause: AbortCause

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize to RFC 8259 strict JSON-compatible dict (NaN/Inf -> None)."""
        hm = np.asarray(self.pan_heightmap_m, dtype=np.float32)
        hm_list: list[list[float | None]] = [
            [_sanitize_float(float(v)) for v in row] for row in hm
        ]
        mask = np.asarray(self.pan_valid_mask, dtype=np.bool_)
        mask_list: list[list[bool]] = [[bool(v) for v in row] for row in mask]
        return {
            "pan_heightmap_m": hm_list,
            "pan_valid_mask": mask_list,
            "pan_grid_bounds_m": [_sanitize_float(v) for v in self.pan_grid_bounds_m],
            "capture_arm_clear": bool(self.capture_arm_clear),
            "pan_pose_m": [_sanitize_float(v) for v in self.pan_pose_m],
            "bowl_pose_m": [_sanitize_float(v) for v in self.bowl_pose_m],
            "joint_q": [_sanitize_float(v) for v in self.joint_q],
            "joint_q_err": [_sanitize_float(v) for v in self.joint_q_err],
            "target_mass_g": _sanitize_float(self.target_mass_g),
            "tolerance_g": _sanitize_float(self.tolerance_g),
            "target_scoop_index": int(self.target_scoop_index),
            "multi_scoop_k": int(self.multi_scoop_k),
            "bowl_mass_g": _sanitize_float(self.bowl_mass_g),
            "last_scoop_delta_g": _sanitize_float(self.last_scoop_delta_g),
            "stroke_index": int(self.stroke_index),
            "elapsed_s": _sanitize_float(self.elapsed_s),
            "abort_cause": self.abort_cause.value,
        }


@runtime_checkable
class ObservationAdapter(Protocol):
    """Pluggable observation adapter (Phase 1 Oracle -> Phase 2 RGB-D)."""

    def reset(self) -> None: ...

    def observe(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        pan_grid_bounds_m: tuple[float, float, float, float],
        pan_floor_z_m: float,
        particle_body_ids: Sequence[int],
        particle_radius_m: float,
        capture_arm_clear: bool,
        pan_pose_m: tuple[float, float, float, float],
        bowl_pose_m: tuple[float, float, float, float],
        joint_q: tuple[float, ...],
        joint_q_err: tuple[float, ...],
        target_mass_g: float,
        tolerance_g: float,
        target_scoop_index: int,
        multi_scoop_k: int,
        bowl_mass_g: float | None,
        last_scoop_delta_g: float | None,
        stroke_index: int,
        elapsed_s: float,
        abort_cause: AbortCause,
    ) -> BeliefState: ...


class OracleBeliefAdapter:
    """Phase 1 exact 24x24 pan heightmap adapter with pre-scoop clear-view caching.

    When capture_arm_clear=False, returns the last cached clear-view heightmap so
    policies cannot cheat with fresh mid-scoop oracle vision.
    """

    def __init__(self, grid_shape: tuple[int, int] = HEIGHTMAP_SHAPE) -> None:
        self._grid_shape = grid_shape
        self._cached_heightmap: np.ndarray | None = None
        self._cached_valid_mask: np.ndarray | None = None

    def reset(self) -> None:
        self._cached_heightmap = None
        self._cached_valid_mask = None

    def get_cache_state(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        hm = None if self._cached_heightmap is None else self._cached_heightmap.copy()
        mask = None if self._cached_valid_mask is None else self._cached_valid_mask.copy()
        return hm, mask

    def set_cache_state(
        self,
        heightmap: np.ndarray | None,
        valid_mask: np.ndarray | None,
    ) -> None:
        self._cached_heightmap = None if heightmap is None else heightmap.copy()
        self._cached_valid_mask = None if valid_mask is None else valid_mask.copy()

    def _compute_heightmap(
        self,
        data: mujoco.MjData,
        pan_grid_bounds_m: tuple[float, float, float, float],
        pan_floor_z_m: float,
        particle_body_ids: Sequence[int],
        particle_radius_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        h_rows, w_cols = self._grid_shape
        xmin, xmax, ymin, ymax = pan_grid_bounds_m
        dx = max(xmax - xmin, 1e-6)
        dy = max(ymax - ymin, 1e-6)

        hm = np.zeros((h_rows, w_cols), dtype=np.float32)
        mask = np.ones((h_rows, w_cols), dtype=np.bool_)

        for bid in particle_body_ids:
            p = data.xpos[bid]
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            if not (xmin <= px <= xmax and ymin <= py <= ymax):
                continue
            if pz < pan_floor_z_m - 0.015:
                continue
            col = int(np.clip(math.floor((px - xmin) / dx * w_cols), 0, w_cols - 1))
            row = int(np.clip(math.floor((py - ymin) / dy * h_rows), 0, h_rows - 1))
            top_h = max(0.0, pz + particle_radius_m - pan_floor_z_m)
            if top_h > hm[row, col]:
                hm[row, col] = np.float32(top_h)

        return hm, mask

    def observe(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        pan_grid_bounds_m: tuple[float, float, float, float],
        pan_floor_z_m: float,
        particle_body_ids: Sequence[int],
        particle_radius_m: float,
        capture_arm_clear: bool,
        pan_pose_m: tuple[float, float, float, float],
        bowl_pose_m: tuple[float, float, float, float],
        joint_q: tuple[float, ...],
        joint_q_err: tuple[float, ...],
        target_mass_g: float,
        tolerance_g: float,
        target_scoop_index: int,
        multi_scoop_k: int,
        bowl_mass_g: float | None,
        last_scoop_delta_g: float | None,
        stroke_index: int,
        elapsed_s: float,
        abort_cause: AbortCause,
    ) -> BeliefState:
        del model
        if capture_arm_clear or self._cached_heightmap is None or self._cached_valid_mask is None:
            hm, mask = self._compute_heightmap(
                data,
                pan_grid_bounds_m,
                pan_floor_z_m,
                particle_body_ids,
                particle_radius_m,
            )
            self._cached_heightmap = hm.copy()
            self._cached_valid_mask = mask.copy()
        else:
            hm = self._cached_heightmap.copy()
            mask = self._cached_valid_mask.copy()

        return BeliefState(
            pan_heightmap_m=hm,
            pan_valid_mask=mask,
            pan_grid_bounds_m=pan_grid_bounds_m,
            capture_arm_clear=bool(capture_arm_clear),
            pan_pose_m=pan_pose_m,
            bowl_pose_m=bowl_pose_m,
            joint_q=joint_q,
            joint_q_err=joint_q_err,
            target_mass_g=float(target_mass_g),
            tolerance_g=float(tolerance_g),
            target_scoop_index=int(target_scoop_index),
            multi_scoop_k=int(multi_scoop_k),
            bowl_mass_g=bowl_mass_g,
            last_scoop_delta_g=last_scoop_delta_g,
            stroke_index=int(stroke_index),
            elapsed_s=float(elapsed_s),
            abort_cause=abort_cause,
        )


@dataclass(frozen=True)
class StrokeResult:
    """Telemetry and updated BeliefState returned by execute_scoop_stroke / execute_shake_retry."""

    belief: BeliefState
    abort_cause: AbortCause
    reflex_triggered: bool
    reflex_strategy: str | None
    duration_s: float
    n_substeps: int
    peak_contact_force_n: float
    peak_non_scrape_impulse_ns: float
    peak_joint_err: float
    peak_ik_cond: float
    mechanical_work_j: float
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvSnapshot:
    """Deterministic full-state snapshot for ScoopEnv.snapshot() / restore()."""

    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    time: float
    qacc_warmstart: np.ndarray
    xfrc_applied: np.ndarray
    bond_state: np.ndarray
    rng_state: dict[str, Any]
    episode_counters: dict[str, Any]


@dataclass
class _PreSettledEntry:
    model: mujoco.MjModel
    xml_string: str
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    time: float
    qacc_warmstart: np.ndarray
    bond_state: np.ndarray


class _SnapshotLRU:
    """Bounded in-memory (+ optional disk) LRU cache for pre-settled scenario states."""

    def __init__(self, max_memory_entries: int = 16, cache_dir: Path | None = None) -> None:
        self._max_entries = max_memory_entries
        self._cache_dir = cache_dir
        self._mem: OrderedDict[tuple[str, ...], _PreSettledEntry] = OrderedDict()

    def get(self, key: tuple[str, ...]) -> _PreSettledEntry | None:
        entry = self._mem.get(key)
        if entry is not None:
            self._mem.move_to_end(key)
            return entry
        return None

    def put(self, key: tuple[str, ...], entry: _PreSettledEntry) -> None:
        self._mem[key] = entry
        self._mem.move_to_end(key)
        while len(self._mem) > self._max_entries:
            self._mem.popitem(last=False)

        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            key_hash = hashlib.sha256("|".join(key).encode("utf-8")).hexdigest()[:24]
            npz_path = self._cache_dir / f"settled_{key_hash}.npz"
            np.savez_compressed(
                npz_path,
                qpos=entry.qpos,
                qvel=entry.qvel,
                ctrl=entry.ctrl,
                time=np.array([entry.time], dtype=np.float64),
                qacc_warmstart=entry.qacc_warmstart,
                bond_state=entry.bond_state,
            )

    def load_disk_arrays(self, key: tuple[str, ...]) -> dict[str, np.ndarray] | None:
        if self._cache_dir is None:
            return None
        key_hash = hashlib.sha256("|".join(key).encode("utf-8")).hexdigest()[:24]
        npz_path = self._cache_dir / f"settled_{key_hash}.npz"
        if not npz_path.is_file():
            return None
        with np.load(npz_path) as data:
            return {k: data[k].copy() for k in data.files}


_GLOBAL_SNAPSHOT_CACHE = _SnapshotLRU(max_memory_entries=16)


class ScoopEnv:
    """Plain Python MuJoCo + Cohesive DEM scooping environment (Phase 1).

    Does not inherit from gymnasium.Env; exposes reset(), get_belief_state(),
    execute_scoop_stroke(), execute_shake_retry(), snapshot(), restore(),
    and outer-evaluator-only get_ground_truth_metrics().
    """

    def __init__(
        self,
        *,
        adapter: ObservationAdapter | None = None,
        base_xml: Path | str = DEFAULT_BASE_XML,
        config_path: Path | str = DEFAULT_EXP_YAML,
        food_presets_path: Path = DEFAULT_FOOD_PRESETS_PATH,
        cache_dir: Path | str | None = None,
    ) -> None:
        self._adapter: ObservationAdapter = (
            adapter if adapter is not None else OracleBeliefAdapter()
        )
        self._base_xml = Path(base_xml)
        self._config_path = Path(config_path)
        self._food_presets_path = Path(food_presets_path)
        self._cache = (
            _SnapshotLRU(max_memory_entries=16, cache_dir=Path(cache_dir))
            if cache_dir is not None
            else _GLOBAL_SNAPSHOT_CACHE
        )

        self._exp_cfg = yaml.safe_load(self._config_path.read_text(encoding="utf-8"))
        self._mjcf_hash = _file_sha256(self._base_xml)
        self._food_preset_hash = _file_sha256(self._food_presets_path)
        self._sim_git_sha = _get_sim_git_sha()

        # Populated by reset()
        self._spec: ScenarioSpec | None = None
        self._preset: FoodPreset | None = None
        self._xml_string: str = ""
        self._seed: int = 42
        self._rng: np.random.Generator = np.random.default_rng(42)
        self._model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._robot_config: RobotConfig | None = None
        self._cohesion: CohesiveDEMKernel | None = None
        self._reflex: SafeRetractReflex | None = None

        self._j_qpos: list[int] = []
        self._j_dof: list[int] = []
        self._tip_id: int = -1
        self._particle_body_ids: list[int] = []
        self._particle_dof_adrs: list[int] = []
        self._spoon_geom_ids: set[int] = set()
        self._obstacle_geom_ids: set[int] = set()
        self._floor_geom_ids: set[int] = set()

        # Episode state counters
        self._stroke_index: int = 0
        self._target_scoop_index: int = 0
        self._elapsed_s: float = 0.0
        self._bowl_mass_g: float = 0.0
        self._last_scoop_delta_g: float | None = None
        self._abort_cause: AbortCause = AbortCause.NONE
        self._reflex_count: int = 0

        # Command log & ~15 Hz rollout recording (for Level 1 trace.json & Level 2 archive.npz)
        self._command_log: list[dict[str, Any]] = []
        self._rec_t: list[float] = []
        self._rec_qpos: list[np.ndarray] = []
        self._rec_impulse: list[float] = []
        self._rec_rim_clearance: list[float] = []
        self._rec_phase_times: dict[str, float] = {}
        self._rec_peak_ik_cond: float = 1.0
        self._rec_max_impulse: float = 0.0
        self._rec_step_counter: int = 0

    def _require_reset(self) -> None:
        if (
            self._model is None
            or self._data is None
            or self._spec is None
            or self._preset is None
            or self._robot_config is None
            or self._cohesion is None
            or self._reflex is None
        ):
            raise RuntimeError("ScoopEnv.reset() must be called before stepping or querying state")

    def _index_scene_ids(self, model: mujoco.MjModel, n_particles: int) -> None:
        self._j_qpos = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in ACTIVE_JOINT_NAMES
        ]
        self._j_dof = [
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in ACTIVE_JOINT_NAMES
        ]
        self._tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip")
        self._particle_body_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bean_{i:03d}")
            for i in range(n_particles)
        ]
        self._particle_dof_adrs = [
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"bean_j_{i:03d}")])
            for i in range(n_particles)
        ]

        self._spoon_geom_ids = set()
        self._obstacle_geom_ids = set()
        self._floor_geom_ids = set()
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("spoon_cup_") or gname == "spoon_handle_col":
                self._spoon_geom_ids.add(gid)
            if gname in _FLOOR_GEOM_NAMES:
                self._floor_geom_ids.add(gid)
            if any(gname.startswith(pref) for pref in _PAN_BOWL_OBSTACLE_PREFIXES):
                self._obstacle_geom_ids.add(gid)

    def _cache_key(self, spec: ScenarioSpec, seed: int) -> tuple[str, ...]:
        return (
            scenario_hash(spec),
            self._mjcf_hash,
            self._food_preset_hash,
            self._sim_git_sha,
            str(int(seed)),
        )

    def reset(self, spec: ScenarioSpec, seed: int = 42) -> BeliefState:
        """Reset environment to pre-settled scenario state (using snapshot cache when available)."""
        self._spec = spec
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._preset = load_food_preset(
            spec.food_preset,
            config_path=self._food_presets_path,
            particle_diameter_scale=spec.particle_diameter_scale,
        )

        key = self._cache_key(spec, self._seed)
        cached = self._cache.get(key)

        if cached is not None:
            model = cached.model
            self._xml_string = cached.xml_string
            if self._model is not model or self._data is None:
                self._model = model
                self._data = mujoco.MjData(model)
                self._robot_config = RobotConfig.from_mujoco(model)
                self._cohesion = CohesiveDEMKernel(model, self._preset)
                self._reflex = SafeRetractReflex(
                    model, self._robot_config, config_path=self._config_path
                )
                self._index_scene_ids(model, spec.n_particles)
            else:
                mujoco.mj_resetData(model, self._data)
                assert self._cohesion is not None
                self._cohesion.update_preset(self._preset)

            self._data.qpos[:] = cached.qpos
            self._data.qvel[:] = cached.qvel
            self._data.ctrl[:] = cached.ctrl
            self._data.time = cached.time
            mujoco.mj_forward(model, self._data)
            self._data.qacc_warmstart[:] = cached.qacc_warmstart
            assert self._cohesion is not None
            self._cohesion.set_bond_state(cached.bond_state)
        else:
            xml_str = build_scene_xml_string(
                self._base_xml,
                spec,
                seed=self._seed,
                food_presets_path=self._food_presets_path,
            )
            self._xml_string = xml_str
            model = mujoco.MjModel.from_xml_string(xml_str)
            data = mujoco.MjData(model)
            self._model = model
            self._data = data
            self._robot_config = RobotConfig.from_mujoco(model)
            self._cohesion = CohesiveDEMKernel(model, self._preset)
            self._reflex = SafeRetractReflex(
                model, self._robot_config, config_path=self._config_path
            )
            self._index_scene_ids(model, spec.n_particles)

            disk_arrs = self._cache.load_disk_arrays(key)
            if disk_arrs is not None and disk_arrs["qpos"].shape == data.qpos.shape:
                data.qpos[:] = disk_arrs["qpos"]
                data.qvel[:] = disk_arrs["qvel"]
                data.ctrl[:] = disk_arrs["ctrl"]
                data.time = float(disk_arrs["time"][0])
                mujoco.mj_forward(model, data)
                data.qacc_warmstart[:] = disk_arrs["qacc_warmstart"]
                self._cohesion.set_bond_state(disk_arrs["bond_state"])
            else:
                data.qpos[self._j_qpos] = SETTLE_CLEAR_Q
                data.ctrl[:] = SETTLE_CLEAR_Q
                mujoco.mj_forward(model, data)
                dt = float(model.opt.timestep)
                n_settle = int(round(0.65 / dt))
                for _ in range(n_settle):
                    self._cohesion.apply(data)
                    data.ctrl[:] = SETTLE_CLEAR_Q
                    mujoco.mj_step(model, data)
                data.time = 0.0
                mujoco.mj_forward(model, data)

            self._cache.put(
                key,
                _PreSettledEntry(
                    model=model,
                    xml_string=xml_str,
                    qpos=data.qpos.copy(),
                    qvel=data.qvel.copy(),
                    ctrl=data.ctrl.copy(),
                    time=float(data.time),
                    qacc_warmstart=data.qacc_warmstart.copy(),
                    bond_state=self._cohesion.get_bond_state().copy(),
                ),
            )

        assert self._reflex is not None
        self._reflex.reset()
        self._adapter.reset()

        self._stroke_index = 0
        self._target_scoop_index = 0
        self._elapsed_s = 0.0
        self._last_scoop_delta_g = None
        self._abort_cause = AbortCause.NONE
        self._reflex_count = 0
        self._bowl_mass_g = self._measure_bowl_mass_g()

        assert self._data is not None
        self._command_log = []
        self._rec_t = [0.0]
        self._rec_qpos = [self._data.qpos.astype(np.float32).copy()]
        self._rec_impulse = [0.0]
        self._rec_rim_clearance = [self._compute_rim_clearance()]
        self._rec_phase_times = {"settled": 0.0}
        self._rec_peak_ik_cond = 1.0
        self._rec_max_impulse = 0.0
        self._rec_step_counter = 0

        return self.get_belief_state(capture_arm_clear=True)

    def _get_active_q(self) -> np.ndarray:
        assert self._data is not None
        return self._data.qpos[self._j_qpos].copy()

    def _get_active_dq(self) -> np.ndarray:
        assert self._data is not None
        return self._data.qvel[self._j_dof].copy()

    def _get_active_ddq(self) -> np.ndarray:
        assert self._data is not None
        return self._data.qacc[self._j_dof].copy()

    def _classify_particles(self) -> dict[str, float]:
        assert self._data is not None and self._preset is not None
        data = self._data
        tip_pos = data.site_xpos[self._tip_id]
        tip_mat = data.site_xmat[self._tip_id].reshape(3, 3)

        in_pan = 0
        in_bowl = 0
        on_spoon = 0
        spilled_table = 0
        spilled_floor = 0

        for bid in self._particle_body_ids:
            p = data.xpos[bid]
            rel = tip_mat.T @ (p - tip_pos)
            if abs(rel[0]) <= 0.034 and abs(rel[1]) <= 0.050 and -0.008 <= rel[2] <= 0.042:
                on_spoon += 1
                continue
            if -0.082 <= p[0] <= 0.082 and -0.516 <= p[1] <= -0.249 and 0.094 <= p[2] <= 0.185:
                in_pan += 1
            elif math.hypot(float(p[0]), float(p[1]) + 0.115) <= 0.098 and 0.094 <= p[2] <= 0.190:
                in_bowl += 1
            elif p[2] >= 0.090:
                spilled_table += 1
            else:
                spilled_floor += 1

        g_per_particle = self._preset.mass_kg * 1000.0
        total_g = len(self._particle_body_ids) * g_per_particle
        classified_g = (in_pan + on_spoon + in_bowl + spilled_table + spilled_floor) * g_per_particle
        return {
            "in_pan_g": float(in_pan * g_per_particle),
            "on_spoon_g": float(on_spoon * g_per_particle),
            "in_bowl_g": float(in_bowl * g_per_particle),
            "spilled_table_g": float(spilled_table * g_per_particle),
            "spilled_floor_g": float(spilled_floor * g_per_particle),
            "total_spilled_g": float((spilled_table + spilled_floor) * g_per_particle),
            "total_food_mass_g": float(total_g),
            "mass_conservation_err": float(abs(total_g - classified_g) / max(total_g, 1e-9)),
        }

    def _measure_bowl_mass_g(self) -> float:
        assert self._data is not None and self._preset is not None
        in_bowl = 0
        for bid in self._particle_body_ids:
            p = self._data.xpos[bid]
            if math.hypot(float(p[0]), float(p[1]) + 0.115) <= 0.098 and 0.094 <= p[2] <= 0.190:
                in_bowl += 1
        return float(in_bowl * self._preset.mass_kg * 1000.0)

    def get_belief_state(self, *, capture_arm_clear: bool = True) -> BeliefState:
        """Build the code-enforced BeliefState via the configured ObservationAdapter."""
        self._require_reset()
        assert self._model is not None and self._data is not None
        assert self._spec is not None and self._preset is not None

        bounds, z_floor = pan_bounds_for_mode(self._spec.pan_mode)
        pan_pose = (0.0, -0.34, z_floor, 0.0)
        q_act = self._get_active_q()
        q_err = np.abs(self._data.ctrl[:6] - q_act)

        return self._adapter.observe(
            self._model,
            self._data,
            pan_grid_bounds_m=bounds,
            pan_floor_z_m=z_floor,
            particle_body_ids=self._particle_body_ids,
            particle_radius_m=float(self._preset.semi_axes_m[2]),
            capture_arm_clear=capture_arm_clear,
            pan_pose_m=pan_pose,
            bowl_pose_m=BOWL_POSE_M,
            joint_q=tuple(float(v) for v in q_act),
            joint_q_err=tuple(float(v) for v in q_err),
            target_mass_g=self._spec.target_mass_g,
            tolerance_g=self._spec.tolerance_g,
            target_scoop_index=self._target_scoop_index,
            multi_scoop_k=self._spec.multi_scoop_k,
            bowl_mass_g=self._bowl_mass_g,
            last_scoop_delta_g=self._last_scoop_delta_g,
            stroke_index=self._stroke_index,
            elapsed_s=self._elapsed_s,
            abort_cause=self._abort_cause,
        )

    def _sense_spoon_obstacle_contact(self) -> tuple[float, float, bool]:
        """Return (max_normal_force_n, max_normal_vel_mps, is_floor_only_contact)."""
        assert self._model is not None and self._data is not None
        model = self._model
        data = self._data

        max_fn = 0.0
        max_vn = 0.0
        saw_obstacle = False
        saw_non_floor = False
        c_force = np.zeros(6, dtype=np.float64)

        for i in range(data.ncon):
            con = data.contact[i]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            if g1 in self._spoon_geom_ids and g2 in self._obstacle_geom_ids:
                obs_g = g2
            elif g2 in self._spoon_geom_ids and g1 in self._obstacle_geom_ids:
                obs_g = g1
            else:
                continue

            saw_obstacle = True
            if obs_g not in self._floor_geom_ids:
                saw_non_floor = True

            mujoco.mj_contactForce(model, data, i, c_force)
            fn = abs(float(c_force[0]))
            if fn > max_fn:
                max_fn = fn

            b1 = int(model.geom_bodyid[g1])
            b2 = int(model.geom_bodyid[g2])
            nx, ny, nz = float(con.frame[0]), float(con.frame[1]), float(con.frame[2])
            vn = abs(
                (float(data.cvel[b2, 3]) - float(data.cvel[b1, 3])) * nx
                + (float(data.cvel[b2, 4]) - float(data.cvel[b1, 4])) * ny
                + (float(data.cvel[b2, 5]) - float(data.cvel[b1, 5])) * nz
            )
            if vn > max_vn:
                max_vn = vn

        is_floor_contact = saw_obstacle and not saw_non_floor
        return max_fn, max_vn, is_floor_contact

    def _compute_rim_clearance(self) -> float:
        """Compute minimum 3D Euclidean distance from spoon_tip to pan or bowl rim."""
        assert self._data is not None and self._spec is not None
        tip = self._data.site_xpos[self._tip_id]
        px, py, pz = float(tip[0]), float(tip[1]), float(tip[2])

        bounds, _ = pan_bounds_for_mode(self._spec.pan_mode)
        xmin, xmax, ymin, ymax = bounds
        z_rim = 0.145
        if xmin <= px <= xmax and ymin <= py <= ymax:
            d_xy_pan = min(px - xmin, xmax - px, py - ymin, ymax - py)
        else:
            dx = max(xmin - px, 0.0, px - xmax)
            dy = max(ymin - py, 0.0, py - ymax)
            d_xy_pan = math.hypot(dx, dy)
        d_pan_rim = math.hypot(d_xy_pan, pz - z_rim)

        r_bowl = math.hypot(px - BOWL_POSE_M[0], py - BOWL_POSE_M[1])
        d_bowl_rim = math.hypot(abs(r_bowl - 0.098), pz - z_rim)
        return float(min(d_pan_rim, d_bowl_rim))

    def _record_frame(self, t_episode_s: float, impulse_ns: float) -> None:
        assert self._data is not None
        self._rec_t.append(float(t_episode_s))
        self._rec_qpos.append(self._data.qpos.astype(np.float32).copy())
        self._rec_impulse.append(float(impulse_ns))
        self._rec_rim_clearance.append(self._compute_rim_clearance())

    def _run_trajectory_with_reflex(
        self,
        traj: QuinticTrajectory,
        *,
        ik_cond: float = 1.0,
        shake_overlay: tuple[float, float, float, float] | None = None,
    ) -> tuple[AbortCause, bool, str | None, float, int, float, float, float, float]:
        """Execute a C2 quintic trajectory at 500 Hz with 50 Hz SafeRetractReflex monitoring.

        Optional shake_overlay = (t_start, t_end, amp_rad, freq_hz) adds a smooth-windowed
        sinusoidal Wrist_Pitch oscillation during [t_start, t_end].
        """
        assert self._model is not None and self._data is not None
        assert self._cohesion is not None and self._reflex is not None
        assert self._robot_config is not None

        self._reflex.reset()

        model = self._model
        data = self._data
        dt = float(model.opt.timestep)
        reflex_stride = max(1, int(round(0.02 / dt)))
        record_stride = max(1, int(round(1.0 / (15.0 * dt))))
        hard_lo = self._robot_config.hard_joint_limits[:, 0]
        hard_hi = self._robot_config.hard_joint_limits[:, 1]

        active_traj = traj
        t_local = 0.0
        total_dur = 0.0
        n_substeps = 0
        abort_cause = AbortCause.NONE
        reflex_triggered = False
        reflex_strategy: str | None = None
        in_retract = False

        peak_force_n = 0.0
        non_scrape_impulse_ns = 0.0
        interval_impulse_ns = 0.0
        peak_joint_err = 0.0
        work_j = 0.0

        while t_local < active_traj.duration - 1e-9:
            q_cmd, _, _ = active_traj.evaluate(t_local)

            if (not in_retract) and shake_overlay is not None:
                s_t0, s_t1, s_amp, s_hz = shake_overlay
                if s_t0 <= t_local <= s_t1 and s_t1 > s_t0 and s_amp > 0.0 and s_hz > 0.0:
                    tau = t_local - s_t0
                    dur_s = s_t1 - s_t0
                    env_win = math.sin(math.pi * tau / dur_s)
                    q_cmd = q_cmd.copy()
                    q_cmd[4] += s_amp * env_win * math.sin(2.0 * math.pi * s_hz * tau)

            q_cmd = np.clip(q_cmd, hard_lo, hard_hi)
            data.ctrl[:6] = q_cmd
            self._cohesion.apply(data)
            mujoco.mj_step(model, data)

            t_local += dt
            total_dur += dt
            n_substeps += 1
            self._rec_step_counter += 1

            q_act = self._get_active_q()
            dq_act = self._get_active_dq()
            act_f = data.actuator_force[:6].copy()
            err = float(np.max(np.abs(q_cmd - q_act)))
            if err > peak_joint_err:
                peak_joint_err = err
            work_j += float(np.sum(np.abs(act_f * dq_act))) * dt

            if (not in_retract) and (n_substeps % reflex_stride == 0):
                fn, vn, is_floor = self._sense_spoon_obstacle_contact()
                if fn > peak_force_n:
                    peak_force_n = fn
                if not is_floor and fn > 0.0:
                    d_imp = fn * (dt * reflex_stride)
                    non_scrape_impulse_ns += d_imp
                    interval_impulse_ns += d_imp

                ddq_act = self._get_active_ddq()
                res = self._reflex.step(
                    q_act,
                    dq_act,
                    ddq_act,
                    q_cmd,
                    act_f,
                    contact_normal_force_n=fn,
                    contact_normal_vel_mps=vn,
                    is_floor_contact=is_floor,
                    ik_cond=ik_cond,
                    dt=dt * reflex_stride,
                )
                if res.triggered:
                    reflex_triggered = True
                    abort_cause = res.abort_cause
                    reflex_strategy = res.strategy
                    self._reflex_count += 1
                    if res.retract_trajectory is not None:
                        active_traj = res.retract_trajectory
                        t_local = 0.0
                        in_retract = True
                    else:
                        self._record_frame(self._elapsed_s + total_dur, interval_impulse_ns)
                        interval_impulse_ns = 0.0
                        break

            if self._rec_step_counter % record_stride == 0:
                self._record_frame(self._elapsed_s + total_dur, interval_impulse_ns)
                interval_impulse_ns = 0.0

        return (
            abort_cause,
            reflex_triggered,
            reflex_strategy,
            total_dur,
            n_substeps,
            peak_force_n,
            non_scrape_impulse_ns,
            peak_joint_err,
            work_j,
        )

    def execute_scoop_stroke(
        self,
        entry_x: float,
        entry_y: float,
        entry_z: float,
        approach_pitch: float,
        drag_len: float,
        lift_pitch_rate: float,
        drop_x: float,
        drop_y: float,
        drop_z: float,
        pour_angle: float,
        shake_amp: float = 0.0,
        shake_hz: float = 0.0,
    ) -> StrokeResult:
        """Execute 1 smooth C2 quintic scoop-and-pour cycle under 50 Hz SafeRetractReflex."""
        self._require_reset()
        assert self._model is not None and self._data is not None
        assert self._robot_config is not None and self._cohesion is not None

        self._command_log.append(
            {
                "name": "execute_scoop_stroke",
                "kwargs": {
                    "entry_x": float(entry_x),
                    "entry_y": float(entry_y),
                    "entry_z": float(entry_z),
                    "approach_pitch": float(approach_pitch),
                    "drag_len": float(drag_len),
                    "lift_pitch_rate": float(lift_pitch_rate),
                    "drop_x": float(drop_x),
                    "drop_y": float(drop_y),
                    "drop_z": float(drop_z),
                    "pour_angle": float(pour_angle),
                    "shake_amp": float(shake_amp),
                    "shake_hz": float(shake_hz),
                },
            }
        )

        t_stroke_start = self._elapsed_s
        prev_bowl_g = self._bowl_mass_g
        q_cur = self._get_active_q()
        z_transit = max(self._robot_config.z_clear_m + 0.025, float(drop_z), 0.205)

        drag_y = float(np.clip(entry_y + drag_len, -0.420, -0.265))
        lift_pitch = float(np.clip(approach_pitch + lift_pitch_rate * 0.65, -0.45, 0.70))
        pour_pitch = float(np.clip(-abs(pour_angle), -0.95, 0.0))

        # Cartesian phases: approach -> entry -> drag -> lift -> transit -> pour -> hold_pour -> clear
        cartesian_targets: list[tuple[np.ndarray, float, float, float]] = [
            (np.array([entry_x, entry_y, z_transit], dtype=np.float64), float(approach_pitch), 0.0, 0.40),
            (np.array([entry_x, entry_y, entry_z], dtype=np.float64), float(approach_pitch), 0.0, 0.45),
            (np.array([entry_x, drag_y, entry_z], dtype=np.float64), float(approach_pitch + 0.10), 0.0, 0.65),
            (np.array([entry_x, drag_y, z_transit], dtype=np.float64), lift_pitch, 0.0, 0.55),
            (np.array([drop_x, drop_y, z_transit], dtype=np.float64), lift_pitch, 0.0, 0.65),
            (np.array([drop_x, drop_y, drop_z], dtype=np.float64), pour_pitch, 0.0, 0.55),
        ]

        waypoints: list[np.ndarray] = [q_cur]
        durations: list[float] = []
        peak_ik_cond = 1.0
        q_prev = q_cur.copy()

        for xyz, pitch, roll, dur in cartesian_targets:
            ik_res = solve_ik(
                self._model,
                xyz,
                target_pitch=pitch,
                target_roll=roll,
                q_init=q_prev,
                config=self._robot_config,
            )
            if not math.isfinite(ik_res.cond_num):
                peak_ik_cond = float("inf")
            else:
                peak_ik_cond = max(peak_ik_cond, float(ik_res.cond_num))
            q_next = ik_res.q if np.all(np.isfinite(ik_res.q)) else q_prev
            waypoints.append(q_next)
            durations.append(dur)
            q_prev = q_next

        # Optional shake phase held at pour pose
        shake_overlay: tuple[float, float, float, float] | None = None
        if shake_amp > 0.0 and shake_hz > 0.0:
            t_shake_start = float(sum(durations))
            shake_dur = float(np.clip(2.0 / max(shake_hz, 0.5), 0.30, 1.20))
            waypoints.append(q_prev.copy())
            durations.append(shake_dur)
            shake_overlay = (t_shake_start, t_shake_start + shake_dur, float(shake_amp), float(shake_hz))

        # Return to clear pose above workspace for clean post-stroke observation
        waypoints.append(SETTLE_CLEAR_Q.copy())
        durations.append(0.45)

        traj = QuinticTrajectory(waypoints, durations)
        (
            abort_cause,
            reflex_triggered,
            reflex_strategy,
            dur_s,
            n_substeps,
            peak_force_n,
            non_scrape_impulse_ns,
            peak_joint_err,
            work_j,
        ) = self._run_trajectory_with_reflex(
            traj,
            ik_cond=peak_ik_cond,
            shake_overlay=shake_overlay,
        )

        # Brief settle so poured particles land in the bowl
        dt = float(self._model.opt.timestep)
        record_stride = max(1, int(round(1.0 / (15.0 * dt))))
        settle_steps = int(round(0.20 / dt))
        q_hold = self._data.ctrl[:6].copy()
        for step_idx in range(settle_steps):
            self._data.ctrl[:6] = q_hold
            self._cohesion.apply(self._data)
            mujoco.mj_step(self._model, self._data)
            dur_s += dt
            self._rec_step_counter += 1
            if self._rec_step_counter % record_stride == 0 or step_idx == settle_steps - 1:
                self._record_frame(t_stroke_start + dur_s, 0.0)
        n_substeps += settle_steps

        if math.isfinite(peak_ik_cond):
            self._rec_peak_ik_cond = max(self._rec_peak_ik_cond, float(peak_ik_cond))
        self._rec_max_impulse = max(self._rec_max_impulse, float(non_scrape_impulse_ns))

        # Record canonical phase timestamps for this stroke
        t_entry = t_stroke_start + durations[0] + durations[1]
        t_drag = t_entry + durations[2]
        t_lift = t_drag + durations[3]
        t_transit = t_lift + durations[4]
        t_pour = t_transit + durations[5]
        t_shake = t_pour + 0.5 * durations[6] if shake_overlay is not None else t_pour
        t_post_drop = t_stroke_start + dur_s
        self._rec_phase_times.update(
            {
                "entry": t_entry,
                "scoop_drag": t_drag,
                "lift": t_lift,
                "transit": t_transit,
                "pour": t_pour,
                "shake": t_shake,
                "post_drop": t_post_drop,
            }
        )

        self._stroke_index += 1
        self._elapsed_s += dur_s
        new_bowl_g = self._measure_bowl_mass_g()
        delta_g = new_bowl_g - prev_bowl_g
        self._bowl_mass_g = new_bowl_g
        self._last_scoop_delta_g = delta_g
        self._abort_cause = abort_cause

        belief = self.get_belief_state(capture_arm_clear=not reflex_triggered)
        return StrokeResult(
            belief=belief,
            abort_cause=abort_cause,
            reflex_triggered=reflex_triggered,
            reflex_strategy=reflex_strategy,
            duration_s=dur_s,
            n_substeps=n_substeps,
            peak_contact_force_n=peak_force_n,
            peak_non_scrape_impulse_ns=non_scrape_impulse_ns,
            peak_joint_err=peak_joint_err,
            peak_ik_cond=peak_ik_cond,
            mechanical_work_j=work_j,
            telemetry={"bowl_delta_g": delta_g},
        )

    def execute_shake_retry(
        self,
        shake_amp_rad: float,
        shake_hz: float,
        n_cycles: int = 2,
    ) -> StrokeResult:
        """Execute a sticky-release flick/shake over the bowl and return updated BeliefState."""
        self._require_reset()
        assert self._model is not None and self._data is not None
        assert self._robot_config is not None and self._cohesion is not None

        self._command_log.append(
            {
                "name": "execute_shake_retry",
                "kwargs": {
                    "shake_amp_rad": float(shake_amp_rad),
                    "shake_hz": float(shake_hz),
                    "n_cycles": int(n_cycles),
                },
            }
        )

        t_retry_start = self._elapsed_s
        prev_bowl_g = self._bowl_mass_g
        q_cur = self._get_active_q()

        bowl_drop_xyz = np.array([0.0, -0.115, 0.195], dtype=np.float64)
        ik_pour = solve_ik(
            self._model,
            bowl_drop_xyz,
            target_pitch=-0.75,
            target_roll=0.0,
            q_init=q_cur,
            config=self._robot_config,
        )
        q_pour = ik_pour.q if np.all(np.isfinite(ik_pour.q)) else q_cur
        peak_ik_cond = float(ik_pour.cond_num) if math.isfinite(ik_pour.cond_num) else float("inf")

        cycles = max(1, int(n_cycles))
        hz = max(float(shake_hz), 0.5)
        amp = float(np.clip(abs(shake_amp_rad), 0.0, 0.5))
        shake_dur = float(np.clip(cycles / hz, 0.25, 2.0))

        waypoints = [q_cur, q_pour, q_pour.copy(), SETTLE_CLEAR_Q.copy()]
        durations = [0.35, shake_dur, 0.35]
        shake_overlay = (0.35, 0.35 + shake_dur, amp, hz)

        traj = QuinticTrajectory(waypoints, durations)
        (
            abort_cause,
            reflex_triggered,
            reflex_strategy,
            dur_s,
            n_substeps,
            peak_force_n,
            non_scrape_impulse_ns,
            peak_joint_err,
            work_j,
        ) = self._run_trajectory_with_reflex(
            traj,
            ik_cond=peak_ik_cond,
            shake_overlay=shake_overlay,
        )

        # Brief settle so dislodged food lands in bowl
        dt = float(self._model.opt.timestep)
        record_stride = max(1, int(round(1.0 / (15.0 * dt))))
        settle_steps = int(round(0.15 / dt))
        q_hold = self._data.ctrl[:6].copy()
        for step_idx in range(settle_steps):
            self._data.ctrl[:6] = q_hold
            self._cohesion.apply(self._data)
            mujoco.mj_step(self._model, self._data)
            dur_s += dt
            self._rec_step_counter += 1
            if self._rec_step_counter % record_stride == 0 or step_idx == settle_steps - 1:
                self._record_frame(t_retry_start + dur_s, 0.0)
        n_substeps += settle_steps

        if math.isfinite(peak_ik_cond):
            self._rec_peak_ik_cond = max(self._rec_peak_ik_cond, float(peak_ik_cond))
        self._rec_max_impulse = max(self._rec_max_impulse, float(non_scrape_impulse_ns))
        self._rec_phase_times["shake"] = t_retry_start + 0.35 + 0.5 * shake_dur
        self._rec_phase_times["post_drop"] = t_retry_start + dur_s

        self._elapsed_s += dur_s
        new_bowl_g = self._measure_bowl_mass_g()
        delta_g = new_bowl_g - prev_bowl_g
        self._bowl_mass_g = new_bowl_g
        self._last_scoop_delta_g = delta_g
        self._abort_cause = abort_cause

        belief = self.get_belief_state(capture_arm_clear=not reflex_triggered)
        return StrokeResult(
            belief=belief,
            abort_cause=abort_cause,
            reflex_triggered=reflex_triggered,
            reflex_strategy=reflex_strategy,
            duration_s=dur_s,
            n_substeps=n_substeps,
            peak_contact_force_n=peak_force_n,
            peak_non_scrape_impulse_ns=non_scrape_impulse_ns,
            peak_joint_err=peak_joint_err,
            peak_ik_cond=peak_ik_cond,
            mechanical_work_j=work_j,
            telemetry={"bowl_delta_g": delta_g, "n_cycles": cycles},
        )

    def snapshot(self) -> EnvSnapshot:
        """Capture deterministic snapshot of physics, DEM bonds, RNG, and episode counters."""
        self._require_reset()
        assert self._data is not None and self._cohesion is not None

        adapter_cache: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
        if isinstance(self._adapter, OracleBeliefAdapter):
            adapter_cache = self._adapter.get_cache_state()

        return EnvSnapshot(
            qpos=self._data.qpos.copy(),
            qvel=self._data.qvel.copy(),
            ctrl=self._data.ctrl.copy(),
            time=float(self._data.time),
            qacc_warmstart=self._data.qacc_warmstart.copy(),
            xfrc_applied=self._data.xfrc_applied.copy(),
            bond_state=self._cohesion.get_bond_state().copy(),
            rng_state=copy.deepcopy(self._rng.bit_generator.state),
            episode_counters={
                "stroke_index": self._stroke_index,
                "target_scoop_index": self._target_scoop_index,
                "elapsed_s": self._elapsed_s,
                "bowl_mass_g": self._bowl_mass_g,
                "last_scoop_delta_g": self._last_scoop_delta_g,
                "abort_cause": self._abort_cause,
                "reflex_count": self._reflex_count,
                "adapter_cache": adapter_cache,
            },
        )

    def restore(self, snap: EnvSnapshot) -> None:
        """Restore exact physics, DEM bond_state, RNG, and episode counters from snapshot."""
        self._require_reset()
        assert self._model is not None and self._data is not None and self._cohesion is not None

        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[:] = snap.qpos
        self._data.qvel[:] = snap.qvel
        self._data.ctrl[:] = snap.ctrl
        self._data.time = snap.time
        self._data.xfrc_applied[:] = snap.xfrc_applied
        mujoco.mj_forward(self._model, self._data)
        self._data.qacc_warmstart[:] = snap.qacc_warmstart
        self._data.xfrc_applied[:] = snap.xfrc_applied

        self._cohesion.set_bond_state(snap.bond_state)
        self._rng.bit_generator.state = copy.deepcopy(snap.rng_state)

        c = snap.episode_counters
        self._stroke_index = int(c["stroke_index"])
        self._target_scoop_index = int(c["target_scoop_index"])
        self._elapsed_s = float(c["elapsed_s"])
        self._bowl_mass_g = float(c["bowl_mass_g"])
        self._last_scoop_delta_g = c["last_scoop_delta_g"]
        self._abort_cause = c["abort_cause"]
        self._reflex_count = int(c["reflex_count"])

        if isinstance(self._adapter, OracleBeliefAdapter):
            hm, mask = c.get("adapter_cache", (None, None))
            self._adapter.set_cache_state(hm, mask)

    def get_ground_truth_metrics(self) -> dict[str, Any]:
        """Outer-evaluator-only ground-truth physics metrics (NEVER exposed on BeliefState)."""
        self._require_reset()
        assert self._model is not None and self._data is not None and self._cohesion is not None

        stats = self._classify_particles()
        ke = compute_particle_ke(
            self._model, self._data, self._particle_body_ids, self._particle_dof_adrs
        )
        max_speed = 0.0
        for dof_adr in self._particle_dof_adrs:
            v = self._data.qvel[dof_adr : dof_adr + 3]
            spd = float(np.linalg.norm(v))
            if spd > max_speed:
                max_speed = spd

        stats["settled_ke_j"] = float(ke)
        stats["max_particle_speed_mps"] = float(max_speed)
        stats["active_bonds"] = int(len(self._cohesion.active_bonds))
        stats["reflex_count"] = int(self._reflex_count)
        stats["stroke_index"] = int(self._stroke_index)
        stats["elapsed_s"] = float(self._elapsed_s)
        return stats

    def get_command_log(self) -> list[dict[str, Any]]:
        """Return a deep copy of all executed macro commands since last reset()."""
        self._require_reset()
        return copy.deepcopy(self._command_log)

    def get_resolved_xml(self) -> str:
        """Return the resolved MJCF XML string for the currently loaded scenario."""
        self._require_reset()
        return self._xml_string

    def get_rollout_recording(self) -> dict[str, Any]:
        """Return ~15 Hz (t, qpos) recording, 4-number kinematics summary, and phase/peak indices."""
        self._require_reset()
        t_arr = np.asarray(self._rec_t, dtype=np.float32)
        qpos_arr = np.asarray(self._rec_qpos, dtype=np.float32)
        n = len(t_arr)

        canonical_phases = (
            "settled",
            "entry",
            "scoop_drag",
            "lift",
            "transit",
            "pour",
            "shake",
            "post_drop",
        )
        phase_indices: dict[str, int] = {}
        for i, p_name in enumerate(canonical_phases):
            if p_name in self._rec_phase_times and n > 0:
                target_t = self._rec_phase_times[p_name]
                phase_indices[p_name] = int(np.argmin(np.abs(t_arr.astype(np.float64) - target_t)))
            elif n > 1:
                phase_indices[p_name] = int(round(i * (n - 1) / (len(canonical_phases) - 1)))
            else:
                phase_indices[p_name] = 0

        if n >= 4:
            diffs = np.diff(t_arr.astype(np.float64))
            pos_diffs = diffs[diffs > 0.0]
            dt_med = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else (1.0 / 15.0)
            q_act = qpos_arr[:, self._j_qpos].astype(np.float64)
            jerk_fd = np.linalg.norm(np.diff(q_act, n=3, axis=0) / (dt_med**3), axis=1)
            peak_jerk = float(np.max(jerk_fd))
            peak_jerk_frame = min(n - 1, int(np.argmax(jerk_fd)) + 2)
        else:
            peak_jerk = 0.0
            peak_jerk_frame = 0

        imp_arr = np.asarray(self._rec_impulse, dtype=np.float64)
        clr_arr = np.asarray(self._rec_rim_clearance, dtype=np.float64)
        if n > 1 and float(np.max(imp_arr[1:])) > 1e-6:
            imp_clear_frame = int(np.argmax(imp_arr[1:])) + 1
        elif n > 1:
            imp_clear_frame = int(np.argmin(clr_arr[1:])) + 1
        else:
            imp_clear_frame = 0

        min_rim_clearance = float(np.min(clr_arr)) if len(clr_arr) > 0 else 0.0
        ik_cond_max = (
            float(self._rec_peak_ik_cond)
            if math.isfinite(self._rec_peak_ik_cond)
            else 1e6
        )

        return {
            "t": t_arr,
            "qpos": qpos_arr,
            "kinematics_summary": {
                "peak_jerk": peak_jerk,
                "max_impulse": float(self._rec_max_impulse),
                "min_rim_clearance": min_rim_clearance,
                "ik_cond_max": ik_cond_max,
            },
            "phase_indices": phase_indices,
            "peak_indices": {
                "peak_jerk_frame": int(peak_jerk_frame),
                "peak_impulse_or_min_clearance_frame": int(imp_clear_frame),
            },
        }
