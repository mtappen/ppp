"""Unified ScoopToolkit, tamper-proof PolicyHarness, and stdio MCP wrapper.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§5, §6)
  - simulation/docs/experimentation_milestones.md (M1)
  - simulation/configs/experimentation.yaml
  - simulation/configs/objective_prompt.md
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from scoop_sim.control import AbortCause
from scoop_sim.env import (
    DomainRandomizationConfig,
    ObservationAdapter,
    RgbdBeliefAdapter,
    ScoopEnv,
)
from scoop_sim.scenarios import DEFAULT_EXP_YAML, SIM_ROOT, ScenarioSpec, load_scenario
from scoop_sim.tracing import (
    TraceManifest,
    _sanitize_json_value,
    render_contact_sheet_from_archive,
    save_archive,
    save_trace,
)

DEFAULT_POLICY_ROOT = SIM_ROOT / "policy"
DEFAULT_BUDGET_PATH = SIM_ROOT / "runs" / "budget.json"
DEFAULT_OBJECTIVE_PROMPT_PATH = SIM_ROOT / "configs" / "objective_prompt.md"

_VALID_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _load_budgets(config_path: Path | str) -> dict[str, Any]:
    p = Path(config_path)
    if p.is_file():
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if isinstance(cfg, dict) and isinstance(cfg.get("budgets"), dict):
            return dict(cfg["budgets"])
    return {}


def _get_git_sha(cwd: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_module_from_path(path: Path, unique_prefix: str) -> Any:
    mod_name = f"_scoop_dyn_{unique_prefix}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _atomic_update_budget(
    budget_path: Path,
    *,
    scenario_id: str,
    scoops: int,
    llm_calls: int,
    llm_calls_per_scoop: float,
    tokens: int = 0,
    wall_clock_s: float = 0.0,
) -> dict[str, Any]:
    budget_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if budget_path.is_file():
        try:
            loaded = json.loads(budget_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}

    data["total_episodes"] = int(data.get("total_episodes", 0)) + 1
    data["total_scoops"] = int(data.get("total_scoops", 0)) + int(scoops)
    data["total_llm_calls"] = int(data.get("total_llm_calls", 0)) + int(llm_calls)
    data["total_tokens"] = int(data.get("total_tokens", 0)) + int(tokens)
    data["wall_clock_s"] = float(data.get("wall_clock_s", 0.0)) + float(wall_clock_s)
    data["last_scenario_id"] = str(scenario_id)
    data["last_llm_calls_per_scoop"] = float(llm_calls_per_scoop)

    payload = json.dumps(_sanitize_json_value(data), indent=2, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".budget_", suffix=".tmp", dir=str(budget_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, budget_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return data


# ---------------------------------------------------------------------------
# ScoopToolkit: Unified JSON-safe tool surface (in-process & MCP)
# ---------------------------------------------------------------------------


class ScoopToolkit:
    """JSON-safe tool wrapper over ScoopEnv enforcing stroke/shake caps and zone permissions."""

    def __init__(
        self,
        env: ScoopEnv,
        *,
        allow_scratch: bool = True,
        policy_root: Path | str | None = None,
        config_path: Path | str = DEFAULT_EXP_YAML,
    ) -> None:
        self._env = env
        self._allow_scratch = bool(allow_scratch)
        self._policy_root = Path(policy_root) if policy_root is not None else DEFAULT_POLICY_ROOT
        budgets = _load_budgets(config_path)

        self._max_top_ups_per_scoop: int = int(budgets.get("max_top_ups_per_scoop", 2))
        self._max_shakes_per_stroke: int = int(budgets.get("max_shakes_per_stroke", 2))
        self._min_shake_delta_g: float = float(budgets.get("min_shake_delta_g", 2.0))

        self._strokes_per_scoop: dict[int, int] = {}
        self._shakes_on_current_stroke: int = 0
        self.total_strokes: int = 0
        self.halted: bool = False
        self.halt_reason: str | None = None

    @property
    def max_strokes_per_scoop(self) -> int:
        return 1 + self._max_top_ups_per_scoop

    def get_belief_state(self) -> dict[str, Any]:
        """Return strict RFC 8259 JSON-safe BeliefState dict (NaN/Inf -> None)."""
        belief = self._env.get_belief_state()
        return _sanitize_json_value(belief.to_json_dict())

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
    ) -> dict[str, Any]:
        """Run one smooth C2 scoop stroke in world SI units; enforces max_top_ups_per_scoop."""
        cur_belief = self._env.get_belief_state()
        scoop_idx = int(cur_belief.target_scoop_index)
        used = self._strokes_per_scoop.get(scoop_idx, 0)
        max_strokes = self.max_strokes_per_scoop

        if used >= max_strokes:
            return _sanitize_json_value(
                {
                    "ok": False,
                    "cap_exceeded": True,
                    "error": (
                        f"Stroke cap exceeded for target_scoop_index={scoop_idx} "
                        f"(max {max_strokes} strokes = 1 + {self._max_top_ups_per_scoop} top-ups)"
                    ),
                    "abort_cause": AbortCause.TIMEOUT.value,
                    "belief": cur_belief.to_json_dict(),
                }
            )

        res = self._env.execute_scoop_stroke(
            entry_x=float(entry_x),
            entry_y=float(entry_y),
            entry_z=float(entry_z),
            approach_pitch=float(approach_pitch),
            drag_len=float(drag_len),
            lift_pitch_rate=float(lift_pitch_rate),
            drop_x=float(drop_x),
            drop_y=float(drop_y),
            drop_z=float(drop_z),
            pour_angle=float(pour_angle),
            shake_amp=float(shake_amp),
            shake_hz=float(shake_hz),
        )
        self._strokes_per_scoop[scoop_idx] = used + 1
        self._shakes_on_current_stroke = 0
        self.total_strokes += 1

        return _sanitize_json_value(
            {
                "ok": res.abort_cause == AbortCause.NONE,
                "cap_exceeded": False,
                "abort_cause": res.abort_cause.value,
                "reflex_triggered": bool(res.reflex_triggered),
                "reflex_strategy": res.reflex_strategy,
                "duration_s": res.duration_s,
                "n_substeps": int(res.n_substeps),
                "peak_contact_force_n": res.peak_contact_force_n,
                "peak_non_scrape_impulse_ns": res.peak_non_scrape_impulse_ns,
                "peak_joint_err": res.peak_joint_err,
                "peak_ik_cond": res.peak_ik_cond,
                "mechanical_work_j": res.mechanical_work_j,
                "telemetry": res.telemetry,
                "belief": res.belief.to_json_dict(),
            }
        )

    def execute_waypoints(
        self,
        waypoints: list[dict[str, float]],
        return_clear: bool = True,
    ) -> dict[str, Any]:
        """Run a 1-12 waypoint smooth C2 trajectory; shares max_top_ups_per_scoop cap."""
        cur_belief = self._env.get_belief_state()
        scoop_idx = int(cur_belief.target_scoop_index)
        used = self._strokes_per_scoop.get(scoop_idx, 0)
        max_strokes = self.max_strokes_per_scoop

        if used >= max_strokes:
            return _sanitize_json_value(
                {
                    "ok": False,
                    "cap_exceeded": True,
                    "error": (
                        f"Stroke cap exceeded for target_scoop_index={scoop_idx} "
                        f"(max {max_strokes} strokes = 1 + {self._max_top_ups_per_scoop} top-ups)"
                    ),
                    "abort_cause": AbortCause.TIMEOUT.value,
                    "belief": cur_belief.to_json_dict(),
                }
            )

        res = self._env.execute_waypoints(
            waypoints=waypoints,
            return_clear=bool(return_clear),
        )
        self._strokes_per_scoop[scoop_idx] = used + 1
        self._shakes_on_current_stroke = 0
        self.total_strokes += 1

        return _sanitize_json_value(
            {
                "ok": res.abort_cause == AbortCause.NONE,
                "cap_exceeded": False,
                "abort_cause": res.abort_cause.value,
                "reflex_triggered": bool(res.reflex_triggered),
                "reflex_strategy": res.reflex_strategy,
                "duration_s": res.duration_s,
                "n_substeps": int(res.n_substeps),
                "peak_contact_force_n": res.peak_contact_force_n,
                "peak_non_scrape_impulse_ns": res.peak_non_scrape_impulse_ns,
                "peak_joint_err": res.peak_joint_err,
                "peak_ik_cond": res.peak_ik_cond,
                "mechanical_work_j": res.mechanical_work_j,
                "telemetry": res.telemetry,
                "belief": res.belief.to_json_dict(),
            }
        )

    def execute_shake_retry(
        self,
        shake_amp_rad: float,
        shake_hz: float,
        n_cycles: int = 2,
    ) -> dict[str, Any]:
        """Run a shake retry at the pour pose; enforces shake cap and STICKY_CLING_STALL."""
        if self._shakes_on_current_stroke >= self._max_shakes_per_stroke:
            return _sanitize_json_value(
                {
                    "ok": False,
                    "cap_exceeded": True,
                    "error": (
                        f"Shake cap exceeded ({self._max_shakes_per_stroke} shakes per stroke)"
                    ),
                    "abort_cause": AbortCause.STICKY_CLING_STALL.value,
                    "belief": self.get_belief_state(),
                }
            )

        res = self._env.execute_shake_retry(
            shake_amp_rad=float(shake_amp_rad),
            shake_hz=float(shake_hz),
            n_cycles=int(n_cycles),
        )
        self._shakes_on_current_stroke += 1

        delta_g = res.telemetry.get("bowl_delta_g")
        if delta_g is None:
            delta_g = res.belief.last_scoop_delta_g

        target_mass_g = float(res.belief.target_mass_g)
        abort_cause = res.abort_cause
        if abort_cause == AbortCause.NONE and delta_g is not None:
            delta_val = float(delta_g)
            if delta_val < self._min_shake_delta_g or delta_val < 0.05 * target_mass_g:
                abort_cause = AbortCause.STICKY_CLING_STALL

        belief_dict = res.belief.to_json_dict()
        belief_dict["abort_cause"] = abort_cause.value

        return _sanitize_json_value(
            {
                "ok": abort_cause == AbortCause.NONE,
                "cap_exceeded": False,
                "abort_cause": abort_cause.value,
                "reflex_triggered": bool(res.reflex_triggered),
                "reflex_strategy": res.reflex_strategy,
                "duration_s": res.duration_s,
                "n_substeps": int(res.n_substeps),
                "peak_contact_force_n": res.peak_contact_force_n,
                "peak_non_scrape_impulse_ns": res.peak_non_scrape_impulse_ns,
                "peak_joint_err": res.peak_joint_err,
                "peak_ik_cond": res.peak_ik_cond,
                "mechanical_work_j": res.mechanical_work_j,
                "telemetry": res.telemetry,
                "belief": belief_dict,
            }
        )

    def safe_halt(self, reason: str) -> dict[str, Any]:
        """Cleanly halt the current episode (e.g. Tier B hardware/sensor fault)."""
        self.halted = True
        self.halt_reason = str(reason)
        return _sanitize_json_value(
            {
                "ok": True,
                "halted": True,
                "reason": self.halt_reason,
                "abort_cause": AbortCause.NONE.value,
            }
        )

    def clear_camera_view(self) -> dict[str, Any]:
        """Move gantry arm to a clear hover pose and capture a fresh unoccluded BeliefState."""
        belief = self._env.clear_camera_view()
        return _sanitize_json_value(
            {
                "ok": True,
                "belief": belief.to_json_dict(),
            }
        )

    def inspect_spoon(self) -> dict[str, Any]:
        """Position spoon under overhead_cam and return observable visual inspection summary."""
        summary = self._env.inspect_spoon()
        return _sanitize_json_value(summary)

    def tare_bowl_scale(self) -> dict[str, Any]:
        """Zero the observable bowl load-cell offset for subsequent bowl_mass_g readings."""
        res = self._env.tare_bowl_scale()
        return _sanitize_json_value(res)

    def run_policy_tool(
        self,
        zone: str,
        name: str,
        kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Load and execute a policy tool from policy/core_tools/ or policy/scratch_skills/."""
        if zone not in ("core", "scratch"):
            raise PermissionError(f"Unsupported policy tool zone: {zone!r}")
        if zone == "scratch" and not self._allow_scratch:
            raise PermissionError("Execution of scratch_skills tools is disabled (allow_scratch=False)")
        if not isinstance(name, str) or not _VALID_TOOL_NAME_RE.match(name):
            raise PermissionError(f"Invalid or unsafe policy tool name: {name!r}")

        subdir = "core_tools" if zone == "core" else "scratch_skills"
        zone_dir = (self._policy_root / subdir).resolve()
        mod_path = (zone_dir / f"{name}.py").resolve()
        if mod_path.parent != zone_dir:
            raise PermissionError(f"Path traversal blocked for policy tool: {name!r}")
        if not mod_path.is_file():
            raise FileNotFoundError(f"Policy tool module not found: {mod_path}")

        module = _load_module_from_path(mod_path, f"{zone}_{name}")
        fn = getattr(module, name, None) or getattr(module, "run", None)
        if not callable(fn):
            raise AttributeError(f"Policy tool {mod_path} defines no callable {name!r} or 'run'")

        result = fn(**(kwargs or {}))
        return _sanitize_json_value(result)

    def get_mcp_tool_schemas(self, include_phase2: bool = False) -> list[dict[str, Any]]:
        """Return unified JSON schemas for ScoopToolkit MCP tools (6 Phase 1 + 3 optional Phase 2)."""
        schemas: list[dict[str, Any]] = [
            {
                "name": "get_belief_state",
                "description": (
                    "Return the current JSON-safe BeliefState (24x24 pan heightmap with null for "
                    "invalid cells, pan_valid_mask, container poses, joint state, and bowl scale)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
            {
                "name": "execute_scoop_stroke",
                "description": (
                    "Execute one smooth C2 quintic scoop-and-pour stroke in world SI units "
                    "(m, rad, rad/s, Hz) under the 50 Hz Safe-Retract reflex."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "entry_x": {"type": "number", "description": "World X entry coordinate (m)"},
                        "entry_y": {"type": "number", "description": "World Y entry coordinate (m)"},
                        "entry_z": {"type": "number", "description": "World Z entry coordinate (m)"},
                        "approach_pitch": {"type": "number", "description": "Spoon pitch at entry (rad)"},
                        "drag_len": {"type": "number", "description": "Forward drag distance along -Y (m)"},
                        "lift_pitch_rate": {"type": "number", "description": "Curl pitch rate during lift (rad/s)"},
                        "drop_x": {"type": "number", "description": "World X pour coordinate (m)"},
                        "drop_y": {"type": "number", "description": "World Y pour coordinate (m)"},
                        "drop_z": {"type": "number", "description": "World Z pour coordinate (m)"},
                        "pour_angle": {"type": "number", "description": "Pour tilt magnitude (rad)"},
                        "shake_amp": {"type": "number", "description": "Optional shake amplitude (rad)", "default": 0.0},
                        "shake_hz": {"type": "number", "description": "Optional shake frequency (Hz)", "default": 0.0},
                    },
                    "required": [
                        "entry_x",
                        "entry_y",
                        "entry_z",
                        "approach_pitch",
                        "drag_len",
                        "lift_pitch_rate",
                        "drop_x",
                        "drop_y",
                        "drop_z",
                        "pour_angle",
                    ],
                },
            },
            {
                "name": "execute_waypoints",
                "description": (
                    "Execute an expressive 1-12 waypoint smooth C2 quintic trajectory in world SI "
                    "units (x, y, z, pitch, optional roll and duration_s) under the 50 Hz "
                    "Safe-Retract reflex."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "waypoints": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 12,
                            "description": "Ordered list of 1-12 Cartesian waypoints in world SI units.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "x": {"type": "number", "description": "World X coordinate (m)"},
                                    "y": {"type": "number", "description": "World Y coordinate (m)"},
                                    "z": {"type": "number", "description": "World Z coordinate (m)"},
                                    "pitch": {"type": "number", "description": "Spoon nose pitch (rad)"},
                                    "roll": {
                                        "type": "number",
                                        "description": "Optional axial Wrist_Roll angle (rad)",
                                        "default": 0.0,
                                    },
                                    "duration_s": {
                                        "type": "number",
                                        "description": "Segment duration in [0.15, 3.0] (s)",
                                        "default": 0.50,
                                    },
                                },
                                "required": ["x", "y", "z", "pitch"],
                            },
                        },
                        "return_clear": {
                            "type": "boolean",
                            "description": "Whether to return to clear hover pose after final waypoint",
                            "default": True,
                        },
                    },
                    "required": ["waypoints"],
                },
            },
            {
                "name": "execute_shake_retry",
                "description": (
                    "Execute a bounded shake retry at the pour pose (capped at max_shakes_per_stroke; "
                    "aborts early with STICKY_CLING_STALL on negligible bowl mass delta)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "shake_amp_rad": {"type": "number", "description": "Shake amplitude (rad)"},
                        "shake_hz": {"type": "number", "description": "Shake frequency (Hz)"},
                        "n_cycles": {"type": "integer", "description": "Number of shake cycles", "default": 2},
                    },
                    "required": ["shake_amp_rad", "shake_hz"],
                },
            },
            {
                "name": "safe_halt",
                "description": "Cleanly halt the episode on an unrecoverable fault or invalid observation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string", "description": "Human-readable halt reason"},
                    },
                    "required": ["reason"],
                },
            },
            {
                "name": "run_policy_tool",
                "description": "Execute a policy helper from policy/core_tools/ or policy/scratch_skills/.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "zone": {"type": "string", "enum": ["core", "scratch"]},
                        "name": {"type": "string", "description": "Python module/function name"},
                        "kwargs": {"type": "object", "description": "Keyword arguments", "default": {}},
                    },
                    "required": ["zone", "name"],
                },
            },
        ]
        if include_phase2:
            schemas.extend(
                [
                    {
                        "name": "clear_camera_view",
                        "description": (
                            "Move the gantry arm to a non-occluding clear-view hover pose and "
                            "capture a fresh BeliefState with capture_arm_clear=True."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {},
                            "required": [],
                        },
                    },
                    {
                        "name": "inspect_spoon",
                        "description": (
                            "Position the spoon under overhead_cam and return observable visual "
                            "inspection metrics (luminance, depth, and pose) without oracle state."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {},
                            "required": [],
                        },
                    },
                    {
                        "name": "tare_bowl_scale",
                        "description": (
                            "Zero the observable bowl load-cell offset for subsequent bowl_mass_g "
                            "readings (returns ok=False if enable_bowl_scale=False)."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {},
                            "required": [],
                        },
                    },
                ]
            )
        return schemas


# ---------------------------------------------------------------------------
# Tamper-proof PolicyHarness
# ---------------------------------------------------------------------------


@dataclass
class EpisodeResult:
    """Structured result returned by PolicyHarness.run_episode()."""

    scenario_id: str
    seed: int
    metrics: dict[str, Any]
    llm_calls_per_scoop: float
    llm_calls: int
    halted: bool
    halt_reason: str | None = None
    trace_path: Path | None = None
    archive_path: Path | None = None
    contact_sheet_path: Path | None = None


class PolicyHarness:
    """Tamper-proof fast-path-first policy execution harness.

    Runs 0-call router.py:select_action() first and escalates to llm_callback only on
    abort_cause != NONE, post-stroke bowl mass outside tolerance_g (with strokes remaining),
    or NotImplementedError. Tracks llm_calls_per_scoop and updates budget.json atomically.
    """

    def __init__(
        self,
        *,
        policy_root: Path | str | None = None,
        budget_path: Path | str | None = None,
        allow_scratch: bool = False,
        llm_callback: Callable[[str, dict[str, Any], ScoopToolkit], Any] | None = None,
        objective_prompt_path: Path | str | None = None,
        config_path: Path | str = DEFAULT_EXP_YAML,
        obs_adapter: ObservationAdapter | None = None,
        dr_config: DomainRandomizationConfig | None = None,
    ) -> None:
        self._policy_root = Path(policy_root) if policy_root is not None else DEFAULT_POLICY_ROOT
        self._budget_path = Path(budget_path) if budget_path is not None else DEFAULT_BUDGET_PATH
        self._allow_scratch = bool(allow_scratch)
        self._llm_callback = llm_callback
        self._objective_prompt_path = (
            Path(objective_prompt_path)
            if objective_prompt_path is not None
            else DEFAULT_OBJECTIVE_PROMPT_PATH
        )
        self._config_path = Path(config_path)
        self._objective_prompt = self._objective_prompt_path.read_text(encoding="utf-8")
        self._obs_adapter = obs_adapter
        self._dr_config = dr_config

    def _load_router_select_action(self) -> Callable[[dict[str, Any]], dict[str, Any]]:
        router_path = self._policy_root / "core_tools" / "router.py"
        if not router_path.is_file():
            raise FileNotFoundError(f"Missing policy router: {router_path}")
        parent_dir = str(self._policy_root.parent.resolve())
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        module = _load_module_from_path(router_path, "router")
        fn = getattr(module, "select_action", None)
        if not callable(fn):
            raise AttributeError(f"{router_path} must define callable select_action(belief)")
        return fn

    def _dispatch_action(self, toolkit: ScoopToolkit, action: dict[str, Any]) -> dict[str, Any]:
        tool = action.get("tool")
        args = action.get("args") if isinstance(action.get("args"), dict) else {}
        if tool == "execute_scoop_stroke":
            return toolkit.execute_scoop_stroke(**args)
        if tool == "execute_waypoints":
            return toolkit.execute_waypoints(**args)
        if tool == "execute_shake_retry":
            return toolkit.execute_shake_retry(**args)
        if tool == "safe_halt":
            return toolkit.safe_halt(str(args.get("reason", "router safe_halt")))
        if tool == "clear_camera_view":
            return toolkit.clear_camera_view()
        if tool == "inspect_spoon":
            return toolkit.inspect_spoon()
        if tool == "tare_bowl_scale":
            return toolkit.tare_bowl_scale()
        if tool == "run_policy_tool":
            return toolkit.run_policy_tool(
                zone=str(args.get("zone", "core")),
                name=str(args.get("name", "")),
                kwargs=args.get("kwargs"),
            )
        raise NotImplementedError(f"Unsupported router tool: {tool!r}")

    def run_episode(
        self,
        spec: ScenarioSpec,
        seed: int = 42,
        out_dir: Path | str | None = None,
        save_archival: bool = False,
    ) -> EpisodeResult:
        """Execute a single episode with 0-call fast-path first and guarded LLM escalation."""
        t_ep_start = time.perf_counter()
        env = ScoopEnv(obs_adapter=self._obs_adapter, dr_config=self._dr_config)
        env.reset(spec, seed=seed)
        toolkit = ScoopToolkit(
            env,
            allow_scratch=self._allow_scratch,
            policy_root=self._policy_root,
            config_path=self._config_path,
        )
        select_action = self._load_router_select_action()

        multi_scoop_k = max(1, int(spec.multi_scoop_k))
        max_strokes = toolkit.max_strokes_per_scoop
        llm_calls = 0
        tokens = 0

        for scoop_idx in range(multi_scoop_k):
            if toolkit.halted:
                break

            if hasattr(env, "set_target_scoop_index"):
                env.set_target_scoop_index(scoop_idx)
            elif hasattr(env, "_target_scoop_index"):
                env._target_scoop_index = scoop_idx

            target_cum_g = float(spec.target_mass_g) * float(scoop_idx + 1)
            tol_g = float(spec.tolerance_g)
            strokes_this_scoop = 0
            escalate = False

            # Step 1: 0-call fast-path via router.select_action(belief)
            belief_dict = toolkit.get_belief_state()
            try:
                action = select_action(belief_dict)
                res = self._dispatch_action(toolkit, action)
                if action.get("tool") in ("execute_scoop_stroke", "execute_waypoints"):
                    strokes_this_scoop += 1
            except NotImplementedError:
                escalate = True
                res = {}

            if toolkit.halted:
                break

            # Determine whether post-fast-path escalation is required
            if not escalate:
                post_belief = toolkit.get_belief_state()
                abort_str = str(res.get("abort_cause", post_belief.get("abort_cause", AbortCause.NONE.value)))
                bowl_mass = post_belief.get("bowl_mass_g")
                out_of_tol = (
                    bowl_mass is not None
                    and abs(float(bowl_mass) - target_cum_g) > tol_g
                )
                if abort_str != AbortCause.NONE.value or (
                    out_of_tol and strokes_this_scoop < max_strokes
                ):
                    escalate = True

            # Step 2: Guarded escalation to llm_callback (if provided)
            if escalate and self._llm_callback is not None:
                while not toolkit.halted and strokes_this_scoop < max_strokes:
                    esc_belief = toolkit.get_belief_state()
                    before_strokes = toolkit.total_strokes
                    cb_ret = self._llm_callback(self._objective_prompt, esc_belief, toolkit)
                    if isinstance(cb_ret, dict):
                        cb_tokens = cb_ret.get("tokens")
                        if isinstance(cb_tokens, int) and not isinstance(cb_tokens, bool):
                            tokens += cb_tokens
                    llm_calls += 1
                    delta_strokes = max(0, toolkit.total_strokes - before_strokes)
                    strokes_this_scoop += delta_strokes

                    if toolkit.halted:
                        break

                    after_belief = toolkit.get_belief_state()
                    after_abort = str(after_belief.get("abort_cause", AbortCause.NONE.value))
                    after_mass = after_belief.get("bowl_mass_g")
                    within_tol = (
                        after_mass is not None
                        and abs(float(after_mass) - target_cum_g) <= tol_g
                    )
                    if within_tol and after_abort == AbortCause.NONE.value:
                        break
                    if delta_strokes == 0:
                        # Callback did not issue a stroke; avoid infinite loop
                        break

        llm_calls_per_scoop = float(llm_calls) / float(multi_scoop_k)
        wall_clock_s = time.perf_counter() - t_ep_start
        _atomic_update_budget(
            self._budget_path,
            scenario_id=spec.scenario_id,
            scoops=multi_scoop_k,
            llm_calls=llm_calls,
            llm_calls_per_scoop=llm_calls_per_scoop,
            tokens=tokens,
            wall_clock_s=wall_clock_s,
        )

        metrics = dict(env.get_ground_truth_metrics())
        rec: dict[str, Any] | None = None
        if hasattr(env, "get_rollout_recording"):
            rec = env.get_rollout_recording()
            from scoop_sim.eval import compute_dlj

            metrics["dlj"] = float(compute_dlj(rec))
        metrics["llm_calls_per_scoop"] = llm_calls_per_scoop
        metrics["llm_calls"] = llm_calls
        metrics["halted"] = toolkit.halted
        metrics["halt_reason"] = toolkit.halt_reason

        trace_path: Path | None = None
        archive_path: Path | None = None
        contact_sheet_path: Path | None = None

        if out_dir is not None:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            commands = list(env.get_command_log())
            if toolkit.halted:
                commands.append({"name": "safe_halt", "kwargs": {"reason": toolkit.halt_reason or ""}})

            effective_dr = self._dr_config
            if effective_dr is None and isinstance(self._obs_adapter, RgbdBeliefAdapter):
                effective_dr = self._obs_adapter.dr_config
            sensor_seed = effective_dr.sensor_seed if effective_dr is not None else None
            control_latency_ms = (
                float(effective_dr.control_latency_ms) if effective_dr is not None else 0.0
            )

            manifest = TraceManifest(
                sim_git_sha=str(getattr(env, "_sim_git_sha", "unknown")),
                mjcf_hash=str(getattr(env, "_mjcf_hash", "unknown")),
                food_preset_hash=str(getattr(env, "_food_preset_hash", "unknown")),
                policy_git_sha=_get_git_sha(self._policy_root if self._policy_root.is_dir() else SIM_ROOT),
                scenario_id=spec.scenario_id,
                scenario_spec=dataclasses.asdict(spec),
                physics_seed=int(seed),
                sensor_seed=sensor_seed,
                control_latency_ms=control_latency_ms,
                commands=commands,
                llm_calls_per_scoop=llm_calls_per_scoop,
                summary=metrics,
            )
            trace_path = save_trace(manifest, out_path)

            if save_archival and rec is not None and hasattr(env, "get_resolved_xml"):
                archive_path = save_archive(
                    out_path / "archive.npz",
                    rec["t"],
                    rec["qpos"],
                    env.get_resolved_xml(),
                    spec,
                    rec["kinematics_summary"],
                    phase_indices=rec["phase_indices"],
                    peak_indices=rec["peak_indices"],
                )
                contact_sheet_path = render_contact_sheet_from_archive(
                    archive_path,
                    out_path / "contact_sheet.png",
                )

        return EpisodeResult(
            scenario_id=spec.scenario_id,
            seed=int(seed),
            metrics=metrics,
            llm_calls_per_scoop=llm_calls_per_scoop,
            llm_calls=llm_calls,
            halted=toolkit.halted,
            halt_reason=toolkit.halt_reason,
            trace_path=trace_path,
            archive_path=archive_path,
            contact_sheet_path=contact_sheet_path,
        )


# ---------------------------------------------------------------------------
# Thin Stdio MCP Server Wrapper (lazy mcp import for offline compatibility)
# ---------------------------------------------------------------------------


def run_mcp_stdio_server(scenario_path: Path | str, seed: int = 42) -> None:
    """Launch a thin 1:1 stdio MCP server over ScoopToolkit for the given scenario YAML."""
    try:
        from mcp import types as mcp_types
        from mcp.server import Server
        from mcp.server.stdio import stdio_server
    except ImportError as exc:
        raise RuntimeError(
            "Optional 'exp' dependency 'mcp' is required to run the stdio MCP server. "
            "Install with: uv sync --extra exp"
        ) from exc

    spec = load_scenario(scenario_path)
    env = ScoopEnv()
    env.reset(spec, seed=seed)
    toolkit = ScoopToolkit(env)

    server = Server("scoop-sim-mcp")

    @server.list_tools()
    async def _list_tools() -> list[Any]:
        return [
            mcp_types.Tool(
                name=s["name"],
                description=s["description"],
                inputSchema=s["inputSchema"],
            )
            for s in toolkit.get_mcp_tool_schemas()
        ]

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict[str, Any] | None) -> list[Any]:
        args = arguments or {}
        if name == "get_belief_state":
            out = toolkit.get_belief_state()
        elif name == "execute_scoop_stroke":
            out = toolkit.execute_scoop_stroke(**args)
        elif name == "execute_waypoints":
            out = toolkit.execute_waypoints(**args)
        elif name == "execute_shake_retry":
            out = toolkit.execute_shake_retry(**args)
        elif name == "safe_halt":
            out = toolkit.safe_halt(str(args.get("reason", "")))
        elif name == "clear_camera_view":
            out = toolkit.clear_camera_view()
        elif name == "inspect_spoon":
            out = toolkit.inspect_spoon()
        elif name == "tare_bowl_scale":
            out = toolkit.tare_bowl_scale()
        elif name == "run_policy_tool":
            out = toolkit.run_policy_tool(
                zone=str(args.get("zone", "core")),
                name=str(args.get("name", "")),
                kwargs=args.get("kwargs"),
            )
        else:
            raise ValueError(f"Unknown MCP tool: {name!r}")
        return [mcp_types.TextContent(type="text", text=json.dumps(out, allow_nan=False))]

    async def _serve() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    asyncio.run(_serve())


# ---------------------------------------------------------------------------
# Stateful Episode Session CLI Helpers (for live Antigravity sub-instance policy)
# ---------------------------------------------------------------------------


def _summarize_belief_for_agent(belief_dict: dict[str, Any]) -> dict[str, Any]:
    """Build a compact, strictly BeliefState-only summary for a live agentic policy."""
    hm = belief_dict.get("pan_heightmap_m") or []
    mask = belief_dict.get("pan_valid_mask") or []
    bounds = belief_dict.get("pan_grid_bounds_m") or [-0.068, 0.068, -0.425, -0.258]
    rows = len(hm)
    cols = len(hm[0]) if rows > 0 else 0
    xmin, xmax, ymin, ymax = [float(v) for v in bounds]

    valid_vals: list[float] = []
    best_h = -1.0
    best_xy: list[float] | None = None
    for r in range(rows):
        for c in range(cols):
            if bool(mask[r][c]) and hm[r][c] is not None:
                val = float(hm[r][c])
                valid_vals.append(val)
                if val > best_h:
                    best_h = val
                    px = xmin + (c + 0.5) / max(cols, 1) * (xmax - xmin)
                    py = ymin + (r + 0.5) / max(rows, 1) * (ymax - ymin)
                    best_xy = [round(px, 4), round(py, 4)]

    heightmap_4x4: list[list[float | None]] = []
    for br in range(4):
        r0 = (br * rows) // 4
        r1 = ((br + 1) * rows) // 4
        row_4: list[float | None] = []
        for bc in range(4):
            c0 = (bc * cols) // 4
            c1 = ((bc + 1) * cols) // 4
            block_vals: list[float] = []
            for r in range(r0, r1):
                for c in range(c0, c1):
                    if bool(mask[r][c]) and hm[r][c] is not None:
                        block_vals.append(float(hm[r][c]))
            row_4.append(round(sum(block_vals) / len(block_vals), 4) if block_vals else None)
        heightmap_4x4.append(row_4)

    raw_q = belief_dict.get("joint_q")
    joint_q_rounded = (
        [round(float(v), 3) for v in raw_q]
        if isinstance(raw_q, (list, tuple))
        else None
    )

    total_cells = max(1, rows * cols)
    return {
        "pan_grid_bounds_m": [round(xmin, 4), round(xmax, 4), round(ymin, 4), round(ymax, 4)],
        "pan_pose_m": belief_dict.get("pan_pose_m"),
        "bowl_pose_m": belief_dict.get("bowl_pose_m"),
        "capture_arm_clear": belief_dict.get("capture_arm_clear"),
        "valid_cell_fraction": round(len(valid_vals) / total_cells, 3),
        "peak_xy_m": best_xy,
        "peak_height_m": round(best_h, 4) if best_h >= 0.0 else None,
        "mean_height_m": round(sum(valid_vals) / len(valid_vals), 4) if valid_vals else None,
        "heightmap_4x4_m": heightmap_4x4,
        "joint_q": joint_q_rounded,
        "target_mass_g": belief_dict.get("target_mass_g"),
        "tolerance_g": belief_dict.get("tolerance_g"),
        "target_scoop_index": belief_dict.get("target_scoop_index"),
        "multi_scoop_k": belief_dict.get("multi_scoop_k"),
        "bowl_mass_g": belief_dict.get("bowl_mass_g"),
        "last_scoop_delta_g": belief_dict.get("last_scoop_delta_g"),
        "stroke_index": belief_dict.get("stroke_index"),
        "elapsed_s": belief_dict.get("elapsed_s"),
        "abort_cause": belief_dict.get("abort_cause"),
    }


def _replay_session_env(
    session_state: dict[str, Any],
) -> tuple[ScoopEnv, ScoopToolkit, ScenarioSpec]:
    spec = load_scenario(Path(session_state["scenario_path"]))
    env = ScoopEnv()
    env.reset(spec, seed=int(session_state["seed"]))
    toolkit = ScoopToolkit(env, allow_scratch=True)
    for cmd in session_state.get("commands", []):
        name = cmd["name"]
        kwargs = dict(cmd.get("kwargs", {}))
        if name == "execute_scoop_stroke":
            toolkit.execute_scoop_stroke(**kwargs)
        elif name == "execute_waypoints":
            toolkit.execute_waypoints(**kwargs)
        elif name == "execute_shake_retry":
            toolkit.execute_shake_retry(**kwargs)
        elif name == "clear_camera_view":
            toolkit.clear_camera_view()
        elif name == "inspect_spoon":
            toolkit.inspect_spoon()
        elif name == "tare_bowl_scale":
            toolkit.tare_bowl_scale()
        elif name == "safe_halt":
            toolkit.safe_halt(str(kwargs.get("reason", "")))
    return env, toolkit, spec


def session_start(scenario_path: Path | str, seed: int, session_dir: Path | str) -> dict[str, Any]:
    """Initialize a stateful agentic episode session and return observable BeliefState summary."""
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    spath = Path(scenario_path).resolve()
    spec = load_scenario(spath)
    env = ScoopEnv()
    belief = env.reset(spec, seed=int(seed))
    state = {
        "scenario_path": str(spath),
        "scenario_id": spec.scenario_id,
        "seed": int(seed),
        "commands": [],
        "llm_steps": 0,
        "halted": False,
    }
    (sdir / "session.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {
        "status": "started",
        "session_dir": str(sdir.resolve()),
        "llm_steps": 0,
        "belief": _summarize_belief_for_agent(belief.to_json_dict()),
    }


def session_step(
    session_dir: Path | str,
    tool_name: str,
    tool_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one macro tool call in an active agentic episode session."""
    sdir = Path(session_dir)
    state_path = sdir / "session.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("halted"):
        return {"status": "already_halted", "llm_steps": state["llm_steps"]}

    _, toolkit, _ = _replay_session_env(state)
    kwargs = dict(tool_args or {})
    if tool_name == "get_belief_state":
        raw_out = toolkit.get_belief_state()
    elif tool_name == "execute_scoop_stroke":
        raw_out = toolkit.execute_scoop_stroke(**kwargs)
        if not (isinstance(raw_out, dict) and raw_out.get("cap_exceeded")):
            state["commands"].append({"name": tool_name, "kwargs": kwargs})
    elif tool_name == "execute_waypoints":
        raw_out = toolkit.execute_waypoints(**kwargs)
        if not (isinstance(raw_out, dict) and raw_out.get("cap_exceeded")):
            state["commands"].append({"name": tool_name, "kwargs": kwargs})
    elif tool_name == "execute_shake_retry":
        raw_out = toolkit.execute_shake_retry(**kwargs)
        if not (isinstance(raw_out, dict) and raw_out.get("cap_exceeded")):
            state["commands"].append({"name": tool_name, "kwargs": kwargs})
    elif tool_name == "clear_camera_view":
        raw_out = toolkit.clear_camera_view()
        state["commands"].append({"name": tool_name, "kwargs": {}})
    elif tool_name == "inspect_spoon":
        raw_out = toolkit.inspect_spoon()
        state["commands"].append({"name": tool_name, "kwargs": {}})
    elif tool_name == "tare_bowl_scale":
        raw_out = toolkit.tare_bowl_scale()
        state["commands"].append({"name": tool_name, "kwargs": {}})
    elif tool_name == "safe_halt":
        raw_out = toolkit.safe_halt(str(kwargs.get("reason", "")))
        state["commands"].append({"name": tool_name, "kwargs": {"reason": str(kwargs.get("reason", ""))}})
        state["halted"] = True
    else:
        raise ValueError(f"Unsupported session tool: {tool_name!r}")

    state["llm_steps"] = int(state.get("llm_steps", 0)) + 1
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    belief_dict = toolkit.get_belief_state()
    return {
        "status": "ok",
        "tool": tool_name,
        "llm_steps": state["llm_steps"],
        "tool_meta": {
            k: v
            for k, v in (raw_out.items() if isinstance(raw_out, dict) else [])
            if k not in ("belief", "pan_heightmap_m", "pan_valid_mask")
        },
        "belief": _summarize_belief_for_agent(belief_dict),
    }


def session_finish(session_dir: Path | str, save_archival: bool = True) -> dict[str, Any]:
    """Finalize an agentic episode session, saving trace.json, summary.json, archive.npz & contact_sheet.png."""
    sdir = Path(session_dir)
    state = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
    env, _, spec = _replay_session_env(state)
    metrics = env.get_ground_truth_metrics()
    llm_steps = int(state.get("llm_steps", 0))
    llm_calls_per_scoop = float(llm_steps) / max(1, int(spec.multi_scoop_k))
    metrics["llm_calls_per_scoop"] = llm_calls_per_scoop
    metrics["llm_calls"] = llm_steps
    metrics["halted"] = bool(state.get("halted", False))

    manifest = TraceManifest(
        sim_git_sha=str(getattr(env, "_sim_git_sha", "unknown")),
        mjcf_hash=str(getattr(env, "_mjcf_hash", "unknown")),
        food_preset_hash=str(getattr(env, "_food_preset_hash", "unknown")),
        policy_git_sha=_get_git_sha(SIM_ROOT),
        scenario_id=spec.scenario_id,
        scenario_spec=dataclasses.asdict(spec),
        physics_seed=int(state["seed"]),
        sensor_seed=None,
        control_latency_ms=0.0,
        commands=list(state.get("commands", [])),
        llm_calls_per_scoop=llm_calls_per_scoop,
        summary=metrics,
    )
    trace_path = save_trace(manifest, sdir)
    archive_path: str | None = None
    contact_sheet_path: str | None = None
    if save_archival:
        rec = env.get_rollout_recording()
        ap = save_archive(
            sdir / "archive.npz",
            rec["t"],
            rec["qpos"],
            env.get_resolved_xml(),
            spec,
            rec["kinematics_summary"],
            phase_indices=rec["phase_indices"],
            peak_indices=rec["peak_indices"],
        )
        cp = render_contact_sheet_from_archive(ap, sdir / "contact_sheet.png")
        archive_path = str(ap)
        contact_sheet_path = str(cp)

    return {
        "status": "finished",
        "scenario_id": spec.scenario_id,
        "llm_calls": llm_steps,
        "llm_calls_per_scoop": llm_calls_per_scoop,
        "metrics": metrics,
        "trace_path": str(trace_path),
        "archive_path": archive_path,
        "contact_sheet_path": contact_sheet_path,
    }
