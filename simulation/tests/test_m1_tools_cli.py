"""M1.3 unit & integration tests: ScoopToolkit, PolicyHarness, pyproject exp deps & CLI.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§2, §3.1, §5, §6)
  - simulation/docs/experimentation_milestones.md (M1)
  - simulation/configs/experimentation.yaml
  - simulation/configs/objective_prompt.md
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from scoop_sim.control import AbortCause
from scoop_sim.env import BeliefState, StrokeResult
from scoop_sim.scenarios import ScenarioSpec
from scoop_sim.tools import (
    EpisodeResult,
    PolicyHarness,
    ScoopToolkit,
    run_mcp_stdio_server,
)
from scoop_sim.tracing import load_archive, load_trace

SIM_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = SIM_ROOT / "pyproject.toml"
OBJECTIVE_PROMPT_PATH = SIM_ROOT / "configs" / "objective_prompt.md"

SAMPLE_STROKE_KWARGS: dict[str, float] = {
    "entry_x": 0.0,
    "entry_y": -0.37,
    "entry_z": 0.130,
    "approach_pitch": -0.20,
    "drag_len": 0.06,
    "lift_pitch_rate": 0.45,
    "drop_x": 0.0,
    "drop_y": -0.115,
    "drop_z": 0.195,
    "pour_angle": 0.80,
    "shake_amp": 0.0,
    "shake_hz": 0.0,
}


def _make_belief_obj(
    *,
    nan_in_heightmap: bool = False,
    target_mass_g: float = 50.0,
    tolerance_g: float = 5.0,
    target_scoop_index: int = 0,
    multi_scoop_k: int = 1,
    bowl_mass_g: float | None = 0.0,
    last_scoop_delta_g: float | None = None,
    stroke_index: int = 0,
    elapsed_s: float = 0.0,
    abort_cause: AbortCause = AbortCause.NONE,
) -> BeliefState:
    hm = np.full((24, 24), 0.015, dtype=np.float32)
    mask = np.ones((24, 24), dtype=np.bool_)
    if nan_in_heightmap:
        hm[0, 0] = np.nan
        hm[5, 7] = np.nan
        mask[0, 0] = False
        mask[5, 7] = False
    return BeliefState(
        pan_heightmap_m=hm,
        pan_valid_mask=mask,
        pan_grid_bounds_m=(-0.068, 0.068, -0.425, -0.258),
        capture_arm_clear=True,
        pan_pose_m=(0.0, -0.34, 0.118, 0.0),
        bowl_pose_m=(0.0, -0.115, 0.094, 0.0),
        joint_q=(0.0, -0.10, -0.60, 0.0, -0.40, 0.0),
        joint_q_err=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        target_mass_g=target_mass_g,
        tolerance_g=tolerance_g,
        target_scoop_index=target_scoop_index,
        multi_scoop_k=multi_scoop_k,
        bowl_mass_g=bowl_mass_g,
        last_scoop_delta_g=last_scoop_delta_g,
        stroke_index=stroke_index,
        elapsed_s=elapsed_s,
        abort_cause=abort_cause,
    )


class _StubScoopEnv:
    """Fast deterministic ScoopEnv double for unit-testing ScoopToolkit & PolicyHarness."""

    def __init__(
        self,
        *,
        stroke_deltas: list[float] | None = None,
        stroke_aborts: list[AbortCause] | None = None,
        shake_deltas: list[float] | None = None,
        target_mass_g: float = 50.0,
        tolerance_g: float = 5.0,
        nan_in_heightmap: bool = False,
    ) -> None:
        self._stroke_deltas = list(stroke_deltas if stroke_deltas is not None else [50.0])
        self._stroke_aborts = list(stroke_aborts if stroke_aborts is not None else [])
        self._shake_deltas = list(shake_deltas if shake_deltas is not None else [0.5])
        self._target_mass_g = target_mass_g
        self._tolerance_g = tolerance_g
        self._nan_in_heightmap = nan_in_heightmap

        self.stroke_calls: int = 0
        self.shake_calls: int = 0
        self._bowl_mass_g: float = 0.0
        self._last_delta_g: float | None = None
        self._stroke_index: int = 0
        self._target_scoop_index: int = 0
        self._multi_scoop_k: int = 1
        self._elapsed_s: float = 0.0
        self._abort_cause: AbortCause = AbortCause.NONE
        self._command_log: list[dict[str, Any]] = []
        self._spec: ScenarioSpec | None = None
        self._seed: int = 42
        self._mjcf_hash: str = "stub_mjcf_hash"
        self._food_preset_hash: str = "stub_preset_hash"
        self._sim_git_sha: str = "stub_git_sha"

    def reset(self, spec: ScenarioSpec, seed: int = 42) -> BeliefState:
        self._spec = spec
        self._seed = seed
        self._target_mass_g = spec.target_mass_g
        self._tolerance_g = spec.tolerance_g
        self._multi_scoop_k = spec.multi_scoop_k
        self._bowl_mass_g = 0.0
        self._last_delta_g = None
        self._stroke_index = 0
        self._target_scoop_index = 0
        self._elapsed_s = 0.0
        self._abort_cause = AbortCause.NONE
        self._command_log = []
        self.stroke_calls = 0
        self.shake_calls = 0
        return self.get_belief_state()

    def get_belief_state(self, *, capture_arm_clear: bool = True) -> BeliefState:
        del capture_arm_clear
        return _make_belief_obj(
            nan_in_heightmap=self._nan_in_heightmap,
            target_mass_g=self._target_mass_g,
            tolerance_g=self._tolerance_g,
            target_scoop_index=self._target_scoop_index,
            multi_scoop_k=self._multi_scoop_k,
            bowl_mass_g=self._bowl_mass_g,
            last_scoop_delta_g=self._last_delta_g,
            stroke_index=self._stroke_index,
            elapsed_s=self._elapsed_s,
            abort_cause=self._abort_cause,
        )

    def execute_scoop_stroke(self, **kwargs: Any) -> StrokeResult:
        idx = self.stroke_calls
        self.stroke_calls += 1
        self._stroke_index += 1
        self._elapsed_s += 2.5
        self._command_log.append({"name": "execute_scoop_stroke", "kwargs": dict(kwargs)})

        delta = self._stroke_deltas[idx] if idx < len(self._stroke_deltas) else self._stroke_deltas[-1]
        abort = self._stroke_aborts[idx] if idx < len(self._stroke_aborts) else AbortCause.NONE
        self._bowl_mass_g += delta
        self._last_delta_g = delta
        self._abort_cause = abort
        belief = self.get_belief_state()
        return StrokeResult(
            belief=belief,
            abort_cause=abort,
            reflex_triggered=abort != AbortCause.NONE,
            reflex_strategy="vertical_c2" if abort != AbortCause.NONE else None,
            duration_s=2.5,
            n_substeps=1250,
            peak_contact_force_n=1.0,
            peak_non_scrape_impulse_ns=0.1,
            peak_joint_err=0.002,
            peak_ik_cond=5.0,
            mechanical_work_j=0.5,
            telemetry={"bowl_delta_g": delta},
        )

    def execute_shake_retry(
        self,
        shake_amp_rad: float,
        shake_hz: float,
        n_cycles: int = 2,
    ) -> StrokeResult:
        idx = self.shake_calls
        self.shake_calls += 1
        self._elapsed_s += 0.8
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
        delta = self._shake_deltas[idx] if idx < len(self._shake_deltas) else self._shake_deltas[-1]
        self._bowl_mass_g += delta
        self._last_delta_g = delta
        self._abort_cause = AbortCause.NONE
        belief = self.get_belief_state()
        return StrokeResult(
            belief=belief,
            abort_cause=AbortCause.NONE,
            reflex_triggered=False,
            reflex_strategy=None,
            duration_s=0.8,
            n_substeps=400,
            peak_contact_force_n=0.5,
            peak_non_scrape_impulse_ns=0.0,
            peak_joint_err=0.001,
            peak_ik_cond=4.0,
            mechanical_work_j=0.2,
            telemetry={"bowl_delta_g": delta, "n_cycles": n_cycles},
        )

    def get_ground_truth_metrics(self) -> dict[str, Any]:
        return {
            "in_pan_g": max(0.0, 100.0 - self._bowl_mass_g),
            "on_spoon_g": 0.0,
            "in_bowl_g": float(self._bowl_mass_g),
            "spilled_table_g": 0.0,
            "spilled_floor_g": 0.0,
            "total_spilled_g": 0.0,
            "total_food_mass_g": 100.0,
            "mass_conservation_err": 0.0,
            "settled_ke_j": 1e-7,
            "max_particle_speed_mps": 0.01,
            "active_bonds": 0,
            "reflex_count": 1 if self._abort_cause != AbortCause.NONE else 0,
            "stroke_index": self._stroke_index,
            "elapsed_s": self._elapsed_s,
        }

    def get_command_log(self) -> list[dict[str, Any]]:
        return list(self._command_log)


def _make_temp_policy_root(tmp_path: Path, router_body: str | None = None) -> Path:
    policy_root = tmp_path / "policy"
    core_dir = policy_root / "core_tools"
    scratch_dir = policy_root / "scratch_skills"
    core_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    (core_dir / "echo_tool.py").write_text(
        "def echo_tool(x: int = 1) -> dict:\n    return {'zone': 'core', 'val': x * 2}\n",
        encoding="utf-8",
    )
    (scratch_dir / "proto_tool.py").write_text(
        "def proto_tool(x: int = 1) -> dict:\n    return {'zone': 'scratch', 'val': x * 3}\n",
        encoding="utf-8",
    )
    if router_body is None:
        router_body = (
            "def select_action(belief: dict) -> dict:\n"
            "    return {\n"
            "        'tool': 'execute_scoop_stroke',\n"
            "        'args': {\n"
            "            'entry_x': 0.0,\n"
            "            'entry_y': -0.37,\n"
            "            'entry_z': 0.130,\n"
            "            'approach_pitch': -0.20,\n"
            "            'drag_len': 0.06,\n"
            "            'lift_pitch_rate': 0.45,\n"
            "            'drop_x': 0.0,\n"
            "            'drop_y': -0.115,\n"
            "            'drop_z': 0.195,\n"
            "            'pour_angle': 0.80,\n"
            "            'shake_amp': 0.0,\n"
            "            'shake_hz': 0.0,\n"
            "        },\n"
            "    }\n"
        )
    (core_dir / "router.py").write_text(router_body, encoding="utf-8")
    return policy_root


# ---------------------------------------------------------------------------
# 1. pyproject.toml optional dependencies
# ---------------------------------------------------------------------------


def test_pyproject_declares_exp_optional_dependencies() -> None:
    """simulation/pyproject.toml declares optional dependency group exp with mcp and httpx."""
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    opt_deps = data.get("project", {}).get("optional-dependencies", {})
    assert "exp" in opt_deps, "Missing [project.optional-dependencies].exp group"
    exp_deps = opt_deps["exp"]
    assert "mcp>=1.0.0" in exp_deps
    assert "httpx>=0.27.0" in exp_deps


# ---------------------------------------------------------------------------
# 2. ScoopToolkit tests
# ---------------------------------------------------------------------------


class TestScoopToolkit:
    def test_get_belief_state_json_safe_nan_to_none(self) -> None:
        """get_belief_state() converts NaN heightmap cells to None and passes strict RFC 8259 JSON."""
        env = _StubScoopEnv(nan_in_heightmap=True)
        tk = ScoopToolkit(env)  # type: ignore[arg-type]

        belief_dict = tk.get_belief_state()
        assert isinstance(belief_dict, dict)
        # Strict JSON serialization must succeed without NaN/Infinity
        serialized = json.dumps(belief_dict, allow_nan=False)
        assert "NaN" not in serialized
        assert belief_dict["pan_heightmap_m"][0][0] is None
        assert belief_dict["pan_heightmap_m"][5][7] is None
        assert belief_dict["pan_valid_mask"][0][0] is False
        assert belief_dict["pan_heightmap_m"][1][1] == pytest.approx(0.015, abs=1e-5)

    def test_execute_scoop_stroke_enforces_top_up_cap_per_scoop(self) -> None:
        """max_top_ups_per_scoop=2 allows 3 strokes per target scoop and rejects the 4th."""
        env = _StubScoopEnv(stroke_deltas=[15.0, 15.0, 15.0, 15.0])
        tk = ScoopToolkit(env)  # type: ignore[arg-type]

        for _ in range(3):
            res = tk.execute_scoop_stroke(**SAMPLE_STROKE_KWARGS)
            json.dumps(res, allow_nan=False)
            assert res.get("abort_cause") == AbortCause.NONE.value

        assert env.stroke_calls == 3

        # 4th stroke for the same target_scoop_index must be blocked
        fourth = tk.execute_scoop_stroke(**SAMPLE_STROKE_KWARGS)
        json.dumps(fourth, allow_nan=False)
        assert env.stroke_calls == 3, "4th stroke should be blocked before stepping env"
        assert (
            fourth.get("abort_cause") == AbortCause.TIMEOUT.value
            or bool(fourth.get("error"))
            or bool(fourth.get("cap_exceeded"))
        )

        # Advancing target_scoop_index resets the per-scoop cap
        env._target_scoop_index = 1
        next_scoop = tk.execute_scoop_stroke(**SAMPLE_STROKE_KWARGS)
        assert env.stroke_calls == 4
        assert next_scoop.get("abort_cause") == AbortCause.NONE.value

    def test_execute_shake_retry_cap_and_sticky_cling_stall(self) -> None:
        """execute_shake_retry enforces max_shakes_per_stroke=2 and STICKY_CLING_STALL thresholds."""
        # Case 1: target=50g (5% = 2.5g). First shake yields 4.0g (OK), second yields 2.2g (< 2.5g -> STALL)
        env = _StubScoopEnv(target_mass_g=50.0, shake_deltas=[4.0, 2.2, 5.0])
        tk = ScoopToolkit(env)  # type: ignore[arg-type]

        r1 = tk.execute_shake_retry(shake_amp_rad=0.15, shake_hz=3.5, n_cycles=2)
        json.dumps(r1, allow_nan=False)
        assert r1.get("abort_cause") == AbortCause.NONE.value
        assert env.shake_calls == 1

        r2 = tk.execute_shake_retry(shake_amp_rad=0.15, shake_hz=3.5, n_cycles=2)
        json.dumps(r2, allow_nan=False)
        assert r2.get("abort_cause") == AbortCause.STICKY_CLING_STALL.value
        assert env.shake_calls == 2

        # 3rd shake on the same stroke exceeds max_shakes_per_stroke=2
        r3 = tk.execute_shake_retry(shake_amp_rad=0.15, shake_hz=3.5, n_cycles=2)
        assert env.shake_calls == 2, "3rd shake must be rejected without stepping env"
        assert (
            r3.get("abort_cause") in (AbortCause.STICKY_CLING_STALL.value, AbortCause.TIMEOUT.value)
            or bool(r3.get("error"))
            or bool(r3.get("cap_exceeded"))
        )

        # Case 2: target=20g (5% = 1.0g), delta=1.5g (< min_shake_delta_g=2.0g -> STALL)
        env2 = _StubScoopEnv(target_mass_g=20.0, shake_deltas=[1.5])
        tk2 = ScoopToolkit(env2)  # type: ignore[arg-type]
        s_low = tk2.execute_shake_retry(shake_amp_rad=0.12, shake_hz=3.0, n_cycles=2)
        assert s_low.get("abort_cause") == AbortCause.STICKY_CLING_STALL.value

    def test_safe_halt_marks_episode_halted(self) -> None:
        """safe_halt(reason) marks the toolkit halted and returns a JSON-safe status dict."""
        env = _StubScoopEnv()
        tk = ScoopToolkit(env)  # type: ignore[arg-type]

        res = tk.safe_halt("camera blackout detected")
        json.dumps(res, allow_nan=False)
        assert res.get("halted") is True
        assert "camera blackout" in str(res.get("reason", ""))
        assert tk.halted is True

    def test_run_policy_tool_zones_and_security(self, tmp_path: Path) -> None:
        """allow_scratch=False blocks scratch zone; path traversal always raises PermissionError."""
        policy_root = _make_temp_policy_root(tmp_path)
        env = _StubScoopEnv()

        # allow_scratch=True permits both core and scratch
        tk_open = ScoopToolkit(env, allow_scratch=True, policy_root=policy_root)  # type: ignore[arg-type]
        core_out = tk_open.run_policy_tool("core", "echo_tool", {"x": 7})
        assert core_out == {"zone": "core", "val": 14}
        scratch_out = tk_open.run_policy_tool("scratch", "proto_tool", {"x": 5})
        assert scratch_out == {"zone": "scratch", "val": 15}

        # allow_scratch=False blocks scratch but still permits core
        tk_locked = ScoopToolkit(env, allow_scratch=False, policy_root=policy_root)  # type: ignore[arg-type]
        assert tk_locked.run_policy_tool("core", "echo_tool", {"x": 3}) == {"zone": "core", "val": 6}
        with pytest.raises(PermissionError):
            tk_locked.run_policy_tool("scratch", "proto_tool", {"x": 5})

        # Path traversal attempts raise PermissionError regardless of allow_scratch
        for bad_name in ("../outside", "../../etc/passwd", "/tmp/evil", "sub/../../escape"):
            with pytest.raises(PermissionError):
                tk_open.run_policy_tool("core", bad_name, {})
            with pytest.raises(PermissionError):
                tk_open.run_policy_tool("scratch", bad_name, {})

    def test_get_mcp_tool_schemas(self) -> None:
        """get_mcp_tool_schemas() returns valid JSON schemas for all 6 unified tools."""
        env = _StubScoopEnv()
        tk = ScoopToolkit(env)  # type: ignore[arg-type]
        schemas = tk.get_mcp_tool_schemas()
        assert isinstance(schemas, list)
        json.dumps(schemas, allow_nan=False)

        names = {s["name"] for s in schemas}
        assert names == {
            "get_belief_state",
            "execute_scoop_stroke",
            "execute_waypoints",
            "execute_shake_retry",
            "safe_halt",
            "run_policy_tool",
        }
        for schema in schemas:
            assert isinstance(schema.get("description"), str) and len(schema["description"]) > 0
            params = schema.get("inputSchema") or schema.get("parameters")
            assert isinstance(params, dict)
            assert params.get("type") == "object"
            assert isinstance(params.get("properties"), dict)

        stroke_schema = next(s for s in schemas if s["name"] == "execute_scoop_stroke")
        stroke_props = (stroke_schema.get("inputSchema") or stroke_schema.get("parameters"))["properties"]
        for arg in ("entry_x", "entry_y", "entry_z", "approach_pitch", "drag_len", "lift_pitch_rate", "drop_x", "drop_y", "drop_z", "pour_angle"):
            assert arg in stroke_props

    def test_run_mcp_stdio_server_is_callable(self) -> None:
        """scoop_sim.tools exports run_mcp_stdio_server without requiring mcp at import time."""
        assert callable(run_mcp_stdio_server)


# ---------------------------------------------------------------------------
# 3. PolicyHarness tests
# ---------------------------------------------------------------------------


class TestPolicyHarness:
    def test_fast_path_zero_llm_calls(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Nominal stroke within tolerance completes via 0-call fast-path without invoking LLM."""
        policy_root = _make_temp_policy_root(tmp_path)
        budget_path = tmp_path / "runs" / "budget.json"
        out_dir = tmp_path / "runs" / "ep_fast"

        stub_env = _StubScoopEnv(stroke_deltas=[50.0])
        monkeypatch.setattr("scoop_sim.tools.ScoopEnv", lambda *a, **kw: stub_env)

        llm_calls: list[dict[str, Any]] = []

        def _spy_llm(prompt: str, belief: dict[str, Any], toolkit: ScoopToolkit) -> None:
            llm_calls.append({"prompt": prompt, "belief": belief, "toolkit": toolkit})

        harness = PolicyHarness(
            policy_root=policy_root,
            budget_path=budget_path,
            allow_scratch=False,
            llm_callback=_spy_llm,
        )
        spec = ScenarioSpec(
            scenario_id="stub_fast_path",
            wave=1,
            food_preset="dry_beans",
            target_mass_g=50.0,
            tolerance_g=5.0,
            multi_scoop_k=1,
        )
        result = harness.run_episode(spec, seed=42, out_dir=out_dir, save_archival=False)

        assert isinstance(result, EpisodeResult)
        assert len(llm_calls) == 0
        assert result.llm_calls_per_scoop == 0.0
        assert result.halted is False
        assert (out_dir / "trace.json").is_file()
        assert (out_dir / "summary.json").is_file()
        assert budget_path.is_file()
        budget_data = json.loads(budget_path.read_text(encoding="utf-8"))
        assert isinstance(budget_data, dict)

        manifest = load_trace(out_dir / "trace.json")
        assert manifest.llm_calls_per_scoop == 0.0
        assert manifest.scenario_id == "stub_fast_path"

    def test_escalates_on_not_implemented_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """PolicyHarness escalates to llm_callback with objective_prompt when router raises NotImplementedError."""
        router_src = (
            "def select_action(belief: dict) -> dict:\n"
            "    raise NotImplementedError('escalate to macro LLM')\n"
        )
        policy_root = _make_temp_policy_root(tmp_path, router_body=router_src)
        budget_path = tmp_path / "runs" / "budget.json"
        out_dir = tmp_path / "runs" / "ep_nie"

        stub_env = _StubScoopEnv(stroke_deltas=[50.0])
        monkeypatch.setattr("scoop_sim.tools.ScoopEnv", lambda *a, **kw: stub_env)

        captured_prompts: list[str] = []

        def _mock_llm(prompt: str, belief: dict[str, Any], toolkit: ScoopToolkit) -> None:
            captured_prompts.append(prompt)
            assert isinstance(belief, dict)
            assert isinstance(toolkit, ScoopToolkit)
            toolkit.execute_scoop_stroke(**SAMPLE_STROKE_KWARGS)

        harness = PolicyHarness(
            policy_root=policy_root,
            budget_path=budget_path,
            allow_scratch=False,
            llm_callback=_mock_llm,
        )
        spec = ScenarioSpec(
            scenario_id="stub_nie",
            wave=1,
            food_preset="dry_beans",
            target_mass_g=50.0,
            tolerance_g=5.0,
            multi_scoop_k=1,
        )
        result = harness.run_episode(spec, seed=42, out_dir=out_dir, save_archival=False)

        assert len(captured_prompts) == 1
        assert "Scoop the target weight" in captured_prompts[0]
        assert result.llm_calls_per_scoop == pytest.approx(1.0)
        assert result.halted is False
        budget_data = json.loads(budget_path.read_text(encoding="utf-8"))
        assert budget_data.get("total_llm_calls", 0) >= 1

    def test_escalates_on_out_of_tolerance_mass(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """PolicyHarness escalates when post-stroke bowl mass is outside tolerance_g with strokes left."""
        policy_root = _make_temp_policy_root(tmp_path)
        budget_path = tmp_path / "runs" / "budget.json"
        out_dir = tmp_path / "runs" / "ep_tol"

        # Fast-path stroke 1 delivers 20g (outside 50 +/- 5g); escalated stroke 2 delivers +30g -> 50g
        stub_env = _StubScoopEnv(stroke_deltas=[20.0, 30.0])
        monkeypatch.setattr("scoop_sim.tools.ScoopEnv", lambda *a, **kw: stub_env)

        escalation_count = 0

        def _mock_llm(prompt: str, belief: dict[str, Any], toolkit: ScoopToolkit) -> None:
            nonlocal escalation_count
            escalation_count += 1
            assert belief["bowl_mass_g"] == pytest.approx(20.0)
            toolkit.execute_scoop_stroke(**SAMPLE_STROKE_KWARGS)

        harness = PolicyHarness(
            policy_root=policy_root,
            budget_path=budget_path,
            allow_scratch=False,
            llm_callback=_mock_llm,
        )
        spec = ScenarioSpec(
            scenario_id="stub_out_of_tol",
            wave=1,
            food_preset="dry_beans",
            target_mass_g=50.0,
            tolerance_g=5.0,
            multi_scoop_k=1,
        )
        result = harness.run_episode(spec, seed=42, out_dir=out_dir, save_archival=False)

        assert escalation_count == 1
        assert stub_env.stroke_calls == 2
        assert result.llm_calls_per_scoop == pytest.approx(1.0)
        assert result.metrics.get("in_bowl_g") == pytest.approx(50.0)

    def test_escalates_on_abort_cause_and_supports_safe_halt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-NONE abort_cause triggers escalation; llm_callback calling safe_halt marks result.halted."""
        policy_root = _make_temp_policy_root(tmp_path)
        budget_path = tmp_path / "runs" / "budget.json"

        stub_env = _StubScoopEnv(stroke_deltas=[0.0], stroke_aborts=[AbortCause.FORCE_LIMIT])
        monkeypatch.setattr("scoop_sim.tools.ScoopEnv", lambda *a, **kw: stub_env)

        def _mock_llm(prompt: str, belief: dict[str, Any], toolkit: ScoopToolkit) -> None:
            assert belief["abort_cause"] == AbortCause.FORCE_LIMIT.value
            toolkit.safe_halt("force limit encountered")

        harness = PolicyHarness(
            policy_root=policy_root,
            budget_path=budget_path,
            allow_scratch=False,
            llm_callback=_mock_llm,
        )
        spec = ScenarioSpec(
            scenario_id="stub_abort",
            wave=1,
            food_preset="dry_beans",
            target_mass_g=50.0,
            tolerance_g=5.0,
            multi_scoop_k=1,
        )
        result = harness.run_episode(spec, seed=42, out_dir=tmp_path / "ep_abort", save_archival=False)

        assert result.halted is True
        assert result.llm_calls_per_scoop >= 1.0

    def test_multi_scoop_advances_target_scoop_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Multi-scoop episodes advance target_scoop_index so >3 total strokes are not falsely capped."""
        observed_indices: list[int] = []
        router_src = (
            "def select_action(belief: dict) -> dict:\n"
            "    return {\n"
            "        'tool': 'execute_scoop_stroke',\n"
            "        'args': {\n"
            "            'entry_x': 0.0, 'entry_y': -0.37, 'entry_z': 0.130,\n"
            "            'approach_pitch': -0.20, 'drag_len': 0.06, 'lift_pitch_rate': 0.45,\n"
            "            'drop_x': 0.0, 'drop_y': -0.115, 'drop_z': 0.195, 'pour_angle': 0.80,\n"
            "            'shake_amp': 0.0, 'shake_hz': 0.0,\n"
            "        },\n"
            "    }\n"
        )
        policy_root = _make_temp_policy_root(tmp_path, router_body=router_src)
        budget_path = tmp_path / "runs" / "budget.json"

        stub_env = _StubScoopEnv(stroke_deltas=[50.0, 50.0, 50.0, 50.0])
        orig_exec = stub_env.execute_scoop_stroke

        def _spy_exec(**kwargs: Any) -> StrokeResult:
            observed_indices.append(stub_env._target_scoop_index)
            return orig_exec(**kwargs)

        stub_env.execute_scoop_stroke = _spy_exec  # type: ignore[method-assign]
        monkeypatch.setattr("scoop_sim.tools.ScoopEnv", lambda *a, **kw: stub_env)

        harness = PolicyHarness(
            policy_root=policy_root,
            budget_path=budget_path,
            allow_scratch=False,
            llm_callback=None,
        )
        spec = ScenarioSpec(
            scenario_id="stub_multi_scoop_k4",
            wave=1,
            food_preset="dry_beans",
            target_mass_g=50.0,
            tolerance_g=5.0,
            multi_scoop_k=4,
        )
        result = harness.run_episode(spec, seed=42, out_dir=tmp_path / "ep_k4", save_archival=False)

        assert observed_indices == [0, 1, 2, 3]
        assert stub_env.stroke_calls == 4
        assert result.metrics.get("in_bowl_g") == pytest.approx(200.0)
        assert result.llm_calls_per_scoop == 0.0
        assert result.halted is False

    def test_real_env_end_to_end_saves_trace_archive_and_contact_sheet(self, tmp_path: Path) -> None:
        """End-to-end PolicyHarness with real ScoopEnv saves trace, summary, archive.npz, and 10-tile sheet."""
        out_dir = tmp_path / "e2e_run"
        budget_path = tmp_path / "budget.json"

        harness = PolicyHarness(
            policy_root=SIM_ROOT / "policy",
            budget_path=budget_path,
            allow_scratch=False,
            llm_callback=None,
        )
        spec = ScenarioSpec(
            scenario_id="m1_3_e2e_smoke",
            wave=1,
            food_preset="dry_beans",
            n_particles=60,
            fill_profile="uniform",
            pan_mode="partitioned_active_bed",
            target_mass_g=20.0,
            tolerance_g=5.0,
            multi_scoop_k=1,
        )
        result = harness.run_episode(spec, seed=42, out_dir=out_dir, save_archival=True)

        assert isinstance(result, EpisodeResult)
        assert result.llm_calls_per_scoop == 0.0
        assert isinstance(result.metrics, dict)
        assert "in_bowl_g" in result.metrics
        assert (out_dir / "trace.json").is_file()
        assert (out_dir / "summary.json").is_file()
        assert (out_dir / "archive.npz").is_file()
        assert (out_dir / "contact_sheet.png").is_file()
        assert budget_path.is_file()

        archive = load_archive(out_dir / "archive.npz")
        assert archive.qpos.dtype == np.float32
        assert len(archive.t) > 1

        with Image.open(out_dir / "contact_sheet.png") as img:
            w, h = img.size
            assert w == 5 * 320
            assert h == 2 * 240 + 36

    def test_budget_tracks_wall_clock_and_tokens_and_dlj_without_archival(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PolicyHarness accumulates wall_clock_s & tokens in budget.json and computes dlj without archival."""
        router_src = (
            "def select_action(belief: dict) -> dict:\n"
            "    raise NotImplementedError('escalate for token accounting')\n"
        )
        policy_root = _make_temp_policy_root(tmp_path, router_body=router_src)
        budget_path = tmp_path / "runs" / "budget.json"
        out_dir = tmp_path / "runs" / "ep_budget_dlj"

        stub_env = _StubScoopEnv(stroke_deltas=[50.0])
        t_arr = np.linspace(0.0, 1.0, 16, dtype=np.float32)
        q_arr = np.zeros((16, 6), dtype=np.float32)
        q_arr[:, 1] = np.sin(np.pi * t_arr)
        stub_env.get_rollout_recording = lambda: {"t": t_arr, "qpos": q_arr}  # type: ignore[attr-defined]
        monkeypatch.setattr("scoop_sim.tools.ScoopEnv", lambda *a, **kw: stub_env)

        def _mock_llm(prompt: str, belief: dict[str, Any], toolkit: ScoopToolkit) -> dict[str, Any]:
            toolkit.execute_scoop_stroke(**SAMPLE_STROKE_KWARGS)
            return {"tokens": 420}

        harness = PolicyHarness(
            policy_root=policy_root,
            budget_path=budget_path,
            allow_scratch=False,
            llm_callback=_mock_llm,
        )
        spec = ScenarioSpec(
            scenario_id="stub_budget_dlj",
            wave=1,
            food_preset="dry_beans",
            target_mass_g=50.0,
            tolerance_g=5.0,
            multi_scoop_k=1,
        )
        result = harness.run_episode(spec, seed=42, out_dir=out_dir, save_archival=False)

        assert "dlj" in result.metrics
        assert isinstance(result.metrics["dlj"], float)
        assert result.metrics["dlj"] != 0.0

        budget_data = json.loads(budget_path.read_text(encoding="utf-8"))
        assert budget_data["total_tokens"] == 420
        assert isinstance(budget_data["wall_clock_s"], float)
        assert budget_data["wall_clock_s"] > 0.0


# ---------------------------------------------------------------------------
# 4. CLI subcommand help tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "expected_tokens"),
    [
        (["--help"], ["run", "tune", "viewer", "render", "mcp", "run-suite"]),
        (["render", "--help"], ["--trace", "--archive", "--out", "--video"]),
        (["mcp", "--help"], ["--scenario", "--seed"]),
        (["run-suite", "--help"], ["--suite", "--seed", "--out", "--archive"]),
        (["run", "--help"], ["--food", "--out", "--seed"]),
    ],
)
def test_cli_subcommand_help(args: list[str], expected_tokens: list[str]) -> None:
    """scoop-sim CLI exposes existing and new M1.3 subcommands with required flags."""
    proc = subprocess.run(
        [sys.executable, "-m", "scoop_sim.cli", *args],
        cwd=SIM_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"CLI exited {proc.returncode}: {proc.stderr}"
    for token in expected_tokens:
        assert token in proc.stdout, f"Expected {token!r} in CLI help output:\n{proc.stdout}"
