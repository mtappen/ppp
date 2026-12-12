"""M4 unit & integration tests: Phase 2 RgbdBeliefAdapter, Realistic DR & Active Perception Tools.

Grounded in:
  - simulation/docs/experimentation_requirements.md (v3, §3.3)
  - simulation/docs/experimentation_architecture.md (v2, §3.1, §5)
  - simulation/docs/experimentation_milestones.md (v2, M4)
  - simulation/docs/simulator_design.md (§6.1)
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scoop_sim.control import AbortCause
from scoop_sim.env import (
    BeliefState,
    ObservationAdapter,
    ScoopEnv,
)
from scoop_sim.eval import evaluate_trial
from scoop_sim.scenarios import ScenarioSpec, load_scenario
from scoop_sim.tools import PolicyHarness, ScoopToolkit
from scoop_sim.tracing import load_trace

SIM_ROOT = Path(__file__).resolve().parent.parent
PINNED_DIR = SIM_ROOT / "scenarios" / "pinned"
SIMULATOR_DESIGN_MD = SIM_ROOT / "docs" / "simulator_design.md"

EXPECTED_PHASE1_BELIEF_FIELDS: tuple[str, ...] = (
    "pan_heightmap_m",
    "pan_valid_mask",
    "pan_grid_bounds_m",
    "capture_arm_clear",
    "pan_pose_m",
    "bowl_pose_m",
    "joint_q",
    "joint_q_err",
    "target_mass_g",
    "tolerance_g",
    "target_scoop_index",
    "multi_scoop_k",
    "bowl_mass_g",
    "last_scoop_delta_g",
    "stroke_index",
    "elapsed_s",
    "abort_cause",
)

EXPECTED_PHASE1_TOOL_NAMES: set[str] = {
    "get_belief_state",
    "execute_scoop_stroke",
    "execute_waypoints",
    "execute_shake_retry",
    "safe_halt",
    "run_policy_tool",
}

EXPECTED_PHASE2_TOOL_NAMES: set[str] = EXPECTED_PHASE1_TOOL_NAMES | {
    "clear_camera_view",
    "inspect_spoon",
    "tare_bowl_scale",
}

FORBIDDEN_ORACLE_SUBSTRINGS: tuple[str, ...] = (
    "on_spoon_g",
    "on_spoon",
    "cohesion_jkr",
    "spoon_adhesion",
    "particle_body",
    "mj_data",
    "mjdata",
)


def _collect_all_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_collect_all_keys(item))
    return keys


def _fast_black_beans_spec() -> ScenarioSpec:
    """Fast cooked_black_beans ScenarioSpec for RGB-D & DR unit tests."""
    return ScenarioSpec(
        scenario_id="m4_test_cooked_black_beans",
        wave=1,
        food_preset="cooked_black_beans",
        particle_diameter_scale=1.0,
        n_particles=120,
        fill_profile="uniform",
        pan_mode="partitioned_active_bed",
        scrape_remaining=False,
        target_mass_g=50.0,
        tolerance_g=5.0,
        multi_scoop_k=1,
        hidden_food_preset=True,
    )


# ---------------------------------------------------------------------------
# 1. BeliefState immutability, DomainRandomizationConfig defaults & RGB-D dropouts
# ---------------------------------------------------------------------------


def test_belief_state_signature_unchanged_and_rgbd_dropouts() -> None:
    """BeliefState keeps exact 17 Phase 1 fields; RgbdBeliefAdapter renders realistic dropouts."""
    from scoop_sim.env import DomainRandomizationConfig, RgbdBeliefAdapter

    # 1. BeliefState field names & order must be 100% unchanged from Phase 1
    assert dataclasses.is_dataclass(BeliefState)
    belief_fields = tuple(f.name for f in dataclasses.fields(BeliefState))
    assert belief_fields == EXPECTED_PHASE1_BELIEF_FIELDS
    assert len(belief_fields) == 17

    # 2. DomainRandomizationConfig frozen dataclass & Phase 2 concrete defaults
    assert dataclasses.is_dataclass(DomainRandomizationConfig)
    dr_cfg = DomainRandomizationConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        dr_cfg.sensor_seed = 999  # type: ignore[misc]

    assert dr_cfg.sensor_seed == 42
    assert dr_cfg.specular_dropout_prob == pytest.approx(0.08)
    assert dr_cfg.dark_ir_dropout_prob == pytest.approx(0.12)
    assert dr_cfg.depth_noise_std_m == pytest.approx(0.002)
    assert dr_cfg.lighting_jitter == pytest.approx(0.15)
    assert dr_cfg.extrinsic_pos_jitter_m == pytest.approx(0.005)
    assert dr_cfg.extrinsic_rot_jitter_deg == pytest.approx(2.0)
    assert dr_cfg.control_latency_ms == pytest.approx(40.0)
    assert dr_cfg.physics_dr_scale == pytest.approx(0.15)
    assert dr_cfg.enable_bowl_scale is True
    assert dr_cfg.bowl_scale_noise_std_g == pytest.approx(0.3)

    # 3. RgbdBeliefAdapter satisfies ObservationAdapter and renders real MuJoCo depth
    adapter = RgbdBeliefAdapter(dr_cfg)
    assert isinstance(adapter, ObservationAdapter)

    spec = _fast_black_beans_spec()
    env = ScoopEnv(obs_adapter=adapter, dr_config=dr_cfg)
    belief = env.reset(spec, seed=42)

    assert isinstance(belief, BeliefState)
    assert belief.capture_arm_clear is True
    assert belief.pan_heightmap_m.shape == (24, 24)
    assert belief.pan_heightmap_m.dtype == np.float32
    assert belief.pan_valid_mask.shape == (24, 24)
    assert belief.pan_valid_mask.dtype == np.bool_

    hm = belief.pan_heightmap_m
    mask = belief.pan_valid_mask
    invalid_count = int(np.sum(~mask))
    valid_count = int(np.sum(mask))

    # Must have both finite valid depth cells AND realistic specular/IR dropout holes
    assert 0 < invalid_count < 576, (
        f"Expected partial RGB-D dropouts (0 < invalid < 576), got {invalid_count}/576"
    )
    assert valid_count + invalid_count == 576
    assert np.all(np.isfinite(hm[mask])), "All valid heightmap cells must be finite"
    assert np.all(np.isnan(hm[~mask])), "All dropped-out cells must be NaN in pan_heightmap_m"
    assert float(np.nanmax(hm)) > 0.002, (
        "Valid RGB-D heightmap cells should reflect non-zero food pile elevation above pan floor"
    )

    # 4. Pre-scoop capture discipline: capture_arm_clear=False returns cached clear-view heightmap
    belief_occluded = env.get_belief_state(capture_arm_clear=False)
    assert belief_occluded.capture_arm_clear is False
    assert np.array_equal(belief_occluded.pan_heightmap_m, hm, equal_nan=True)
    assert np.array_equal(belief_occluded.pan_valid_mask, mask)

    # 5. Strict RFC 8259 JSON serialization converts NaN -> None cleanly
    json_dict = belief.to_json_dict()
    serialized = json.dumps(json_dict, allow_nan=False)
    assert "NaN" not in serialized
    assert "Infinity" not in serialized

    hm_json = json_dict["pan_heightmap_m"]
    mask_json = json_dict["pan_valid_mask"]
    none_cells = sum(1 for row in hm_json for v in row if v is None)
    false_cells = sum(1 for row in mask_json for v in row if not v)
    assert none_cells == invalid_count
    assert false_cells == invalid_count


# ---------------------------------------------------------------------------
# 2. Determinism, latency ring buffer, bowl-scale toggle & physics DR
# ---------------------------------------------------------------------------


def test_rgbd_determinism_latency_and_bowl_scale_toggle() -> None:
    """Same sensor_seed is bit-identical, different seed differs, latency delays obs, scale toggles."""
    from scoop_sim.env import DomainRandomizationConfig, RgbdBeliefAdapter

    spec = _fast_black_beans_spec()

    # 1. Determinism: identical sensor_seed -> bit-identical heightmap & mask
    cfg_a1 = DomainRandomizationConfig(sensor_seed=123, control_latency_ms=0.0)
    cfg_a2 = DomainRandomizationConfig(sensor_seed=123, control_latency_ms=0.0)
    env_a1 = ScoopEnv(obs_adapter=RgbdBeliefAdapter(cfg_a1), dr_config=cfg_a1)
    env_a2 = ScoopEnv(obs_adapter=RgbdBeliefAdapter(cfg_a2), dr_config=cfg_a2)

    b_a1 = env_a1.reset(spec, seed=42)
    b_a2 = env_a2.reset(spec, seed=42)

    assert np.array_equal(b_a1.pan_heightmap_m, b_a2.pan_heightmap_m, equal_nan=True)
    assert np.array_equal(b_a1.pan_valid_mask, b_a2.pan_valid_mask)
    assert b_a1.bowl_mass_g == b_a2.bowl_mass_g

    # 2. Different sensor_seed -> distinct noise/dropout realization
    cfg_b = DomainRandomizationConfig(sensor_seed=987, control_latency_ms=0.0)
    env_b = ScoopEnv(obs_adapter=RgbdBeliefAdapter(cfg_b), dr_config=cfg_b)
    b_b = env_b.reset(spec, seed=42)

    same_hm = np.array_equal(b_a1.pan_heightmap_m, b_b.pan_heightmap_m, equal_nan=True)
    same_mask = np.array_equal(b_a1.pan_valid_mask, b_b.pan_valid_mask)
    assert not (same_hm and same_mask), (
        "Different sensor_seed must produce distinct RGB-D noise/dropout patterns"
    )

    # 3. Physics DR: physics_dr_scale > 0 perturbs CohesiveDEMKernel preset vs baseline (scale=0.0)
    cfg_no_dr = DomainRandomizationConfig(sensor_seed=123, physics_dr_scale=0.0)
    env_no_dr = ScoopEnv(obs_adapter=RgbdBeliefAdapter(cfg_no_dr), dr_config=cfg_no_dr)
    env_no_dr.reset(spec, seed=42)

    assert env_a1._cohesion is not None and env_no_dr._cohesion is not None
    p_dr = env_a1._cohesion.preset
    p_base = env_no_dr._cohesion.preset
    assert (
        p_dr.cohesion_jkr != p_base.cohesion_jkr
        or p_dr.friction_slide != p_base.friction_slide
        or p_dr.spoon_adhesion != p_base.spoon_adhesion
    ), "physics_dr_scale > 0 must randomize food cohesion/friction on reset()"

    # 4. Bowl scale toggle: enable_bowl_scale=False -> bowl_mass_g & last_scoop_delta_g are None
    cfg_no_scale = DomainRandomizationConfig(
        sensor_seed=42,
        enable_bowl_scale=False,
        control_latency_ms=0.0,
    )
    env_no_scale = ScoopEnv(obs_adapter=RgbdBeliefAdapter(cfg_no_scale), dr_config=cfg_no_scale)
    b_no_scale = env_no_scale.reset(spec, seed=42)
    assert b_no_scale.bowl_mass_g is None
    assert b_no_scale.last_scoop_delta_g is None

    # 5. Control latency ring buffer: returns delayed observations for control_latency_ms > 0
    cfg_lat = DomainRandomizationConfig(sensor_seed=42, control_latency_ms=60.0)
    adapter_lat = RgbdBeliefAdapter(cfg_lat)
    adapter_lat.reset()

    assert env_a1._model is not None and env_a1._data is not None
    assert env_a1._preset is not None
    common_kwargs: dict[str, Any] = {
        "pan_grid_bounds_m": b_a1.pan_grid_bounds_m,
        "pan_floor_z_m": b_a1.pan_pose_m[2],
        "particle_body_ids": env_a1._particle_body_ids,
        "particle_radius_m": float(env_a1._preset.semi_axes_m[2]),
        "capture_arm_clear": True,
        "pan_pose_m": b_a1.pan_pose_m,
        "bowl_pose_m": b_a1.bowl_pose_m,
        "joint_q_err": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "target_mass_g": 50.0,
        "tolerance_g": 5.0,
        "target_scoop_index": 0,
        "multi_scoop_k": 1,
        "bowl_mass_g": 0.0,
        "last_scoop_delta_g": None,
        "stroke_index": 0,
        "abort_cause": AbortCause.NONE,
    }

    q0 = (0.0, -0.10, -0.50, 0.0, -0.30, 0.0)
    q1 = (0.01, -0.12, -0.52, 0.0, -0.32, 0.0)
    q2 = (0.02, -0.14, -0.54, 0.0, -0.34, 0.0)
    q3 = (0.03, -0.16, -0.56, 0.0, -0.36, 0.0)

    obs_t0 = adapter_lat.observe(env_a1._model, env_a1._data, joint_q=q0, elapsed_s=0.00, **common_kwargs)
    obs_t20 = adapter_lat.observe(env_a1._model, env_a1._data, joint_q=q1, elapsed_s=0.02, **common_kwargs)
    obs_t80 = adapter_lat.observe(env_a1._model, env_a1._data, joint_q=q2, elapsed_s=0.08, **common_kwargs)
    obs_t150 = adapter_lat.observe(env_a1._model, env_a1._data, joint_q=q3, elapsed_s=0.15, **common_kwargs)

    # At t=0.00, only t=0.00 is in the ring buffer
    assert obs_t0.joint_q == q0
    # At t=0.02 with 60 ms latency, target time is <= 0.00 -> must still return t=0.00 frame (not q1)
    assert obs_t20.joint_q == q0
    # At t=0.08 with 60 ms latency, target time is 0.02 -> returns delayed frame (q1, not latest q2)
    assert obs_t80.joint_q == q1
    # At t=0.15 with 60 ms latency, target time is 0.09 -> returns delayed frame (q2, not latest q3)
    assert obs_t150.joint_q == q2


# ---------------------------------------------------------------------------
# 3. Phase 2 Active-Perception Tools & Zero Oracle Leakage
# ---------------------------------------------------------------------------


def test_phase2_active_perception_tools_and_no_oracle_leak() -> None:
    """clear_camera_view, inspect_spoon (no on_spoon_g leak), tare_bowl_scale & 8-tool MCP schema."""
    from scoop_sim.env import DomainRandomizationConfig, RgbdBeliefAdapter

    spec = _fast_black_beans_spec()
    dr_cfg = DomainRandomizationConfig(
        sensor_seed=42,
        control_latency_ms=0.0,
        enable_bowl_scale=True,
        bowl_scale_noise_std_g=0.0,
    )
    env = ScoopEnv(obs_adapter=RgbdBeliefAdapter(dr_cfg), dr_config=dr_cfg)
    env.reset(spec, seed=42)
    tk = ScoopToolkit(env)

    # 1. MCP tool schemas: Phase 1 default = 6 tools; include_phase2=True = 9 tools
    schemas_p1_default = tk.get_mcp_tool_schemas()
    schemas_p1_explicit = tk.get_mcp_tool_schemas(include_phase2=False)
    schemas_p2 = tk.get_mcp_tool_schemas(include_phase2=True)

    assert {s["name"] for s in schemas_p1_default} == EXPECTED_PHASE1_TOOL_NAMES
    assert {s["name"] for s in schemas_p1_explicit} == EXPECTED_PHASE1_TOOL_NAMES
    assert {s["name"] for s in schemas_p2} == EXPECTED_PHASE2_TOOL_NAMES
    for schema in schemas_p2:
        assert isinstance(schema.get("description"), str) and len(schema["description"]) > 0
        params = schema.get("inputSchema")
        assert isinstance(params, dict) and params.get("type") == "object"

    # 2. clear_camera_view(): moves arm to clear hover pose and returns fresh capture_arm_clear=True
    clear_res = tk.clear_camera_view()
    assert isinstance(clear_res, dict)
    json.dumps(clear_res, allow_nan=False)
    assert clear_res.get("ok") is True
    assert isinstance(clear_res.get("belief"), dict)
    assert clear_res["belief"]["capture_arm_clear"] is True

    # 3. inspect_spoon(): positions spoon under overhead_cam & NEVER leaks on_spoon_g or oracle fields
    inspect_res = tk.inspect_spoon()
    assert isinstance(inspect_res, dict)
    serialized_inspect = json.dumps(inspect_res, allow_nan=False)
    assert inspect_res.get("ok") is True

    all_keys = [k.lower() for k in _collect_all_keys(inspect_res)]
    for forbidden in FORBIDDEN_ORACLE_SUBSTRINGS:
        assert not any(forbidden in k for k in all_keys), (
            f"inspect_spoon() leaked forbidden oracle key matching {forbidden!r}: {all_keys}"
        )
        assert forbidden not in serialized_inspect.lower(), (
            f"inspect_spoon() leaked forbidden oracle token {forbidden!r} in output"
        )

    # 4. tare_bowl_scale(): zeros subsequent bowl_mass_g readings when enabled
    # Simulate non-zero bowl mass before taring to ensure tare actually zeros a non-zero offset
    env._bowl_mass_g = 37.5
    pre_tare_belief = tk.get_belief_state()
    assert pre_tare_belief["bowl_mass_g"] == pytest.approx(37.5, abs=1e-3)

    tare_res = tk.tare_bowl_scale()
    assert isinstance(tare_res, dict)
    json.dumps(tare_res, allow_nan=False)
    assert tare_res.get("ok") is True

    post_tare_belief = tk.get_belief_state()
    assert post_tare_belief["bowl_mass_g"] == pytest.approx(0.0, abs=1e-3)

    # Subsequent mass increase should be measured relative to the tared zero
    env._bowl_mass_g = 52.5
    after_add_belief = tk.get_belief_state()
    assert after_add_belief["bowl_mass_g"] == pytest.approx(15.0, abs=1e-3)

    # 5. tare_bowl_scale() when enable_bowl_scale=False returns ok=False and leaves bowl_mass_g=None
    dr_disabled = DomainRandomizationConfig(
        sensor_seed=42,
        control_latency_ms=0.0,
        enable_bowl_scale=False,
    )
    env_disabled = ScoopEnv(obs_adapter=RgbdBeliefAdapter(dr_disabled), dr_config=dr_disabled)
    env_disabled.reset(spec, seed=42)
    tk_disabled = ScoopToolkit(env_disabled)

    tare_disabled_res = tk_disabled.tare_bowl_scale()
    assert isinstance(tare_disabled_res, dict)
    json.dumps(tare_disabled_res, allow_nan=False)
    assert tare_disabled_res.get("ok") is False
    assert tk_disabled.get_belief_state()["bowl_mass_g"] is None


# ---------------------------------------------------------------------------
# 4. End-to-End Phase 2 Baseline Core Tool Survival
# ---------------------------------------------------------------------------


def test_baseline_core_tool_survives_phase2_rgbd(tmp_path: Path) -> None:
    """policy/core_tools/baseline_scoop.py runs end-to-end under Phase 2 RGB-D + DR with 0 Class 0 violations."""
    from scoop_sim.env import DomainRandomizationConfig, RgbdBeliefAdapter

    spec = load_scenario(PINNED_DIR / "02_cooked_beans_uniform.yaml")
    dr_cfg = DomainRandomizationConfig()
    adapter = RgbdBeliefAdapter(dr_cfg)

    budget_path = tmp_path / "runs" / "budget.json"
    out_dir = tmp_path / "runs" / "m4_baseline_ep"

    harness = PolicyHarness(
        budget_path=budget_path,
        allow_scratch=False,
        obs_adapter=adapter,
        dr_config=dr_cfg,
    )
    result = harness.run_episode(spec, seed=42, out_dir=out_dir, save_archival=False)

    assert result.halted is False, f"Baseline core_tools halted unexpectedly: {result.halt_reason}"
    assert result.llm_calls == 0
    assert result.llm_calls_per_scoop == pytest.approx(0.0)
    assert int(result.metrics.get("stroke_index", 0)) >= 1

    # Class 0 invariants must have zero violations
    trial_eval = evaluate_trial(result.metrics, None, spec)
    assert trial_eval.class0_violations == [], (
        f"Phase 2 baseline run had Class 0 violations: {trial_eval.class0_violations}"
    )

    # Trace manifest must be written cleanly and record Phase 2 sensor_seed & control_latency_ms
    assert result.trace_path is not None and result.trace_path.is_file()
    manifest = load_trace(result.trace_path)
    assert manifest.sensor_seed == dr_cfg.sensor_seed
    assert manifest.control_latency_ms == pytest.approx(dr_cfg.control_latency_ms)


# ---------------------------------------------------------------------------
# 5. Documentation Gate: simulator_design.md documents RGB-D
# ---------------------------------------------------------------------------


def test_simulator_design_documents_rgbd() -> None:
    """simulation/docs/simulator_design.md documents overhead RGB-D alongside overhead_cam."""
    assert SIMULATOR_DESIGN_MD.is_file()
    text = SIMULATOR_DESIGN_MD.read_text(encoding="utf-8")
    lower = text.lower()

    assert "overhead_cam" in lower
    assert "rgb-d" in lower or "rgbd" in lower, (
        "simulator_design.md must document RGB-D capability alongside overhead_cam"
    )
    assert "specular" in lower or "multipath" in lower, (
        "simulator_design.md must note stainless-steel specular/multipath depth dropouts in Phase 2"
    )
    assert "dropout" in lower or "pan_valid_mask" in lower, (
        "simulator_design.md must note IR/specular depth dropout masks"
    )
    assert "enable_bowl_scale" in text, (
        "simulator_design.md must keep enable_bowl_scale documented as configurable"
    )
