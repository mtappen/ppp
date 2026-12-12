"""M1.1 unit & integration tests: Scenarios, Feasibility Gate, ScoopEnv & BeliefState.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§3, §6)
  - simulation/docs/experimentation_milestones.md (M1)
  - simulation/docs/experimentation_requirements.md (§3.2, §4, §5)
  - simulation/configs/experimentation.yaml
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from scoop_sim.cohesion import load_food_preset
from scoop_sim.control import AbortCause
from scoop_sim.env import (
    BeliefState,
    ObservationAdapter,
    OracleBeliefAdapter,
    ScoopEnv,
    StrokeResult,
)
from scoop_sim.scenarios import (
    FeasibilityResult,
    ScenarioSpec,
    build_scene_xml_string,
    check_scenario_feasibility,
    load_scenario,
    scenario_hash,
)

SIM_ROOT = Path(__file__).resolve().parent.parent
GANTRY_XML = SIM_ROOT / "assets" / "gantry_scoop.xml"
EXP_YAML = SIM_ROOT / "configs" / "experimentation.yaml"
PINNED_DIR = SIM_ROOT / "scenarios" / "pinned"

EXPECTED_BELIEF_FIELDS = (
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

FORBIDDEN_BELIEF_SUBSTRINGS = (
    "cohesion",
    "jkr",
    "friction",
    "adhesion",
    "mass_kg",
    "food_preset",
    "particle",
    "on_spoon",
    "mj_data",
    "mjdata",
    "bond",
    "qpos",
    "qvel",
)

PINNED_SCENARIO_EXPECTATIONS = [
    ("01_dry_beans_uniform.yaml", "dry_beans", "uniform", None, False),
    ("02_cooked_beans_uniform.yaml", "cooked_black_beans", "uniform", None, False),
    ("03_cooked_beans_corner.yaml", "cooked_black_beans", "corner_front_right", None, False),
    ("04_sticky_beans_mound.yaml", "sticky_black_beans", "mound", None, False),
    ("05_jasmine_rice_uniform.yaml", "cooked_jasmine_rice", "uniform", None, False),
    ("06_cooked_beans_depleted.yaml", "cooked_black_beans", "depleted", 220, True),
]


def _get_env_internal_model_data(env: ScoopEnv) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Helper for test-side verification of physics/cache invariants."""
    model = getattr(env, "_model", None) or getattr(env, "model", None)
    data = getattr(env, "_data", None) or getattr(env, "data", None)
    assert model is not None and data is not None, (
        "ScoopEnv should hold an internal MuJoCo model/data after reset()"
    )
    return model, data


def _get_env_cohesion(env: ScoopEnv):
    cohesion = getattr(env, "_cohesion", None) or getattr(env, "cohesion", None)
    assert cohesion is not None, "ScoopEnv should hold an internal CohesiveDEMKernel after reset()"
    return cohesion


# ---------------------------------------------------------------------------
# 1. ScenarioSpec, Hashing & In-Memory XML Fill-Profile Builder
# ---------------------------------------------------------------------------


def test_scenario_spec_load_hash_and_fill_profiles(tmp_path: Path) -> None:
    assert dataclasses.is_dataclass(ScenarioSpec)

    spec = ScenarioSpec(
        scenario_id="unit_test_spec",
        wave=1,
        food_preset="cooked_black_beans",
    )
    # Verify frozen immutability and §3.3 defaults
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.n_particles = 100  # type: ignore[misc]

    assert spec.particle_diameter_scale == 1.0
    assert spec.n_particles == 360
    assert spec.fill_profile == "uniform"
    assert spec.pan_mode == "partitioned_active_bed"
    assert spec.scrape_remaining is False
    assert spec.target_mass_g == 50.0
    assert spec.tolerance_g == 5.0
    assert spec.multi_scoop_k == 1
    assert spec.hidden_food_preset is False
    assert spec.disturbances == ()

    # scenario_hash determinism & sensitivity
    h1 = scenario_hash(spec)
    h2 = scenario_hash(
        ScenarioSpec(
            scenario_id="unit_test_spec",
            wave=1,
            food_preset="cooked_black_beans",
        )
    )
    assert isinstance(h1, str) and len(h1) >= 16
    assert h1 == h2
    assert scenario_hash(dataclasses.replace(spec, n_particles=200)) != h1
    assert scenario_hash(dataclasses.replace(spec, fill_profile="mound")) != h1
    assert scenario_hash(dataclasses.replace(spec, particle_diameter_scale=0.8)) != h1

    # Round-trip load_scenario from YAML (converts list disturbances -> tuple)
    yaml_path = tmp_path / "sample_scenario.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "scenario_id": "yaml_test",
                "wave": 1,
                "food_preset": "dry_beans",
                "particle_diameter_scale": 0.9,
                "n_particles": 120,
                "fill_profile": "crater",
                "pan_mode": "partitioned_active_bed",
                "scrape_remaining": True,
                "target_mass_g": 40.0,
                "tolerance_g": 4.0,
                "multi_scoop_k": 2,
                "hidden_food_preset": True,
                "disturbances": [],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_scenario(yaml_path)
    assert isinstance(loaded, ScenarioSpec)
    assert loaded.scenario_id == "yaml_test"
    assert loaded.food_preset == "dry_beans"
    assert loaded.particle_diameter_scale == pytest.approx(0.9)
    assert loaded.n_particles == 120
    assert loaded.fill_profile == "crater"
    assert loaded.scrape_remaining is True
    assert loaded.multi_scoop_k == 2
    assert loaded.hidden_food_preset is True
    assert loaded.disturbances == ()

    # In-memory XML generation across all 6 fill profiles with zero disk writes
    assets_before = set(GANTRY_XML.parent.iterdir())
    centroids: dict[str, np.ndarray] = {}
    for profile in (
        "uniform",
        "mound",
        "corner_front_right",
        "corner_back_left",
        "crater",
        "depleted",
    ):
        p_spec = ScenarioSpec(
            scenario_id=f"fill_{profile}",
            wave=1,
            food_preset="cooked_black_beans",
            n_particles=60,
            fill_profile=profile,
        )
        xml_str = build_scene_xml_string(GANTRY_XML, p_spec, seed=42)
        assert isinstance(xml_str, str) and "<mujoco" in xml_str

        model = mujoco.MjModel.from_xml_string(xml_str)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        # Partitioned bed geoms must exist in partitioned_active_bed mode
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pan_active_divider") >= 0
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pan_false_bottom") >= 0

        pts = []
        for i in range(p_spec.n_particles):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bean_{i:03d}")
            assert bid >= 0, f"Missing particle body bean_{i:03d} for profile={profile}"
            p = data.xpos[bid].copy()
            assert -0.068 - 1e-3 <= p[0] <= 0.068 + 1e-3, (
                f"x={p[0]:.4f} outside active bed for profile={profile}"
            )
            assert -0.425 - 1e-3 <= p[1] <= -0.258 + 1e-3, (
                f"y={p[1]:.4f} outside active bed for profile={profile}"
            )
            assert p[2] >= 0.118 - 1e-3, f"z={p[2]:.4f} below false bottom for profile={profile}"
            pts.append(p)
        centroids[profile] = np.mean(pts, axis=0)

    # Zero files created in assets/
    assets_after = set(GANTRY_XML.parent.iterdir())
    assert assets_after == assets_before, "build_scene_xml_string must not write files to disk"

    # Corner profiles must bias centroids to opposite X quadrants
    assert centroids["corner_front_right"][0] > 0.01
    assert centroids["corner_back_left"][0] < -0.01
    assert centroids["corner_front_right"][1] > centroids["corner_back_left"][1]

    # particle_diameter_scale must scale geom semi-axes by s and mass by s**3
    scaled_spec = ScenarioSpec(
        scenario_id="scaled_test",
        wave=1,
        food_preset="cooked_black_beans",
        particle_diameter_scale=0.75,
        n_particles=12,
    )
    scaled_xml = build_scene_xml_string(GANTRY_XML, scaled_spec, seed=42)
    scaled_model = mujoco.MjModel.from_xml_string(scaled_xml)
    expected_preset = load_food_preset("cooked_black_beans", particle_diameter_scale=0.75)
    gid0 = mujoco.mj_name2id(scaled_model, mujoco.mjtObj.mjOBJ_GEOM, "bean_g_000")
    bid0 = mujoco.mj_name2id(scaled_model, mujoco.mjtObj.mjOBJ_BODY, "bean_000")
    assert np.allclose(scaled_model.geom_size[gid0], expected_preset.semi_axes_m, rtol=1e-3)
    assert scaled_model.body_mass[bid0] == pytest.approx(expected_preset.mass_kg, rel=1e-3)


# ---------------------------------------------------------------------------
# 2. BeliefState Forbidden Fields, Pre-Scoop Cache & JSON NaN Serialization
# ---------------------------------------------------------------------------


def test_belief_forbidden_fields_and_json_nan() -> None:
    # Exact frozen dataclass field contract from experimentation_architecture.md §3.1
    assert dataclasses.is_dataclass(BeliefState)
    field_names = tuple(f.name for f in dataclasses.fields(BeliefState))
    assert field_names == EXPECTED_BELIEF_FIELDS

    # Zero forbidden physics, raw particle, or mid-lift on_spoon fields
    for name in field_names:
        lower = name.lower()
        for bad in FORBIDDEN_BELIEF_SUBSTRINGS:
            assert bad not in lower, f"Forbidden substring {bad!r} in BeliefState field {name!r}"

    # ObservationAdapter must be a Protocol; OracleBeliefAdapter instantiable
    assert getattr(ObservationAdapter, "_is_protocol", False) is True
    adapter = OracleBeliefAdapter()
    assert adapter is not None

    # Test to_json_dict() converting NaN -> None and passing strict json.dumps(allow_nan=False)
    hm = np.full((24, 24), 0.015, dtype=np.float32)
    mask = np.ones((24, 24), dtype=bool)
    hm[0, 0] = np.nan
    hm[12, 7] = np.nan
    mask[0, 0] = False
    mask[12, 7] = False

    belief = BeliefState(
        pan_heightmap_m=hm,
        pan_valid_mask=mask,
        pan_grid_bounds_m=(-0.068, 0.068, -0.425, -0.258),
        capture_arm_clear=True,
        pan_pose_m=(0.0, -0.34, 0.118, 0.0),
        bowl_pose_m=(0.0, -0.115, 0.094, 0.0),
        joint_q=(0.0, -0.35, -0.5, 0.0, -0.5, 0.0),
        joint_q_err=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        target_mass_g=50.0,
        tolerance_g=5.0,
        target_scoop_index=0,
        multi_scoop_k=1,
        bowl_mass_g=0.0,
        last_scoop_delta_g=None,
        stroke_index=0,
        elapsed_s=0.0,
        abort_cause=AbortCause.NONE,
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        belief.stroke_index = 99  # type: ignore[misc]

    payload = belief.to_json_dict()
    assert isinstance(payload, dict)
    assert payload["pan_heightmap_m"][0][0] is None
    assert payload["pan_heightmap_m"][12][7] is None
    assert payload["pan_heightmap_m"][1][1] == pytest.approx(0.015, abs=1e-5)
    assert payload["pan_valid_mask"][0][0] is False
    assert payload["pan_valid_mask"][1][1] is True
    assert payload["abort_cause"] == "NONE"

    # Must serialize cleanly with allow_nan=False (RFC 8259 strict JSON)
    serialized = json.dumps(payload, allow_nan=False)
    assert "NaN" not in serialized
    assert "Infinity" not in serialized

    # Verify OracleBeliefAdapter pre-scoop capture discipline via ScoopEnv:
    # capture_arm_clear=False must return the LAST CACHED clear-view heightmap,
    # never cheating with fresh mid-scoop oracle particle positions.
    small_spec = ScenarioSpec(
        scenario_id="belief_cache_unit",
        wave=1,
        food_preset="cooked_black_beans",
        n_particles=48,
        fill_profile="uniform",
        scrape_remaining=True,
    )
    env = ScoopEnv(adapter=OracleBeliefAdapter())
    b_clear_1 = env.reset(small_spec, seed=42)
    assert isinstance(b_clear_1, BeliefState)
    assert b_clear_1.capture_arm_clear is True
    assert b_clear_1.pan_heightmap_m.shape == (24, 24)
    assert b_clear_1.pan_heightmap_m.dtype == np.float32
    assert b_clear_1.pan_valid_mask.shape == (24, 24)
    assert b_clear_1.pan_valid_mask.dtype == np.bool_
    assert float(np.nanmax(b_clear_1.pan_heightmap_m)) > 0.0

    # Shift all particles upward in MuJoCo state to simulate mid-scoop disturbance
    model, data = _get_env_internal_model_data(env)
    for i in range(small_spec.n_particles):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"bean_j_{i:03d}")
        qadr = int(model.jnt_qposadr[jid])
        data.qpos[qadr + 2] += 0.035
    mujoco.mj_forward(model, data)

    # When arm is NOT clear, adapter must return the cached heightmap (identical to b_clear_1)
    b_occluded = env.get_belief_state(capture_arm_clear=False)
    assert b_occluded.capture_arm_clear is False
    assert np.array_equal(b_occluded.pan_heightmap_m, b_clear_1.pan_heightmap_m)

    # When arm IS clear again, adapter recomputes the updated heightmap
    b_clear_2 = env.get_belief_state(capture_arm_clear=True)
    assert b_clear_2.capture_arm_clear is True
    assert not np.array_equal(b_clear_2.pan_heightmap_m, b_clear_1.pan_heightmap_m)
    assert float(np.nanmax(b_clear_2.pan_heightmap_m)) > float(np.nanmax(b_clear_1.pan_heightmap_m))


# ---------------------------------------------------------------------------
# 3. 4-Point Automated Feasibility Gate & 6 Pinned Scenarios
# ---------------------------------------------------------------------------


def test_feasibility_gate() -> None:
    exp_cfg = yaml.safe_load(EXP_YAML.read_text(encoding="utf-8"))
    ke_max = float(exp_cfg["feasibility"]["KE_max"])

    # 3a. Reject intentionally unreachable scenario (full_pan deep/back corner)
    unreachable_spec = ScenarioSpec(
        scenario_id="bad_unreachable_full_pan",
        wave=1,
        food_preset="cooked_black_beans",
        n_particles=120,
        fill_profile="corner_back_left",
        pan_mode="full_pan",
        target_mass_g=30.0,
    )
    res_unreach = check_scenario_feasibility(unreachable_spec, seed=42, base_xml=GANTRY_XML)
    assert isinstance(res_unreach, FeasibilityResult)
    assert res_unreach.ok is False
    assert len(res_unreach.reasons) >= 1

    # 3b. Reject insufficient reachable mass (< 1.5 * target_mass_g) when scrape_remaining=False
    # 60 cooked black beans * 0.60 g = 36.0 g < 1.5 * 50.0 g = 75.0 g
    low_mass_spec = ScenarioSpec(
        scenario_id="bad_low_mass",
        wave=1,
        food_preset="cooked_black_beans",
        n_particles=60,
        fill_profile="uniform",
        pan_mode="partitioned_active_bed",
        scrape_remaining=False,
        target_mass_g=50.0,
    )
    res_low_mass = check_scenario_feasibility(low_mass_spec, seed=42, base_xml=GANTRY_XML)
    assert res_low_mass.ok is False
    assert len(res_low_mass.reasons) >= 1

    # 3c. Same low-mass scenario MUST pass when scrape_remaining=True (mass check exempted)
    scrape_spec = dataclasses.replace(
        low_mass_spec,
        scenario_id="ok_scrape_remaining",
        scrape_remaining=True,
    )
    res_scrape = check_scenario_feasibility(scrape_spec, seed=42, base_xml=GANTRY_XML)
    assert res_scrape.ok is True, f"Expected scrape_remaining=True to pass, got {res_scrape.reasons}"
    assert len(res_scrape.reasons) == 0

    # 3d. Reject calibrated parameter bound violations (unknown preset or scale outside [0.5, 2.0])
    bad_preset_spec = ScenarioSpec(
        scenario_id="bad_preset",
        wave=1,
        food_preset="nonexistent_food_xyz",
        n_particles=150,
    )
    res_bad_preset = check_scenario_feasibility(bad_preset_spec, seed=42, base_xml=GANTRY_XML)
    assert res_bad_preset.ok is False
    assert len(res_bad_preset.reasons) >= 1

    for bad_scale in (0.25, 2.5):
        bad_scale_spec = ScenarioSpec(
            scenario_id=f"bad_scale_{bad_scale}",
            wave=1,
            food_preset="cooked_black_beans",
            particle_diameter_scale=bad_scale,
            n_particles=150,
        )
        res_bad_scale = check_scenario_feasibility(bad_scale_spec, seed=42, base_xml=GANTRY_XML)
        assert res_bad_scale.ok is False, f"Expected scale={bad_scale} to be rejected"
        assert len(res_bad_scale.reasons) >= 1

    # 3e. Validate all 6 stratified pinned YAMLs exist, match contracts, and pass feasibility
    assert PINNED_DIR.is_dir(), f"Missing pinned scenarios directory: {PINNED_DIR}"
    for fname, exp_food, exp_fill, exp_n, exp_scrape in PINNED_SCENARIO_EXPECTATIONS:
        ypath = PINNED_DIR / fname
        assert ypath.is_file(), f"Missing pinned scenario YAML: {ypath}"
        spec = load_scenario(ypath)
        assert spec.food_preset == exp_food, f"{fname}: expected {exp_food}, got {spec.food_preset}"
        assert spec.fill_profile == exp_fill, f"{fname}: expected {exp_fill}, got {spec.fill_profile}"
        assert spec.scrape_remaining is exp_scrape, f"{fname}: scrape_remaining mismatch"
        if exp_n is not None:
            assert spec.n_particles == exp_n, f"{fname}: expected n_particles={exp_n}, got {spec.n_particles}"

        res = check_scenario_feasibility(spec, seed=42, base_xml=GANTRY_XML)
        assert res.ok is True, f"Pinned scenario {fname} failed feasibility: {res.reasons}"
        assert len(res.reasons) == 0
        assert math.isfinite(res.settled_ke) and res.settled_ke < ke_max
        assert res.reachable_mass_g > 0.0
        assert len(res.centroid_xyz) == 3 and all(math.isfinite(c) for c in res.centroid_xyz)


# ---------------------------------------------------------------------------
# 4. ScoopEnv Reset Snapshot Cache (< 50 ms) & Snapshot/Restore Roundtrip
# ---------------------------------------------------------------------------


def test_scoop_env_reset_cache_and_snapshot_roundtrip() -> None:
    # Phase 1 ScoopEnv must be a plain Python class (NOT inheriting from gymnasium.Env)
    base_names = {cls.__name__ for cls in ScoopEnv.__mro__}
    assert "Env" not in base_names, "Phase 1 ScoopEnv must not inherit from gymnasium.Env"

    spec = ScenarioSpec(
        scenario_id="cache_and_snapshot_sticky",
        wave=1,
        food_preset="sticky_black_beans",
        n_particles=80,
        fill_profile="mound",
        scrape_remaining=True,
    )

    env = ScoopEnv()

    # Cold reset (settles physics and populates pre-settled snapshot cache)
    b1 = env.reset(spec, seed=42)
    assert isinstance(b1, BeliefState)
    assert b1.stroke_index == 0
    assert b1.elapsed_s == 0.0
    assert b1.abort_cause == AbortCause.NONE

    # Capture settled DEM bond state immediately after cold reset, then clear bonds
    # so the warm cache hit must genuinely restore bond_state without calling cohesion.apply()
    cohesion_cold = _get_env_cohesion(env)
    bonds_cold = cohesion_cold.get_bond_state().copy()
    assert bonds_cold.shape[0] > 0, "Expected active DEM bonds on settled sticky_black_beans"
    cohesion_cold.reset()
    assert cohesion_cold.get_bond_state().shape[0] == 0

    # Warm reset (cache hit must be < 50 ms and restore heightmap, joint_q, and bond_state)
    t0 = time.perf_counter()
    b2 = env.reset(spec, seed=42)
    cache_hit_ms = (time.perf_counter() - t0) * 1000.0
    assert cache_hit_ms < 50.0, f"Snapshot cache hit took {cache_hit_ms:.1f} ms (expected < 50 ms)"
    assert np.array_equal(b1.pan_heightmap_m, b2.pan_heightmap_m)
    assert b1.joint_q == b2.joint_q

    cohesion = _get_env_cohesion(env)
    assert np.array_equal(cohesion.get_bond_state(), bonds_cold), (
        "Warm reset() snapshot cache did not restore cohesion.get_bond_state()"
    )

    # Verify get_ground_truth_metrics() is on ScoopEnv and NOT on BeliefState
    assert not hasattr(b2, "get_ground_truth_metrics")
    gt = env.get_ground_truth_metrics()
    assert isinstance(gt, dict) and len(gt) > 0
    for k, v in gt.items():
        if isinstance(v, (int, float)):
            assert math.isfinite(v), f"Non-finite ground-truth metric {k}={v}"

    # Snapshot -> step forward -> verify state changed -> restore -> verify bit-exact match
    model, data = _get_env_internal_model_data(env)

    qpos_before = data.qpos.copy()
    qvel_before = data.qvel.copy()
    ctrl_before = data.ctrl.copy()
    time_before = float(data.time)
    bonds_before = cohesion.get_bond_state().copy()
    assert bonds_before.shape[0] > 0, "Expected active DEM bonds before snapshot()"

    snap = env.snapshot()

    # Advance physics for 40 substeps with mutated ctrl to change qpos, qvel, ctrl, time, and bonds
    mutated_ctrl = ctrl_before + 0.05
    for _ in range(40):
        data.ctrl[:] = mutated_ctrl
        cohesion.apply(data)
        mujoco.mj_step(model, data)
    qpos_after_run1 = data.qpos.copy()
    bonds_after_run1 = cohesion.get_bond_state().copy()
    assert not np.array_equal(qpos_before, qpos_after_run1)
    assert not np.array_equal(data.ctrl, ctrl_before)
    assert float(data.time) != time_before

    # Restore snapshot and verify bit-exact qpos, qvel, ctrl, time, and DEM bond_state
    env.restore(snap)
    assert np.array_equal(data.qpos, qpos_before)
    assert np.array_equal(data.qvel, qvel_before)
    assert np.array_equal(data.ctrl, ctrl_before)
    assert float(data.time) == time_before
    assert np.array_equal(cohesion.get_bond_state(), bonds_before)

    # Continuing 40 substeps from restored snapshot must match run1 bit-for-bit
    for _ in range(40):
        data.ctrl[:] = mutated_ctrl
        cohesion.apply(data)
        mujoco.mj_step(model, data)
    assert np.array_equal(data.qpos, qpos_after_run1)
    assert np.array_equal(cohesion.get_bond_state(), bonds_after_run1)


# ---------------------------------------------------------------------------
# 5. End-to-End Scoop Stroke + Shake Retry on Pinned Scenario 02
# ---------------------------------------------------------------------------


def test_scoop_env_execute_stroke_and_shake() -> None:
    spec = load_scenario(PINNED_DIR / "02_cooked_beans_uniform.yaml")
    env = ScoopEnv()
    b0 = env.reset(spec, seed=42)
    assert b0.stroke_index == 0
    assert b0.elapsed_s == 0.0
    assert b0.bowl_mass_g == pytest.approx(0.0, abs=1e-6)
    assert b0.abort_cause == AbortCause.NONE

    stroke_res = env.execute_scoop_stroke(
        entry_x=0.0,
        entry_y=-0.38,
        entry_z=0.130,
        approach_pitch=-0.20,
        drag_len=0.07,
        lift_pitch_rate=0.50,
        drop_x=0.0,
        drop_y=-0.115,
        drop_z=0.195,
        pour_angle=0.80,
        shake_amp=0.10,
        shake_hz=3.0,
    )
    assert isinstance(stroke_res, StrokeResult)
    b1 = stroke_res.belief
    assert isinstance(b1, BeliefState)
    assert b1.stroke_index == 1
    assert b1.elapsed_s > 0.0
    assert b1.bowl_mass_g is not None and b1.bowl_mass_g >= 0.0
    assert b1.last_scoop_delta_g is not None and math.isfinite(b1.last_scoop_delta_g)
    assert isinstance(b1.abort_cause, AbortCause)
    assert len(b1.joint_q) == 6 and all(math.isfinite(x) for x in b1.joint_q)
    assert len(b1.joint_q_err) == 6 and all(math.isfinite(x) for x in b1.joint_q_err)
    assert np.all(np.isfinite(b1.pan_heightmap_m))

    # Zero NaN / particle explosion after stroke
    _, data = _get_env_internal_model_data(env)
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert float(np.max(np.abs(data.qvel))) < 10.0

    # Execute sticky-release shake retry over bowl
    shake_res = env.execute_shake_retry(
        shake_amp_rad=0.15,
        shake_hz=4.0,
        n_cycles=2,
    )
    assert isinstance(shake_res, StrokeResult)
    b2 = shake_res.belief
    assert isinstance(b2, BeliefState)
    assert b2.elapsed_s > b1.elapsed_s
    assert b2.bowl_mass_g is not None and b2.bowl_mass_g >= 0.0
    assert isinstance(b2.abort_cause, AbortCause)
    assert len(b2.joint_q) == 6 and all(math.isfinite(x) for x in b2.joint_q)
    assert len(b2.joint_q_err) == 6 and all(math.isfinite(x) for x in b2.joint_q_err)
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert float(np.max(np.abs(data.qvel))) < 10.0


def test_scoop_env_telemetry_timeout_snapshot_and_sensor_invalid() -> None:
    """Verify Phase 1 telemetry keys, snapshot preservation, T_max timeout, and SENSOR_INVALID."""
    spec = ScenarioSpec(
        scenario_id="telemetry_and_timeout_unit",
        wave=1,
        food_preset="dry_beans",
        n_particles=48,
        fill_profile="uniform",
        scrape_remaining=True,
        multi_scoop_k=1,
    )
    env = ScoopEnv()
    env.reset(spec, seed=42)

    gt0 = env.get_ground_truth_metrics()
    for key in (
        "peak_non_scrape_impulse_ns",
        "mechanical_work_j",
        "abort_cause",
        "max_penetration_m",
        "min_rim_clearance_m",
        "solver_converged",
    ):
        assert key in gt0, f"Missing ground-truth metric key: {key}"
    assert gt0["mechanical_work_j"] == pytest.approx(0.0)
    assert gt0["abort_cause"] == AbortCause.NONE.value
    assert gt0["solver_converged"] is True

    # Run a short stroke and check telemetry accumulation + snapshot/restore preservation
    res = env.execute_scoop_stroke(
        entry_x=0.0,
        entry_y=-0.37,
        entry_z=0.130,
        approach_pitch=-0.20,
        drag_len=0.05,
        lift_pitch_rate=0.40,
        drop_x=0.0,
        drop_y=-0.115,
        drop_z=0.195,
        pour_angle=0.70,
    )
    assert res.mechanical_work_j > 0.0
    gt1 = env.get_ground_truth_metrics()
    assert gt1["mechanical_work_j"] == pytest.approx(res.mechanical_work_j, rel=1e-6)
    assert gt1["max_penetration_m"] >= 0.0
    assert gt1["min_rim_clearance_m"] >= 0.0
    assert gt1["solver_converged"] is True

    snap = env.snapshot()
    env._total_mechanical_work_j = 999.0
    env._max_penetration_m = 0.999
    env._solver_converged = False
    env.restore(snap)
    gt_restored = env.get_ground_truth_metrics()
    assert gt_restored["mechanical_work_j"] == pytest.approx(gt1["mechanical_work_j"])
    assert gt_restored["max_penetration_m"] == pytest.approx(gt1["max_penetration_m"])
    assert gt_restored["solver_converged"] is True

    # Enforce runtime T_max timeout (T_max_single_s = 25.0)
    env._elapsed_s = 24.95
    timeout_res = env.execute_scoop_stroke(
        entry_x=0.0,
        entry_y=-0.37,
        entry_z=0.130,
        approach_pitch=-0.20,
        drag_len=0.05,
        lift_pitch_rate=0.40,
        drop_x=0.0,
        drop_y=-0.115,
        drop_z=0.195,
        pour_angle=0.70,
    )
    assert timeout_res.abort_cause == AbortCause.TIMEOUT
    assert timeout_res.belief.abort_cause == AbortCause.TIMEOUT
    assert env.get_ground_truth_metrics()["abort_cause"] == AbortCause.TIMEOUT.value

    # All-invalid pan_valid_mask surfaces AbortCause.SENSOR_INVALID
    class _BlackoutAdapter(OracleBeliefAdapter):
        def _compute_heightmap(self, data, pan_grid_bounds_m, pan_floor_z_m, particle_body_ids, particle_radius_m):
            hm = np.full(self._grid_shape, np.nan, dtype=np.float32)
            mask = np.zeros(self._grid_shape, dtype=np.bool_)
            return hm, mask

    env_blackout = ScoopEnv(adapter=_BlackoutAdapter())
    b_invalid = env_blackout.reset(spec, seed=42)
    assert not np.any(b_invalid.pan_valid_mask)
    assert b_invalid.abort_cause == AbortCause.SENSOR_INVALID
