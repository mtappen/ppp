"""Tests for Phase 1 scenario feasibility literature bounds and Phase 1->2 exit-check scenarios.

Covers drift items:
  - Calibrated parameter bounds check in check_scenario_feasibility() against
    LITERATURE_PHYSICS_BOUNDS (docs/food_physics_research.md & configs/food_presets.yaml).
  - Phase 1 -> 2 exit-check scenarios under scenarios/exit_check/ (multi_scoop_k=3,
    hidden_food_preset=True, varied particle_diameter_scale 0.75 vs 1.0).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import yaml

from scoop_sim.cohesion import DEFAULT_FOOD_PRESETS_PATH, load_food_preset
from scoop_sim.scenarios import (
    LITERATURE_PHYSICS_BOUNDS,
    FeasibilityResult,
    ScenarioSpec,
    check_scenario_feasibility,
    load_scenario,
)

SIM_ROOT = Path(__file__).resolve().parent.parent
GANTRY_XML = SIM_ROOT / "assets" / "gantry_scoop.xml"
EXIT_CHECK_DIR = SIM_ROOT / "scenarios" / "exit_check"


def test_all_existing_food_presets_pass_literature_bounds() -> None:
    """Every preset in configs/food_presets.yaml must lie within LITERATURE_PHYSICS_BOUNDS."""
    raw = yaml.safe_load(DEFAULT_FOOD_PRESETS_PATH.read_text(encoding="utf-8"))["presets"]
    assert len(raw) >= 4

    expected_keys = {
        "cohesion_jkr",
        "spoon_adhesion",
        "friction_slide",
        "friction_roll",
        "break_dist_m",
    }
    assert expected_keys.issubset(set(LITERATURE_PHYSICS_BOUNDS.keys()))

    for preset_name in raw:
        preset = load_food_preset(preset_name)
        for param_name, (lo, hi) in LITERATURE_PHYSICS_BOUNDS.items():
            val = float(getattr(preset, param_name))
            assert lo <= val <= hi, (
                f"Preset {preset_name!r} has {param_name}={val} outside [{lo}, {hi}]"
            )

        spec = ScenarioSpec(
            scenario_id=f"bounds_ok_{preset_name}",
            wave=1,
            food_preset=preset_name,
            n_particles=120,
            fill_profile="uniform",
            pan_mode="partitioned_active_bed",
            scrape_remaining=True,
            target_mass_g=20.0,
        )
        res = check_scenario_feasibility(spec, seed=42, base_xml=GANTRY_XML)
        assert isinstance(res, FeasibilityResult)
        assert res.ok is True, f"Preset {preset_name!r} failed feasibility: {res.reasons}"


@pytest.mark.parametrize(
    ("case_name", "yaml_field", "bad_value", "expected_param"),
    [
        ("negative_cohesion", "cohesion_jkr", -0.2, "cohesion_jkr"),
        ("huge_cohesion", "cohesion_jkr", 15.0, "cohesion_jkr"),
        ("negative_spoon_adhesion", "spoon_adhesion", -0.1, "spoon_adhesion"),
        ("huge_spoon_adhesion", "spoon_adhesion", 10.0, "spoon_adhesion"),
        ("low_friction_slide", "friction_slide", 0.05, "friction_slide"),
        ("extreme_friction_slide", "friction_slide", 3.5, "friction_slide"),
        ("low_friction_roll", "friction_roll", 0.001, "friction_roll"),
        ("extreme_friction_roll", "friction_roll", 1.5, "friction_roll"),
        ("negative_break_dist", "break_dist_mm", -1.0, "break_dist_m"),
        ("huge_break_dist", "break_dist_mm", 25.0, "break_dist_m"),
    ],
)
def test_out_of_bounds_synthetic_food_presets_rejected(
    tmp_path: Path,
    case_name: str,
    yaml_field: str,
    bad_value: float,
    expected_param: str,
) -> None:
    """Synthetic presets violating LITERATURE_PHYSICS_BOUNDS must fail feasibility."""
    raw = yaml.safe_load(DEFAULT_FOOD_PRESETS_PATH.read_text(encoding="utf-8"))
    modified = copy.deepcopy(raw)
    synthetic_name = f"synthetic_{case_name}"
    synthetic_cfg = copy.deepcopy(modified["presets"]["cooked_black_beans"])
    synthetic_cfg[yaml_field] = bad_value
    modified["presets"][synthetic_name] = synthetic_cfg

    custom_presets_path = tmp_path / f"food_presets_{case_name}.yaml"
    custom_presets_path.write_text(yaml.safe_dump(modified), encoding="utf-8")

    spec = ScenarioSpec(
        scenario_id=f"reject_{case_name}",
        wave=1,
        food_preset=synthetic_name,
        n_particles=120,
        fill_profile="uniform",
        pan_mode="partitioned_active_bed",
        scrape_remaining=True,
    )
    res = check_scenario_feasibility(
        spec,
        seed=42,
        base_xml=GANTRY_XML,
        food_presets_path=custom_presets_path,
    )
    assert res.ok is False, f"Expected {case_name} to be rejected by feasibility gate"
    assert any(expected_param in reason for reason in res.reasons), (
        f"Expected violation reason mentioning {expected_param!r}, got {res.reasons}"
    )


@pytest.mark.parametrize(
    ("filename", "expected_scale"),
    [
        ("p1_exit_k3_hidden_fine.yaml", 0.75),
        ("p1_exit_k3_hidden_nominal.yaml", 1.0),
    ],
)
def test_phase1_to_2_exit_check_scenarios(filename: str, expected_scale: float) -> None:
    """Exit-check YAMLs must load with K=3, hidden_food_preset=True, varied scale, and pass feasibility."""
    path = EXIT_CHECK_DIR / filename
    assert path.is_file(), f"Missing exit-check scenario YAML: {path}"

    spec = load_scenario(path)
    assert spec.multi_scoop_k == 3
    assert spec.hidden_food_preset is True
    assert spec.pan_mode == "partitioned_active_bed"
    assert spec.particle_diameter_scale == pytest.approx(expected_scale)

    res = check_scenario_feasibility(spec, seed=42, base_xml=GANTRY_XML)
    assert res.ok is True, f"Exit-check scenario {filename} failed feasibility: {res.reasons}"
    assert len(res.reasons) == 0
    assert math.isfinite(res.settled_ke)
    assert res.reachable_mass_g >= 1.5 * spec.target_mass_g
    assert len(res.centroid_xyz) == 3 and all(math.isfinite(c) for c in res.centroid_xyz)
