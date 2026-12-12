"""M0.1 unit tests: experimentation configs, objective prompt, and cohesive DEM snapshot/scaling."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
import yaml

from scoop_sim.cohesion import CohesiveDEMKernel, FoodPreset, load_food_preset

SIM_ROOT = Path(__file__).resolve().parent.parent


def _flatten_yaml_leaves(obj: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested YAML mappings to leaf key -> value, rejecting duplicate leaf keys."""
    leaves: dict[str, Any] = {}

    def _walk(node: dict[str, Any]) -> None:
        for k, v in node.items():
            if isinstance(v, dict):
                _walk(v)
            else:
                assert k not in leaves, f"Duplicate leaf key {k!r} in experimentation.yaml"
                leaves[k] = v

    _walk(obj)
    return leaves


def _build_mini_cohesive_xml(preset: FoodPreset, n_particles: int = 12) -> str:
    """Build a fast, self-contained in-memory MuJoCo XML scene.

    Contains a pan floor with retaining walls, a spoon geom (`spoon_cup_0`), and
    `n_particles` cohesive `bean_g_XX` ellipsoid particles. Disables solver
    warmstart so restoring (qpos, qvel, time, bond_state) is bit-exact.
    """
    a, b, c = preset.semi_axes_m
    mass = preset.mass_kg
    # Place 12 particles in a compact 3x2x2 cluster directly above the pan floor & spoon_cup_0
    # so both particle-particle and particle-spoon contacts/bonds form within ~40-80 steps.
    dx = 2.05 * a
    dy = 2.05 * b
    dz = 2.10 * c
    bodies: list[str] = []
    idx = 0
    for iz in range(2):
        for iy in range(2):
            for ix in range(3):
                if idx >= n_particles:
                    break
                x = (ix - 1.0) * dx
                y = (iy - 0.5) * dy
                z = 0.010 + c + iz * dz
                bodies.append(
                    f'    <body name="bean_{idx:02d}" pos="{x:.6f} {y:.6f} {z:.6f}">\n'
                    f'      <freejoint name="bean_j_{idx:02d}"/>\n'
                    f'      <geom name="bean_g_{idx:02d}" type="ellipsoid" '
                    f'size="{a:.6f} {b:.6f} {c:.6f}" mass="{mass:.6f}" '
                    f'friction="{preset.friction_slide} {preset.friction_roll} 0.001" '
                    f'solref="{preset.solref_timeconst} {preset.solref_damping}"/>\n'
                    f"    </body>"
                )
                idx += 1

    bodies_xml = "\n".join(bodies)
    return f"""<mujoco model="mini_cohesive_test">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast">
    <flag warmstart="disable"/>
  </option>
  <worldbody>
    <geom name="pan_floor" type="box" pos="0 0 0" size="0.06 0.06 0.005" rgba="0.7 0.7 0.7 1"/>
    <geom name="pan_wall_px" type="box" pos="0.055 0 0.02" size="0.005 0.06 0.02"/>
    <geom name="pan_wall_nx" type="box" pos="-0.055 0 0.02" size="0.005 0.06 0.02"/>
    <geom name="pan_wall_py" type="box" pos="0 0.055 0.02" size="0.06 0.005 0.02"/>
    <geom name="pan_wall_ny" type="box" pos="0 -0.055 0.02" size="0.06 0.005 0.02"/>
    <geom name="spoon_cup_0" type="box" pos="0 0 0.006" size="0.025 0.015 0.002" rgba="0.8 0.8 0.9 1"/>
{bodies_xml}
  </worldbody>
</mujoco>
"""


# ---------------------------------------------------------------------------
# 1. configs/experimentation.yaml
# ---------------------------------------------------------------------------


def test_experimentation_yaml_defaults_and_bounds() -> None:
    cfg_path = SIM_ROOT / "configs" / "experimentation.yaml"
    assert cfg_path.is_file(), f"Missing {cfg_path}"

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict) and raw, "experimentation.yaml must parse to a non-empty mapping"
    flat = _flatten_yaml_leaves(raw)

    expected_floats: dict[str, float] = {
        # Reflex thresholds
        "F_slam_max": 12.0,
        "F_slam_duration_s": 0.040,
        "F_floor_max": 35.0,
        "F_scrape_max": 4.0,
        "v_scrape_normal_max": 0.05,
        "e_max": 0.05,
        "stall_duration_s": 0.150,
        "forcerange_sat_ratio": 0.95,
        "ik_cond_max": 50.0,
        "z_clear_m": 0.185,
        # Class 0 thresholds
        "mass_conservation_err_max": 0.01,
        "max_particle_speed_mps": 10.0,
        "max_penetration_m": 0.005,
        "T_max_single_s": 25.0,
        "T_max_per_scoop_s": 20.0,
        # Class 1 thresholds
        "tolerance_g": 5.0,
        "S_max_g": 3.0,
        "C_max_ns": 2.5,
        # Feasibility thresholds
        "KE_max": 1e-4,
        "mass_sufficiency_ratio": 1.5,
        # CRN & promotion defaults
        "non_inferiority_eps": 0.05,
        "refactor_parity_tol": 0.02,
        # Budgets & escalation
        "min_shake_delta_g": 2.0,
    }

    expected_ints: dict[str, int] = {
        "max_reflex_count": 2,
        "max_scratch_skills": 5,
        "max_top_ups_per_scoop": 2,
        "max_shakes_per_stroke": 2,
        "max_quarantine_per_wave": 1,
        "calibration_wave_cadence": 3,
        "max_tokens_per_wave": 500000,
        "max_wall_clock_s_per_wave": 3600,
    }

    for key, expected in expected_floats.items():
        assert key in flat, f"Missing required float key {key!r} in experimentation.yaml"
        val = flat[key]
        assert isinstance(val, (int, float)) and not isinstance(val, bool), (
            f"{key!r} must be numeric, got {type(val).__name__}"
        )
        assert val > 0, f"{key!r} must be > 0, got {val}"
        assert val == pytest.approx(expected), f"{key!r}: expected {expected}, got {val}"

    for key, expected in expected_ints.items():
        assert key in flat, f"Missing required int key {key!r} in experimentation.yaml"
        val = flat[key]
        assert isinstance(val, int) and not isinstance(val, bool), (
            f"{key!r} must be int, got {type(val).__name__}"
        )
        assert val > 0, f"{key!r} must be > 0, got {val}"
        assert val == expected, f"{key!r}: expected {expected}, got {val}"

    assert "crn_seeds_k3" in flat, "Missing required key 'crn_seeds_k3'"
    assert "crn_seeds_k7" in flat, "Missing required key 'crn_seeds_k7'"
    seeds_k3 = flat["crn_seeds_k3"]
    seeds_k7 = flat["crn_seeds_k7"]
    assert seeds_k3 == [101, 202, 303]
    assert seeds_k7 == [101, 202, 303, 404, 505, 606, 707]
    assert all(isinstance(s, int) and not isinstance(s, bool) for s in seeds_k7)
    assert len(set(seeds_k7)) == 7
    assert seeds_k7[:3] == seeds_k3

    # Physical/logical relational invariants
    assert flat["F_scrape_max"] < flat["F_slam_max"]
    assert 0.0 < flat["forcerange_sat_ratio"] <= 1.0


# ---------------------------------------------------------------------------
# 2. configs/objective_prompt.md
# ---------------------------------------------------------------------------


def test_objective_prompt_md_exists_and_has_priority_order() -> None:
    prompt_path = SIM_ROOT / "configs" / "objective_prompt.md"
    assert prompt_path.is_file(), f"Missing {prompt_path}"

    text = prompt_path.read_text(encoding="utf-8")
    assert text.strip(), "objective_prompt.md must not be empty"
    lower = text.lower()

    # Exact Draft v1 core objective phrases from experimentation_requirements.md §6.1
    assert "scoop the target weight of food from the hotel pan and deposit it cleanly into the bowl" in lower
    assert "smooth, fluid, human-like motion" in lower
    assert "light, controlled pan-floor contact" in lower
    assert "unrecoverable hardware fault" in lower
    assert "halt safely" in lower

    # Trade-off priority order:
    # (1) Weight accuracy & minimal spillage -> (2) Smooth, safe, human-like motion -> (3) Cycle time / speed
    p1 = lower.find("weight accuracy")
    p2 = lower.find("smooth, safe, human-like motion")
    p3 = lower.find("cycle time / speed")
    assert p1 != -1, "Missing priority (1): weight accuracy & minimal spillage"
    assert p2 != -1, "Missing priority (2): smooth, safe, human-like motion"
    assert p3 != -1, "Missing priority (3): cycle time / speed"
    assert p1 < p2 < p3, f"Trade-off priority order must be (1) < (2) < (3), got positions {p1}, {p2}, {p3}"


# ---------------------------------------------------------------------------
# 3. load_food_preset() CWD independence & particle_diameter_scale
# ---------------------------------------------------------------------------


def test_load_food_preset_from_arbitrary_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir("/tmp")
    preset = load_food_preset("cooked_black_beans")
    assert preset.name == "cooked_black_beans"
    assert preset.mass_kg == pytest.approx(0.60e-3)
    assert preset.semi_axes_m == pytest.approx((6.2e-3, 4.6e-3, 3.8e-3))

    with pytest.raises(KeyError):
        load_food_preset("nonexistent_food_preset")


def test_load_food_preset_particle_diameter_scale() -> None:
    base = load_food_preset("sticky_black_beans", particle_diameter_scale=1.0)
    scale = 0.75
    scaled = load_food_preset("sticky_black_beans", particle_diameter_scale=scale)

    # semi_axes_m scaled by s, mass_kg scaled by s**3
    for a_scaled, a_base in zip(scaled.semi_axes_m, base.semi_axes_m, strict=True):
        assert a_scaled == pytest.approx(a_base * scale, rel=1e-9)
    assert scaled.mass_kg == pytest.approx(base.mass_kg * (scale**3), rel=1e-9)

    # Particle density rho_p = mass / volume is preserved
    def _volume(p: FoodPreset) -> float:
        a, b, c = p.semi_axes_m
        return (4.0 / 3.0) * math.pi * a * b * c

    rho_base = base.mass_kg / _volume(base)
    rho_scaled = scaled.mass_kg / _volume(scaled)
    assert rho_scaled == pytest.approx(rho_base, rel=1e-9)

    # Quadratic Bond-number scaling preserved (real_radius_m unchanged, R_sim scales by s -> scale^2)
    assert scaled.real_radius_m == pytest.approx(base.real_radius_m, rel=1e-9)
    assert scaled.sim_equiv_radius_m == pytest.approx(base.sim_equiv_radius_m * scale, rel=1e-9)
    assert scaled.coarse_grain_scale == pytest.approx(base.coarse_grain_scale * (scale**2), rel=1e-9)

    # Reject non-positive scales
    for bad_scale in (0.0, -0.5, -1.0):
        with pytest.raises(ValueError):
            load_food_preset("sticky_black_beans", particle_diameter_scale=bad_scale)


# ---------------------------------------------------------------------------
# 4. CohesiveDEMKernel.get_bond_state() / set_bond_state()
# ---------------------------------------------------------------------------


def test_bond_state_empty_sorting_and_validation() -> None:
    preset = load_food_preset("sticky_black_beans")
    model = mujoco.MjModel.from_xml_string(_build_mini_cohesive_xml(preset))
    kernel = CohesiveDEMKernel(model, preset)

    # Empty state: shape (0, 2), dtype int32
    empty = kernel.get_bond_state()
    assert isinstance(empty, np.ndarray)
    assert empty.shape == (0, 2)
    assert empty.dtype == np.int32

    # Unsorted / non-canonical pairs (including reversed gid1 > gid2) get
    # canonicalized to (min, max) and deterministically sorted on get_bond_state()
    unsorted = np.array([[12, 10], [7, 5], [5, 6], [8, 9]], dtype=np.int32)
    kernel.set_bond_state(unsorted)
    restored = kernel.get_bond_state()
    expected = np.array([[5, 6], [5, 7], [8, 9], [10, 12]], dtype=np.int32)
    assert restored.dtype == np.int32
    assert np.array_equal(restored, expected)

    # Empty array clears active_bonds
    kernel.set_bond_state(np.empty((0, 2), dtype=np.int32))
    cleared = kernel.get_bond_state()
    assert cleared.shape == (0, 2)
    assert cleared.dtype == np.int32

    # Invalid shapes raise ValueError
    for bad in (
        np.array([1, 2, 3], dtype=np.int32),
        np.zeros((2, 3), dtype=np.int32),
        np.zeros((1, 2, 2), dtype=np.int32),
    ):
        with pytest.raises(ValueError):
            kernel.set_bond_state(bad)


# ---------------------------------------------------------------------------
# 5. Determinism across PYTHONHASHSEED & Snapshot Roundtrip
# ---------------------------------------------------------------------------


def test_cohesion_determinism(tmp_path: Path) -> None:
    preset = load_food_preset("sticky_black_beans")
    xml_str = _build_mini_cohesive_xml(preset)
    xml_file = tmp_path / "scene.xml"
    xml_file.write_text(xml_str, encoding="utf-8")

    worker_code = """
import sys
from pathlib import Path
import mujoco
import numpy as np
from scoop_sim.cohesion import CohesiveDEMKernel, load_food_preset

xml_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])

preset = load_food_preset("sticky_black_beans")
model = mujoco.MjModel.from_xml_string(xml_path.read_text(encoding="utf-8"))
data = mujoco.MjData(model)
kernel = CohesiveDEMKernel(model, preset)

for _ in range(100):
    mujoco.mj_forward(model, data)
    kernel.apply(data)
    mujoco.mj_step(model, data)

np.savez(out_path, qpos=data.qpos, bonds=kernel.get_bond_state())
"""

    outputs: list[Path] = []
    for hash_seed in ("1", "999"):
        out_path = tmp_path / f"run_{hash_seed}.npz"
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = hash_seed
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["PYTHONPATH"] = str(SIM_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        res = subprocess.run(
            [sys.executable, "-c", worker_code, str(xml_file), str(out_path)],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Subprocess (PYTHONHASHSEED={hash_seed}) failed:\n{res.stderr}"
        outputs.append(out_path)

    run1 = np.load(outputs[0])
    run2 = np.load(outputs[1])

    assert run1["bonds"].dtype == np.int32
    assert run1["bonds"].ndim == 2 and run1["bonds"].shape[1] == 2
    assert run1["bonds"].shape[0] > 0, "Expected cohesive bonds to form during determinism rollout"
    assert np.array_equal(run1["qpos"], run2["qpos"]), "Final particle qpos differed across PYTHONHASHSEEDs"
    assert np.array_equal(run1["bonds"], run2["bonds"]), "Final bond_state differed across PYTHONHASHSEEDs"


def test_bond_snapshot_roundtrip() -> None:
    preset = load_food_preset("sticky_black_beans")
    model = mujoco.MjModel.from_xml_string(_build_mini_cohesive_xml(preset))
    data = mujoco.MjData(model)
    kernel = CohesiveDEMKernel(model, preset)

    # Step until cohesive bonds form
    for _ in range(80):
        mujoco.mj_forward(model, data)
        kernel.apply(data)
        mujoco.mj_step(model, data)

    # Induce upward separation on the upper layer (beans 6..11) so inter-layer
    # cohesive bonds enter the 1-bit hysteresis stretch zone (0 < dist < d_break)
    for idx in range(6, 12):
        data.qvel[6 * idx + 2] = 0.8
    for _ in range(4):
        mujoco.mj_forward(model, data)
        kernel.apply(data)
        mujoco.mj_step(model, data)

    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()
    saved_time = float(data.time)
    saved_bonds = kernel.get_bond_state().copy()
    assert saved_bonds.dtype == np.int32
    assert saved_bonds.shape[0] > 0, "Expected active bonds at snapshot point"

    # Confirm at least one active bond is currently in the hysteresis stretch zone (0 < dist < d_break)
    mujoco.mj_forward(model, data)
    saved_bond_set = {(int(r[0]), int(r[1])) for r in saved_bonds}
    stretched_bonds = [
        (int(data.contact[i].geom1), int(data.contact[i].geom2))
        for i in range(data.ncon)
        if 0.0 < float(data.contact[i].dist) < kernel.d_break
        and (
            min(int(data.contact[i].geom1), int(data.contact[i].geom2)),
            max(int(data.contact[i].geom1), int(data.contact[i].geom2)),
        )
        in saved_bond_set
    ]
    assert len(stretched_bonds) > 0, "Expected stretched bonds (0 < dist < d_break) at snapshot time"

    # Continue original rollout for 50 steps
    for _ in range(50):
        mujoco.mj_forward(model, data)
        kernel.apply(data)
        mujoco.mj_step(model, data)

    # Positive control: restore snapshot + set_bond_state() on fresh MjData + kernel -> bit-identical
    data_fresh = mujoco.MjData(model)
    kernel_fresh = CohesiveDEMKernel(model, preset)
    data_fresh.qpos[:] = saved_qpos
    data_fresh.qvel[:] = saved_qvel
    data_fresh.time = saved_time
    kernel_fresh.set_bond_state(saved_bonds)

    for _ in range(50):
        mujoco.mj_forward(model, data_fresh)
        kernel_fresh.apply(data_fresh)
        mujoco.mj_step(model, data_fresh)

    assert np.array_equal(data.qpos, data_fresh.qpos), "qpos diverged after bond snapshot restore"
    assert np.array_equal(data.qvel, data_fresh.qvel), "qvel diverged after bond snapshot restore"
    assert np.array_equal(kernel.get_bond_state(), kernel_fresh.get_bond_state()), (
        "bond_state diverged after bond snapshot restore"
    )

    # Negative control: restoring (qpos, qvel, time) WITHOUT set_bond_state() must diverge
    data_no_bonds = mujoco.MjData(model)
    kernel_no_bonds = CohesiveDEMKernel(model, preset)
    data_no_bonds.qpos[:] = saved_qpos
    data_no_bonds.qvel[:] = saved_qvel
    data_no_bonds.time = saved_time

    for _ in range(50):
        mujoco.mj_forward(model, data_no_bonds)
        kernel_no_bonds.apply(data_no_bonds)
        mujoco.mj_step(model, data_no_bonds)

    assert not np.array_equal(data.qpos, data_no_bonds.qpos), (
        "Negative control failed: omitting set_bond_state() did not diverge, so stretched bonds were not exercised"
    )
