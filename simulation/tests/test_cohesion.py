"""Unit tests for CohesiveDEMKernel (margin/gap zero-explosion & hysteresis)."""

from pathlib import Path

import mujoco

from scoop_sim.cohesion import CohesiveDEMKernel, load_food_preset
from scoop_sim.milestone1_scoop import build_food_scene_xml


def test_cohesive_dem_no_explosion_and_bonds_form() -> None:
    preset = load_food_preset("cooked_black_beans")
    xml_out = Path("assets/_test_mini_beans.xml")
    try:
        build_food_scene_xml(Path("assets/gantry_scoop.xml"), xml_out, preset=preset, n_particles=120, seed=7)

        model = mujoco.MjModel.from_xml_path(str(xml_out))
        data = mujoco.MjData(model)
        kernel = CohesiveDEMKernel(model, preset)
        mujoco.mj_forward(model, data)

        max_bonds = 0
        for _ in range(120):
            nb = kernel.apply(data)
            max_bonds = max(max_bonds, nb)
            mujoco.mj_step(model, data)

        assert max_bonds > 10, f"Expected cohesive bonds to form, got max_bonds={max_bonds}"
        # Check linear velocities of freejoint particles (6 DOFs each: 3 linear, 3 angular)
        lin_vels = data.qvel[8:].reshape(-1, 6)[:, :3]
        assert abs(lin_vels).max() < 1.0, f"Particles exploded: max_lin_vel={abs(lin_vels).max():.3f} m/s"
    finally:
        xml_out.unlink(missing_ok=True)
