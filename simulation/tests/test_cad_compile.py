"""Phase 0 sanity tests: CAD-to-MJCF compilation and kinematic reachability."""

from pathlib import Path

import mujoco
import numpy as np


def test_compiled_mjcf_loads_and_reaches_containers() -> None:
    xml_path = Path("assets/gantry_scoop.xml")
    assert xml_path.exists(), "Run tools/sc_to_mjcf.py first"

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    assert model.nu == 6, f"Expected 6 active actuators, got {model.nu}"

    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip")
    assert tip_id >= 0

    # Sweep workspace to confirm spoon reaches pan bottom (z=98mm) and clears bowl rim (z=170mm)
    zs, ys = [], []
    for gy in np.linspace(-0.425, 0.345, 7):
        for sp in np.linspace(-1.2, 1.2, 11):
            for wp in np.linspace(-1.5, 1.5, 11):
                data.qpos[:] = 0.0
                data.qpos[1] = gy
                data.qpos[2] = sp
                data.qpos[4] = wp
                mujoco.mj_forward(model, data)
                p = data.site_xpos[tip_id]
                zs.append(p[2])
                ys.append(p[1])

    assert min(zs) <= 0.098, f"Spoon cannot reach pan floor (min z={min(zs):.3f}m)"
    assert max(zs) >= 0.250, f"Spoon cannot clear bowl rim (max z={max(zs):.3f}m)"
    assert min(ys) <= -0.512, f"Spoon cannot reach back of pan (min y={min(ys):.3f}m)"
    assert max(ys) >= -0.015, f"Spoon cannot reach front of bowl (max y={max(ys):.3f}m)"
