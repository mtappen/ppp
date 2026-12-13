"""Reusable diagnostic to measure actual single-scoop mass delivery in MuJoCo.

Usage:
    uv --directory simulation run --no-sync python tools/diag_scoop_capacity.py scenarios/pinned/02_cooked_beans_uniform.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

from scoop_sim.env import ScoopEnv
from scoop_sim.scenarios import load_scenario


def main() -> int:
    sc_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("scenarios/pinned/02_cooked_beans_uniform.yaml")
    spec = load_scenario(sc_path)
    env = ScoopEnv()
    env.reset(spec, seed=42)

    # Probe 3 scoop depths/curls to measure physical single-scoop capacity
    trials = [
        (
            "tapered_scoop_clean",
            [
                {"x": 0.0, "y": -0.31, "z": 0.20, "pitch": -0.60, "roll": 0.0, "duration_s": 0.4},
                {"x": 0.0, "y": -0.31, "z": 0.142, "pitch": -0.60, "roll": 0.0, "duration_s": 0.4},
                {"x": 0.0, "y": -0.382, "z": 0.136, "pitch": -0.48, "roll": 0.0, "duration_s": 0.7},
                {"x": 0.0, "y": -0.390, "z": 0.160, "pitch": -0.15, "roll": 0.0, "duration_s": 0.4},
                {"x": 0.0, "y": -0.385, "z": 0.190, "pitch": 0.05, "roll": 0.0, "duration_s": 0.45},
                {"x": 0.0, "y": -0.36, "z": 0.215, "pitch": 0.05, "roll": 0.0, "duration_s": 0.45},
                {"x": 0.0, "y": -0.115, "z": 0.215, "pitch": 0.0, "roll": 0.0, "duration_s": 0.7},
                {"x": 0.0, "y": -0.115, "z": 0.215, "pitch": -0.80, "roll": 2.0, "duration_s": 0.7},
                {"x": 0.0, "y": -0.115, "z": 0.215, "pitch": -0.80, "roll": 2.0, "duration_s": 0.4},
                {"x": 0.0, "y": -0.115, "z": 0.215, "pitch": 0.0, "roll": 0.0, "duration_s": 0.5},
            ],
        ),
    ]

    for name, wps in trials:
        env.reset(spec, seed=42)
        sr = env.execute_waypoints(wps, return_clear=True)
        m = env.get_ground_truth_metrics()
        print(
            f"{name}: abort={sr.abort_cause.value} reflex={sr.reflex_triggered} "
            f"ik_ok={sr.telemetry.get('ik_converged')} ik_cond={sr.peak_ik_cond:.1f} "
            f"peak_f={sr.peak_contact_force_n:.1f}N imp={sr.peak_non_scrape_impulse_ns:.2f}N*s "
            f"pair={sr.telemetry.get('peak_contact_pair')} "
            f"in_bowl={m['in_bowl_g']:.1f}g on_spoon={m['on_spoon_g']:.1f}g spill={m['total_spilled_g']:.1f}g"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
