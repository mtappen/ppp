"""CLI entry point for the Gantry Scoop Robot Simulator."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="scoop-sim", description="Gantry Scoop Robot Simulator CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", aliases=["milestone1"], help="Run a scoop simulation and render clip + contact sheet")
    p_run.add_argument("--food", type=str, default="cooked_black_beans", help="Preset in configs/food_presets.yaml")
    p_run.add_argument("--out", type=Path, default=Path("runs/cooked_beans"))
    p_run.add_argument("--n-beans", type=int, default=360)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--cohesion", type=float, default=None, help="Override cohesion_jkr (J/m^2)")
    p_run.add_argument("--spoon-adhesion", type=float, default=None, help="Override spoon_adhesion (J/m^2)")
    p_run.add_argument("--break-dist", type=float, default=None, help="Override break_dist_mm")
    p_run.add_argument("--friction", type=float, default=None, help="Override friction_slide")
    p_run.add_argument("--roll-friction", type=float, default=None, help="Override friction_roll")
    p_run.add_argument("--damping", type=float, default=None, help="Override solref_damping")

    p_tune = sub.add_parser("tune", help="Launch local browser slider UI for live food parameter tuning")
    p_tune.add_argument("--port", type=int, default=8765)
    p_tune.add_argument("--n-beans", type=int, default=240)

    p_view = sub.add_parser("viewer", help="Launch native interactive MuJoCo 3D viewer with YAML hot-reload")
    p_view.add_argument("--food", type=str, default="cooked_black_beans")
    p_view.add_argument("--n-beans", type=int, default=240)
    p_view.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd in ("run", "milestone1"):
        from scoop_sim.milestone1_scoop import run_milestone1

        overrides = {
            "cohesion_jkr": args.cohesion,
            "spoon_adhesion": args.spoon_adhesion,
            "break_dist_mm": args.break_dist,
            "friction_slide": args.friction,
            "friction_roll": args.roll_friction,
            "solref_damping": args.damping,
        }
        run_milestone1(args.out, n_beans=args.n_beans, seed=args.seed, food_preset=args.food, overrides=overrides)
    elif args.cmd == "tune":
        from scoop_sim.tuner import run_web_tuner

        run_web_tuner(port=args.port, n_beans=args.n_beans)
    elif args.cmd == "viewer":
        from scoop_sim.tuner import run_live_viewer

        run_live_viewer(food_preset=args.food, n_beans=args.n_beans, seed=args.seed)


if __name__ == "__main__":
    main()
