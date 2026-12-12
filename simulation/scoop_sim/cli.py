"""CLI entry point for the Gantry Scoop Robot Simulator."""

from __future__ import annotations

import argparse
import json
import os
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

    p_render = sub.add_parser("render", help="Render contact sheet and/or MP4 video from trace.json or archive.npz")
    p_render.add_argument("--trace", type=Path, default=None, help="Path to Level 1 trace.json to replay")
    p_render.add_argument("--archive", type=Path, default=None, help="Path to Level 2 archive.npz to render directly")
    p_render.add_argument("--out", type=Path, default=Path("runs/render"), help="Output directory for rendered assets")
    p_render.add_argument("--video", action="store_true", help="Also render side-by-side MP4 video")

    p_mcp = sub.add_parser("mcp", help="Launch 1:1 stdio MCP server over ScoopToolkit for a scenario")
    p_mcp.add_argument("--scenario", type=Path, required=True, help="Path to ScenarioSpec YAML")
    p_mcp.add_argument("--seed", type=int, default=42, help="Physics RNG seed")

    p_suite = sub.add_parser("run-suite", help="Run PolicyHarness over a scenario YAML or directory of scenarios")
    p_suite.add_argument("--suite", type=Path, required=True, help="Scenario YAML file or directory of scenario YAMLs")
    p_suite.add_argument("--seed", type=int, default=42, help="Physics RNG seed")
    p_suite.add_argument("--out", type=Path, default=Path("runs/suite"), help="Output directory for traces & summaries")
    p_suite.add_argument("--archive", action="store_true", help="Save Level 2 archive.npz + 10-tile contact_sheet.png")

    p_eval = sub.add_parser("eval", help="Run CRN evaluation (and optional Champion-vs-Challenger worktree comparison)")
    p_eval.add_argument("--suite", type=Path, required=True, help="Scenario YAML file or directory of scenario YAMLs")
    p_eval.add_argument("--seeds", type=str, default="101,202,303", help="Comma-separated CRN physics seeds")
    p_eval.add_argument("--champion-ref", type=str, default=None, help="Git ref for Champion baseline (isolated worktree)")
    p_eval.add_argument("--challenger-ref", type=str, default="HEAD", help="Git ref for Challenger (or 'working-tree')")
    p_eval.add_argument("--out", type=Path, default=Path("runs/eval"), help="Output directory for eval summaries & traces")
    p_eval.add_argument(
        "--branch-type",
        type=str,
        default="exploit",
        choices=["exploit", "refactor", "explore"],
        help="Branch type for promotion gate",
    )
    p_eval.add_argument("--archive", action="store_true", help="Save Level 2 archive.npz + 10-tile contact_sheet.png")

    args = parser.parse_args()
    if args.cmd != "viewer":
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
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
    elif args.cmd == "render":
        from scoop_sim.tracing import (
            render_contact_sheet_from_archive,
            render_video_from_archive,
            replay_trace,
        )

        if args.archive is None and args.trace is None:
            parser.error("render requires either --trace or --archive")

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.archive is not None:
            archive_path = Path(args.archive)
            render_contact_sheet_from_archive(archive_path, out_dir / "contact_sheet.png")
        else:
            replay_trace(args.trace, out_dir=out_dir, save_archival=True)
            archive_path = out_dir / "archive.npz"

        if args.video:
            render_video_from_archive(archive_path, out_dir / "video.mp4")
    elif args.cmd == "mcp":
        from scoop_sim.tools import run_mcp_stdio_server

        run_mcp_stdio_server(args.scenario, seed=args.seed)
    elif args.cmd == "run-suite":
        from scoop_sim.scenarios import load_scenario
        from scoop_sim.tools import PolicyHarness

        suite_path = Path(args.suite)
        if suite_path.is_file():
            yaml_files = [suite_path]
        elif suite_path.is_dir():
            yaml_files = sorted(suite_path.glob("*.yaml"))
        else:
            parser.error(f"Suite path does not exist: {suite_path}")

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        harness = PolicyHarness(budget_path=out_dir / "budget.json", allow_scratch=False)
        results: list[dict[str, object]] = []
        for yf in yaml_files:
            spec = load_scenario(yf)
            res = harness.run_episode(
                spec,
                seed=args.seed,
                out_dir=out_dir / spec.scenario_id,
                save_archival=bool(args.archive),
            )
            results.append(
                {
                    "scenario_id": res.scenario_id,
                    "seed": res.seed,
                    "llm_calls_per_scoop": res.llm_calls_per_scoop,
                    "halted": res.halted,
                    "metrics": res.metrics,
                }
            )
        (out_dir / "suite_summary.json").write_text(
            json.dumps(results, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    elif args.cmd == "eval":
        import dataclasses
        import subprocess

        from scoop_sim.eval import (
            compute_contrastive_diffs,
            compute_reanchor_hash,
            decide_promotion,
            run_ref_in_worktree,
            run_suite_crn,
        )
        from scoop_sim.scenarios import SIM_ROOT

        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if not seeds:
            parser.error("--seeds must contain at least one integer seed")

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            repo_root = Path(
                subprocess.check_output(
                    ["git", "rev-parse", "--show-toplevel"],
                    cwd=SIM_ROOT,
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
        except Exception:
            repo_root = SIM_ROOT.parent

        if args.challenger_ref == "working-tree":
            challenger_evals = run_suite_crn(
                args.suite,
                seeds,
                out_dir=out_dir / "challenger",
                save_archival=bool(args.archive),
            )
        else:
            challenger_evals = run_ref_in_worktree(
                repo_root,
                args.challenger_ref,
                args.suite,
                seeds,
                out_dir / "challenger",
                save_archival=bool(args.archive),
            )

        summary: dict[str, object] = {
            "reanchor_hash": compute_reanchor_hash(repo_root),
            "seeds": seeds,
            "challenger_ref": args.challenger_ref,
            "challenger": [ev.to_dict() for ev in challenger_evals],
        }
        if challenger_evals:
            summary["contrastive_diffs"] = compute_contrastive_diffs(challenger_evals)

        if args.champion_ref is not None:
            champion_evals = run_ref_in_worktree(
                repo_root,
                args.champion_ref,
                args.suite,
                seeds,
                out_dir / "champion",
                save_archival=bool(args.archive),
            )
            decision = decide_promotion(
                champion_evals,
                challenger_evals,
                branch_type=args.branch_type,
            )
            summary["champion_ref"] = args.champion_ref
            summary["champion"] = [ev.to_dict() for ev in champion_evals]
            summary["decision"] = dataclasses.asdict(decision)

        (out_dir / "eval_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
