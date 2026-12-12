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
    p_eval.add_argument("--canary", action="store_true", help="Run fast K=1 canary screen on active + pinned suites")
    p_eval.add_argument(
        "--pinned-suite",
        type=Path,
        default=Path("scenarios/pinned"),
        help="Pinned suite path used with --canary",
    )

    p_promote = sub.add_parser(
        "promote",
        help="Run write-scope guard, compression gate, oscillation lock, budget check, and wave report",
    )
    p_promote.add_argument("--base-ref", type=str, default="champ-w0", help="Base Champion git ref")
    p_promote.add_argument("--head-ref", type=str, default="HEAD", help="Challenger git ref")
    p_promote.add_argument("--wave", type=int, default=1, help="Current wave number")
    p_promote.add_argument("--policy-root", type=Path, default=Path("policy"), help="Path to policy/ root")
    p_promote.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Path to runs/ directory")
    p_promote.add_argument("--out", type=Path, default=Path("runs/promote"), help="Output directory for report")
    p_promote.add_argument("--repo-root", type=Path, default=None, help="Optional git repository root override")
    p_promote.add_argument(
        "--eval-json",
        type=Path,
        default=None,
        help="Optional path to active eval_results.json or eval_summary.json",
    )
    p_promote.add_argument(
        "--pinned-eval-json",
        type=Path,
        default=None,
        help="Optional path to pinned eval_results.json or eval_summary.json",
    )
    p_promote.add_argument(
        "--holdout-eval-json",
        type=Path,
        default=None,
        help="Optional path to holdout eval_results.json or eval_summary.json",
    )
    p_promote.add_argument(
        "--next-wave-plan",
        type=str,
        default="",
        help="Optional next-wave plan text appended to wave_report.md",
    )

    p_quorum = sub.add_parser(
        "quorum",
        help="Aggregate recurring failure signatures into 1-2 Sprint Bottlenecks + contrastive diffs",
    )
    p_quorum.add_argument(
        "--eval-json",
        type=Path,
        required=True,
        help="Path to eval_results.json or eval_summary.json",
    )
    p_quorum.add_argument("--out", type=Path, default=None, help="Optional output path for quorum JSON")

    p_rewind = sub.add_parser(
        "rewind-probe",
        help="Replay trace.json to t_rewind, snapshot DEM bond_state, and run local perturbation grid",
    )
    p_rewind.add_argument("--trace", type=Path, required=True, help="Path to Level 1 trace.json")
    p_rewind.add_argument("--t-offset", type=float, default=0.5, help="Seconds before peak event to rewind")
    p_rewind.add_argument("--out", type=Path, default=None, help="Optional output path for probe JSON")

    p_feedback = sub.add_parser(
        "feedback",
        help="Route typed human feedback (hint, anchor, scenario_defect, global_principle)",
    )
    p_feedback.add_argument(
        "--type",
        dest="feedback_type",
        type=str,
        required=True,
        choices=["hint", "anchor", "scenario_defect", "global_principle"],
        help="Typed human feedback category",
    )
    p_feedback.add_argument("--text", type=str, required=True, help="Human feedback text")
    p_feedback.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Path to runs/ directory")
    p_feedback.add_argument("--trace-id", type=str, default=None, help="Trace ID (for anchor feedback)")
    p_feedback.add_argument("--label", type=int, default=None, help="1-5 anchor rating (for anchor feedback)")
    p_feedback.add_argument("--regime", type=str, default="unknown", help="Food/regime tag (for anchor feedback)")
    p_feedback.add_argument("--wave", type=int, default=None, help="Optional wave number")

    p_triage = sub.add_parser(
        "triage",
        help="Human triage for provisionally quarantined scenarios (scenario_defect or keep)",
    )
    p_triage.add_argument(
        "--quarantine-dir",
        type=Path,
        default=Path("scenarios/quarantine"),
        help="Path to scenarios/quarantine/ directory",
    )
    p_triage.add_argument("--scenario-id", type=str, required=True, help="Quarantined scenario_id to triage")
    p_triage.add_argument(
        "--verdict",
        type=str,
        required=True,
        choices=["scenario_defect", "keep"],
        help="Human triage verdict",
    )
    p_triage.add_argument(
        "--restore-dir",
        type=Path,
        default=Path("scenarios/active"),
        help="Destination directory when verdict is 'keep'",
    )

    p_sess = sub.add_parser("session", help="Stateful step-by-step episode session for a live agentic policy")
    sess_sub = p_sess.add_subparsers(dest="session_cmd", required=True)
    p_s_start = sess_sub.add_parser("start", help="Start a new episode session")
    p_s_start.add_argument("--scenario", type=Path, required=True)
    p_s_start.add_argument("--seed", type=int, default=42)
    p_s_start.add_argument("--session-dir", type=Path, required=True)
    p_s_step = sess_sub.add_parser("step", help="Submit one macro tool command to an active session")
    p_s_step.add_argument("--session-dir", type=Path, required=True)
    p_s_step.add_argument("--tool", type=str, required=True)
    p_s_step.add_argument("--args", type=str, default="{}", help="JSON object of tool arguments")
    p_s_fin = sess_sub.add_parser("finish", help="Finalize session and render trace/archive/contact sheet")
    p_s_fin.add_argument("--session-dir", type=Path, required=True)
    p_s_fin.add_argument("--no-archive", action="store_true")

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
            needs_reanchor,
            run_ref_in_worktree,
            run_suite_crn,
        )
        from scoop_sim.scenarios import SIM_ROOT

        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if not seeds:
            parser.error("--seeds must contain at least one integer seed")

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.canary:
            from scoop_sim.eval import run_canary_screen

            canary_res = run_canary_screen(
                args.suite,
                args.pinned_suite,
                seed=seeds[0],
                out_dir=out_dir / "canary",
            )
            canary_payload = (
                dataclasses.asdict(canary_res)
                if dataclasses.is_dataclass(canary_res)
                else canary_res
            )
            text = json.dumps(canary_payload, indent=2, allow_nan=False)
            (out_dir / "canary_summary.json").write_text(text, encoding="utf-8")
            print(text)
            return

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

        summary_path = out_dir / "eval_summary.json"
        prior_hash: str | None = None
        if summary_path.is_file():
            try:
                prior_raw = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(prior_raw, dict) and isinstance(prior_raw.get("reanchor_hash"), str):
                    prior_hash = prior_raw["reanchor_hash"]
            except Exception:
                prior_hash = None

        current_hash = compute_reanchor_hash(repo_root)
        reanchor_triggered = (
            bool(needs_reanchor(prior_hash, current_hash)) if prior_hash is not None else False
        )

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
            "reanchor_hash": current_hash,
            "reanchor_triggered": reanchor_triggered,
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

        summary_path.write_text(
            json.dumps(summary, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    elif args.cmd == "promote":
        import dataclasses
        import subprocess

        from scoop_sim.eval import TrialEval
        from scoop_sim.exp import (
            check_budget_cap,
            check_compression_gate,
            check_escalation_triggers,
            check_oscillation_lock,
            check_write_scope,
            extract_git_changed_symbols,
            generate_wave_report,
            select_anomaly_clips,
        )
        from scoop_sim.scenarios import SIM_ROOT

        def _load_eval_json(path: Path | None) -> list[TrialEval]:
            if path is None:
                return []
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "challenger" in raw:
                items = raw["challenger"]
            elif isinstance(raw, list):
                items = raw
            else:
                parser.error(f"Eval JSON must be a list of TrialEval dicts or an eval_summary.json dict: {path}")
            return [TrialEval.from_dict(item) for item in items]

        if args.repo_root is not None:
            repo_root = Path(args.repo_root).resolve()
        else:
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

        runs_dir = Path(args.runs_dir)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        ws = check_write_scope(repo_root, args.base_ref, args.head_ref)
        cg = check_compression_gate(args.policy_root, runs_dir / "skill_registry.json")
        changed_symbols = extract_git_changed_symbols(repo_root, args.base_ref, args.head_ref)
        osc = check_oscillation_lock(
            runs_dir / "wave_history.json",
            current_changes=changed_symbols,
        )
        bcap = check_budget_cap(runs_dir / "budget.json")
        escalation = check_escalation_triggers(
            wave=args.wave,
            budget_result=bcap,
            oscillation_result=osc,
            prompt_edit_proposed=ws.prompt_edit_proposed,
        )

        active_evals = _load_eval_json(args.eval_json)
        pinned_evals = _load_eval_json(args.pinned_eval_json)
        holdout_evals = _load_eval_json(args.holdout_eval_json) if args.holdout_eval_json is not None else None
        anomaly_clips = select_anomaly_clips(active_evals)

        payload = {
            "ok": bool(ws.ok and cg.ok and osc.ok and bcap.ok),
            "write_scope": dataclasses.asdict(ws),
            "compression_gate": dataclasses.asdict(cg),
            "oscillation_lock": dataclasses.asdict(osc),
            "budget_cap": dataclasses.asdict(bcap),
            "escalation": escalation,
        }
        (out_dir / "promote_gates.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        report_md = generate_wave_report(
            wave=args.wave,
            active_evals=active_evals,
            pinned_evals=pinned_evals,
            holdout_evals=holdout_evals,
            tool_diff="\n".join(ws.changed_files),
            anomaly_clips=anomaly_clips,
            next_wave_plan=args.next_wave_plan,
        )
        (out_dir / "wave_report.md").write_text(report_md, encoding="utf-8")
        print(json.dumps(payload, indent=2, allow_nan=False))
    elif args.cmd == "quorum":
        import dataclasses

        from scoop_sim.eval import TrialEval
        from scoop_sim.exp import compute_evidence_quorum

        raw = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "challenger" in raw:
            items = raw["challenger"]
        elif isinstance(raw, list):
            items = raw
        else:
            parser.error("eval-json must be a list of TrialEval dicts or an eval_summary.json dict")

        evals = [TrialEval.from_dict(item) for item in items]
        q_res = compute_evidence_quorum(evals)
        out_payload = dataclasses.asdict(q_res)
        text = json.dumps(out_payload, indent=2, allow_nan=False)
        if args.out is not None:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")
        print(text)
    elif args.cmd == "rewind-probe":
        import dataclasses

        from scoop_sim.exp import rewind_and_probe

        res = rewind_and_probe(args.trace, t_offset_s=args.t_offset)
        text = json.dumps(dataclasses.asdict(res), indent=2, allow_nan=False)
        if args.out is not None:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")
        print(text)
    elif args.cmd == "feedback":
        from scoop_sim.exp import route_human_feedback

        rec = route_human_feedback(
            args.feedback_type,
            args.text,
            args.runs_dir,
            trace_id=args.trace_id,
            label=args.label,
            regime=args.regime,
            wave=args.wave,
        )
        print(json.dumps(rec, indent=2, allow_nan=False))
    elif args.cmd == "triage":
        from scoop_sim.exp import triage_quarantined

        res = triage_quarantined(
            args.quarantine_dir,
            args.scenario_id,
            args.verdict,
            restore_dir=args.restore_dir,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
    elif args.cmd == "session":
        from scoop_sim.tools import session_finish, session_start, session_step

        if args.session_cmd == "start":
            out = session_start(args.scenario, seed=args.seed, session_dir=args.session_dir)
        elif args.session_cmd == "step":
            out = session_step(args.session_dir, args.tool, json.loads(args.args))
        elif args.session_cmd == "finish":
            out = session_finish(args.session_dir, save_archival=not bool(args.no_archive))
        else:
            parser.error(f"Unknown session subcommand: {args.session_cmd}")
        print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
