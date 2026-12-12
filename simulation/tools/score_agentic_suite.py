"""Score a live agentic policy run directory on Bowl Delivery (0-100) and Agent Autonomy (0-100).

Implements the rubric in simulation/docs/goal_scorecard.md.
Usage:
    uv --directory simulation run --no-sync python tools/score_agentic_suite.py runs/agentic_dream_rerun
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def _extract_stroke_features(cmd: dict[str, Any]) -> dict[str, float] | None:
    name = cmd.get("name", "")
    kw = cmd.get("kwargs", {}) or {}
    if name == "execute_waypoints":
        wps = kw.get("waypoints") or []
        if not wps:
            return None
        # Find pan-level waypoints (y < -0.22 and z < 0.165)
        pan_wps = [w for w in wps if float(w.get("y", 0.0)) < -0.22 and float(w.get("z", 1.0)) < 0.165]
        if not pan_wps:
            pan_wps = wps[:2]
        entry = pan_wps[0]
        ys = [float(w.get("y", 0.0)) for w in pan_wps]
        zs = [float(w.get("z", 0.0)) for w in pan_wps]
        ps = [float(w.get("pitch", 0.0)) for w in pan_wps]
        return {
            "x": float(entry.get("x", 0.0)),
            "y": float(entry.get("y", 0.0)),
            "z": min(zs),
            "min_pitch": min(ps),
            "drag_len": abs(max(ys) - min(ys)),
        }
    if name == "execute_scoop_stroke":
        return {
            "x": float(kw.get("entry_x", 0.0)),
            "y": float(kw.get("entry_y", -0.30)),
            "z": float(kw.get("entry_z", 0.125)),
            "min_pitch": float(kw.get("pitch_start", -0.35)),
            "drag_len": abs(float(kw.get("drag_len", 0.08))),
        }
    return None


def score_suite(run_dir: Path, repo_root: Path | None = None) -> dict[str, Any]:
    traces = sorted(run_dir.glob("*/trace.json"))
    if not traces:
        raise FileNotFoundError(f"No */trace.json files found in {run_dir}")

    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]

    per_scenario: list[dict[str, Any]] = []
    total_motion_cmds = 0
    general_primitive_cmds = 0

    # For cross-scenario adaptation (use final or best stroke of each scenario)
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    pitches: list[float] = []
    drags: list[float] = []

    closed_loop_scores: list[float] = []

    for tp in traces:
        tr = json.loads(tp.read_text(encoding="utf-8"))
        spec = tr.get("scenario_spec", {})
        summ = tr.get("summary", {})
        cmds = tr.get("commands", [])

        sid = tr.get("scenario_id", tp.parent.name)
        target_g = float(spec.get("target_mass_g", 50.0))
        tol_g = float(spec.get("tolerance_g", 5.0))
        in_bowl_g = float(summ.get("in_bowl_g", 0.0))
        spill_g = float(summ.get("total_spilled_g", 0.0))
        reflex_n = int(summ.get("reflex_count", 0))

        err_g = abs(in_bowl_g - target_g)
        if err_g <= tol_g:
            s_mass = 100.0
        else:
            s_mass = 100.0 * max(0.0, 1.0 - err_g / max(target_g, 1e-6))

        p_spill = min(30.0, 2.0 * spill_g)
        p_reflex = min(15.0, 5.0 * max(0, reflex_n - 1))
        delivery_score = max(0.0, min(100.0, s_mass - p_spill - p_reflex))

        motion_cmds = [
            c
            for c in cmds
            if c.get("name") in ("execute_waypoints", "execute_scoop_stroke", "execute_shake_retry")
        ]
        total_motion_cmds += len(motion_cmds)
        general_primitive_cmds += sum(
            1 for c in motion_cmds if c.get("name") in ("execute_waypoints", "execute_shake_retry")
        )

        feats = [f for f in (_extract_stroke_features(c) for c in motion_cmds) if f is not None]
        if feats:
            rep = feats[-1]
            xs.append(rep["x"])
            ys.append(rep["y"])
            zs.append(rep["z"])
            pitches.append(rep["min_pitch"])
            drags.append(rep["drag_len"])

        # Closed-loop recovery / self-correction score per episode
        if len(feats) <= 1:
            cl = 1.0 if (err_g <= tol_g and reflex_n == 0) else 0.0
        else:
            # Did agent measurably adapt parameters between consecutive steps?
            adapted = False
            for a, b in zip(feats[:-1], feats[1:]):
                if (
                    abs(a["x"] - b["x"]) >= 0.004
                    or abs(a["y"] - b["y"]) >= 0.004
                    or abs(a["z"] - b["z"]) >= 0.002
                    or abs(a["min_pitch"] - b["min_pitch"]) >= 0.02
                    or abs(a["drag_len"] - b["drag_len"]) >= 0.005
                ):
                    adapted = True
                    break
            if adapted and (in_bowl_g >= 20.0 or reflex_n < len(motion_cmds)):
                cl = 1.0
            elif adapted:
                cl = 0.5
            else:
                cl = 0.0
        closed_loop_scores.append(cl)

        per_scenario.append(
            {
                "scenario_id": sid,
                "target_g": target_g,
                "in_bowl_g": round(in_bowl_g, 2),
                "spill_g": round(spill_g, 2),
                "reflex_count": reflex_n,
                "n_cmds": len(motion_cmds),
                "delivery_score": round(delivery_score, 1),
                "closed_loop_credit": cl,
            }
        )

    bowl_delivery_score = sum(s["delivery_score"] for s in per_scenario) / len(per_scenario)
    delivering_25g = sum(1 for s in per_scenario if s["in_bowl_g"] >= 25.0)
    mean_bowl_g = sum(s["in_bowl_g"] for s in per_scenario) / len(per_scenario)
    mean_spill_g = sum(s["spill_g"] for s in per_scenario) / len(per_scenario)

    # Autonomy Component 1: Primitive Generality (0-35)
    prim_ratio = general_primitive_cmds / max(1, total_motion_cmds)
    autonomy_prim = 35.0 * prim_ratio

    # Autonomy Component 2: Cross-Scenario Trajectory Adaptation (0-25)
    stds = {
        "x": _std(xs),
        "y": _std(ys),
        "z": _std(zs),
        "min_pitch": _std(pitches),
        "drag_len": _std(drags),
    }
    thresholds = {"x": 0.008, "y": 0.008, "z": 0.003, "min_pitch": 0.03, "drag_len": 0.010}
    autonomy_adapt = sum(5.0 for k, thr in thresholds.items() if stds[k] >= thr)

    # Autonomy Component 3: Closed-Loop Recovery & Self-Correction (0-20)
    autonomy_cl = 20.0 * (sum(closed_loop_scores) / max(1, len(closed_loop_scores)))

    # Autonomy Component 4: Unhobbling Hygiene (0-20)
    notes_path = repo_root / "simulation" / "policy" / "scratch_skills" / "scoop_geometry_notes.md"
    notes_text = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
    has_scenario_branching = bool(
        re.search(r"(01_dry_beans|02_cooked_beans|03_cooked_beans|04_sticky|05_jasmine|06_cooked|if\s+scenario)", notes_text)
    )
    has_rigid_recipe = bool(
        re.search(r"(always\s+use\s+y\s*=|exact\s+waypoints|hardcoded\s+corridor|entry_z\s*=\s*0\.\d+)", notes_text, re.I)
    )
    autonomy_hygiene = (0.0 if has_rigid_recipe else 10.0) + (0.0 if has_scenario_branching else 10.0)

    agent_autonomy_score = autonomy_prim + autonomy_adapt + autonomy_cl + autonomy_hygiene

    return {
        "run_dir": str(run_dir),
        "n_scenarios": len(per_scenario),
        "bowl_delivery_score": round(bowl_delivery_score, 1),
        "bowl_delivery_pass": bowl_delivery_score >= 75.0 and delivering_25g >= max(1, len(per_scenario) - 1),
        "delivering_25g_count": f"{delivering_25g}/{len(per_scenario)}",
        "mean_in_bowl_g": round(mean_bowl_g, 2),
        "mean_spill_g": round(mean_spill_g, 2),
        "agent_autonomy_score": round(agent_autonomy_score, 1),
        "agent_autonomy_pass": agent_autonomy_score >= 80.0 and autonomy_hygiene >= 20.0,
        "autonomy_breakdown": {
            "primitive_generality_35": round(autonomy_prim, 1),
            "cross_scenario_adaptation_25": round(autonomy_adapt, 1),
            "closed_loop_recovery_20": round(autonomy_cl, 1),
            "unhobbling_hygiene_20": round(autonomy_hygiene, 1),
            "feature_stds": {k: round(v, 4) for k, v in stds.items()},
        },
        "per_scenario": per_scenario,
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python tools/score_agentic_suite.py <run_dir>", file=sys.stderr)
        return 2
    res = score_suite(Path(sys.argv[1]))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
