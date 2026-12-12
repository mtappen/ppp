"""Reusable Antigravity run_workflow script for live agentic policy evaluation.

Spawns isolated Antigravity policy sub-instances in batches across scenario YAMLs,
interacting strictly through `scoop-sim session {start|step|finish}`.
"""

import json
from pathlib import Path

sim_root = Path(args.get("sim_root", "/home/htappen/ppp/simulation"))
suite_dirs = args.get("suite_dirs", ["scenarios/pinned", "scenarios/active"])
seed = int(args.get("seed", 42))
batch_size = max(1, int(args.get("batch_size", 4)))
out_dir_rel = str(args.get("out_dir", "runs/agentic_suite"))
skill_notes = args.get("skill_notes", ["simulation/policy/scratch_skills/scoop_geometry_notes.md"])

all_scenarios: list[Path] = []
for sdir in suite_dirs:
    p = sim_root / sdir
    if p.is_file():
        all_scenarios.append(p)
    elif p.is_dir():
        all_scenarios.extend(sorted(p.glob("*.yaml")))

notes_block = "\n".join(f"- `{n}`" for n in skill_notes) if skill_notes else "- (none)"

EPISODE_SCHEMA = {
    "type": "object",
    "properties": {
        "scenario_id": {"type": "string"},
        "llm_calls": {"type": "integer"},
        "in_bowl_g": {"type": "number"},
        "total_spilled_g": {"type": "number"},
        "reflex_count": {"type": "integer"},
        "elapsed_s": {"type": "number"},
        "summary": {"type": "string"},
    },
    "required": [
        "scenario_id",
        "llm_calls",
        "in_bowl_g",
        "total_spilled_g",
        "reflex_count",
        "elapsed_s",
        "summary",
    ],
}


def make_episode_agent(sc_path: Path):
    sc_rel = str(sc_path.relative_to(sim_root))
    sc_id = sc_path.stem
    sess_rel = f"{out_dir_rel}/{sc_id}"
    return agent(
        prompt=f"""You are a live Antigravity scooping policy sub-instance running scenario `{sc_id}` (`seed={seed}`).

STRICT ISOLATION RULES:
- Read ONLY `simulation/configs/objective_prompt.md` and these skill notes:
{notes_block}
- NEVER read scenario YAML files, `food_presets.yaml`, or `scoop_sim/` internals. Reason purely from `BeliefState` JSON returned by `scoop-sim session`.

COMMANDS (run from `/home/htappen/ppp`):
1. Start: `uv --directory simulation run --no-sync scoop-sim session start --scenario {sc_rel} --seed {seed} --session-dir {sess_rel}`
2. Step (up to 3 strokes): `uv --directory simulation run --no-sync scoop-sim session step --session-dir {sess_rel} --tool execute_scoop_stroke --args '<json>'`
   (or `--tool execute_shake_retry --args '{{"shake_amp_rad": 0.14, "shake_hz": 4.0, "n_cycles": 2}}'`)
3. Finish: `uv --directory simulation run --no-sync scoop-sim session finish --session-dir {sess_rel}`

Inspect `BeliefState` after every stroke (`bowl_mass_g`, `last_scoop_delta_g`, `abort_cause`, `peak_xy_m`, `peak_height_m`), adapt your next stroke to hit `50 g +/- 5 g` smoothly with minimal spillage and zero reflex triggers, then call `session finish` and return the final metrics via `finish`.""",
        schema=EPISODE_SCHEMA,
        role=f"Policy Agent ({sc_id})",
    )


results = []
for i in range(0, len(all_scenarios), batch_size):
    batch = all_scenarios[i : i + batch_size]
    phase(f"Live Agentic Batch {i // batch_size + 1} ({len(batch)} scenarios)")
    batch_res = await parallel(batch, make_episode_agent)
    for r in batch_res:
        log(
            f"{r['scenario_id']}: bowl={r['in_bowl_g']:.1f}g spill={r['total_spilled_g']:.1f}g "
            f"reflex={r['reflex_count']} calls={r['llm_calls']} t={r['elapsed_s']:.2f}s"
        )
    results.extend(batch_res)

out_summary = sim_root / out_dir_rel / "suite_summary.json"
out_summary.parent.mkdir(parents=True, exist_ok=True)
out_summary.write_text(json.dumps(results, indent=2), encoding="utf-8")
{"total_scenarios": len(results), "summary_path": str(out_summary), "results": results}
