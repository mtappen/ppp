"""Reusable Antigravity run_workflow script for corpus-wide Scoop Dreaming.

Phases:
  1. Orient & Deterministic Pre-Scan (suite_summary + watermark check)
  2. 5 Parallel Read-Only Goldfish Dreamers
  3. Pareto Synthesizer -> writes dream_report.md & updates .dream_state.json
"""

import json
from datetime import datetime, timezone
from pathlib import Path

repo_root = Path(args.get("repo_root", "/home/htappen/ppp"))
runs_dir = repo_root / args.get("runs_dir", "simulation/runs/agentic_suite")
out_report = repo_root / args.get("out_report", "simulation/runs/dream_report.md")
watermark_path = repo_root / args.get("watermark_path", "simulation/runs/.dream_state.json")

# ── Phase 1: Orient & Pre-Scan ────────────────────────────────────────────────
phase("Phase 1: Orient & Deterministic Pre-Scan")

summary_file = runs_dir / "suite_summary.json"
suite_data = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else []
watermark = json.loads(watermark_path.read_text(encoding="utf-8")) if watermark_path.is_file() else {"dreamed_run_ids": []}

run_ids = [str(r.get("scenario_id", "")) for r in suite_data]
compact_digest = "\n".join(
    f"- {r.get('scenario_id')}: bowl={r.get('in_bowl_g')}g spill={r.get('total_spilled_g')}g "
    f"reflex={r.get('reflex_count')} calls={r.get('llm_calls')} t={r.get('elapsed_s'):.2f}s | {r.get('summary', '')[:260]}"
    for r in suite_data
)
log(f"Loaded {len(suite_data)} runs from {runs_dir} (previously dreamed: {len(watermark.get('dreamed_run_ids', []))})")

DREAMER_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "evidence": {"type": "string"},
                    "still_active_in_code": {"type": "boolean"},
                    "root_cause": {"type": "string"},
                    "proposal": {"type": "string"},
                    "confidence": {"type": "integer"},
                },
                "required": ["title", "evidence", "still_active_in_code", "root_cause", "proposal", "confidence"],
            },
        },
        "prune_list": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["findings", "prune_list", "summary"],
}

DREAMER_SPECS = [
    (
        "Physics & Trajectory Dreamer",
        "Inspect systemic physical, kinematic, contact, reflex, and IK bottlenecks across >= 2 scenarios. "
        "Verify every finding against current `simulation/scoop_sim/control.py` and `simulation/scoop_sim/env.py`.",
    ),
    (
        "Skill-to-Tool Distillation Dreamer",
        "Hunt for repeated tactical patterns across >= 2 scenarios that should graduate into deterministic "
        "`simulation/policy/core_tools/` (with zero scenario-ID branching) and identify prose in `scratch_skills/` to delete.",
    ),
    (
        "Minimalism & Anti-Over-Constraint Dreamer",
        "Audit `simulation/configs/objective_prompt.md`, `simulation/policy/scratch_skills/`, and `simulation/policy/core_tools/` "
        "for scar tissue, duplication, single-scenario idioms, and overly prescriptive 'how' rules that stifle agent creativity.",
    ),
    (
        "Harness Unhobbling Auditor",
        "Read `.agents/skills/scoop-dream/references/unhobbling_playbook.md` and audit `simulation/scoop_sim/tools.py`, "
        "`simulation/scoop_sim/env.py`, and `simulation/scoop_sim/control.py` for narrow wrappers, hair-trigger reflexes, or schema traps.",
    ),
    (
        "Adversarial Next-Wave Dreamer",
        "Analyze where the current policy and skills will break next once basic pouring succeeds, and propose 3–5 concrete, "
        "physically feasible next-wave scenario families targeting those blind spots.",
    ),
]

# ── Phase 2: 5 Parallel Read-Only Goldfish Dreamers ───────────────────────────
phase("Phase 2: 5 Parallel Goldfish Dreamers")

def make_dreamer(spec):
    role_name, focus = spec
    return agent(
        prompt=f"""You are the read-only **{role_name}** in a `scoop-dream` cycle.

Focus: {focus}

Corpus digest ({len(suite_data)} runs in `{runs_dir}`):
{compact_digest}

Rules:
- Verify findings against current files on disk before reporting (`still_active_in_code`).
- Require recurrence across >= 2 scenarios (except Class 0 safety/physics bugs).
- Return top 3–5 high-signal findings (evidence first, then confidence 0–100) and a concise `prune_list`.""",
        schema=DREAMER_SCHEMA,
        role=role_name,
        type_name="research",
    )

dreamer_outputs = await parallel(DREAMER_SPECS, make_dreamer)
for (role_name, _), out in zip(DREAMER_SPECS, dreamer_outputs):
    log(f"{role_name}: {len(out['findings'])} findings, {len(out['prune_list'])} prune items")

# ── Phase 3: Pareto Synthesizer ───────────────────────────────────────────────
phase("Phase 3: Pareto Synthesis & Dream Report")

bundled = {role_name: out for (role_name, _), out in zip(DREAMER_SPECS, dreamer_outputs)}
report_md = await agent(
    prompt=f"""You are the Pareto Synthesizer for `scoop-dream`.
Synthesize these 5 Dreamer reports into a concise, actionable Markdown **Dream Report** (`dream_report.md`):

{json.dumps(bundled, indent=2)}

Structure strictly into:
1. **Cross-Dreamer Convergence** (ranked findings corroborated by >= 2 Dreamers with confidence >= 80)
2. **Part A — Skill & Prompt Consolidation / Pruning** (exact deletions & loosenings)
3. **Part B — Simulator, Harness & Core-Tool Upgrades** (P0/P1/P2 engineering actions)
4. **Part C — Next-Wave Scenario Proposals** (3–5 feasible adversarial scenarios)

ANTI-OVER-CONSTRAINT FILTER (MANDATORY): Reject or rewrite any proposal that prescribes *how* the live policy agent must move (magic angles, rigid entry_z corridors, step-by-step numeric recipes). Only accept changes that fix genuine physics/harness bugs, improve observation clarity, or expand expressive action primitives so the policy agent stays free to invent its own trajectories.

Return ONLY the clean Markdown document.""",
    schema={"type": "string"},
    role="Pareto Synthesizer",
    type_name="research",
)

out_report.parent.mkdir(parents=True, exist_ok=True)
out_report.write_text(report_md, encoding="utf-8")

# ── Phase 4: Update Watermark ─────────────────────────────────────────────────
phase("Phase 4: Update Dream Watermark")
prev_ids = list(watermark.get("dreamed_run_ids", []))
merged_ids = sorted(set(prev_ids + run_ids))
new_watermark = {
    "last_dreamed_utc": datetime.now(timezone.utc).isoformat(),
    "runs_dir": str(runs_dir),
    "dreamed_run_ids": merged_ids,
    "report_path": str(out_report),
}
watermark_path.parent.mkdir(parents=True, exist_ok=True)
watermark_path.write_text(json.dumps(new_watermark, indent=2), encoding="utf-8")
log(f"Wrote {out_report} ({len(report_md)} chars) and updated {watermark_path}")

{"report_path": str(out_report), "watermark_path": str(watermark_path), "run_count": len(run_ids)}
