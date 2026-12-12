---
name: scoop-dream
description: >-
  Corpus-wide offline dreaming, skill-to-tool distillation, and harness unhobbling
  workflow for the Gantry Scoop Robot experimentation platform (adapted from
  BoardGameBuilder's bgb-dream + Claude Auto-Dream). Run periodically across a
  wave of completed runs to prune scar tissue, graduate repeated patterns into
  `policy/core_tools/`, unhobble overly narrow wrappers/constraints, and synthesize
  next-wave scenarios.
---

# Scoop Corpus-Wide Dreaming & Unhobbling (`scoop-dream`)

Run `scoop-dream` offline across **multiple** completed runs (e.g., at wave boundaries or after 3+ runs) to turn raw trajectory experience into cleaner skills, deterministic `core_tools/`, and an un-hobbled harness.

---

## Core Dreaming Rules (Non-Negotiable)

1. **Cross-Scenario Quorum (`>= 2` Scenarios/Regimes):** Never memorize single-scenario scar tissue. Every tactical pattern promoted into `policy/scratch_skills/` or `policy/core_tools/` must recur across `>= 2` scenarios or seeds (exempting Class 0 safety/physics bugs). Zero scenario-ID or food-preset branching.
2. **Verify Against Current Truth:** Always verify every finding from old runs against the *current* code on disk (`simulation/scoop_sim/`, `simulation/policy/`, `simulation/configs/`) before proposing changes.
3. **3-Layer Progressive Disclosure:**
   - **Layer 1 (`simulation/configs/objective_prompt.md`):** Lean natural-language objective & priority order (human-approved edits only).
   - **Layer 2 (`simulation/policy/scratch_skills/*.md`):** High-level geometric/tactical principles & adaptation rules (`<= 65` lines; prune-first, never append-only).
   - **Layer 3 (`simulation/policy/core_tools/*.py`):** Compact, typed, unit-tested deterministic tools graduated from proven patterns—deleting redundant Layer 2 prose once promoted.
4. **Prune-First & Anti-Over-Constraint:** Actively delete duplicated prose, obsolete rules, and **over-constraining micro-recipes** or narrow wrappers that stop the policy agent from inventing its own trajectories (see `references/unhobbling_playbook.md`).
5. **Pareto Balance:** Optimize jointly across **Portion Accuracy & Low Spillage**, **Smooth/Safe Motion**, **Cycle Time**, and **Minimalism / Agent Autonomy**.

---

## How to Run

Use the single reusable workflow script `.agents/skills/scoop-dream/run_dream.py` via `run_workflow`:

```python
run_workflow(
    ScriptPath="/home/htappen/ppp/.agents/skills/scoop-dream/run_dream.py",
    Description="Scoop Dream pass over completed agentic suite",
    Args={
        "runs_dir": "simulation/runs/agentic_suite",
        "out_report": "simulation/runs/dream_report.md",
        "watermark_path": "simulation/runs/.dream_state.json",
    },
)
```

## 4-Phase Pipeline

1. **Phase 1 (Orient & Deterministic Pre-Scan):** Read `runs/.dream_state.json` watermark, inventory `suite_summary.json` / `trace.json` / `summary.json` / `contact_sheet.png`, and run deterministic failure-signature aggregation.
2. **Phase 2 (5 Parallel Read-Only Goldfish Dreamers):**
   - **Physics & Trajectory Dreamer**: Systemic contact, reflex, IK, and smoothness bottlenecks.
   - **Distillation Dreamer**: Repeated patterns across `>= 2` scenarios to graduate into `policy/core_tools/` + prose to delete.
   - **Minimalism & Anti-Over-Constraint Dreamer**: Prunes scar tissue, checks 3-layer budgets, flags prescriptive *how* micromanagement.
   - **Harness Unhobbling Auditor**: Audits `ScoopEnv`, `ScoopToolkit`, `control.py`, and prompts against `references/unhobbling_playbook.md`.
   - **Adversarial Next-Wave Dreamer**: Predicts policy blind spots and proposes feasibility-gated next-wave scenarios.
3. **Phase 3 (Pareto Synthesizer):** Ranks findings corroborated by `>= 2` Dreamers (`confidence >= 80`), splits into **Part A (Skill/Prompt Pruning)**, **Part B (Sim/Harness/Core-Tool Upgrades)**, and **Part C (Next-Wave Scenarios)**, and writes `dream_report.md`.
4. **Phase 4 (Verify & Watermark):** Update `runs/.dream_state.json` with timestamp, dreamed run IDs, and 1-line summary.
