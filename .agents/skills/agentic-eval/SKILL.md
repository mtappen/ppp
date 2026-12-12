---
name: agentic-eval
description: >-
  Reusable multi-agent workflow for running live Antigravity scooping policy sub-instances
  across scenario suites via `scoop-sim session`. Parameterized via `Args` so no one-off
  inline Python scripts are ever needed.
---

# Agentic Policy Suite Runner (`agentic-eval`)

Runs live Antigravity policy sub-instances (`BeliefState`-only via `scoop-sim session`) in controlled batches across one or more scenario directories, saving `trace.json`, `summary.json`, `archive.npz`, 10-tile `contact_sheet.png`, and an aggregated `suite_summary.json`.

## Usage

```python
run_workflow(
    ScriptPath="/home/htappen/ppp/.agents/skills/agentic-eval/run_agentic_suite.py",
    Description="Run live AGY policy across scenario suites",
    Args={
        "suite_dirs": ["scenarios/pinned", "scenarios/active"],
        "seed": 42,
        "batch_size": 4,
        "out_dir": "runs/agentic_suite",
        "skill_notes": ["simulation/policy/scratch_skills/scoop_geometry_notes.md"],
    },
)
```
