---
name: tdd-chunk-dev
description: >-
  Chunked Test-Driven Development with multi-agent spec auditing and confidence-scored
  code review (adapted from obra/superpowers subagent-driven-development + Anthropic's
  official code-review methodology). Use when implementing milestones, features, or
  non-trivial code chunks from a design/plan document.
---

# TDD Chunk Development Workflow

Implements a well-scoped code chunk using **four distinct specialized agent roles** orchestrated via Antigravity's `run_workflow` tool:

1. **Test Author (TDD Red)**: Reads the spec/plan, writes failing tests covering all contracts and edge cases *before* any implementation exists, and verifies they fail for the right reason.
2. **Test-vs-Spec Auditor** *(fresh read-only agent)*: Audits the tests against the spec to catch weak assertions, missing edge cases, or spec drift before coding begins. Loops back to Test Author if gaps are found.
3. **Implementer (TDD Green)**: Fresh agent writes the minimal, clean implementation to make the audited tests pass—**strictly forbidden from weakening or deleting tests**—and verifies the full test command passes.
4. **Code Reviewer** *(fresh read-only agent, using `code-review`)*: Runs a 4-vector confidence-scored review (`confidence >= 80` threshold) for spec compliance, bugs, security/isolation, and test fidelity. Loops back to the Implementer on `REQUEST_CHANGES` until `APPROVE`.

---

## How to Run

Invoke `run_workflow` with the bundled `tdd_chunk_workflow.py` script (either repo-local `.agents/skills/tdd-chunk-dev/tdd_chunk_workflow.py` or global `~/.gemini/config/skills/tdd-chunk-dev/tdd_chunk_workflow.py`):

```python
run_workflow(
    ScriptPath="/abs/path/to/tdd_chunk_workflow.py",
    Description="TDD Chunk: <chunk_name>",
    Args={
        "chunk_name": "M0.1 — cohesion.py snapshot & diameter scaling",
        "spec_paths": [
            "simulation/docs/experimentation_architecture.md",
            "simulation/docs/experimentation_milestones.md",
        ],
        "chunk_instructions": "Implement sorted get/set_bond_state() and particle_diameter_scale (scaling mass_kg by s**3) in scoop_sim/cohesion.py.",
        "test_cmd": "cd simulation && uv run pytest -v",
        "max_audit_rounds": 2,
        "max_review_rounds": 3,
    },
)
```

## Rules

- **Keep chunks focused**: 1–3 tightly related files or one logical sub-milestone per run.
- **Never skip Test-vs-Spec Audit**: Auditing tests *before* implementation catches bad assertions while changes are cheap.
- **Protect test integrity**: The Implementer may only add tests or fix genuinely broken test syntax/imports flagged by the Auditor—never weaken assertions to force green.
- **Escalate cleanly**: If `max_audit_rounds` or `max_review_rounds` is exhausted without `APPROVE`, stop and report the remaining blockers to the user.
