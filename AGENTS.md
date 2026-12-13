# Agent Instructions

## Git Workflow

- **Separate branch per user**: Each user must do their work in their own dedicated branch rather than directly on `main`.
- Before making edits or commits, check the current branch. If you are on `main`, switch to or create a branch for the current user (e.g., `<username>` or `<username>/<topic>`).
- Do not commit or push directly to `main` unless explicitly instructed to perform a merge into `main`.
- **Commit and push completed work**: After completing a task that modifies repository files (and verifying relevant tests/checks pass), stage only the files you intentionally created or modified (never unrelated untracked files), commit with a clear message, and push to the user's dedicated branch on `origin`.

## Implementation Workflow (Chunked TDD + Multi-Agent Review)

- For non-trivial features or milestone chunks, use the **`tdd-chunk-dev`** skill (`.agents/skills/tdd-chunk-dev/SKILL.md` / `~/.gemini/config/skills/tdd-chunk-dev/SKILL.md`) via `run_workflow` with `tdd_chunk_workflow.py`.
- Each chunk runs four distinct specialized agent roles in sequence:
  1. **Test Author (TDD Red)** — writes failing tests from the spec before implementation.
  2. **Test-vs-Spec Auditor** (read-only) — verifies test coverage and assertions match the spec before coding begins.
  3. **Implementer (TDD Green)** — writes minimal code to pass the audited tests (never weakens/deletes assertions).
  4. **Code Reviewer** (read-only, `code-review` skill, confidence `>= 80`) — reviews the diff and loops fixes until `APPROVE`.

## Live Agentic Policy Evaluation

- To evaluate live Antigravity scooping policy sub-instances across scenario suites, always use the single reusable workflow `.agents/skills/agentic-eval/run_agentic_suite.py` via `run_workflow` (parameterized by `Args`) rather than generating one-off inline Python scripts.

## Offline Dreaming & Harness Unhobbling

- Periodically across completed waves (or after 3+ runs), run `.agents/skills/scoop-dream/run_dream.py` (`.agents/skills/scoop-dream/SKILL.md`) via `run_workflow` to consolidate cross-scenario findings, prune scar tissue, distill patterns into `policy/core_tools/`, and unhobble overly narrow wrappers/constraints.

## Terminal & Script Execution (Auto-Approvable Shapes)

- **Never generate one-off inline `run_workflow` `Script` blobs** — always invoke reusable checked-in workflow scripts (`ScriptPath`) parameterized via `Args`.
- **Avoid one-off multiline `python -c "..."` commands** — put reusable diagnostics and evaluators in `simulation/tools/` (e.g., `simulation/tools/score_agentic_suite.py`) and invoke them with clean, prefix-matchable single commands (`uv --directory simulation run --no-sync python tools/<script>.py ...`).
- **Keep `BypassSandbox: true` commands single and prefix-matchable** — never chain `git add && git commit && git push` in one unsandboxed command (which disables prefix matching and re-prompts the user). Run `git add`, `git commit`, and `git push` as separate simple commands so "always allow" applies cleanly.
