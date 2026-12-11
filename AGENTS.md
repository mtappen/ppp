# Agent Instructions

## Git Workflow

- **Separate branch per user**: Each user must do their work in their own dedicated branch rather than directly on `main`.
- Before making edits or commits, check the current branch. If you are on `main`, switch to or create a branch for the current user (e.g., `<username>` or `<username>/<topic>`).
- Do not commit or push directly to `main` unless explicitly instructed to perform a merge into `main`.

## Implementation Workflow (Chunked TDD + Multi-Agent Review)

- For non-trivial features or milestone chunks, use the **`tdd-chunk-dev`** skill (`.agents/skills/tdd-chunk-dev/SKILL.md` / `~/.gemini/config/skills/tdd-chunk-dev/SKILL.md`) via `run_workflow` with `tdd_chunk_workflow.py`.
- Each chunk runs four distinct specialized agent roles in sequence:
  1. **Test Author (TDD Red)** — writes failing tests from the spec before implementation.
  2. **Test-vs-Spec Auditor** (read-only) — verifies test coverage and assertions match the spec before coding begins.
  3. **Implementer (TDD Green)** — writes minimal code to pass the audited tests (never weakens/deletes assertions).
  4. **Code Reviewer** (read-only, `code-review` skill, confidence `>= 80`) — reviews the diff and loops fixes until `APPROVE`.
