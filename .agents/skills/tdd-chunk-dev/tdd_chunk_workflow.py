"""Reusable Antigravity run_workflow script for Chunked TDD + Multi-Agent Review.

Pipeline per chunk:
  1. Test Author (TDD Red) -> write failing tests from spec
  2. Test-vs-Spec Auditor (read-only) -> verify tests match spec & edge cases
  3. Implementer (TDD Green) -> write minimal code to pass tests without weakening them
  4. Code Reviewer (read-only, confidence >= 80) -> APPROVE or REQUEST_CHANGES fix loop
"""

chunk_name = args["chunk_name"]
spec_paths = args.get("spec_paths", [])
chunk_instructions = args["chunk_instructions"]
test_cmd = args.get("test_cmd", "pytest -v")
max_audit_rounds = int(args.get("max_audit_rounds", 2))
max_review_rounds = int(args.get("max_review_rounds", 3))

specs_block = "\n".join(f"- {p}" for p in spec_paths) if spec_paths else "- (no external spec files listed)"

TEST_RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "test_files": {"type": "array", "items": {"type": "string"}},
        "red_verified": {"type": "boolean"},
        "summary": {"type": "string"},
    },
    "required": ["test_files", "red_verified", "summary"],
}

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["APPROVE", "REQUEST_CHANGES"]},
        "gaps": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["verdict", "gaps", "summary"],
}

IMPL_SCHEMA = {
    "type": "object",
    "properties": {
        "changed_files": {"type": "array", "items": {"type": "string"}},
        "tests_passed": {"type": "boolean"},
        "summary": {"type": "string"},
    },
    "required": ["changed_files", "tests_passed", "summary"],
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["APPROVE", "REQUEST_CHANGES"]},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "severity": {"type": "string", "enum": ["blocker", "major"]},
                    "confidence": {"type": "integer"},
                    "location": {"type": "string"},
                    "category": {"type": "string"},
                    "issue": {"type": "string"},
                    "suggested_fix": {"type": "string"},
                },
                "required": ["severity", "confidence", "location", "category", "issue", "suggested_fix"],
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["verdict", "findings", "summary"],
}

# ── Phase 1 & 2: TDD Red + Test-vs-Spec Audit ─────────────────────────────────
phase(f"TDD Red & Test Audit: {chunk_name}")

test_author = agent(
    prompt=(
        "You are a specialist TDD Test Author. You write crisp, thorough, non-trivial "
        "tests BEFORE implementation exists, strictly grounded in the specification. "
        "Never write production implementation code—only test files (and minimal fixtures/configs if specified)."
    ),
    role=f"Test Author ({chunk_name})",
)

test_res = await test_author(
    f"""Write failing tests for chunk: **{chunk_name}**.

Spec documents to read:
{specs_block}

Chunk scope & verification gates:
{chunk_instructions}

Steps:
1. Read the relevant sections of the spec documents and existing codebase conventions.
2. Write comprehensive tests covering all contracts, edge cases, and verification gates for this chunk.
3. Run `{test_cmd}` to verify the new tests fail for the right reason (missing implementation/behavior, not test syntax bugs).
4. Call `finish` with the list of test files, `red_verified`, and a concise summary.""",
    schema=TEST_RESULT_SCHEMA,
)
log(f"Test Author wrote {test_res['test_files']} (red_verified={test_res['red_verified']})")

audit_verdict = None
for round_idx in range(1, max_audit_rounds + 1):
    audit_verdict = await agent(
        prompt=f"""You are a skeptical, read-only Test-vs-Spec Auditor (round {round_idx}/{max_audit_rounds}).

Chunk: **{chunk_name}**
Spec documents:
{specs_block}
Chunk scope:
{chunk_instructions}
Test files to audit: {test_res['test_files']}

Inspect every test file against the spec and chunk requirements. Check:
1. Does every specified contract, invariant, error case, and edge case have a real assertion?
2. Are any assertions overly permissive, tautological, or overly mocked so a broken implementation could still pass?
3. Do the tests match the exact signatures, units, and file paths in the spec?

Return `APPROVE` if the test suite is solid and ready for implementation; otherwise return `REQUEST_CHANGES` with concrete, actionable `gaps`.""",
        schema=AUDIT_SCHEMA,
        role=f"Test-vs-Spec Auditor R{round_idx}",
        type_name="research",
    )
    log(f"Test Audit R{round_idx}: {audit_verdict['verdict']} — {audit_verdict['summary']}")
    if audit_verdict["verdict"] == "APPROVE":
        break
    if round_idx < max_audit_rounds:
        test_res = await test_author(
            f"""Address these Test-vs-Spec Audit gaps and re-verify TDD Red with `{test_cmd}`:
{audit_verdict['gaps']}""",
            schema=TEST_RESULT_SCHEMA,
        )

del test_author

if audit_verdict["verdict"] != "APPROVE":
    raise RuntimeError(f"Test-vs-Spec Audit did not approve after {max_audit_rounds} rounds: {audit_verdict['gaps']}")

# ── Phase 3: TDD Green (Implementer) ──────────────────────────────────────────
phase(f"Implementer (TDD Green): {chunk_name}")

implementer = agent(
    prompt=(
        "You are a specialist Implementation Engineer. Write clean, minimal, spec-compliant "
        "production code to make the audited test suite pass. You are STRICTLY FORBIDDEN "
        "from weakening, skipping, or deleting existing test assertions to make tests pass."
    ),
    role=f"Implementer ({chunk_name})",
)

impl_res = await implementer(
    f"""Implement chunk: **{chunk_name}**.

Spec documents:
{specs_block}

Chunk scope:
{chunk_instructions}

Audited test files (DO NOT weaken assertions):
{test_res['test_files']}

Steps:
1. Read the spec sections and audited tests.
2. Implement the minimal, clean production code satisfying all contracts.
3. Run `{test_cmd}` and confirm all tests pass.
4. Call `finish` with `changed_files`, `tests_passed`, and a concise summary.""",
    schema=IMPL_SCHEMA,
)
log(f"Implementer changed {impl_res['changed_files']} (tests_passed={impl_res['tests_passed']})")

# ── Phase 4: Code Review + Fix Loop (Claude Official code-review Methodology) ─
phase(f"Code Review & Fix Loop: {chunk_name}")

review_res = None
for round_idx in range(1, max_review_rounds + 1):
    review_res = await agent(
        prompt=f"""You are a rigorous, read-only Code Reviewer (round {round_idx}/{max_review_rounds}).
Follow the `code-review` skill methodology (read `~/.gemini/config/skills/code-review/SKILL.md` if available):
- Inspect `git diff` plus changed files: {impl_res['changed_files']} and tests: {test_res['test_files']}.
- Read spec documents:
{specs_block}
- Check 4 vectors: (1) Spec & Guideline Compliance, (2) Bugs/Logic Flaws/Edge Cases, (3) Security/Isolation/Contract Boundaries, (4) Test Fidelity (verify no tests were weakened).
- Score every candidate finding 0–100 and DROP everything scoring < 80.
- Return `APPROVE` if zero findings >= 80, else `REQUEST_CHANGES` with only verified findings >= 80.""",
        schema=REVIEW_SCHEMA,
        role=f"Code Reviewer R{round_idx}",
        type_name="research",
    )
    log(f"Code Review R{round_idx}: {review_res['verdict']} ({len(review_res['findings'])} findings >= 80)")
    if review_res["verdict"] == "APPROVE":
        break
    if round_idx < max_review_rounds:
        impl_res = await implementer(
            f"""Fix all verified code-review findings (confidence >= 80) below, do NOT weaken tests, and re-run `{test_cmd}` to verify green:
{review_res['findings']}""",
            schema=IMPL_SCHEMA,
        )
        log(f"Implementer Fix R{round_idx}: tests_passed={impl_res['tests_passed']}")

del implementer

{
    "chunk_name": chunk_name,
    "status": review_res["verdict"],
    "test_files": test_res["test_files"],
    "changed_files": impl_res["changed_files"],
    "tests_passed": impl_res["tests_passed"],
    "remaining_findings": review_res["findings"],
    "summary": review_res["summary"],
}
