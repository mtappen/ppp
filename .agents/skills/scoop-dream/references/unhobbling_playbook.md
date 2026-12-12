# Living Harness & Prompt Unhobbling Playbook (Robotics Edition)

- **Last Refreshed:** 2026-12-12
- **Adapted From:** `BoardGameBuilder/.agents/skills/bgb-dream/references/unhobbling_playbook.md` & Lance Martin (Anthropic), *"Unhobbling Agent Harnesses"* (Dec 2026).
- **Maintenance Rule:** Keep concise and pruned during every `scoop-dream` cycle—never append-only.

---

## 1. Anti-Patterns to Hunt & Strip

1. **Narrow, Over-Engineered Action Wrappers:** Forcing a policy agent through rigid fixed-template macros (e.g., 12-knob scripted scoop templates) when expressive, safe primitives (e.g., arbitrary `C²` waypoint trajectories `execute_waypoints`) let the agent invent better scooping, scraping, and pouring motions directly.
2. **Over-Prescriptive Process Guidance ("How" Instead of "What"):** Long procedural recipes in `scratch_skills/` micromanaging exact angles/numbers instead of stating physical geometry, outcomes, and invariants.
3. **Zero-Tolerance Hair-Trigger Reflexes:** Safety reflexes that abort on harmless millimeter compliance/overshoot rather than genuine hardware crashes/jams—blocking valid trajectories before they can finish.
4. **Per-Step / Mid-Sprint LLM Judges & Verification Rituals:** Running heavy VLM judges or 6-agent review committees mid-sprint instead of at wave promotion boundaries.
5. **Verdict-First Rigid JSON Schemas:** Putting `winner`/`approved`/`score` before `reason`/`findings` in constrained schemas (always put evidence/analysis before verdict).
6. **Hidden or Undersized Budgets & Context Bloat:** Dumping full 24×24 raw arrays or giant transcripts when compact `BeliefState` summaries + targeted failure slices give clearer signal.
7. **Instruction Boosters ("Hype Words"):** Blanket ALL-CAPS warnings (`CRITICAL`, `NEVER FORGET`) that bloat context without improving control accuracy.

---

## 2. Non-Negotiable Guardrails to Preserve

Unhobbling never removes real physics or evaluation integrity. Always keep:
- **Physical Environment Realism:** True CAD joint stops, actuator `forcerange`, container/pan geometry, and cohesive DEM physics.
- **Hard Write-Scope & Observation Isolation:** Builder cannot edit `scoop_sim/`, `configs/objective_prompt.md`, or read `$SCOOP_SIM_HOLDOUT_DIR`; policy never sees `on_spoon_g` or hidden `FoodPreset` physics.
- **Independent Macro-Boundary Evaluation:** Deterministic Class 0/1 gates + blinded wave-boundary Judge.
- **Human-in-the-Loop Governance:** Human approval for `objective_prompt.md` revisions and periodic Judge calibration.
