"""Zero-LLM fast-path action router for PolicyHarness.

Delegates nominal observations to pure BeliefState-only core tools.
"""

from __future__ import annotations

from typing import Any

from policy.core_tools.baseline_scoop import plan_baseline_scoop
from policy.core_tools.reflex_recovery import plan_recovery_action


def select_action(belief: dict[str, Any]) -> dict[str, Any]:
    """Select the next macro tool call from a JSON-safe BeliefState dict."""
    abort_cause = str(belief.get("abort_cause", "NONE") or "NONE")
    if abort_cause != "NONE":
        return plan_recovery_action(belief)
    return plan_baseline_scoop(belief)
