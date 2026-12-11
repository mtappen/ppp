"""Zero-LLM fast-path action router for PolicyHarness.

Delegates nominal observations to pure BeliefState-only core tools.
"""

from __future__ import annotations

from typing import Any

from policy.core_tools.baseline_scoop import plan_baseline_scoop


def select_action(belief: dict[str, Any]) -> dict[str, Any]:
    """Select the next macro tool call from a JSON-safe BeliefState dict."""
    return plan_baseline_scoop(belief)
