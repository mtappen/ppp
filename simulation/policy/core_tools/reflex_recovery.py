"""Pure BeliefState-only reflex recovery planner.

Adapts stroke parameters in response to prior abort_cause without inspecting
hidden physics or external identifiers.
"""

from __future__ import annotations

from typing import Any

from policy.core_tools.baseline_scoop import plan_baseline_scoop


def plan_recovery_action(belief: dict[str, Any]) -> dict[str, Any]:
    """Plan a recovery scoop stroke from a JSON-safe BeliefState dict.

    Returns ``safe_halt`` when the underlying heightmap observation is invalid.
    """
    base_action = plan_baseline_scoop(belief)
    if base_action.get("tool") != "execute_scoop_stroke":
        return base_action

    args = dict(base_action["args"])
    bounds = belief.get("pan_grid_bounds_m") or [-0.068, 0.068, -0.425, -0.258]
    xmin, xmax, ymin, ymax = (float(v) for v in bounds)
    pan_cx = 0.5 * (xmin + xmax)
    pan_cy = 0.5 * (ymin + ymax)
    margin_y_back = min(0.055, 0.34 * (ymax - ymin))

    abort_cause = str(belief.get("abort_cause", "NONE") or "NONE")

    if abort_cause == "FORCE_LIMIT":
        args["entry_z"] = min(0.178, float(args["entry_z"]) + 0.004)
        entry_y = float(args["entry_y"])
        entry_y = entry_y + 0.35 * (pan_cy - entry_y)
        args["entry_y"] = entry_y
        args["drag_len"] = min(float(args["drag_len"]), max(0.015, entry_y - (ymin + margin_y_back)))
        args["approach_pitch"] = max(-0.65, float(args["approach_pitch"]) - 0.08)
    elif abort_cause in ("JOINT_LIMIT", "IK_SINGULARITY"):
        entry_x = float(args["entry_x"])
        entry_y = float(args["entry_y"])
        args["entry_x"] = entry_x + 0.40 * (pan_cx - entry_x)
        args["entry_y"] = entry_y + 0.40 * (pan_cy - entry_y)
        args["drag_len"] = min(
            float(args["drag_len"]),
            max(0.015, args["entry_y"] - (ymin + margin_y_back)),
        )
        args["approach_pitch"] = -0.30
        args["drop_z"] = 0.210
    else:
        entry_x = float(args["entry_x"])
        entry_y = float(args["entry_y"])
        args["entry_x"] = entry_x + 0.30 * (pan_cx - entry_x)
        args["entry_y"] = entry_y + 0.30 * (pan_cy - entry_y)
        args["entry_z"] = min(0.178, float(args["entry_z"]) + 0.004)
        args["drag_len"] = min(
            max(0.015, 0.85 * float(args["drag_len"])),
            max(0.015, args["entry_y"] - (ymin + margin_y_back)),
        )

    return {"tool": "execute_scoop_stroke", "args": args}
