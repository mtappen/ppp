"""Pure BeliefState-only baseline scoop planner.

Grounded in simulation/docs/experimentation_architecture.md (§3.1, §5).
Never inspects or branches on scenario names or hidden food physics.
"""

from __future__ import annotations

import math
from typing import Any


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def plan_baseline_scoop(belief: dict[str, Any]) -> dict[str, Any]:
    """Plan a reachable scoop stroke purely from the JSON-safe BeliefState dict.

    Returns either an ``execute_scoop_stroke`` action dict or a ``safe_halt``
    action dict when no valid pan heightmap cells are available.
    """
    heightmap = belief.get("pan_heightmap_m")
    valid_mask = belief.get("pan_valid_mask")
    bounds = belief.get("pan_grid_bounds_m")

    if (
        not isinstance(heightmap, list)
        or not isinstance(valid_mask, list)
        or not isinstance(bounds, (list, tuple))
        or len(bounds) != 4
        or len(heightmap) == 0
    ):
        return {
            "tool": "safe_halt",
            "args": {"reason": "Invalid or missing pan heightmap observation"},
        }

    rows = len(heightmap)
    cols = len(heightmap[0]) if isinstance(heightmap[0], list) else 0
    if cols == 0 or len(valid_mask) != rows:
        return {
            "tool": "safe_halt",
            "args": {"reason": "Malformed pan heightmap or validity mask"},
        }

    xmin = _safe_float(bounds[0])
    xmax = _safe_float(bounds[1])
    ymin = _safe_float(bounds[2])
    ymax = _safe_float(bounds[3])
    if xmin is None or xmax is None or ymin is None or ymax is None or xmax <= xmin or ymax <= ymin:
        return {
            "tool": "safe_halt",
            "args": {"reason": "Invalid pan grid bounds"},
        }

    # Find highest valid finite cell in pan_heightmap_m
    best_h = -1.0
    best_r = -1
    best_c = -1
    for r in range(rows):
        h_row = heightmap[r]
        m_row = valid_mask[r]
        if not isinstance(h_row, list) or not isinstance(m_row, list) or len(h_row) != cols or len(m_row) != cols:
            continue
        for c in range(cols):
            if not bool(m_row[c]):
                continue
            val = _safe_float(h_row[c])
            if val is None:
                continue
            if val > best_h:
                best_h = val
                best_r = r
                best_c = c

    if best_r < 0 or best_c < 0:
        return {
            "tool": "safe_halt",
            "args": {"reason": "No valid pan heightmap cells observed"},
        }

    # Convert peak cell to world meters
    peak_x = xmin + (best_c + 0.5) / cols * (xmax - xmin)
    peak_y = ymin + (best_r + 0.5) / rows * (ymax - ymin)
    peak_h = max(0.0, best_h)

    pan_pose = belief.get("pan_pose_m")
    pan_floor_z = 0.118
    if isinstance(pan_pose, (list, tuple)) and len(pan_pose) >= 3:
        z_val = _safe_float(pan_pose[2])
        if z_val is not None:
            pan_floor_z = z_val

    bowl_pose = belief.get("bowl_pose_m")
    bowl_x, bowl_y, bowl_z = 0.0, -0.115, 0.094
    if isinstance(bowl_pose, (list, tuple)) and len(bowl_pose) >= 3:
        bx = _safe_float(bowl_pose[0])
        by = _safe_float(bowl_pose[1])
        bz = _safe_float(bowl_pose[2])
        if bx is not None and by is not None and bz is not None:
            bowl_x, bowl_y, bowl_z = bx, by, bz

    target_mass_g = _safe_float(belief.get("target_mass_g"))
    if target_mass_g is None or target_mass_g <= 0.0:
        target_mass_g = 50.0
    raw_scoop_idx = belief.get("target_scoop_index", 0)
    if isinstance(raw_scoop_idx, (int, float)) and not isinstance(raw_scoop_idx, bool):
        scoop_idx = max(0, int(raw_scoop_idx))
    else:
        scoop_idx = 0
    target_cum_g = target_mass_g * float(scoop_idx + 1)
    bowl_mass_g = _safe_float(belief.get("bowl_mass_g"))
    current_mass_g = bowl_mass_g if bowl_mass_g is not None else 0.0
    remaining_g = max(0.0, target_cum_g - current_mass_g)
    mass_ratio = min(1.0, max(0.15, remaining_g / target_mass_g))

    # Adapt drag length and entry depth for top-up strokes with spoon cup & handle clearance
    desired_drag = 0.025 + 0.025 * mass_ratio
    margin_x = min(0.030, 0.22 * (xmax - xmin))
    # Account for ~35mm spoon cup overhang past spoon_tip (-Y) to clear back divider
    margin_y_back = min(0.055, 0.34 * (ymax - ymin))
    # Keep spoon tip back of pan_wall_back (y=-0.240) and bowl_wall (y=-0.215) so handle clears both rims
    margin_y_front = min(0.055, 0.34 * (ymax - ymin))

    entry_x = min(xmax - margin_x, max(xmin + margin_x, peak_x))
    # Spoon drags forward along -Y: center [entry_y - drag_len, entry_y] on peak_y
    entry_y = peak_y + 0.50 * desired_drag
    entry_y = min(ymax - margin_y_front, max(ymin + margin_y_back + 0.015, entry_y))

    max_drag_avail = max(0.015, entry_y - (ymin + margin_y_back))
    drag_len = min(desired_drag, max_drag_avail)

    # Higher (shallower) entry when remaining mass is small; keep tilted cup above pan floor & handle above rim
    depth_frac = 0.10 + 0.25 * (1.0 - mass_ratio)
    entry_z = pan_floor_z + 0.034 + depth_frac * peak_h
    entry_z = min(min(pan_floor_z + 0.055, 0.175), max(pan_floor_z + 0.032, entry_z))

    drop_z = max(bowl_z + 0.125, 0.220)

    return {
        "tool": "execute_scoop_stroke",
        "args": {
            "entry_x": float(entry_x),
            "entry_y": float(entry_y),
            "entry_z": float(entry_z),
            "approach_pitch": -0.45,
            "drag_len": float(drag_len),
            "lift_pitch_rate": 0.72,
            "drop_x": float(bowl_x),
            "drop_y": float(bowl_y),
            "drop_z": float(drop_z),
            "pour_angle": 0.72,
            "shake_amp": 0.10,
            "shake_hz": 3.5,
        },
    }
