"""Unit tests for policy/core_tools/baseline_scoop.py and policy/core_tools/router.py.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§2, §3.1, §5)
  - simulation/docs/experimentation_milestones.md (M1)
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pytest

from policy.core_tools.baseline_scoop import plan_baseline_scoop
from policy.core_tools.router import select_action

SIM_ROOT = Path(__file__).resolve().parents[2]
CORE_TOOLS_DIR = SIM_ROOT / "policy" / "core_tools"

ACTIVE_BOUNDS = (-0.068, 0.068, -0.425, -0.258)
PAN_FLOOR_Z = 0.118
BOWL_POSE = (0.0, -0.115, 0.094, 0.0)

REQUIRED_STROKE_ARGS: tuple[str, ...] = (
    "entry_x",
    "entry_y",
    "entry_z",
    "approach_pitch",
    "drag_len",
    "lift_pitch_rate",
    "drop_x",
    "drop_y",
    "drop_z",
    "pour_angle",
)

FORBIDDEN_SCENARIO_LITERALS: tuple[str, ...] = (
    "scenario_id",
    "01_dry_beans_uniform",
    "02_cooked_beans_uniform",
    "03_cooked_beans_corner",
    "04_sticky_beans_mound",
    "05_jasmine_rice_uniform",
    "06_cooked_beans_depleted",
    "dry_beans",
    "cooked_black_beans",
    "sticky_black_beans",
    "cooked_jasmine_rice",
)


def _cell_center_xy(
    row: int,
    col: int,
    *,
    rows: int = 24,
    cols: int = 24,
    bounds: tuple[float, float, float, float] = ACTIVE_BOUNDS,
) -> tuple[float, float]:
    xmin, xmax, ymin, ymax = bounds
    x = xmin + (col + 0.5) / cols * (xmax - xmin)
    y = ymin + (row + 0.5) / rows * (ymax - ymin)
    return x, y


def _make_belief(
    *,
    heightmap: list[list[float | None]] | None = None,
    valid_mask: list[list[bool]] | None = None,
    bounds: tuple[float, float, float, float] = ACTIVE_BOUNDS,
    target_mass_g: float = 50.0,
    tolerance_g: float = 5.0,
    bowl_mass_g: float | None = 0.0,
    last_scoop_delta_g: float | None = None,
    stroke_index: int = 0,
    abort_cause: str = "NONE",
) -> dict[str, Any]:
    rows, cols = 24, 24
    if heightmap is None:
        heightmap = [[0.012 for _ in range(cols)] for _ in range(rows)]
    if valid_mask is None:
        valid_mask = [[True for _ in range(cols)] for _ in range(rows)]
    return {
        "pan_heightmap_m": heightmap,
        "pan_valid_mask": valid_mask,
        "pan_grid_bounds_m": list(bounds),
        "capture_arm_clear": True,
        "pan_pose_m": [0.0, -0.34, PAN_FLOOR_Z, 0.0],
        "bowl_pose_m": list(BOWL_POSE),
        "joint_q": [0.0, -0.10, -0.60, 0.0, -0.40, 0.0],
        "joint_q_err": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "target_mass_g": target_mass_g,
        "tolerance_g": tolerance_g,
        "target_scoop_index": 0,
        "multi_scoop_k": 1,
        "bowl_mass_g": bowl_mass_g,
        "last_scoop_delta_g": last_scoop_delta_g,
        "stroke_index": stroke_index,
        "elapsed_s": 0.0,
        "abort_cause": abort_cause,
    }


def _assert_valid_stroke_action(action: dict[str, Any]) -> dict[str, float]:
    assert isinstance(action, dict)
    assert action.get("tool") == "execute_scoop_stroke"
    args = action.get("args")
    assert isinstance(args, dict)
    for key in REQUIRED_STROKE_ARGS:
        assert key in args, f"Missing required stroke arg: {key}"
        val = args[key]
        assert isinstance(val, (int, float)) and not isinstance(val, bool)
        assert math.isfinite(float(val)), f"Non-finite stroke arg {key}={val}"
    # Strict JSON-safe check
    json.dumps(action, allow_nan=False)
    return args


class TestBaselineScoopPlanner:
    def test_targets_peak_in_world_meters(self) -> None:
        """Planner locates the food heightmap peak in world meters and targets the bowl."""
        hm_right = [[0.005 for _ in range(24)] for _ in range(24)]
        peak_row_r, peak_col_r = 8, 18
        hm_right[peak_row_r][peak_col_r] = 0.032
        peak_x_r, peak_y_r = _cell_center_xy(peak_row_r, peak_col_r)

        action_r = plan_baseline_scoop(_make_belief(heightmap=hm_right))
        args_r = _assert_valid_stroke_action(action_r)

        xmin, xmax, ymin, ymax = ACTIVE_BOUNDS
        assert xmin <= args_r["entry_x"] <= xmax
        assert ymin <= args_r["entry_y"] <= ymax
        assert PAN_FLOOR_Z <= args_r["entry_z"] < 0.185
        assert args_r["drag_len"] > 0.0
        assert abs(args_r["entry_x"] - peak_x_r) <= 0.025
        # Drag path should pass near/through the peak Y coordinate
        assert args_r["entry_y"] <= peak_y_r + 0.035
        assert args_r["entry_y"] + args_r["drag_len"] >= peak_y_r - 0.035
        # Drop targets bowl pose
        assert abs(args_r["drop_x"] - BOWL_POSE[0]) <= 0.03
        assert abs(args_r["drop_y"] - BOWL_POSE[1]) <= 0.03

        # Shift peak to the opposite side (negative X) and verify entry_x tracks it
        hm_left = [[0.005 for _ in range(24)] for _ in range(24)]
        peak_row_l, peak_col_l = 12, 5
        hm_left[peak_row_l][peak_col_l] = 0.034
        peak_x_l, _ = _cell_center_xy(peak_row_l, peak_col_l)

        action_l = plan_baseline_scoop(_make_belief(heightmap=hm_left))
        args_l = _assert_valid_stroke_action(action_l)
        assert abs(args_l["entry_x"] - peak_x_l) <= 0.025
        assert args_l["entry_x"] < 0.0 < args_r["entry_x"]

    def test_handles_none_and_false_masked_cells(self) -> None:
        """Planner ignores None cells and pan_valid_mask=False spikes without crashing."""
        hm: list[list[float | None]] = [[0.004 for _ in range(24)] for _ in range(24)]
        mask = [[True for _ in range(24)] for _ in range(24)]

        # Inject masked bogus spikes on the right side (+X)
        for r in range(24):
            for c in range(14, 24):
                hm[r][c] = 0.25
                mask[r][c] = False

        # Inject JSON-serialized None (NaN) cells with mask=True
        for r in range(0, 6):
            for c in range(0, 12):
                hm[r][c] = None

        # Place genuine valid peak on the left side (-X)
        valid_r, valid_c = 10, 5
        hm[valid_r][valid_c] = 0.028
        mask[valid_r][valid_c] = True
        peak_x, _ = _cell_center_xy(valid_r, valid_c)

        action = plan_baseline_scoop(_make_belief(heightmap=hm, valid_mask=mask))
        args = _assert_valid_stroke_action(action)
        assert abs(args["entry_x"] - peak_x) <= 0.025
        assert args["entry_x"] < 0.0

    def test_adapts_on_top_up_strokes(self) -> None:
        """Top-up stroke with small remaining mass adjusts depth or drag length vs full scoop."""
        hm = [[0.022 for _ in range(24)] for _ in range(24)]
        hm[10][12] = 0.030

        full_action = plan_baseline_scoop(
            _make_belief(heightmap=hm, target_mass_g=50.0, bowl_mass_g=0.0, stroke_index=0)
        )
        topup_action = plan_baseline_scoop(
            _make_belief(heightmap=hm, target_mass_g=50.0, bowl_mass_g=40.0, stroke_index=1)
        )
        full_args = _assert_valid_stroke_action(full_action)
        topup_args = _assert_valid_stroke_action(topup_action)

        # Lighter top-up should either enter higher (shallower) or drag a shorter distance
        assert (topup_args["entry_z"] > full_args["entry_z"]) or (
            topup_args["drag_len"] < full_args["drag_len"]
        )

    def test_handles_none_bowl_mass_gracefully(self) -> None:
        """When bowl scale is disabled (bowl_mass_g=None), planner still produces a valid stroke."""
        hm = [[0.018 for _ in range(24)] for _ in range(24)]
        action = plan_baseline_scoop(_make_belief(heightmap=hm, bowl_mass_g=None))
        _assert_valid_stroke_action(action)

    def test_multi_scoop_uses_cumulative_target_mass(self) -> None:
        """On target_scoop_index >= 1, remaining mass uses cumulative target_mass_g * (idx + 1)."""
        hm = [[0.022 for _ in range(24)] for _ in range(24)]
        hm[10][12] = 0.030

        b0 = _make_belief(heightmap=hm, target_mass_g=50.0, bowl_mass_g=0.0, stroke_index=0)
        b1 = _make_belief(heightmap=hm, target_mass_g=50.0, bowl_mass_g=50.0, stroke_index=1)
        b1["target_scoop_index"] = 1
        b1["multi_scoop_k"] = 3

        a0 = _assert_valid_stroke_action(plan_baseline_scoop(b0))
        a1 = _assert_valid_stroke_action(plan_baseline_scoop(b1))

        assert a1["entry_z"] == pytest.approx(a0["entry_z"], abs=1e-6)
        assert a1["drag_len"] == pytest.approx(a0["drag_len"], abs=1e-6)

    def test_safe_halts_when_mask_all_false(self) -> None:
        """All-False pan_valid_mask returns a clean safe_halt action."""
        mask = [[False for _ in range(24)] for _ in range(24)]
        action = plan_baseline_scoop(_make_belief(valid_mask=mask))
        assert action.get("tool") == "safe_halt"
        args = action.get("args")
        assert isinstance(args, dict)
        assert isinstance(args.get("reason"), str) and len(args["reason"].strip()) > 0

    def test_safe_halts_when_all_heightmap_cells_none(self) -> None:
        """All-None heightmap (e.g. total depth blackout) returns safe_halt even if mask is True."""
        hm: list[list[float | None]] = [[None for _ in range(24)] for _ in range(24)]
        action = plan_baseline_scoop(_make_belief(heightmap=hm))
        assert action.get("tool") == "safe_halt"
        assert isinstance(action.get("args", {}).get("reason"), str)


class TestRouterAndAstHygiene:
    def test_router_select_action_nominal_and_halt(self) -> None:
        """router.select_action delegates to plan_baseline_scoop for nominal and halt cases."""
        nominal_action = select_action(_make_belief())
        _assert_valid_stroke_action(nominal_action)

        all_false = [[False for _ in range(24)] for _ in range(24)]
        halt_action = select_action(_make_belief(valid_mask=all_false))
        assert halt_action.get("tool") == "safe_halt"
        assert isinstance(halt_action.get("args", {}).get("reason"), str)

    @pytest.mark.parametrize("filename", ["baseline_scoop.py", "router.py"])
    def test_zero_scenario_id_branching_in_core_tools(self, filename: str) -> None:
        """AST audit ensures core_tools contain zero scenario_id or food-preset branching."""
        src_path = CORE_TOOLS_DIR / filename
        assert src_path.is_file(), f"Expected core tool file: {src_path}"
        source = src_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(src_path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                lower_val = node.value.lower()
                for forbidden in FORBIDDEN_SCENARIO_LITERALS:
                    assert forbidden not in lower_val, (
                        f"Forbidden literal {forbidden!r} found in {filename}: {node.value!r}"
                    )
            elif isinstance(node, ast.Name):
                assert node.id != "scenario_id", f"Forbidden identifier 'scenario_id' in {filename}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "scenario_id", f"Forbidden attribute 'scenario_id' in {filename}"
