"""Stateless experimentation guardrails, recovery primitives, and wave reporting.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§8)
  - simulation/docs/experimentation_milestones.md (M3)
  - simulation/docs/experimentation_requirements.md (§2.2, §2.3, §6.3)
  - simulation/configs/experimentation.yaml
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import scoop_sim.scenarios as scenarios_mod
from scoop_sim.env import ScoopEnv
from scoop_sim.eval import (
    TrialEval,
    compute_contrastive_diffs,
    evaluate_trial,
    load_experimentation_config,
)
from scoop_sim.judge import append_anchor_label
from scoop_sim.scenarios import ScenarioSpec
from scoop_sim.tracing import _extract_cmd_name_and_kwargs, _spec_from_dict, load_trace

_ALLOWED_WRITE_PREFIXES: tuple[str, ...] = (
    "simulation/policy/",
    "simulation/tests/policy/",
)

_PROPOSED_OBJECTIVE_PROMPT_PATH = "simulation/policy/proposed_objective_prompt.md"

_FORBIDDEN_CORE_TOKENS: tuple[str, ...] = (
    "scenario_id",
    "dry_beans",
    "cooked_black_beans",
    "sticky_black_beans",
    "cooked_jasmine_rice",
)

_VALID_TRIAGE_VERDICTS: frozenset[str] = frozenset({"scenario_defect", "keep"})

_FEEDBACK_ROUTES: dict[str, str] = {
    "hint": "sprint_hypothesis_queue",
    "anchor": "judge_anchors_jsonl",
    "scenario_defect": "quarantine_triage_queue",
    "global_principle": "proposed_objective_prompt_queue",
}

DEFAULT_PROBE_DELTAS: tuple[dict[str, float], ...] = (
    {"lift_pitch_rate": 0.15},
    {"lift_pitch_rate": -0.15},
    {"drag_len": 0.015},
    {"drag_len": -0.015},
    {"entry_z": -0.004},
    {"pour_angle": 0.12},
)


# ---------------------------------------------------------------------------
# 1. Write-Scope Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WriteScopeResult:
    """Result of validating git diff write scope against allowed policy paths."""

    ok: bool
    violations: tuple[str, ...]
    changed_files: tuple[str, ...]
    prompt_edit_proposed: bool


def check_write_scope(
    repo_root: Path | str,
    base_ref: str,
    head_ref: str = "HEAD",
) -> WriteScopeResult:
    """Run `git diff --name-only <base_ref>..<head_ref>` and enforce policy write scope.

    Hard-rejects any modified file outside `simulation/policy/` and `simulation/tests/policy/`.
    Flags `prompt_edit_proposed=True` if `simulation/policy/proposed_objective_prompt.md` changed.
    """
    repo = Path(repo_root).resolve()
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}..{head_ref}"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    changed = [
        line.strip().replace("\\", "/")
        for line in proc.stdout.splitlines()
        if line.strip()
    ]
    violations = [
        rel
        for rel in changed
        if not any(rel.startswith(prefix) for prefix in _ALLOWED_WRITE_PREFIXES)
    ]
    prompt_edit_proposed = _PROPOSED_OBJECTIVE_PROMPT_PATH in changed
    return WriteScopeResult(
        ok=len(violations) == 0,
        violations=tuple(violations),
        changed_files=tuple(changed),
        prompt_edit_proposed=prompt_edit_proposed,
    )


def extract_git_changed_symbols(
    repo_root: Path | str,
    base_ref: str,
    head_ref: str = "HEAD",
) -> list[tuple[str, str]]:
    """Extract changed/added top-level Python (file, symbol) tuples between git refs.

    Inspects `git diff --name-only <base_ref>..<head_ref>` for `.py` files and compares
    top-level function/class AST definitions between `base_ref` and `head_ref`.
    Falls back to `(rel_path, "<module>")` if a file is deleted, unparseable, or has
    only module-level changes.
    """
    repo = Path(repo_root).resolve()
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}..{head_ref}"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    py_files = [
        line.strip().replace("\\", "/")
        for line in proc.stdout.splitlines()
        if line.strip().endswith(".py")
    ]

    def _git_show(ref: str, rel_path: str) -> str | None:
        show = subprocess.run(
            ["git", "show", f"{ref}:{rel_path}"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
        if show.returncode != 0:
            return None
        return show.stdout

    def _top_level_defs(source: str) -> dict[str, str] | None:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return None
        defs: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs[node.name] = ast.dump(node, include_attributes=False)
        return defs

    results: list[tuple[str, str]] = []
    for rel in py_files:
        head_src = _git_show(head_ref, rel)
        if head_src is None:
            results.append((rel, "<module>"))
            continue

        head_defs = _top_level_defs(head_src)
        if head_defs is None:
            results.append((rel, "<module>"))
            continue

        base_src = _git_show(base_ref, rel)
        base_defs: dict[str, str] = {}
        if base_src is not None:
            parsed_base = _top_level_defs(base_src)
            if parsed_base is not None:
                base_defs = parsed_base

        changed_names: list[str] = [
            name for name, dump in head_defs.items() if base_defs.get(name) != dump
        ]
        for name in base_defs:
            if name not in head_defs:
                changed_names.append(name)

        if changed_names:
            for name in changed_names:
                results.append((rel, name))
        else:
            results.append((rel, "<module>"))

    return results


# ---------------------------------------------------------------------------
# 2. Compression Gate (AST Lint, Scratch Cap & 2-Wave Survival)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompressionGateResult:
    """Result of core_tools AST lint, scratch_skills cap, and 2-wave survival ledger check."""

    ok: bool
    ast_violations: tuple[str, ...]
    scratch_skill_count: int
    max_scratch_skills: int
    ready_for_graduation: tuple[str, ...]


def _check_token_violation(text: str) -> str | None:
    lower = text.lower()
    for token in _FORBIDDEN_CORE_TOKENS:
        if token in lower:
            return f"forbidden token {token!r}"
    if lower.endswith(".yaml") or lower.endswith(".yml"):
        return f"scenario YAML literal {text!r}"
    return None


def _lint_core_tool_ast(py_file: Path) -> list[str]:
    violations: list[str] = []
    try:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError as exc:
        return [f"{py_file.name}: SyntaxError: {exc}"]

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, ast.Name):
            reason = _check_token_violation(node.id)
            if reason:
                violations.append(f"{py_file.name}:{lineno}: identifier {node.id!r} ({reason})")
        elif isinstance(node, ast.arg):
            reason = _check_token_violation(node.arg)
            if reason:
                violations.append(f"{py_file.name}:{lineno}: argument {node.arg!r} ({reason})")
        elif isinstance(node, ast.Attribute):
            reason = _check_token_violation(node.attr)
            if reason:
                violations.append(f"{py_file.name}:{lineno}: attribute {node.attr!r} ({reason})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            reason = _check_token_violation(node.name)
            if reason:
                violations.append(f"{py_file.name}:{lineno}: definition {node.name!r} ({reason})")
        elif isinstance(node, ast.keyword) and node.arg is not None:
            reason = _check_token_violation(node.arg)
            if reason:
                violations.append(f"{py_file.name}:{lineno}: keyword {node.arg!r} ({reason})")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            reason = _check_token_violation(node.value)
            if reason:
                violations.append(f"{py_file.name}:{lineno}: literal {node.value!r} ({reason})")

    return violations


def _load_skill_registry(registry_path: Path) -> dict[str, dict[str, Any]]:
    if not registry_path.is_file():
        return {}
    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    return dict(raw) if isinstance(raw, dict) else {}


def record_skill_survival(
    skill_registry_path: Path | str,
    skill_name: str,
    wave: int,
) -> dict[str, Any]:
    """Record that `skill_name` survived `wave` in `runs/skill_registry.json`."""
    reg_path = Path(skill_registry_path)
    registry = _load_skill_registry(reg_path)
    entry = dict(registry.get(skill_name, {}))
    waves = sorted({int(w) for w in entry.get("waves", [])} | {int(wave)})
    entry["waves"] = waves
    entry["wave_count"] = len(waves)
    entry["ready_for_graduation"] = len(waves) >= 2
    registry[skill_name] = entry

    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")
    return registry


def check_compression_gate(
    policy_root: Path | str,
    skill_registry_path: Path | str,
    max_scratch_skills: int = 5,
) -> CompressionGateResult:
    """Enforce core_tools AST hygiene, scratch_skills cap, and 2-wave graduation ledger."""
    root = Path(policy_root)
    core_dir = root / "core_tools"
    scratch_dir = root / "scratch_skills"

    ast_violations: list[str] = []
    if core_dir.is_dir():
        for py_file in sorted(core_dir.rglob("*.py")):
            ast_violations.extend(_lint_core_tool_ast(py_file))

    scratch_files: list[Path] = []
    if scratch_dir.is_dir():
        scratch_files = sorted(
            p for p in scratch_dir.glob("*.py") if p.name != "__init__.py"
        )
    scratch_count = len(scratch_files)

    registry = _load_skill_registry(Path(skill_registry_path))
    ready: list[str] = []
    for name, meta in sorted(registry.items()):
        if isinstance(meta, Mapping):
            waves = {int(w) for w in meta.get("waves", [])}
            if len(waves) >= 2:
                ready.append(str(name))

    ok = len(ast_violations) == 0 and scratch_count <= int(max_scratch_skills)
    return CompressionGateResult(
        ok=ok,
        ast_violations=tuple(ast_violations),
        scratch_skill_count=scratch_count,
        max_scratch_skills=int(max_scratch_skills),
        ready_for_graduation=tuple(ready),
    )


# ---------------------------------------------------------------------------
# 3. Evidence Quorum
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Bottleneck:
    """Actionable failure signature surfaced by Evidence Quorum."""

    signature: str
    count: int
    scenarios: tuple[str, ...]
    seeds: tuple[int, ...]
    is_class0: bool


@dataclass(frozen=True)
class QuorumResult:
    """Result of Evidence Quorum aggregation + self-contrastive kinematic diffs."""

    bottlenecks: tuple[Bottleneck, ...]
    signature_counts: dict[str, int]
    contrastive_diffs: dict[str, Any] | None


def _extract_failure_signatures(
    ev: TrialEval,
    *,
    tolerance_g: float,
    s_max_g: float,
    c_max_ns: float,
) -> list[str]:
    sigs: list[str] = []
    for v in ev.class0_violations:
        tag = str(v).split("=")[0].strip() or "VIOLATION"
        sigs.append(f"CLASS0:{tag}")

    if not ev.passed:
        if ev.portion_err_g > tolerance_g:
            if ev.target_total_g > 0.0 and ev.in_bowl_g < ev.target_total_g:
                sigs.append("UNDER_SCOOP")
            else:
                sigs.append("OVER_SCOOP")
        if ev.spilled_g > s_max_g:
            sigs.append("RIM_SPILL")
        if ev.peak_impulse_ns > c_max_ns:
            sigs.append("IMPULSE_EXCEEDED")
        if ev.reflex_triggered or ev.reflex_count > 0:
            sigs.append("REFLEX_TRIGGERED")
        if ev.abort_cause and ev.abort_cause != "NONE":
            sigs.append(f"ABORT:{ev.abort_cause}")
    return sigs


def compute_evidence_quorum(
    trial_evals: Sequence[TrialEval],
    *,
    cfg: Mapping[str, Any] | None = None,
    max_bottlenecks: int = 2,
) -> QuorumResult:
    """Aggregate recurring failure signatures into top 1-2 Sprint Bottlenecks.

    Class 0 violations bypass quorum immediately. All other signatures require
    recurrence across >= 2 distinct scenarios OR >= 2 distinct seeds of the same scenario.
    """
    resolved_cfg = dict(cfg) if cfg is not None else load_experimentation_config()
    c1 = resolved_cfg.get("class1", {}) if isinstance(resolved_cfg.get("class1"), Mapping) else {}
    tolerance_g = float(c1.get("tolerance_g", 5.0))
    s_max_g = float(c1.get("S_max_g", 3.0))
    c_max_ns = float(c1.get("C_max_ns", 2.5))

    sig_count: dict[str, int] = defaultdict(int)
    sig_scenarios: dict[str, set[str]] = defaultdict(set)
    sig_seeds_by_scenario: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    sig_all_seeds: dict[str, set[int]] = defaultdict(set)

    for ev in trial_evals:
        for sig in _extract_failure_signatures(
            ev, tolerance_g=tolerance_g, s_max_g=s_max_g, c_max_ns=c_max_ns
        ):
            sig_count[sig] += 1
            sig_scenarios[sig].add(ev.scenario_id)
            sig_seeds_by_scenario[sig][ev.scenario_id].add(int(ev.seed))
            sig_all_seeds[sig].add(int(ev.seed))

    actionable: list[Bottleneck] = []
    for sig, count in sig_count.items():
        is_c0 = sig.startswith("CLASS0:")
        n_scenarios = len(sig_scenarios[sig])
        max_seeds_same_scen = max(
            (len(seeds) for seeds in sig_seeds_by_scenario[sig].values()),
            default=0,
        )
        if is_c0 or n_scenarios >= 2 or max_seeds_same_scen >= 2:
            actionable.append(
                Bottleneck(
                    signature=sig,
                    count=count,
                    scenarios=tuple(sorted(sig_scenarios[sig])),
                    seeds=tuple(sorted(sig_all_seeds[sig])),
                    is_class0=is_c0,
                )
            )

    actionable.sort(
        key=lambda b: (
            0 if b.is_class0 else 1,
            -len(b.scenarios),
            -b.count,
            -len(b.seeds),
            b.signature,
        )
    )
    top_bottlenecks = tuple(actionable[: max(0, int(max_bottlenecks))])
    diffs = compute_contrastive_diffs(trial_evals) if trial_evals else None
    return QuorumResult(
        bottlenecks=top_bottlenecks,
        signature_counts=dict(sig_count),
        contrastive_diffs=diffs,
    )


# ---------------------------------------------------------------------------
# 4. 3-Wave Oscillation Lock
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OscillationResult:
    """Result of checking proposed changes/params against the 3-wave oscillation lock."""

    ok: bool
    conflicts: tuple[str, ...]
    window_waves: tuple[int, ...]


def _load_wave_history(history_path: Path) -> list[dict[str, Any]]:
    if not history_path.is_file():
        return []
    raw = json.loads(history_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    return sorted(
        (dict(item) for item in raw if isinstance(item, Mapping)),
        key=lambda x: int(x.get("wave", 0)),
    )


def record_wave_history(
    wave_history_path: Path | str,
    wave: int,
    changes: Sequence[tuple[str, str]],
    numeric_params: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Persist modified (file, symbol) pairs and numeric tool params for `wave`."""
    path = Path(wave_history_path)
    history = _load_wave_history(path)
    entry = {
        "wave": int(wave),
        "changes": [[str(f), str(sym)] for f, sym in changes],
        "numeric_params": {str(k): float(v) for k, v in (numeric_params or {}).items()},
    }
    history = [item for item in history if int(item.get("wave", -1)) != int(wave)]
    history.append(entry)
    history.sort(key=lambda x: int(x.get("wave", 0)))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf-8")
    return history


def check_oscillation_lock(
    wave_history_path: Path | str,
    current_changes: Sequence[tuple[str, str]],
    numeric_params: Mapping[str, float] | None = None,
    *,
    window_waves: int = 3,
    param_tol_frac: float = 0.10,
) -> OscillationResult:
    """Flag (file, symbol) reversals within the last 3 waves or numeric params returning
    within 10% of their w-2 or w-3 values.
    """
    history = _load_wave_history(Path(wave_history_path))
    if not history:
        return OscillationResult(ok=True, conflicts=(), window_waves=())

    recent = history[-int(window_waves) :]
    recent_wave_nums = tuple(int(item["wave"]) for item in recent)
    conflicts: list[str] = []

    # 1. Check (file, symbol) re-touch / revert within last 3 waves
    recent_symbols: dict[tuple[str, str], int] = {}
    for item in recent:
        w = int(item["wave"])
        for pair in item.get("changes", []):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                recent_symbols[(str(pair[0]), str(pair[1]))] = w

    for f_path, sym in current_changes:
        key = (str(f_path), str(sym))
        if key in recent_symbols:
            conflicts.append(
                f"Symbol oscillation: ({key[0]}, {key[1]}) already modified in wave {recent_symbols[key]}"
            )

    # 2. Check numeric params returning within param_tol_frac (10%) of w-2 or w-3
    #    (excluding w-1 = history[-1] so keeping a w-1 param unchanged is allowed).
    if numeric_params and len(history) >= 2:
        w1_params = history[-1].get("numeric_params", {})
        older_entries = history[max(0, len(history) - int(window_waves)) : -1]
        for param_name, raw_val in numeric_params.items():
            val = float(raw_val)
            # If unchanged from w-1, it is not moving back
            if param_name in w1_params and math.isclose(
                val, float(w1_params[param_name]), rel_tol=1e-9, abs_tol=1e-12
            ):
                continue
            for prev_entry in older_entries:
                prev_params = prev_entry.get("numeric_params", {})
                if param_name not in prev_params:
                    continue
                prev_val = float(prev_params[param_name])
                if abs(prev_val) <= 1e-12:
                    within = abs(val - prev_val) <= param_tol_frac
                else:
                    within = abs(val - prev_val) / abs(prev_val) <= param_tol_frac + 1e-12
                if within:
                    conflicts.append(
                        f"Param oscillation: {param_name}={val:.4g} returned within "
                        f"{param_tol_frac * 100:.0f}% of wave {prev_entry['wave']} value {prev_val:.4g}"
                    )
                    break

    return OscillationResult(
        ok=len(conflicts) == 0,
        conflicts=tuple(conflicts),
        window_waves=recent_wave_nums,
    )


# ---------------------------------------------------------------------------
# 5. Provisional Quarantine & Triage
# ---------------------------------------------------------------------------


def quarantine_scenario(
    scenario_path: Path | str,
    quarantine_dir: Path | str,
    wave: int,
    max_per_wave: int = 1,
) -> Path:
    """Provisionally quarantine a scenario YAML (capped at <= max_per_wave per wave)."""
    src = Path(scenario_path)
    q_dir = Path(quarantine_dir)
    q_dir.mkdir(parents=True, exist_ok=True)

    existing_for_wave = 0
    for yf in q_dir.glob("*.yaml"):
        raw_existing = yaml.safe_load(yf.read_text(encoding="utf-8"))
        if isinstance(raw_existing, Mapping) and int(raw_existing.get("quarantine_wave", -1)) == int(wave):
            existing_for_wave += 1

    if existing_for_wave >= int(max_per_wave):
        raise ValueError(
            f"Quarantine cap exceeded for wave {wave}: {existing_for_wave} >= max_per_wave={max_per_wave}"
        )

    raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Scenario YAML must be a mapping: {src}")

    raw["quarantine_status"] = "QUARANTINED_PENDING_HUMAN"
    raw["quarantine_wave"] = int(wave)

    dest = q_dir / src.name
    dest.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    src.unlink()
    return dest


def triage_quarantined(
    quarantine_dir: Path | str,
    scenario_id: str,
    verdict: str,
    *,
    restore_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Human triage for a provisionally quarantined scenario ('scenario_defect' or 'keep')."""
    if verdict not in _VALID_TRIAGE_VERDICTS:
        raise ValueError(
            f"Invalid triage verdict {verdict!r}; expected one of {sorted(_VALID_TRIAGE_VERDICTS)}"
        )

    q_dir = Path(quarantine_dir)
    match_path: Path | None = None
    match_raw: dict[str, Any] | None = None
    if q_dir.is_dir():
        for yf in sorted(q_dir.glob("*.yaml")):
            raw = yaml.safe_load(yf.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and (
                str(raw.get("scenario_id", "")) == str(scenario_id) or yf.stem == str(scenario_id)
            ):
                match_path = yf
                match_raw = raw
                break

    if match_path is None or match_raw is None:
        raise FileNotFoundError(
            f"Quarantined scenario {scenario_id!r} not found in {q_dir}"
        )

    if verdict == "scenario_defect":
        match_raw["quarantine_status"] = "CONFIRMED_SCENARIO_DEFECT"
        match_path.write_text(yaml.safe_dump(match_raw, sort_keys=False), encoding="utf-8")
        return {
            "scenario_id": str(scenario_id),
            "verdict": verdict,
            "quarantine_status": "CONFIRMED_SCENARIO_DEFECT",
            "path": str(match_path),
        }

    # verdict == "keep": restore to active directory
    target_dir = Path(restore_dir) if restore_dir is not None else q_dir.parent / "active"
    target_dir.mkdir(parents=True, exist_ok=True)
    match_raw.pop("quarantine_status", None)
    match_raw.pop("quarantine_wave", None)
    restored_path = target_dir / match_path.name
    restored_path.write_text(yaml.safe_dump(match_raw, sort_keys=False), encoding="utf-8")
    match_path.unlink()
    return {
        "scenario_id": str(scenario_id),
        "verdict": verdict,
        "quarantine_status": "RESTORED",
        "path": str(restored_path),
    }


def effective_wave_pass_rate(
    passed: int,
    total: int,
    pending_quarantine_count: int = 0,
) -> float:
    """Compute wave pass rate counting QUARANTINED_PENDING_HUMAN scenarios as fails."""
    denom = int(total) + int(pending_quarantine_count)
    if denom <= 0:
        return 0.0
    return float(passed) / float(denom)


# ---------------------------------------------------------------------------
# 6. On-Demand Rewind-and-Probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewindProbeResult:
    """Result of deterministic replay to t_rewind, snapshot restore, and local probe grid."""

    trace_path: str
    t_peak_event: float
    t_rewind: float
    bond_state_captured: bool
    passing_probes: int
    probe_results: tuple[dict[str, Any], ...]
    recommendation: str


def _apply_probe_delta(
    base_kwargs: Mapping[str, Any],
    delta: Mapping[str, float],
) -> dict[str, Any]:
    out = dict(base_kwargs)
    for k, dv in delta.items():
        if k in out and isinstance(out[k], (int, float)):
            new_val = float(out[k]) + float(dv)
            if k == "drag_len":
                new_val = max(0.01, new_val)
            elif k == "lift_pitch_rate":
                new_val = max(0.05, new_val)
            out[k] = new_val
    return out


def rewind_and_probe(
    trace_path: Path | str,
    t_offset_s: float = 0.5,
    probe_deltas: Sequence[Mapping[str, float]] | None = None,
    *,
    cfg: Mapping[str, Any] | None = None,
) -> RewindProbeResult:
    """Replay trace.json to t_rewind = max(0, t_peak_event - t_offset_s), capture env.snapshot()
    including DEM bond_state, and evaluate local perturbation probes.

    >= 1 passing probe -> 'EXPLOIT'; 0 passing -> 'EXPLORE'.
    """
    trace_p = Path(trace_path)
    manifest = load_trace(trace_p)
    spec = _spec_from_dict(manifest.scenario_spec)
    resolved_cfg = dict(cfg) if cfg is not None else load_experimentation_config()
    deltas = list(probe_deltas) if probe_deltas is not None else list(DEFAULT_PROBE_DELTAS)

    # Pass 1: Deterministically replay commands to locate t_peak_event and per-command end times
    env = ScoopEnv()
    env.reset(spec, seed=manifest.physics_seed)
    cmd_end_times: list[float] = []
    parsed_cmds: list[tuple[str, dict[str, Any]]] = []
    for cmd in manifest.commands:
        name, kwargs = _extract_cmd_name_and_kwargs(cmd)
        parsed_cmds.append((name, kwargs))
        if name == "execute_scoop_stroke":
            env.execute_scoop_stroke(**kwargs)
        elif name == "execute_shake_retry":
            env.execute_shake_retry(**kwargs)
        elif name == "safe_halt":
            cmd_end_times.append(float(env.get_ground_truth_metrics().get("elapsed_s", 0.0)))
            break
        cmd_end_times.append(float(env.get_ground_truth_metrics().get("elapsed_s", 0.0)))

    rec = env.get_rollout_recording()
    t_arr = np.asarray(rec.get("t", []), dtype=np.float64)
    peak_idx = int(rec.get("peak_indices", {}).get("peak_impulse_or_min_clearance_frame", 0))
    if t_arr.size > 0:
        peak_idx = int(np.clip(peak_idx, 0, t_arr.size - 1))
        t_peak_event = float(t_arr[peak_idx])
    else:
        t_peak_event = 0.0
    t_rewind = max(0.0, t_peak_event - float(t_offset_s))

    # Locate the scoop stroke index to perturb (first command ending after t_rewind, or last stroke)
    target_idx = 0
    for idx, (name, _) in enumerate(parsed_cmds):
        if name == "execute_scoop_stroke":
            target_idx = idx
            if idx < len(cmd_end_times) and cmd_end_times[idx] >= t_rewind:
                break

    # Pass 2: Replay up to target_idx and capture deterministic snapshot (including DEM bond_state)
    env.reset(spec, seed=manifest.physics_seed)
    base_work_j = 0.0
    base_abort_cause = "NONE"
    for idx in range(target_idx):
        name, kwargs = parsed_cmds[idx]
        if name == "execute_scoop_stroke":
            sr = env.execute_scoop_stroke(**kwargs)
            base_work_j += float(sr.mechanical_work_j)
            base_abort_cause = sr.abort_cause.value
        elif name == "execute_shake_retry":
            sr = env.execute_shake_retry(**kwargs)
            base_work_j += float(sr.mechanical_work_j)
            base_abort_cause = sr.abort_cause.value
        elif name == "safe_halt":
            break

    snap = env.snapshot()
    bond_state_captured = isinstance(snap.bond_state, np.ndarray)

    # Snapshot cumulative rollout recording buffers/scalars so probes stay isolated
    base_rec_t = list(env._rec_t)
    base_rec_qpos = list(env._rec_qpos)
    base_rec_impulse = list(env._rec_impulse)
    base_rec_rim_clearance = list(env._rec_rim_clearance)
    base_rec_phase_times = dict(env._rec_phase_times)
    base_rec_max_impulse = float(env._rec_max_impulse)
    base_rec_peak_ik_cond = float(env._rec_peak_ik_cond)
    base_rec_step_counter = int(env._rec_step_counter)

    # Pass 3: Evaluate perturbation grid from restored snapshot
    probe_results: list[dict[str, Any]] = []
    passing_probes = 0
    for delta in deltas:
        env.restore(snap)
        env._rec_t = list(base_rec_t)
        env._rec_qpos = list(base_rec_qpos)
        env._rec_impulse = list(base_rec_impulse)
        env._rec_rim_clearance = list(base_rec_rim_clearance)
        env._rec_phase_times = dict(base_rec_phase_times)
        env._rec_max_impulse = base_rec_max_impulse
        env._rec_peak_ik_cond = base_rec_peak_ik_cond
        env._rec_step_counter = base_rec_step_counter

        probe_peak_impulse = base_rec_max_impulse
        probe_work_j = base_work_j
        probe_abort_cause = base_abort_cause
        for idx in range(target_idx, len(parsed_cmds)):
            name, kwargs = parsed_cmds[idx]
            sr = None
            if idx == target_idx and name == "execute_scoop_stroke":
                perturbed = _apply_probe_delta(kwargs, delta)
                sr = env.execute_scoop_stroke(**perturbed)
            elif name == "execute_scoop_stroke":
                sr = env.execute_scoop_stroke(**kwargs)
            elif name == "execute_shake_retry":
                sr = env.execute_shake_retry(**kwargs)
            elif name == "safe_halt":
                break
            if sr is not None:
                probe_peak_impulse = max(probe_peak_impulse, float(sr.peak_non_scrape_impulse_ns))
                probe_work_j += float(sr.mechanical_work_j)
                if sr.abort_cause.value != "NONE":
                    probe_abort_cause = sr.abort_cause.value

        gt = env.get_ground_truth_metrics()
        gt["seed"] = manifest.physics_seed
        gt["peak_non_scrape_impulse_ns"] = probe_peak_impulse
        gt["mechanical_work_j"] = probe_work_j
        gt["abort_cause"] = probe_abort_cause
        probe_rec = env.get_rollout_recording()
        ev = evaluate_trial(gt, probe_rec, spec, resolved_cfg)
        if ev.passed:
            passing_probes += 1
        probe_results.append(
            {
                "delta": {str(k): float(v) for k, v in delta.items()},
                "passed": bool(ev.passed),
                "portion_err_g": float(ev.portion_err_g),
                "spilled_g": float(ev.spilled_g),
                "peak_impulse_ns": float(ev.peak_impulse_ns),
                "class0_violations": list(ev.class0_violations),
            }
        )

    recommendation = "EXPLOIT" if passing_probes >= 1 else "EXPLORE"
    return RewindProbeResult(
        trace_path=str(trace_p),
        t_peak_event=t_peak_event,
        t_rewind=t_rewind,
        bond_state_captured=bond_state_captured,
        passing_probes=passing_probes,
        probe_results=tuple(probe_results),
        recommendation=recommendation,
    )


# ---------------------------------------------------------------------------
# 7. Typed Human Feedback Router
# ---------------------------------------------------------------------------


def route_human_feedback(
    feedback_type: str,
    text: str,
    runs_dir: Path | str,
    *,
    trace_id: str | None = None,
    label: int | None = None,
    regime: str = "unknown",
    wave: int | None = None,
) -> dict[str, Any]:
    """Route typed human feedback (`hint`, `anchor`, `scenario_defect`, `global_principle`)."""
    if feedback_type not in _FEEDBACK_ROUTES:
        raise ValueError(
            f"Unsupported feedback_type {feedback_type!r}; expected one of {sorted(_FEEDBACK_ROUTES)}"
        )
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Feedback text must be a non-empty string")

    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)
    route = _FEEDBACK_ROUTES[feedback_type]

    if feedback_type == "anchor":
        anchor_label = 3 if label is None else int(label)
        anchor_entry = append_anchor_label(
            runs_path / "anchors.jsonl",
            trace_id=trace_id or "unspecified",
            label=anchor_label,
            regime=regime,
            notes=text.strip(),
        )
        return {
            "timestamp": anchor_entry["timestamp"],
            "feedback_type": "anchor",
            "route": route,
            "text": text.strip(),
            "anchor": anchor_entry,
        }

    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "feedback_type": feedback_type,
        "route": route,
        "text": text.strip(),
    }
    if wave is not None:
        record["wave"] = int(wave)

    log_path = runs_path / "feedback_log.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, allow_nan=False) + "\n")
    return record


# ---------------------------------------------------------------------------
# 8. Adversarial Next-Wave Scenario Generator
# ---------------------------------------------------------------------------


def _candidate_templates_for_bottleneck(
    wave_num: int,
    signature: str,
    idx_start: int,
) -> list[ScenarioSpec]:
    sig = signature.upper()
    if "UNDER_SCOOP" in sig:
        return [
            ScenarioSpec(
                scenario_id=f"w{wave_num}_adv_{idx_start:02d}_depleted_cooked",
                wave=wave_num,
                food_preset="cooked_black_beans",
                n_particles=220,
                fill_profile="depleted",
                scrape_remaining=True,
                target_mass_g=45.0,
                tolerance_g=5.0,
            ),
            ScenarioSpec(
                scenario_id=f"w{wave_num}_adv_{idx_start + 1:02d}_corner_sticky",
                wave=wave_num,
                food_preset="sticky_black_beans",
                n_particles=300,
                fill_profile="corner_back_left",
                target_mass_g=50.0,
                tolerance_g=5.0,
            ),
        ]
    if "RIM_SPILL" in sig or "OVER_SCOOP" in sig:
        return [
            ScenarioSpec(
                scenario_id=f"w{wave_num}_adv_{idx_start:02d}_rim_corner_rice",
                wave=wave_num,
                food_preset="cooked_jasmine_rice",
                n_particles=360,
                fill_profile="corner_front_right",
                target_mass_g=50.0,
                tolerance_g=5.0,
            ),
            ScenarioSpec(
                scenario_id=f"w{wave_num}_adv_{idx_start + 1:02d}_mound_dry",
                wave=wave_num,
                food_preset="dry_beans",
                n_particles=360,
                fill_profile="mound",
                target_mass_g=45.0,
                tolerance_g=5.0,
            ),
        ]
    return [
        ScenarioSpec(
            scenario_id=f"w{wave_num}_adv_{idx_start:02d}_crater_sticky",
            wave=wave_num,
            food_preset="sticky_black_beans",
            n_particles=320,
            fill_profile="crater",
            target_mass_g=50.0,
            tolerance_g=5.0,
        ),
        ScenarioSpec(
            scenario_id=f"w{wave_num}_adv_{idx_start + 1:02d}_corner_cooked",
            wave=wave_num,
            food_preset="cooked_black_beans",
            n_particles=320,
            fill_profile="corner_front_right",
            target_mass_g=50.0,
            tolerance_g=5.0,
        ),
    ]


def generate_next_wave_scenarios(
    wave_num: int,
    bottlenecks: Sequence[str | Bottleneck],
    out_dir: Path | str,
    *,
    check_feasibility: bool = True,
    seed: int = 42,
) -> list[Path]:
    """Synthesize candidate next-wave ScenarioSpec YAMLs targeting bottlenecks,
    gating every candidate through `scenarios.check_scenario_feasibility()`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sigs: list[str] = []
    for item in bottlenecks:
        if isinstance(item, Bottleneck):
            sigs.append(item.signature)
        else:
            sigs.append(str(item))
    if not sigs:
        sigs = ["GENERAL"]

    candidates: list[ScenarioSpec] = []
    idx = 1
    for sig in sigs:
        batch = _candidate_templates_for_bottleneck(int(wave_num), sig, idx)
        candidates.extend(batch)
        idx += len(batch)

    written: list[Path] = []
    for spec in candidates:
        if check_feasibility:
            feas = scenarios_mod.check_scenario_feasibility(spec, seed=seed)
            if not feas.ok:
                continue
        payload = dataclasses.asdict(spec)
        payload["disturbances"] = list(spec.disturbances)
        dest = out_path / f"{spec.scenario_id}.yaml"
        dest.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        written.append(dest)

    return written


# ---------------------------------------------------------------------------
# 9. Budget Cap Check & Markdown Wave Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetCheckResult:
    """Result of checking runs/budget.json against configured per-wave budget caps."""

    ok: bool
    exceeded: tuple[str, ...]
    total_tokens: int
    wall_clock_s: float
    max_tokens_per_wave: int
    max_wall_clock_s_per_wave: float


def check_budget_cap(
    budget_path: Path | str,
    cfg: Mapping[str, Any] | None = None,
) -> BudgetCheckResult:
    """Check `runs/budget.json` against `max_tokens_per_wave` and `max_wall_clock_s_per_wave`."""
    resolved_cfg = dict(cfg) if cfg is not None else load_experimentation_config()
    budgets = (
        resolved_cfg.get("budgets", {})
        if isinstance(resolved_cfg.get("budgets"), Mapping)
        else {}
    )
    max_tokens = int(budgets.get("max_tokens_per_wave", 500_000))
    max_wall_s = float(budgets.get("max_wall_clock_s_per_wave", 3600.0))

    p = Path(budget_path)
    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
    else:
        raw = {}

    total_tokens = int(raw.get("total_tokens", 0) or 0)
    wall_clock_s = float(raw.get("wall_clock_s", 0.0) or 0.0)

    exceeded: list[str] = []
    if total_tokens > max_tokens:
        exceeded.append(f"total_tokens={total_tokens} exceeds max_tokens_per_wave={max_tokens}")
    if wall_clock_s > max_wall_s:
        exceeded.append(
            f"wall_clock_s={wall_clock_s:.1f}s exceeds max_wall_clock_s_per_wave={max_wall_s:.1f}s"
        )

    return BudgetCheckResult(
        ok=len(exceeded) == 0,
        exceeded=tuple(exceeded),
        total_tokens=total_tokens,
        wall_clock_s=wall_clock_s,
        max_tokens_per_wave=max_tokens,
        max_wall_clock_s_per_wave=max_wall_s,
    )


def _format_scorecard_row(
    label: str,
    evals: Sequence[TrialEval],
    *,
    pending_quarantine_count: int = 0,
) -> str:
    n = len(evals)
    passed = sum(1 for ev in evals if ev.passed)
    rate = effective_wave_pass_rate(passed, n, pending_quarantine_count) if (n + pending_quarantine_count) > 0 else 0.0
    c0 = sum(len(ev.class0_violations) for ev in evals)
    mean_err = float(np.mean([ev.portion_err_g for ev in evals])) if n > 0 else 0.0
    mean_spill = float(np.mean([ev.spilled_g for ev in evals])) if n > 0 else 0.0
    mean_llm = float(np.mean([ev.llm_calls_per_scoop for ev in evals])) if n > 0 else 0.0
    denom = n + pending_quarantine_count
    return (
        f"| {label} | {passed}/{denom} ({rate * 100:.1f}%) | {c0} "
        f"| {mean_err:.2f} g | {mean_spill:.2f} g | {mean_llm:.2f} |"
    )


def select_anomaly_clips(
    trial_evals: Sequence[TrialEval],
    *,
    judge_disagreements: Sequence[str] = (),
    max_clips: int = 3,
) -> list[str]:
    """Select up to `max_clips` descriptive anomaly clip identifiers in priority order:

    1. Judge disagreements
    2. Passing trials with `reflex_triggered=True`
    3. Passing trials with worst `|dlj|` or `peak_impulse_ns`
    4. Failing trials

    Returns strings formatted as `"{scenario_id}/seed_{seed} ({reason})"`.
    """
    limit = int(max_clips)
    if limit <= 0:
        return []

    selected: list[str] = []
    seen_keys: set[str] = set()

    def _trial_key(ev: TrialEval) -> str:
        return f"{ev.scenario_id}/seed_{int(ev.seed)}"

    def _add(key: str, reason: str) -> bool:
        if len(selected) >= limit or key in seen_keys:
            return False
        seen_keys.add(key)
        selected.append(f"{key} ({reason})")
        return True

    eval_by_key: dict[str, TrialEval] = {_trial_key(ev): ev for ev in trial_evals}
    eval_by_scenario: dict[str, list[TrialEval]] = defaultdict(list)
    for ev in trial_evals:
        eval_by_scenario[ev.scenario_id].append(ev)

    # Priority 1: Judge disagreements
    for item in judge_disagreements:
        if len(selected) >= limit:
            break
        raw = str(item).strip()
        if not raw:
            continue
        if raw in eval_by_key:
            _add(raw, "judge_disagreement")
        elif raw in eval_by_scenario:
            ev = eval_by_scenario[raw][0]
            _add(_trial_key(ev), "judge_disagreement")
        else:
            _add(raw, "judge_disagreement")

    if len(selected) >= limit:
        return selected

    # Priority 2: Passing trials with reflex_triggered=True
    passing_reflex = sorted(
        (ev for ev in trial_evals if ev.passed and ev.reflex_triggered),
        key=lambda ev: (-int(ev.reflex_count), -float(ev.peak_impulse_ns), ev.scenario_id, int(ev.seed)),
    )
    for ev in passing_reflex:
        if len(selected) >= limit:
            break
        _add(_trial_key(ev), "reflex_triggered")

    if len(selected) >= limit:
        return selected

    # Priority 3: Passing trials with worst |dlj| or peak_impulse_ns
    remaining_passing = [
        ev
        for ev in trial_evals
        if ev.passed
        and _trial_key(ev) not in seen_keys
        and (abs(float(ev.dlj)) > 0.0 or float(ev.peak_impulse_ns) > 0.0)
    ]
    if remaining_passing:
        worst_dlj = max(
            remaining_passing,
            key=lambda ev: (abs(float(ev.dlj)), float(ev.peak_impulse_ns), ev.scenario_id, int(ev.seed)),
        )
        if abs(float(worst_dlj.dlj)) > 0.0:
            _add(_trial_key(worst_dlj), f"worst_dlj={float(worst_dlj.dlj):.1f}")

    if len(selected) < limit:
        remaining_passing = [
            ev
            for ev in remaining_passing
            if _trial_key(ev) not in seen_keys
        ]
        if remaining_passing:
            worst_imp = max(
                remaining_passing,
                key=lambda ev: (float(ev.peak_impulse_ns), abs(float(ev.dlj)), ev.scenario_id, int(ev.seed)),
            )
            if float(worst_imp.peak_impulse_ns) > 0.0:
                _add(_trial_key(worst_imp), f"worst_impulse={float(worst_imp.peak_impulse_ns):.2f}Ns")

    if len(selected) < limit:
        remaining_passing = sorted(
            (ev for ev in remaining_passing if _trial_key(ev) not in seen_keys),
            key=lambda ev: (-abs(float(ev.dlj)), -float(ev.peak_impulse_ns), ev.scenario_id, int(ev.seed)),
        )
        for ev in remaining_passing:
            if len(selected) >= limit:
                break
            _add(_trial_key(ev), f"worst_dlj={float(ev.dlj):.1f}")

    if len(selected) >= limit:
        return selected

    # Priority 4: Failing trials
    failing = sorted(
        (ev for ev in trial_evals if not ev.passed),
        key=lambda ev: (
            -len(ev.class0_violations),
            -float(ev.portion_err_g),
            -float(ev.spilled_g),
            -float(ev.peak_impulse_ns),
            ev.scenario_id,
            int(ev.seed),
        ),
    )
    for ev in failing:
        if len(selected) >= limit:
            break
        reason = "class0_violation" if ev.class0_violations else "failed"
        _add(_trial_key(ev), reason)

    return selected


def check_escalation_triggers(
    *,
    wave: int,
    budget_result: BudgetCheckResult | None = None,
    oscillation_result: OscillationResult | None = None,
    prompt_edit_proposed: bool = False,
    stalled_attempts: int = 0,
    pending_quarantine_count: int = 0,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all human-escalation pause triggers for the current wave."""
    resolved_cfg = dict(cfg) if cfg is not None else load_experimentation_config()
    budgets = (
        resolved_cfg.get("budgets", {})
        if isinstance(resolved_cfg.get("budgets"), Mapping)
        else {}
    )
    cadence = int(budgets.get("calibration_wave_cadence", 3))

    reasons: list[str] = []
    if budget_result is not None and not budget_result.ok:
        detail = "; ".join(budget_result.exceeded) if budget_result.exceeded else "budget exceeded"
        reasons.append(f"budget_cap_exceeded: {detail}")
    if oscillation_result is not None and not oscillation_result.ok:
        detail = "; ".join(oscillation_result.conflicts) if oscillation_result.conflicts else "oscillation conflict"
        reasons.append(f"oscillation_lock_conflict: {detail}")
    if prompt_edit_proposed:
        reasons.append("objective_prompt_edit_proposed")
    if int(stalled_attempts) >= 3:
        reasons.append(f"stalled_attempts={int(stalled_attempts)} (>= 3)")
    if int(pending_quarantine_count) > 0:
        reasons.append(f"pending_quarantine_triage={int(pending_quarantine_count)}")
    if int(wave) > 0 and cadence > 0 and int(wave) % cadence == 0:
        reasons.append(f"calibration_wave_cadence (wave={int(wave)}, cadence={cadence})")

    return {
        "escalate": len(reasons) > 0,
        "reasons": reasons,
    }


def generate_wave_report(
    *,
    wave: int,
    active_evals: Sequence[TrialEval],
    pinned_evals: Sequence[TrialEval] = (),
    holdout_evals: Sequence[TrialEval] | None = None,
    archive_evals: Sequence[TrialEval] | None = None,
    llm_calls_trend: Sequence[float] = (),
    tool_diff: str = "",
    anomaly_clips: Sequence[str | Path] = (),
    pending_quarantine_count: int = 0,
    next_wave_plan: str = "",
) -> str:
    """Emit a markdown Wave Report with CRN scorecards, llm_calls_per_scoop trend,
    policy tool diff, anomaly/disagreement clips, and next-wave plan.
    """
    lines: list[str] = [
        f"# Wave {int(wave)} Report",
        "",
        "## CRN Scorecards",
        "",
        "| Suite | Pass Rate | Class 0 Violations | Mean |Δm| | Mean Spill | Mean llm_calls_per_scoop |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
        _format_scorecard_row(
            "Active", active_evals, pending_quarantine_count=pending_quarantine_count
        ),
        _format_scorecard_row("Pinned", pinned_evals),
    ]

    if holdout_evals is not None or int(wave) >= 2:
        lines.append(_format_scorecard_row("Holdout", holdout_evals or ()))
    if archive_evals is not None or (int(wave) > 0 and int(wave) % 3 == 0):
        lines.append(_format_scorecard_row("Archive", archive_evals or ()))

    lines.extend(["", "## `llm_calls_per_scoop` Trend", ""])
    if llm_calls_trend:
        trend_str = " -> ".join(
            f"W{i + 1}: {float(v):.2f}" for i, v in enumerate(llm_calls_trend)
        )
        lines.append(trend_str)
    else:
        lines.append("No trend data recorded.")

    lines.extend(["", "## Policy Tool Diff", "", "```diff"])
    lines.append(tool_diff.strip() if tool_diff.strip() else "(no changes)")
    lines.append("```")

    lines.extend(["", "## Anomaly & Disagreement Clips", ""])
    if anomaly_clips:
        for clip in anomaly_clips:
            lines.append(f"- `{clip}`")
    else:
        lines.append("- None")

    lines.extend(["", "## Next-Wave Plan", ""])
    lines.append(next_wave_plan.strip() if next_wave_plan.strip() else "No next-wave plan recorded.")

    return "\n".join(lines) + "\n"
