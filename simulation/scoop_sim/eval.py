"""Evaluation metrics, isolated git-worktree CRN runner, promotion gate, and contrastive diffs.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§7.1, §7.2)
  - simulation/docs/experimentation_milestones.md (M2)
  - simulation/docs/experimentation_requirements.md (§2.1, §2.2, §2.3, §6.2)
  - simulation/configs/experimentation.yaml
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scoop_sim.scenarios import DEFAULT_EXP_YAML, SIM_ROOT, ScenarioSpec, load_scenario
from scoop_sim.tools import PolicyHarness
from scoop_sim.tracing import _sanitize_json_value

_VALID_BRANCH_TYPES = ("exploit", "refactor", "explore")
_PASSING_JUDGE_VERDICTS = ("WIN", "TIE", "SKIPPED")


def load_experimentation_config(config_path: Path | str = DEFAULT_EXP_YAML) -> dict[str, Any]:
    """Load default experimentation & safety thresholds from YAML."""
    p = Path(config_path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return dict(raw) if isinstance(raw, dict) else {}


# ---------------------------------------------------------------------------
# 1. Class 0 & Class 1 Metrics
# ---------------------------------------------------------------------------


@dataclass
class TrialEval:
    """Structured per-trial evaluation result (Class 0 + Class 1)."""

    scenario_id: str
    seed: int
    passed: bool
    class0_violations: list[str]
    portion_err_g: float
    spilled_g: float
    cycle_time_s: float
    dlj: float
    mechanical_work_j: float
    peak_impulse_ns: float
    reflex_triggered: bool
    llm_calls_per_scoop: float
    min_rim_clearance_m: float = 0.0
    in_bowl_g: float = 0.0
    target_total_g: float = 0.0
    reflex_count: int = 0
    abort_cause: str = "NONE"
    halt_reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_value(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrialEval:
        return cls(
            scenario_id=str(data["scenario_id"]),
            seed=int(data["seed"]),
            passed=bool(data["passed"]),
            class0_violations=[str(v) for v in data.get("class0_violations", [])],
            portion_err_g=float(data["portion_err_g"]),
            spilled_g=float(data["spilled_g"]),
            cycle_time_s=float(data["cycle_time_s"]),
            dlj=float(data["dlj"]),
            mechanical_work_j=float(data["mechanical_work_j"]),
            peak_impulse_ns=float(data["peak_impulse_ns"]),
            reflex_triggered=bool(data["reflex_triggered"]),
            llm_calls_per_scoop=float(data["llm_calls_per_scoop"]),
            min_rim_clearance_m=float(data.get("min_rim_clearance_m", 0.0)),
            in_bowl_g=float(data.get("in_bowl_g", 0.0)),
            target_total_g=float(data.get("target_total_g", 0.0)),
            reflex_count=int(data.get("reflex_count", 0)),
            abort_cause=str(data.get("abort_cause", "NONE")),
            halt_reason=data.get("halt_reason"),
            extra=dict(data.get("extra", {})) if isinstance(data.get("extra"), Mapping) else {},
        )


def compute_dlj(recording: Mapping[str, Any] | None) -> float:
    """Compute Dimensionless Jerk (DLJ) from a trajectory recording.

    Uses Hogan & Sternad's velocity-normalized dimensionless jerk:
        DLJ = -(D^3 / v_peak^2) * integral(||d^3q / dt^3||^2 dt)
    Returns 0.0 when the recording is absent, too short, or stationary.
    """
    if not recording or "t" not in recording or "qpos" not in recording:
        return 0.0

    t = np.asarray(recording["t"], dtype=np.float64).reshape(-1)
    qpos = np.asarray(recording["qpos"], dtype=np.float64)
    if qpos.ndim == 1:
        qpos = qpos[:, None]

    if t.size < 4 or qpos.shape[0] != t.size:
        return 0.0
    # Slice to active robot joints (matching tracing.py) so free-joint particle DOFs never contaminate DLJ
    n_act = min(6, qpos.shape[1])
    if n_act == 0:
        return 0.0
    qpos = qpos[:, :n_act]
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(qpos))):
        return 0.0

    dt = np.diff(t)
    if np.any(dt <= 0.0):
        # Deduplicate or filter strictly increasing timestamps
        keep = np.concatenate(([True], dt > 1e-9))
        t = t[keep]
        qpos = qpos[keep]
        if t.size < 4:
            return 0.0

    duration = float(t[-1] - t[0])
    if duration <= 1e-9:
        return 0.0

    vel = np.gradient(qpos, t, axis=0)
    v_norms = np.linalg.norm(vel, axis=1)
    v_peak = float(np.max(v_norms))
    if not math.isfinite(v_peak) or v_peak <= 1e-9:
        return 0.0

    acc = np.gradient(vel, t, axis=0)
    jerk = np.gradient(acc, t, axis=0)
    jerk_sq = np.sum(jerk * jerk, axis=1)

    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    integral = float(trapz_fn(jerk_sq, t))
    dlj = -(duration**3 / (v_peak**2)) * integral
    return float(dlj) if math.isfinite(dlj) else 0.0


def evaluate_trial(
    ground_truth: Mapping[str, Any],
    recording: Mapping[str, Any] | None,
    spec: ScenarioSpec,
    cfg: Mapping[str, Any] | None = None,
) -> TrialEval:
    """Evaluate a single trial against Class 0 invariants and Class 1 operational thresholds."""
    resolved_cfg = dict(cfg) if cfg is not None else load_experimentation_config()
    c0 = resolved_cfg.get("class0", {}) if isinstance(resolved_cfg.get("class0"), Mapping) else {}
    c1 = resolved_cfg.get("class1", {}) if isinstance(resolved_cfg.get("class1"), Mapping) else {}

    mass_err_max = float(c0.get("mass_conservation_err_max", 0.01))
    max_speed_lim = float(c0.get("max_particle_speed_mps", 10.0))
    max_pen_lim = float(c0.get("max_penetration_m", 0.005))
    t_max_single = float(c0.get("T_max_single_s", 25.0))
    t_max_per_scoop = float(c0.get("T_max_per_scoop_s", 20.0))
    max_reflex_count = int(c0.get("max_reflex_count", 2))

    s_max_g = float(c1.get("S_max_g", 3.0))
    c_max_ns = float(c1.get("C_max_ns", 2.5))

    multi_scoop_k = max(1, int(spec.multi_scoop_k))
    t_max = t_max_single if multi_scoop_k == 1 else t_max_per_scoop * float(multi_scoop_k)

    violations: list[str] = []

    # 1. Mass conservation error
    mass_err_raw = ground_truth.get("mass_conservation_err", 0.0)
    mass_err = float(mass_err_raw) if mass_err_raw is not None else float("nan")
    if not math.isfinite(mass_err) or abs(mass_err) > mass_err_max:
        violations.append(
            f"mass_conservation_err={mass_err} exceeds max {mass_err_max}"
        )

    # 2. Particle NaN / explosion
    max_speed_raw = ground_truth.get("max_particle_speed_mps", 0.0)
    max_speed = float(max_speed_raw) if max_speed_raw is not None else float("nan")
    if not math.isfinite(max_speed) or max_speed > max_speed_lim:
        violations.append(
            f"max_particle_speed_mps={max_speed} exceeds max {max_speed_lim}"
        )

    # 3. Penetration ceiling (when reported)
    if "max_penetration_m" in ground_truth and ground_truth["max_penetration_m"] is not None:
        max_pen = float(ground_truth["max_penetration_m"])
        if not math.isfinite(max_pen) or max_pen > max_pen_lim:
            violations.append(
                f"max_penetration_m={max_pen} exceeds max {max_pen_lim}"
            )

    # 4. Hard joint-limit crash
    abort_raw = ground_truth.get("abort_cause", "NONE")
    abort_cause = str(getattr(abort_raw, "value", abort_raw))
    if abort_cause == "JOINT_LIMIT":
        violations.append("abort_cause=JOINT_LIMIT (hard joint-limit crash)")

    # 5. Episode timeout
    elapsed_raw = ground_truth.get("elapsed_s", 0.0)
    elapsed_s = float(elapsed_raw) if elapsed_raw is not None else float("nan")
    if not math.isfinite(elapsed_s) or elapsed_s > t_max:
        violations.append(f"elapsed_s={elapsed_s} exceeds T_max={t_max}")

    # 6. Excess Safe-Retract reflex triggers
    reflex_count = int(ground_truth.get("reflex_count", 0) or 0)
    if reflex_count > max_reflex_count:
        violations.append(
            f"reflex_count={reflex_count} exceeds max_reflex_count={max_reflex_count}"
        )

    # 7. MuJoCo solver convergence
    if ground_truth.get("solver_converged") is False:
        violations.append("solver_converged=False (MuJoCo solver failed to converge)")

    # Class 1 operational metrics
    target_total_g = float(spec.target_mass_g) * float(multi_scoop_k)
    in_bowl_g = float(ground_truth.get("in_bowl_g", 0.0) or 0.0)
    portion_err_g = abs(in_bowl_g - target_total_g)
    spilled_g = float(ground_truth.get("total_spilled_g", 0.0) or 0.0)
    mechanical_work_j = float(ground_truth.get("mechanical_work_j", 0.0) or 0.0)

    peak_imp_raw = ground_truth.get("peak_non_scrape_impulse_ns")
    if peak_imp_raw is None:
        peak_imp_raw = ground_truth.get("peak_impulse_ns")
    if peak_imp_raw is None and recording and isinstance(recording.get("kinematics_summary"), Mapping):
        peak_imp_raw = recording["kinematics_summary"].get("max_impulse", 0.0)
    peak_impulse_ns = float(peak_imp_raw) if peak_imp_raw is not None else 0.0

    min_rim_raw = ground_truth.get("min_rim_clearance_m")
    if min_rim_raw is None and recording and isinstance(recording.get("kinematics_summary"), Mapping):
        min_rim_raw = recording["kinematics_summary"].get("min_rim_clearance", 0.0)
    min_rim_clearance_m = float(min_rim_raw) if min_rim_raw is not None else 0.0

    reflex_triggered = reflex_count > 0
    llm_calls_per_scoop = float(ground_truth.get("llm_calls_per_scoop", 0.0) or 0.0)
    if recording is not None:
        dlj = compute_dlj(recording)
    else:
        dlj_fallback = float(ground_truth.get("dlj", 0.0) or 0.0)
        dlj = dlj_fallback if math.isfinite(dlj_fallback) else 0.0

    passed = (
        len(violations) == 0
        and portion_err_g <= float(spec.tolerance_g)
        and spilled_g <= s_max_g
        and peak_impulse_ns <= c_max_ns
    )

    return TrialEval(
        scenario_id=str(spec.scenario_id),
        seed=int(ground_truth.get("seed", 0)),
        passed=bool(passed),
        class0_violations=violations,
        portion_err_g=float(portion_err_g),
        spilled_g=float(spilled_g),
        cycle_time_s=float(elapsed_s),
        dlj=float(dlj),
        mechanical_work_j=float(mechanical_work_j),
        peak_impulse_ns=float(peak_impulse_ns),
        reflex_triggered=bool(reflex_triggered),
        llm_calls_per_scoop=float(llm_calls_per_scoop),
        min_rim_clearance_m=float(min_rim_clearance_m),
        in_bowl_g=float(in_bowl_g),
        target_total_g=float(target_total_g),
        reflex_count=int(reflex_count),
        abort_cause=abort_cause,
        halt_reason=ground_truth.get("halt_reason"),
    )


# ---------------------------------------------------------------------------
# 2. Auto RE-ANCHOR Hash
# ---------------------------------------------------------------------------


def compute_reanchor_hash(repo_root: Path | str) -> str:
    """Compute deterministic SHA-256 over simulator, assets, and config files for Auto RE-ANCHOR.

    Covers:
      - simulation/scoop_sim/** (excluding __pycache__, *.pyc, *.pyo)
      - simulation/assets/** (excluding __pycache__, *.pyc, *.pyo)
      - simulation/configs/food_presets.yaml (if present)
      - simulation/configs/experimentation.yaml (if present)
    """
    root = Path(repo_root).resolve()
    sim_dir = root / "simulation"

    targets: list[Path] = []
    for subdir in (sim_dir / "scoop_sim", sim_dir / "assets"):
        if subdir.is_dir():
            for p in sorted(subdir.rglob("*")):
                if not p.is_file():
                    continue
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                    continue
                targets.append(p)

    for rel in (
        Path("simulation/configs/food_presets.yaml"),
        Path("simulation/configs/experimentation.yaml"),
    ):
        cand = root / rel
        if cand.is_file():
            targets.append(cand)

    # Sort deterministically by POSIX relative path
    unique_sorted = sorted(set(targets), key=lambda p: p.relative_to(root).as_posix())
    h = hashlib.sha256()
    for p in unique_sorted:
        rel_posix = p.relative_to(root).as_posix().encode("utf-8")
        content = p.read_bytes()
        h.update(rel_posix)
        h.update(b"\x00")
        h.update(str(len(content)).encode("ascii"))
        h.update(b"\x00")
        h.update(content)
        h.update(b"\n")
    return h.hexdigest()


def needs_reanchor(champion_hash: str | None, current_hash: str) -> bool:
    """Return True if Champion must be re-evaluated head-to-head on current sim/config hash."""
    return champion_hash is None or champion_hash != current_hash


# ---------------------------------------------------------------------------
# 3. Two-Stage Paired CRN Gate & Promotion Decision Table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromotionDecision:
    """Structured outcome of the CRN gate and Promotion Decision Table."""

    promote: bool
    needs_k7_expansion: bool
    reason: str
    branch_type: str
    champion_pass_rate: float
    challenger_pass_rate: float
    challenger_class0_count: int
    judge_verdict: str


def _pair_trials(
    champion_evals: Sequence[TrialEval],
    challenger_evals: Sequence[TrialEval],
) -> list[tuple[TrialEval, TrialEval]]:
    champ_by_key = {(ev.scenario_id, ev.seed): ev for ev in champion_evals}
    pairs: list[tuple[TrialEval, TrialEval]] = []
    for ch in challenger_evals:
        key = (ch.scenario_id, ch.seed)
        if key in champ_by_key:
            pairs.append((champ_by_key[key], ch))
    if not pairs and len(champion_evals) == len(challenger_evals):
        pairs = list(zip(champion_evals, challenger_evals))
    return pairs


def _paired_mean_regressed(
    pairs: Sequence[tuple[TrialEval, TrialEval]],
    eps: float,
) -> tuple[bool, str]:
    if not pairs:
        return False, ""

    checks: list[tuple[str, str, float, float]] = [
        (
            "portion_err_g",
            "g",
            float(np.mean([c.portion_err_g for c, _ in pairs])),
            float(np.mean([ch.portion_err_g for _, ch in pairs])),
        ),
        (
            "|dlj|",
            "",
            float(np.mean([abs(c.dlj) for c, _ in pairs])),
            float(np.mean([abs(ch.dlj) for _, ch in pairs])),
        ),
        (
            "spilled_g",
            "g",
            float(np.mean([c.spilled_g for c, _ in pairs])),
            float(np.mean([ch.spilled_g for _, ch in pairs])),
        ),
        (
            "peak_impulse_ns",
            " N*s",
            float(np.mean([c.peak_impulse_ns for c, _ in pairs])),
            float(np.mean([ch.peak_impulse_ns for _, ch in pairs])),
        ),
        (
            "mechanical_work_j",
            " J",
            float(np.mean([c.mechanical_work_j for c, _ in pairs])),
            float(np.mean([ch.mechanical_work_j for _, ch in pairs])),
        ),
        (
            "reflex_triggered rate",
            "",
            float(np.mean([1.0 if c.reflex_triggered else 0.0 for c, _ in pairs])),
            float(np.mean([1.0 if ch.reflex_triggered else 0.0 for _, ch in pairs])),
        ),
    ]

    for metric_name, unit, champ_val, chal_val in checks:
        limit = champ_val * (1.0 + eps) if champ_val > 0.0 else eps
        if chal_val > limit + 1e-12:
            return (
                True,
                f"paired mean {metric_name} regressed ({chal_val:.3f}{unit} > {limit:.3f}{unit})",
            )

    return False, ""


def decide_promotion(
    champion_evals: Sequence[TrialEval],
    challenger_evals: Sequence[TrialEval],
    *,
    branch_type: str = "exploit",
    judge_verdict: str = "SKIPPED",
    champion_complexity: int | None = None,
    challenger_complexity: int | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> PromotionDecision:
    """Apply the two-stage paired CRN gate (K=3 -> K=7) and Promotion Decision Table."""
    btype = str(branch_type).lower()
    if btype not in _VALID_BRANCH_TYPES:
        raise ValueError(f"Unsupported branch_type={branch_type!r}; expected one of {_VALID_BRANCH_TYPES}")

    resolved_cfg = dict(cfg) if cfg is not None else load_experimentation_config()
    crn_cfg = resolved_cfg.get("crn", {}) if isinstance(resolved_cfg.get("crn"), Mapping) else {}
    non_inferiority_eps = float(crn_cfg.get("non_inferiority_eps", 0.05))
    refactor_parity_tol = float(crn_cfg.get("refactor_parity_tol", 0.02))

    verdict = str(judge_verdict).upper()
    champ_rate = (
        sum(1 for ev in champion_evals if ev.passed) / float(len(champion_evals))
        if champion_evals
        else 0.0
    )
    chal_rate = (
        sum(1 for ev in challenger_evals if ev.passed) / float(len(challenger_evals))
        if challenger_evals
        else 0.0
    )
    chal_c0 = sum(len(ev.class0_violations) for ev in challenger_evals)

    def _decision(promote: bool, expand: bool, reason: str) -> PromotionDecision:
        return PromotionDecision(
            promote=promote,
            needs_k7_expansion=expand,
            reason=reason,
            branch_type=btype,
            champion_pass_rate=champ_rate,
            challenger_pass_rate=chal_rate,
            challenger_class0_count=chal_c0,
            judge_verdict=verdict,
        )

    if not challenger_evals:
        return _decision(False, False, "No challenger trials provided")

    # Hard Gate 1: Zero tolerance for Class 0 violations across all branches
    if chal_c0 > 0:
        return _decision(False, False, f"Rejected: {chal_c0} Class 0 violation(s)")

    # Hard Gate 2: Judge verdict must be WIN, TIE, or SKIPPED
    if verdict not in _PASSING_JUDGE_VERDICTS:
        return _decision(False, False, f"Rejected: judge_verdict={verdict}")

    # Refactor/Distill branch: parity within refactor_parity_tol AND complexity/LLM reduction
    if btype == "refactor":
        if chal_rate + 1e-12 < champ_rate - refactor_parity_tol:
            return _decision(
                False,
                False,
                f"Rejected refactor: pass_rate {chal_rate:.3f} < champ {champ_rate:.3f} - {refactor_parity_tol:.3f}",
            )

        champ_llm = (
            float(np.mean([ev.llm_calls_per_scoop for ev in champion_evals]))
            if champion_evals
            else 0.0
        )
        chal_llm = float(np.mean([ev.llm_calls_per_scoop for ev in challenger_evals]))
        lower_llm = chal_llm < champ_llm - 1e-12
        lower_complexity = (
            champion_complexity is not None
            and challenger_complexity is not None
            and int(challenger_complexity) < int(champion_complexity)
        )
        if not (lower_llm or lower_complexity):
            return _decision(
                False,
                False,
                "Rejected refactor: no reduction in llm_calls_per_scoop or complexity",
            )
        return _decision(
            True,
            False,
            "Promoted refactor: parity held with strictly lower LLM calls or complexity",
        )

    # Exploit / Explore branches: exact two-stage K=3 -> K=7 paired CRN gate per scenario
    chal_by_sc: dict[str, list[TrialEval]] = defaultdict(list)
    champ_by_sc: dict[str, list[TrialEval]] = defaultdict(list)
    for ev in challenger_evals:
        chal_by_sc[ev.scenario_id].append(ev)
    for ev in champion_evals:
        champ_by_sc[ev.scenario_id].append(ev)

    expand_reasons: list[str] = []
    for sc_id, sc_chal in sorted(chal_by_sc.items()):
        sc_champ = champ_by_sc.get(sc_id, [])
        pairs = _pair_trials(sc_champ, sc_chal)
        k = len(sc_chal)
        passes = sum(1 for ev in sc_chal if ev.passed)
        regressed, reg_msg = _paired_mean_regressed(pairs, non_inferiority_eps)

        if k == 3:
            if passes <= 1:
                return _decision(
                    False,
                    False,
                    f"Rejected at K=3 on {sc_id}: {passes}/3 passed",
                )
            if passes == 2:
                expand_reasons.append(f"{sc_id}: 2/3 passed at K=3")
            elif passes == 3 and regressed:
                expand_reasons.append(f"{sc_id}: 3/3 passed but {reg_msg}")
        elif k == 7:
            if passes < 6:
                return _decision(
                    False,
                    False,
                    f"Rejected at K=7 on {sc_id}: {passes}/7 passed (requires >= 6/7)",
                )
            if regressed:
                return _decision(
                    False,
                    False,
                    f"Rejected at K=7 on {sc_id}: {reg_msg}",
                )
        else:
            # General fallback for custom seed counts
            min_passes = math.ceil(k * (6.0 / 7.0)) if k > 3 else k
            if passes < min_passes:
                return _decision(
                    False,
                    False,
                    f"Rejected on {sc_id}: {passes}/{k} passed (requires >= {min_passes}/{k})",
                )
            if regressed:
                return _decision(
                    False,
                    False,
                    f"Rejected on {sc_id}: {reg_msg}",
                )

    if expand_reasons:
        return _decision(
            False,
            True,
            "Expand to fixed K=7: " + "; ".join(expand_reasons),
        )

    return _decision(
        True,
        False,
        f"Promoted ({btype}): 0 Class 0 violations, CRN gate passed, judge={verdict}",
    )


# ---------------------------------------------------------------------------
# 4. Direct CRN Runner & Isolated git-worktree Subprocess Runner
# ---------------------------------------------------------------------------


def _collect_suite_yamls(suite_dir: Path | str | Sequence[Path | str]) -> list[Path]:
    if isinstance(suite_dir, (str, Path)):
        suite_path = Path(suite_dir)
        if suite_path.is_file():
            return [suite_path]
        if suite_path.is_dir():
            yamls = sorted(suite_path.glob("*.yaml"))
            if not yamls:
                raise FileNotFoundError(f"No scenario YAML files found in suite directory: {suite_path}")
            return yamls
        raise FileNotFoundError(f"Suite path does not exist: {suite_path}")

    yamls: list[Path] = []
    for item in suite_dir:
        p = Path(item)
        if not p.is_file():
            raise FileNotFoundError(f"Scenario YAML file does not exist: {p}")
        yamls.append(p)
    if not yamls:
        raise FileNotFoundError("No scenario YAML files provided")
    return yamls


def run_suite_crn(
    suite_dir: Path | str | Sequence[Path | str],
    seeds: Sequence[int],
    *,
    policy_root: Path | str | None = None,
    out_dir: Path | str | None = None,
    cfg: Mapping[str, Any] | None = None,
    save_archival: bool = False,
) -> list[TrialEval]:
    """Execute a scenario suite over CRN seeds directly in-process and return TrialEvals."""
    yaml_files = _collect_suite_yamls(suite_dir)
    resolved_cfg = dict(cfg) if cfg is not None else load_experimentation_config()

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        budget_path = out_path / "budget.json"
    else:
        budget_path = Path(tempfile.mkdtemp(prefix="scoop_budget_")) / "budget.json"

    harness = PolicyHarness(
        policy_root=policy_root,
        budget_path=budget_path,
        allow_scratch=False,
    )

    evals: list[TrialEval] = []
    for yf in yaml_files:
        spec = load_scenario(yf)
        for seed in seeds:
            seed_int = int(seed)
            trial_out = (out_path / spec.scenario_id / f"seed_{seed_int}") if out_path is not None else None
            ep = harness.run_episode(
                spec,
                seed=seed_int,
                out_dir=trial_out,
                save_archival=save_archival,
            )
            gt = dict(ep.metrics)
            gt.setdefault("seed", seed_int)
            gt.setdefault("llm_calls_per_scoop", ep.llm_calls_per_scoop)
            gt.setdefault("halt_reason", ep.halt_reason)

            recording: dict[str, Any] | None = None
            if ep.archive_path is not None and ep.archive_path.is_file():
                with np.load(ep.archive_path, allow_pickle=False) as arc:
                    recording = {"t": arc["t"], "qpos": arc["qpos"]}
                    if "metadata_json" in arc:
                        try:
                            meta = json.loads(arc["metadata_json"].tobytes().decode("utf-8"))
                            if isinstance(meta, Mapping) and isinstance(meta.get("kinematics_summary"), Mapping):
                                recording["kinematics_summary"] = dict(meta["kinematics_summary"])
                        except Exception:
                            pass

            ev = evaluate_trial(gt, recording, spec, resolved_cfg)
            evals.append(ev)

    if out_path is not None:
        results_payload = [ev.to_dict() for ev in evals]
        (out_path / "eval_results.json").write_text(
            json.dumps(_sanitize_json_value(results_payload), indent=2, allow_nan=False),
            encoding="utf-8",
        )

    return evals


def run_canary_screen(
    active_dir: Path | str,
    pinned_dir: Path | str,
    seed: int = 101,
    *,
    n_canaries: int = 5,
    policy_root: Path | str | None = None,
    out_dir: Path | str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> list[TrialEval]:
    """Fast Tier A canary screen: 1 seed over all Active YAMLs + up to n_canaries sorted Pinned YAMLs."""
    active_path = Path(active_dir)
    if active_path.is_file():
        active_yamls = [active_path]
    elif active_path.is_dir():
        active_yamls = sorted(active_path.glob("*.yaml"))
    else:
        active_yamls = []

    pinned_path = Path(pinned_dir)
    limit = max(0, int(n_canaries))
    if pinned_path.is_file():
        pinned_yamls = [pinned_path] if limit > 0 else []
    elif pinned_path.is_dir() and limit > 0:
        pinned_yamls = sorted(pinned_path.glob("*.yaml"))[:limit]
    else:
        pinned_yamls = []

    selected: list[Path] = []
    seen: set[Path] = set()
    for yf in [*active_yamls, *pinned_yamls]:
        resolved = yf.resolve()
        if resolved not in seen:
            seen.add(resolved)
            selected.append(yf)

    if not selected:
        raise FileNotFoundError(
            f"No scenario YAML files found in active_dir={active_path} or pinned_dir={pinned_path}"
        )

    return run_suite_crn(
        selected,
        [int(seed)],
        policy_root=policy_root,
        out_dir=out_dir,
        cfg=cfg,
        save_archival=False,
    )


def run_ref_in_worktree(
    repo_root: Path | str,
    git_ref: str,
    suite_dir: Path | str,
    seeds: Sequence[int],
    out_dir: Path | str,
    *,
    save_archival: bool = False,
    timeout_s: float = 600.0,
) -> list[TrialEval]:
    """Run CRN evaluation for `git_ref` in an isolated temporary git worktree + fresh subprocess.

    Never modifies the active working tree or leaks policy modules into parent sys.modules.
    Always removes the temporary worktree in a `finally:` block.
    """
    repo = Path(repo_root).resolve()
    suite = Path(suite_dir).resolve()
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    wt_parent = Path(tempfile.mkdtemp(prefix="scoop_wt_"))
    wt_dir = wt_parent / "checkout"

    worktree_created = False
    try:
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt_dir), str(git_ref)],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        worktree_created = True

        wt_sim_dir = wt_dir / "simulation"
        wt_policy_dir = wt_sim_dir / "policy"

        env = dict(os.environ)
        # Keep host SIM_ROOT first so scoop_sim/configs always come from the current harness
        # (required for Auto RE-ANCHOR and older Champion tags like champ-w0). PolicyHarness
        # inserts wt_sim_dir at sys.path[0] after scoop_sim loads so policy.* resolves from the worktree.
        py_entries = [str(SIM_ROOT)]
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            py_entries.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(py_entries)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MUJOCO_GL"] = "egl"

        seeds_csv = ",".join(str(int(s)) for s in seeds)
        cmd = [
            sys.executable,
            "-m",
            "scoop_sim.eval",
            "--suite",
            str(suite),
            "--seeds",
            seeds_csv,
            "--policy-root",
            str(wt_policy_dir),
            "--out",
            str(out_path),
        ]
        if save_archival:
            cmd.append("--archive")

        proc = subprocess.run(
            cmd,
            cwd=SIM_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worktree evaluation failed for ref={git_ref!r} (exit {proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        results_file = out_path / "eval_results.json"
        if not results_file.is_file():
            raise RuntimeError(f"Worktree evaluation produced no eval_results.json at {results_file}")

        raw_list = json.loads(results_file.read_text(encoding="utf-8"))
        return [TrialEval.from_dict(item) for item in raw_list]
    finally:
        if worktree_created:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_dir)],
                cwd=repo,
                capture_output=True,
                text=True,
                check=False,
            )
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=repo,
                capture_output=True,
                text=True,
                check=False,
            )
        shutil.rmtree(wt_parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. Self-Contrastive Kinematic Diffs
# ---------------------------------------------------------------------------


def _trial_score(ev: TrialEval) -> float:
    """Higher-is-better composite score for ranking a policy's own rollouts."""
    score = 0.0
    score -= 1000.0 * float(len(ev.class0_violations))
    if ev.passed:
        score += 100.0
    score -= 2.0 * float(ev.portion_err_g)
    score -= 3.0 * float(ev.spilled_g)
    score -= 5.0 * float(ev.peak_impulse_ns)
    score -= 0.2 * float(ev.cycle_time_s)
    score -= 1e-3 * math.log1p(abs(float(ev.dlj)))
    if ev.reflex_triggered:
        score -= 5.0
    return score


def compute_contrastive_diffs(trial_evals: Sequence[TrialEval]) -> dict[str, Any]:
    """Contrast a policy's highest- vs. lowest-scored rollouts and report physical deltas."""
    if not trial_evals:
        raise ValueError("trial_evals must be non-empty")

    ranked = sorted(trial_evals, key=_trial_score)
    worst = ranked[0]
    best = ranked[-1]

    deltas: dict[str, Any] = {
        "portion_err_g": float(worst.portion_err_g - best.portion_err_g),
        "spilled_g": float(worst.spilled_g - best.spilled_g),
        "dlj": float(worst.dlj - best.dlj),
        "peak_impulse_ns": float(worst.peak_impulse_ns - best.peak_impulse_ns),
        "cycle_time_s": float(worst.cycle_time_s - best.cycle_time_s),
        "min_rim_clearance_m": float(worst.min_rim_clearance_m - best.min_rim_clearance_m),
        "reflex_triggered": int(worst.reflex_triggered) - int(best.reflex_triggered),
    }

    drivers: list[str] = []
    if worst.class0_violations:
        drivers.append(f"Class 0 violations ({'; '.join(worst.class0_violations)})")
    if deltas["portion_err_g"] > 0.5:
        drivers.append(f"+{deltas['portion_err_g']:.2f}g portion error")
    if deltas["spilled_g"] > 0.5:
        drivers.append(f"+{deltas['spilled_g']:.2f}g spillage")
    if deltas["peak_impulse_ns"] > 0.2:
        drivers.append(f"+{deltas['peak_impulse_ns']:.2f} N*s peak impulse")
    if abs(worst.dlj) > abs(best.dlj) * 1.1:
        drivers.append(f"higher jerk (|DLJ| {abs(worst.dlj):.1f} vs {abs(best.dlj):.1f})")
    if deltas["cycle_time_s"] > 1.0:
        drivers.append(f"+{deltas['cycle_time_s']:.2f}s cycle time")
    if worst.min_rim_clearance_m < best.min_rim_clearance_m - 0.005:
        drivers.append(
            f"tighter rim clearance ({worst.min_rim_clearance_m:.3f}m vs {best.min_rim_clearance_m:.3f}m)"
        )
    if worst.reflex_triggered and not best.reflex_triggered:
        drivers.append("Safe-Retract reflex triggered")

    if drivers:
        takeaway = (
            f"Worst rollout ({worst.scenario_id}, seed={worst.seed}) underperformed "
            f"best ({best.scenario_id}, seed={best.seed}) primarily due to: "
            + ", ".join(drivers)
            + "."
        )
    else:
        takeaway = (
            f"Rollouts {best.scenario_id} (seed={best.seed}) and {worst.scenario_id} "
            f"(seed={worst.seed}) performed comparably across physical metrics."
        )

    return {
        "best": best.to_dict(),
        "worst": worst.to_dict(),
        "deltas": deltas,
        "takeaway": takeaway,
    }


# ---------------------------------------------------------------------------
# Subprocess entry point for worktree worker (`python -m scoop_sim.eval`)
# ---------------------------------------------------------------------------


def _main() -> None:
    parser = argparse.ArgumentParser(description="Internal CRN suite evaluator worker")
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="101,202,303")
    parser.add_argument("--policy-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    run_suite_crn(
        args.suite,
        seeds,
        policy_root=args.policy_root,
        out_dir=args.out,
        save_archival=bool(args.archive),
    )


if __name__ == "__main__":
    _main()
