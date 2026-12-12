"""M2.1 unit & integration tests: Eval Metrics, Worktree CRN Runner & Contrastive Diffs.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§7.1, §7.2)
  - simulation/docs/experimentation_milestones.md (M2)
  - simulation/docs/experimentation_requirements.md (§2.1, §2.2, §2.3, §6.2)
  - simulation/configs/experimentation.yaml
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from scoop_sim.eval import (
    PromotionDecision,
    TrialEval,
    _paired_mean_regressed,
    compute_contrastive_diffs,
    compute_reanchor_hash,
    decide_promotion,
    evaluate_trial,
    needs_reanchor,
    run_canary_screen,
    run_ref_in_worktree,
    run_suite_crn,
)
from scoop_sim.scenarios import ScenarioSpec

SIM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXP_CFG_PATH = SIM_ROOT / "configs" / "experimentation.yaml"


def _load_exp_cfg() -> dict[str, Any]:
    return yaml.safe_load(DEFAULT_EXP_CFG_PATH.read_text(encoding="utf-8"))


def _make_spec(
    *,
    scenario_id: str = "w1_test_beans",
    target_mass_g: float = 50.0,
    tolerance_g: float = 5.0,
    multi_scoop_k: int = 1,
) -> ScenarioSpec:
    return ScenarioSpec(
        scenario_id=scenario_id,
        wave=1,
        food_preset="cooked_black_beans",
        n_particles=120,
        fill_profile="uniform",
        pan_mode="partitioned_active_bed",
        target_mass_g=target_mass_g,
        tolerance_g=tolerance_g,
        multi_scoop_k=multi_scoop_k,
    )


def _make_gt(
    *,
    in_bowl_g: float = 50.0,
    total_spilled_g: float = 0.5,
    mass_conservation_err: float = 0.0,
    max_particle_speed_mps: float = 0.4,
    elapsed_s: float = 10.0,
    reflex_count: int = 0,
    abort_cause: str = "NONE",
    peak_non_scrape_impulse_ns: float = 0.4,
    mechanical_work_j: float = 1.2,
    llm_calls_per_scoop: float = 0.0,
    seed: int = 101,
    max_penetration_m: float | None = None,
) -> dict[str, Any]:
    gt: dict[str, Any] = {
        "in_bowl_g": in_bowl_g,
        "total_spilled_g": total_spilled_g,
        "mass_conservation_err": mass_conservation_err,
        "max_particle_speed_mps": max_particle_speed_mps,
        "elapsed_s": elapsed_s,
        "reflex_count": reflex_count,
        "abort_cause": abort_cause,
        "peak_non_scrape_impulse_ns": peak_non_scrape_impulse_ns,
        "mechanical_work_j": mechanical_work_j,
        "llm_calls_per_scoop": llm_calls_per_scoop,
        "seed": seed,
    }
    if max_penetration_m is not None:
        gt["max_penetration_m"] = max_penetration_m
    return gt


def _make_smooth_recording(
    *,
    duration_s: float = 4.0,
    n_frames: int = 61,
    amplitude: float = 0.25,
    jerk_spike: float = 0.0,
    max_impulse: float = 0.4,
) -> dict[str, Any]:
    """Synthetic 15 Hz trajectory recording compatible with ScoopEnv.get_rollout_recording()."""
    t = np.linspace(0.0, duration_s, n_frames, dtype=np.float32)
    tau = t.astype(np.float64) / max(duration_s, 1e-6)
    # Smooth C2 quintic profile 10*tau^3 - 15*tau^4 + 6*tau^5
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    qpos = np.zeros((n_frames, 6), dtype=np.float32)
    qpos[:, 0] = (amplitude * s).astype(np.float32)
    qpos[:, 1] = (-0.34 + 0.10 * s).astype(np.float32)
    qpos[:, 2] = (-0.40 + 0.15 * np.sin(math.pi * tau)).astype(np.float32)
    if jerk_spike > 0.0 and n_frames > 10:
        # Inject sharp high-frequency oscillation to increase dimensionless jerk
        mid = n_frames // 2
        for k in range(-3, 4):
            qpos[mid + k, 0] += float(jerk_spike * (1.0 if k % 2 == 0 else -1.0))
    return {
        "t": t,
        "qpos": qpos,
        "kinematics_summary": {
            "peak_jerk": 1.0 + 100.0 * jerk_spike,
            "max_impulse": float(max_impulse),
            "min_rim_clearance": 0.03,
            "ik_cond_max": 5.0,
        },
        "phase_indices": {"settled": 0, "post_drop": n_frames - 1},
        "peak_indices": {"peak_jerk_frame": n_frames // 2, "peak_impulse_or_min_clearance_frame": 1},
    }


def _eval_trial(
    cfg: dict[str, Any],
    *,
    scenario_id: str = "w1_test_beans",
    seed: int = 101,
    in_bowl_g: float = 50.0,
    target_mass_g: float = 50.0,
    tolerance_g: float = 5.0,
    multi_scoop_k: int = 1,
    total_spilled_g: float = 0.5,
    elapsed_s: float = 10.0,
    reflex_count: int = 0,
    abort_cause: str = "NONE",
    peak_impulse_ns: float = 0.4,
    mechanical_work_j: float = 1.2,
    llm_calls_per_scoop: float = 0.0,
    mass_conservation_err: float = 0.0,
    max_particle_speed_mps: float = 0.4,
    max_penetration_m: float | None = None,
    jerk_spike: float = 0.0,
) -> TrialEval:
    spec = _make_spec(
        scenario_id=scenario_id,
        target_mass_g=target_mass_g,
        tolerance_g=tolerance_g,
        multi_scoop_k=multi_scoop_k,
    )
    gt = _make_gt(
        in_bowl_g=in_bowl_g,
        total_spilled_g=total_spilled_g,
        mass_conservation_err=mass_conservation_err,
        max_particle_speed_mps=max_particle_speed_mps,
        elapsed_s=elapsed_s,
        reflex_count=reflex_count,
        abort_cause=abort_cause,
        peak_non_scrape_impulse_ns=peak_impulse_ns,
        mechanical_work_j=mechanical_work_j,
        llm_calls_per_scoop=llm_calls_per_scoop,
        seed=seed,
        max_penetration_m=max_penetration_m,
    )
    rec = _make_smooth_recording(jerk_spike=jerk_spike, max_impulse=peak_impulse_ns)
    return evaluate_trial(gt, rec, spec, cfg)


def _init_mock_reanchor_repo(root: Path) -> None:
    """Create a minimal mock repo layout for Auto RE-ANCHOR hash tests."""
    (root / "simulation" / "scoop_sim").mkdir(parents=True, exist_ok=True)
    (root / "simulation" / "assets").mkdir(parents=True, exist_ok=True)
    (root / "simulation" / "configs").mkdir(parents=True, exist_ok=True)
    (root / "simulation" / "policy" / "core_tools").mkdir(parents=True, exist_ok=True)

    (root / "simulation" / "scoop_sim" / "__init__.py").write_text("", encoding="utf-8")
    (root / "simulation" / "scoop_sim" / "eval.py").write_text("# eval v1\n", encoding="utf-8")
    (root / "simulation" / "assets" / "gantry_scoop.xml").write_text("<mujoco/>\n", encoding="utf-8")
    (root / "simulation" / "configs" / "food_presets.yaml").write_text("presets: {}\n", encoding="utf-8")
    (root / "simulation" / "configs" / "experimentation.yaml").write_text("class0: {}\n", encoding="utf-8")
    (root / "simulation" / "policy" / "core_tools" / "router.py").write_text("# policy v1\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Class 0 & Class 1 Metrics, CRN K=3->K=7 Gate, Promotion Table & RE-ANCHOR
# ---------------------------------------------------------------------------


def test_class0_and_crn_gate(tmp_path: Path) -> None:
    """Core M2.1 gate: Class 0 auto-fails, per-trial pass, K=3->K=7 CRN, Refactor parity, RE-ANCHOR."""
    cfg = _load_exp_cfg()
    spec = _make_spec(target_mass_g=50.0, tolerance_g=5.0, multi_scoop_k=1)

    # --- A. Nominal passing trial ---
    nominal = evaluate_trial(
        _make_gt(in_bowl_g=48.0, total_spilled_g=1.0, elapsed_s=12.0, reflex_count=0, peak_non_scrape_impulse_ns=0.8),
        _make_smooth_recording(max_impulse=0.8),
        spec,
        cfg,
    )
    assert isinstance(nominal, TrialEval)
    assert len(nominal.class0_violations) == 0
    assert nominal.portion_err_g == pytest.approx(2.0)
    assert nominal.spilled_g == pytest.approx(1.0)
    assert nominal.cycle_time_s == pytest.approx(12.0)
    assert math.isfinite(nominal.dlj)
    assert nominal.mechanical_work_j == pytest.approx(1.2)
    assert nominal.peak_impulse_ns == pytest.approx(0.8)
    assert nominal.reflex_triggered is False
    assert nominal.llm_calls_per_scoop == pytest.approx(0.0)
    assert nominal.passed is True

    # Reflex triggered once or twice is Class 1 flag, NOT Class 0 violation
    ev_reflex_ok = _eval_trial(cfg, reflex_count=2)
    assert len(ev_reflex_ok.class0_violations) == 0
    assert ev_reflex_ok.reflex_triggered is True
    assert ev_reflex_ok.passed is True

    # --- B. All 6 Class 0 Catastrophic Invariants (zero tolerance) ---
    class0_cases = [
        ("mass_conservation", {"mass_conservation_err": 0.015}),
        ("particle_explosion", {"max_particle_speed_mps": 10.5}),
        ("particle_nan", {"max_particle_speed_mps": float("nan")}),
        ("penetration", {"max_penetration_m": 0.006}),
        ("joint_limit", {"abort_cause": "JOINT_LIMIT"}),
        ("timeout_single", {"elapsed_s": 25.5}),
        ("excess_reflex", {"reflex_count": 3}),
    ]
    for label, overrides in class0_cases:
        ev = _eval_trial(cfg, **overrides)
        assert len(ev.class0_violations) >= 1, f"Expected Class 0 violation for {label}"
        assert ev.passed is False, f"Expected passed=False for Class 0 case {label}"

    # --- C. Class 1 Operational Failures (0 Class 0 violations, passed=False) ---
    ev_bad_portion = _eval_trial(cfg, in_bowl_g=43.0)  # |43 - 50| = 7.0 > 5.0
    assert len(ev_bad_portion.class0_violations) == 0
    assert ev_bad_portion.portion_err_g == pytest.approx(7.0)
    assert ev_bad_portion.passed is False

    ev_bad_spill = _eval_trial(cfg, total_spilled_g=3.5)  # > S_max_g=3.0
    assert len(ev_bad_spill.class0_violations) == 0
    assert ev_bad_spill.passed is False

    ev_bad_impulse = _eval_trial(cfg, peak_impulse_ns=2.8)  # > C_max_ns=2.5
    assert len(ev_bad_impulse.class0_violations) == 0
    assert ev_bad_impulse.passed is False

    # --- D. Two-Stage Paired CRN Gate (K=3 -> K=7, no sequential peeking) ---
    seeds_k3 = [101, 202, 303]
    seeds_k7 = [101, 202, 303, 404, 505, 606, 707]

    champ_k3 = [_eval_trial(cfg, seed=s, in_bowl_g=48.0, jerk_spike=0.0) for s in seeds_k3]

    # K=3: 0/3 -> hard reject (do NOT expand to K=7)
    chal_0_of_3 = [_eval_trial(cfg, seed=s, in_bowl_g=35.0) for s in seeds_k3]
    dec_0 = decide_promotion(champ_k3, chal_0_of_3, branch_type="exploit", judge_verdict="WIN", cfg=cfg)
    assert isinstance(dec_0, PromotionDecision)
    assert dec_0.promote is False
    assert dec_0.needs_k7_expansion is False

    # K=3: 1/3 -> hard reject (do NOT expand to K=7)
    chal_1_of_3 = [
        _eval_trial(cfg, seed=101, in_bowl_g=49.0),
        _eval_trial(cfg, seed=202, in_bowl_g=35.0),
        _eval_trial(cfg, seed=303, in_bowl_g=35.0),
    ]
    dec_1 = decide_promotion(champ_k3, chal_1_of_3, branch_type="exploit", judge_verdict="WIN", cfg=cfg)
    assert dec_1.promote is False
    assert dec_1.needs_k7_expansion is False

    # K=3: 2/3 -> expand to fixed K=7
    chal_2_of_3 = [
        _eval_trial(cfg, seed=101, in_bowl_g=49.0),
        _eval_trial(cfg, seed=202, in_bowl_g=49.0),
        _eval_trial(cfg, seed=303, in_bowl_g=35.0),
    ]
    dec_2 = decide_promotion(champ_k3, chal_2_of_3, branch_type="exploit", judge_verdict="TIE", cfg=cfg)
    assert dec_2.promote is False
    assert dec_2.needs_k7_expansion is True

    # K=3: 3/3 with non-inferior paired mean -> advance / promote
    chal_3_of_3_good = [_eval_trial(cfg, seed=s, in_bowl_g=49.0, jerk_spike=0.0) for s in seeds_k3]
    dec_3_good = decide_promotion(champ_k3, chal_3_of_3_good, branch_type="exploit", judge_verdict="TIE", cfg=cfg)
    assert dec_3_good.promote is True
    assert dec_3_good.needs_k7_expansion is False

    # K=3: 3/3 BUT paired mean portion_err_g regresses > 5% vs Champion -> expand to fixed K=7
    # Champion mean portion_err_g = 2.0 g; Challenger mean portion_err_g = 4.0 g (> 2.0 * 1.05)
    chal_3_of_3_regress_err = [_eval_trial(cfg, seed=s, in_bowl_g=46.0, jerk_spike=0.0) for s in seeds_k3]
    dec_3_reg_err = decide_promotion(
        champ_k3, chal_3_of_3_regress_err, branch_type="exploit", judge_verdict="TIE", cfg=cfg
    )
    assert dec_3_reg_err.promote is False
    assert dec_3_reg_err.needs_k7_expansion is True

    # K=3: 3/3 BUT paired mean |dlj| regresses > 5% vs Champion -> expand to fixed K=7
    chal_3_of_3_regress_dlj = [_eval_trial(cfg, seed=s, in_bowl_g=48.0, jerk_spike=0.20) for s in seeds_k3]
    dec_3_reg_dlj = decide_promotion(
        champ_k3, chal_3_of_3_regress_dlj, branch_type="exploit", judge_verdict="TIE", cfg=cfg
    )
    assert dec_3_reg_dlj.promote is False
    assert dec_3_reg_dlj.needs_k7_expansion is True

    # K=7: 6/7 pass AND non-inferior paired CRN mean -> promote
    champ_k7 = [_eval_trial(cfg, seed=s, in_bowl_g=47.0, jerk_spike=0.0) for s in seeds_k7]
    chal_6_of_7_good = [
        _eval_trial(cfg, seed=s, in_bowl_g=49.5 if idx < 6 else 44.0, jerk_spike=0.0)
        for idx, s in enumerate(seeds_k7)
    ]
    dec_k7_pass = decide_promotion(champ_k7, chal_6_of_7_good, branch_type="exploit", judge_verdict="WIN", cfg=cfg)
    assert dec_k7_pass.promote is True
    assert dec_k7_pass.needs_k7_expansion is False

    # K=7: 5/7 pass -> reject (requires >= 6/7)
    chal_5_of_7 = [
        _eval_trial(cfg, seed=s, in_bowl_g=49.5 if idx < 5 else 44.0, jerk_spike=0.0)
        for idx, s in enumerate(seeds_k7)
    ]
    dec_k7_fail = decide_promotion(champ_k7, chal_5_of_7, branch_type="exploit", judge_verdict="WIN", cfg=cfg)
    assert dec_k7_fail.promote is False
    assert dec_k7_fail.needs_k7_expansion is False

    # K=7: 7/7 pass BUT paired mean portion_err_g regresses > 5% -> reject
    chal_7_of_7_reg = [_eval_trial(cfg, seed=s, in_bowl_g=45.5, jerk_spike=0.0) for s in seeds_k7]
    dec_k7_reg = decide_promotion(champ_k7, chal_7_of_7_reg, branch_type="exploit", judge_verdict="WIN", cfg=cfg)
    assert dec_k7_reg.promote is False
    assert dec_k7_reg.needs_k7_expansion is False

    # --- E. Refactor/Distill Parity + Complexity Reduction Rule ---
    # 50 trials so 1 trial = 2% (exact boundary of refactor_parity_tol = 0.02)
    champ_ref = [
        _eval_trial(cfg, scenario_id=f"sc_{i}", seed=101, in_bowl_g=49.0, llm_calls_per_scoop=1.0)
        for i in range(50)
    ]
    # 49/50 = 98% vs 100% (within 2% parity tol) AND lower llm_calls_per_scoop (0.2 < 1.0) -> PROMOTE
    chal_ref_ok_llm = [
        _eval_trial(
            cfg,
            scenario_id=f"sc_{i}",
            seed=101,
            in_bowl_g=49.0 if i < 49 else 40.0,
            llm_calls_per_scoop=0.2,
        )
        for i in range(50)
    ]
    dec_ref_llm = decide_promotion(
        champ_ref,
        chal_ref_ok_llm,
        branch_type="refactor",
        judge_verdict="TIE",
        champion_complexity=100,
        challenger_complexity=100,
        cfg=cfg,
    )
    assert dec_ref_llm.promote is True

    # Parity holds AND equal llm_calls_per_scoop, but strictly lower complexity (80 < 100) -> PROMOTE
    chal_ref_ok_loc = [
        _eval_trial(
            cfg,
            scenario_id=f"sc_{i}",
            seed=101,
            in_bowl_g=49.0 if i < 49 else 40.0,
            llm_calls_per_scoop=1.0,
        )
        for i in range(50)
    ]
    dec_ref_loc = decide_promotion(
        champ_ref,
        chal_ref_ok_loc,
        branch_type="refactor",
        judge_verdict="SKIPPED",
        champion_complexity=100,
        challenger_complexity=80,
        cfg=cfg,
    )
    assert dec_ref_loc.promote is True

    # Parity holds, but NO reduction in llm_calls_per_scoop AND NO reduction in complexity -> REJECT
    dec_ref_no_gain = decide_promotion(
        champ_ref,
        chal_ref_ok_loc,
        branch_type="refactor",
        judge_verdict="WIN",
        champion_complexity=100,
        challenger_complexity=100,
        cfg=cfg,
    )
    assert dec_ref_no_gain.promote is False

    # Pass rate drops by 4% (48/50 = 96% < 100% - 2%) even with lower llm_calls -> REJECT
    chal_ref_too_low = [
        _eval_trial(
            cfg,
            scenario_id=f"sc_{i}",
            seed=101,
            in_bowl_g=49.0 if i < 48 else 40.0,
            llm_calls_per_scoop=0.0,
        )
        for i in range(50)
    ]
    dec_ref_low = decide_promotion(
        champ_ref,
        chal_ref_too_low,
        branch_type="refactor",
        judge_verdict="WIN",
        champion_complexity=100,
        challenger_complexity=50,
        cfg=cfg,
    )
    assert dec_ref_low.promote is False

    # --- F. Auto RE-ANCHOR Hash ---
    mock_repo = tmp_path / "mock_repo"
    _init_mock_reanchor_repo(mock_repo)

    h0 = compute_reanchor_hash(mock_repo)
    assert isinstance(h0, str) and len(h0) == 64
    assert compute_reanchor_hash(mock_repo) == h0
    assert needs_reanchor(None, h0) is True
    assert needs_reanchor(h0, h0) is False

    # Editing policy/ must NOT change RE-ANCHOR hash
    (mock_repo / "simulation" / "policy" / "core_tools" / "router.py").write_text("# policy v2\n", encoding="utf-8")
    assert compute_reanchor_hash(mock_repo) == h0

    # Editing configs/experimentation.yaml MUST change RE-ANCHOR hash
    (mock_repo / "simulation" / "configs" / "experimentation.yaml").write_text("class0:\n  max_reflex_count: 1\n", encoding="utf-8")
    h1 = compute_reanchor_hash(mock_repo)
    assert h1 != h0
    assert needs_reanchor(h0, h1) is True

    # Editing configs/food_presets.yaml MUST change RE-ANCHOR hash
    (mock_repo / "simulation" / "configs" / "food_presets.yaml").write_text("presets:\n  beans: {}\n", encoding="utf-8")
    h2 = compute_reanchor_hash(mock_repo)
    assert h2 != h1

    # Editing scoop_sim/ MUST change RE-ANCHOR hash
    (mock_repo / "simulation" / "scoop_sim" / "eval.py").write_text("# eval v2\n", encoding="utf-8")
    h3 = compute_reanchor_hash(mock_repo)
    assert h3 != h2

    # Adding scoop_sim/judge.py MUST change RE-ANCHOR hash
    (mock_repo / "simulation" / "scoop_sim" / "judge.py").write_text("# judge v1\n", encoding="utf-8")
    h4 = compute_reanchor_hash(mock_repo)
    assert h4 != h3

    # Editing assets/gantry_scoop.xml MUST change RE-ANCHOR hash
    (mock_repo / "simulation" / "assets" / "gantry_scoop.xml").write_text("<mujoco model='v2'/>\n", encoding="utf-8")
    h5 = compute_reanchor_hash(mock_repo)
    assert h5 != h4


def test_evaluate_trial_multi_scoop_and_dlj_edges() -> None:
    """Verify multi-scoop target mass & T_max scaling, plus DLJ with/without trajectory recording."""
    cfg = _load_exp_cfg()
    spec_k3 = _make_spec(target_mass_g=50.0, tolerance_g=5.0, multi_scoop_k=3)

    # Multi-scoop target = 150.0 g, T_max = 20.0 * 3 = 60.0 s
    ev_ok = evaluate_trial(
        _make_gt(in_bowl_g=147.0, elapsed_s=55.0),
        _make_smooth_recording(duration_s=5.0),
        spec_k3,
        cfg,
    )
    assert len(ev_ok.class0_violations) == 0
    assert ev_ok.portion_err_g == pytest.approx(3.0)
    assert ev_ok.passed is True

    # Exceeding T_max = 60.0 s triggers Class 0 timeout
    ev_timeout = evaluate_trial(
        _make_gt(in_bowl_g=150.0, elapsed_s=61.0),
        _make_smooth_recording(duration_s=5.0),
        spec_k3,
        cfg,
    )
    assert len(ev_timeout.class0_violations) >= 1
    assert ev_timeout.passed is False

    # recording=None still returns a finite float DLJ
    ev_no_rec = evaluate_trial(_make_gt(in_bowl_g=50.0), None, _make_spec(), cfg)
    assert isinstance(ev_no_rec.dlj, float)
    assert math.isfinite(ev_no_rec.dlj)

    # Jerky trajectory produces strictly larger |dlj| than smooth quintic trajectory
    ev_smooth = evaluate_trial(_make_gt(in_bowl_g=50.0), _make_smooth_recording(jerk_spike=0.0), _make_spec(), cfg)
    ev_jerky = evaluate_trial(_make_gt(in_bowl_g=50.0), _make_smooth_recording(jerk_spike=0.25), _make_spec(), cfg)
    assert abs(ev_jerky.dlj) > abs(ev_smooth.dlj)


def test_promotion_class0_and_judge_loss_reject_all_branches() -> None:
    """Any Class 0 violation or Judge LOSS blocks promotion on exploit, explore, and refactor branches."""
    cfg = _load_exp_cfg()
    seeds_k3 = [101, 202, 303]
    champ = [_eval_trial(cfg, seed=s, in_bowl_g=48.0, llm_calls_per_scoop=1.0) for s in seeds_k3]
    chal_clean = [_eval_trial(cfg, seed=s, in_bowl_g=49.5, llm_calls_per_scoop=0.0) for s in seeds_k3]
    chal_class0 = [
        _eval_trial(cfg, seed=101, in_bowl_g=49.5, llm_calls_per_scoop=0.0),
        _eval_trial(cfg, seed=202, in_bowl_g=49.5, llm_calls_per_scoop=0.0),
        _eval_trial(cfg, seed=303, in_bowl_g=49.5, llm_calls_per_scoop=0.0, abort_cause="JOINT_LIMIT"),
    ]

    # Explore branch promotes on clean CRN + WIN/TIE/SKIPPED
    dec_explore_ok = decide_promotion(champ, chal_clean, branch_type="explore", judge_verdict="SKIPPED", cfg=cfg)
    assert dec_explore_ok.promote is True

    # Judge LOSS rejects across all branch types
    for btype in ("exploit", "explore", "refactor"):
        dec_loss = decide_promotion(
            champ,
            chal_clean,
            branch_type=btype,
            judge_verdict="LOSS",
            champion_complexity=100,
            challenger_complexity=50,
            cfg=cfg,
        )
        assert dec_loss.promote is False, f"Judge LOSS must reject branch_type={btype}"

    # Any Class 0 violation rejects across all branch types (and does not expand to K=7)
    for btype in ("exploit", "explore", "refactor"):
        dec_c0 = decide_promotion(
            champ,
            chal_class0,
            branch_type=btype,
            judge_verdict="WIN",
            champion_complexity=100,
            challenger_complexity=50,
            cfg=cfg,
        )
        assert dec_c0.promote is False, f"Class 0 violation must reject branch_type={btype}"
        assert dec_c0.needs_k7_expansion is False


# ---------------------------------------------------------------------------
# 2. Isolated git worktree Subprocess Runner & run_suite_crn
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _write_router_with_marker(router_path: Path, marker: str) -> None:
    router_path.parent.mkdir(parents=True, exist_ok=True)
    router_path.write_text(
        f'"""Test router exporting {marker}."""\n'
        f"import os\n\n"
        f"POLICY_MARKER = {marker!r}\n\n"
        f"def select_action(belief: dict) -> dict:\n"
        f'    omp = os.environ.get("OMP_NUM_THREADS", "")\n'
        f'    blas = os.environ.get("OPENBLAS_NUM_THREADS", "")\n'
        f'    gl = os.environ.get("MUJOCO_GL", "")\n'
        f'    reason = f"marker={{POLICY_MARKER}}|omp={{omp}}|blas={{blas}}|gl={{gl}}"\n'
        f'    return {{"tool": "safe_halt", "args": {{"reason": reason}}}}\n',
        encoding="utf-8",
    )


def _write_tiny_suite(suite_dir: Path) -> Path:
    suite_dir.mkdir(parents=True, exist_ok=True)
    spec_path = suite_dir / "tiny_beans.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "scenario_id": "tiny_worktree_beans",
                "wave": 1,
                "food_preset": "cooked_black_beans",
                "n_particles": 12,
                "fill_profile": "uniform",
                "pan_mode": "partitioned_active_bed",
                "target_mass_g": 20.0,
                "tolerance_g": 5.0,
                "multi_scoop_k": 1,
            }
        ),
        encoding="utf-8",
    )
    return suite_dir


def test_worktree_isolation(tmp_path: Path) -> None:
    """Two git refs run in isolated git worktrees + fresh subprocesses without dirtying working tree or sys.modules."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")

    router_path = repo / "simulation" / "policy" / "core_tools" / "router.py"
    router_path.parent.mkdir(parents=True, exist_ok=True)
    (repo / "simulation" / "policy" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "simulation" / "policy" / "core_tools" / "__init__.py").write_text("", encoding="utf-8")

    # Commit 1: ref_a
    _write_router_with_marker(router_path, "REF_A")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "commit ref_a")
    _git(repo, "tag", "ref_a")

    # Commit 2: ref_b
    _write_router_with_marker(router_path, "REF_B")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "commit ref_b")
    _git(repo, "tag", "ref_b")

    # Dirty the active working tree + add an untracked file to prove worktree runner never touches it
    _write_router_with_marker(router_path, "DIRTY_WORKING_TREE")
    untracked = repo / "untracked_sentinel.txt"
    untracked.write_text("do-not-touch", encoding="utf-8")

    suite_dir = _write_tiny_suite(tmp_path / "suite")
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    # Ensure no policy.core_tools.router is pre-loaded in parent sys.modules
    pre_modules = set(sys.modules.keys())

    res_a = run_ref_in_worktree(repo, "ref_a", suite_dir, [101], out_a)
    res_b = run_ref_in_worktree(repo, "ref_b", suite_dir, [101], out_b)

    assert res_a is not None
    assert res_b is not None

    # Verify each ref executed its own isolated commit with pinned deterministic env vars
    a_payloads = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out_a.rglob("*.json")))
    b_payloads = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out_b.rglob("*.json")))
    assert "marker=REF_A|omp=1|blas=1|gl=egl" in a_payloads
    assert "marker=REF_B" not in a_payloads
    assert "DIRTY_WORKING_TREE" not in a_payloads

    assert "marker=REF_B|omp=1|blas=1|gl=egl" in b_payloads
    assert "marker=REF_A" not in b_payloads
    assert "DIRTY_WORKING_TREE" not in b_payloads

    # Active working tree must be completely untouched
    assert "DIRTY_WORKING_TREE" in router_path.read_text(encoding="utf-8")
    assert untracked.read_text(encoding="utf-8") == "do-not-touch"

    # Temporary worktrees must be completely cleaned up
    wt_list = _git(repo, "worktree", "list", "--porcelain")
    wt_paths = [line for line in wt_list.splitlines() if line.startswith("worktree ")]
    assert len(wt_paths) == 1, f"Expected only main worktree after cleanup, got: {wt_paths}"

    # Parent process sys.modules must not be polluted with worktree policy modules
    new_policy_mods = [
        m for m in (set(sys.modules.keys()) - pre_modules)
        if m == "policy" or m.startswith("policy.")
    ]
    assert new_policy_mods == [], f"Worktree leaked modules into parent sys.modules: {new_policy_mods}"

    # Cleanup must also hold if evaluation raises an error (e.g. missing suite_dir)
    with pytest.raises(Exception):
        run_ref_in_worktree(repo, "ref_a", tmp_path / "nonexistent_suite", [101], tmp_path / "out_err")
    wt_list_after_err = _git(repo, "worktree", "list", "--porcelain")
    wt_paths_after_err = [line for line in wt_list_after_err.splitlines() if line.startswith("worktree ")]
    assert len(wt_paths_after_err) == 1, f"Worktree leaked after error: {wt_paths_after_err}"


def test_run_suite_crn_direct(tmp_path: Path) -> None:
    """run_suite_crn executes a suite in-tree/directly and returns TrialEval results."""
    policy_root = tmp_path / "policy"
    _write_router_with_marker(policy_root / "core_tools" / "router.py", "DIRECT_CRN")
    suite_dir = _write_tiny_suite(tmp_path / "suite")
    out_dir = tmp_path / "out_direct"

    results = run_suite_crn(suite_dir, [101], policy_root=policy_root, out_dir=out_dir)
    assert isinstance(results, list)
    assert len(results) == 1
    assert isinstance(results[0], TrialEval)
    assert results[0].scenario_id == "tiny_worktree_beans"
    assert results[0].seed == 101
    assert math.isfinite(results[0].portion_err_g)
    assert math.isfinite(results[0].dlj)


# ---------------------------------------------------------------------------
# 3. Self-Contrastive Kinematic Diffs
# ---------------------------------------------------------------------------


def test_contrastive_diffs() -> None:
    """compute_contrastive_diffs contrasts highest- vs. lowest-scored rollouts with exact deltas."""
    cfg = _load_exp_cfg()

    best_trial = _eval_trial(
        cfg,
        scenario_id="sc_best",
        seed=101,
        in_bowl_g=49.5,          # portion_err_g = 0.5
        total_spilled_g=0.2,     # spilled_g = 0.2
        elapsed_s=8.0,           # cycle_time_s = 8.0
        peak_impulse_ns=0.3,     # peak_impulse_ns = 0.3
        reflex_count=0,          # reflex_triggered = False
        jerk_spike=0.0,
    )
    mid_trial = _eval_trial(
        cfg,
        scenario_id="sc_mid",
        seed=202,
        in_bowl_g=47.0,          # portion_err_g = 3.0
        total_spilled_g=1.2,
        elapsed_s=12.0,
        peak_impulse_ns=1.1,
        reflex_count=0,
        jerk_spike=0.05,
    )
    worst_trial = _eval_trial(
        cfg,
        scenario_id="sc_worst",
        seed=303,
        in_bowl_g=36.0,          # portion_err_g = 14.0 (fails Class 1)
        total_spilled_g=4.7,     # spilled_g = 4.7
        elapsed_s=19.5,          # cycle_time_s = 19.5
        peak_impulse_ns=3.1,     # peak_impulse_ns = 3.1
        reflex_count=1,          # reflex_triggered = True
        jerk_spike=0.25,
    )

    diff = compute_contrastive_diffs([mid_trial, worst_trial, best_trial])
    assert isinstance(diff, dict)

    # Identify best vs worst rollouts
    best_info = diff["best"]
    worst_info = diff["worst"]
    best_id = best_info.scenario_id if isinstance(best_info, TrialEval) else best_info["scenario_id"]
    worst_id = worst_info.scenario_id if isinstance(worst_info, TrialEval) else worst_info["scenario_id"]
    assert best_id == "sc_best"
    assert worst_id == "sc_worst"

    # Concrete physical deltas (worst - best)
    deltas = diff["deltas"]
    assert isinstance(deltas, dict)
    assert deltas["portion_err_g"] == pytest.approx(worst_trial.portion_err_g - best_trial.portion_err_g)
    assert deltas["spilled_g"] == pytest.approx(worst_trial.spilled_g - best_trial.spilled_g)
    assert deltas["dlj"] == pytest.approx(worst_trial.dlj - best_trial.dlj)
    assert deltas["peak_impulse_ns"] == pytest.approx(worst_trial.peak_impulse_ns - best_trial.peak_impulse_ns)
    assert deltas["cycle_time_s"] == pytest.approx(worst_trial.cycle_time_s - best_trial.cycle_time_s)
    assert "reflex_triggered" in deltas
    assert deltas["reflex_triggered"] in (1, True, (False, True))

    # Human-readable physical takeaway
    takeaway = diff["takeaway"]
    assert isinstance(takeaway, str) and len(takeaway.strip()) > 0


# ---------------------------------------------------------------------------
# 4. CLI `eval` Subcommand Help Test
# ---------------------------------------------------------------------------


def test_cli_eval_help() -> None:
    """scoop-sim eval --help exits 0 and exposes all required M2.1 evaluation flags."""
    top = subprocess.run(
        [sys.executable, "-m", "scoop_sim.cli", "--help"],
        cwd=SIM_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert top.returncode == 0, f"Top-level CLI help failed: {top.stderr}"
    assert "eval" in top.stdout, f"Expected 'eval' subcommand in CLI help:\n{top.stdout}"

    proc = subprocess.run(
        [sys.executable, "-m", "scoop_sim.cli", "eval", "--help"],
        cwd=SIM_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"CLI eval --help exited {proc.returncode}: {proc.stderr}"
    for flag in ("--suite", "--seeds", "--champion-ref", "--challenger-ref", "--out"):
        assert flag in proc.stdout, f"Expected {flag!r} in `scoop-sim eval --help`:\n{proc.stdout}"


def test_dlj_ignores_particle_qpos_columns() -> None:
    """compute_dlj / evaluate_trial must slice to the 6 active robot joints and ignore free-joint particle DOFs."""
    cfg = _load_exp_cfg()
    base_rec = _make_smooth_recording(jerk_spike=0.0)
    n_frames = base_rec["qpos"].shape[0]
    rng = np.random.default_rng(12345)
    noisy_particles = rng.normal(loc=0.0, scale=50.0, size=(n_frames, 7 * 12)).astype(np.float32)
    full_rec = dict(base_rec)
    full_rec["qpos"] = np.concatenate([base_rec["qpos"], noisy_particles], axis=1)
    assert full_rec["qpos"].shape == (n_frames, 6 + 7 * 12)

    ev_robot_only = evaluate_trial(_make_gt(in_bowl_g=50.0), base_rec, _make_spec(), cfg)
    ev_with_particles = evaluate_trial(_make_gt(in_bowl_g=50.0), full_rec, _make_spec(), cfg)
    assert ev_with_particles.dlj == pytest.approx(ev_robot_only.dlj, rel=1e-6, abs=1e-9)


def test_worktree_older_ref_without_eval_module(tmp_path: Path) -> None:
    """run_ref_in_worktree runs host scoop_sim even when the target git ref has an older scoop_sim/ lacking eval.py."""
    repo = tmp_path / "legacy_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")

    # Simulate an older baseline tag (like champ-w0) that has simulation/scoop_sim/ without eval.py
    (repo / "simulation" / "scoop_sim").mkdir(parents=True, exist_ok=True)
    (repo / "simulation" / "scoop_sim" / "__init__.py").write_text("# legacy scoop_sim without eval\n", encoding="utf-8")

    router_path = repo / "simulation" / "policy" / "core_tools" / "router.py"
    router_path.parent.mkdir(parents=True, exist_ok=True)
    (repo / "simulation" / "policy" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "simulation" / "policy" / "core_tools" / "__init__.py").write_text("", encoding="utf-8")
    _write_router_with_marker(router_path, "LEGACY_CHAMP_W0")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "legacy champ-w0")
    _git(repo, "tag", "champ-w0")

    suite_dir = _write_tiny_suite(tmp_path / "suite")
    out_dir = tmp_path / "out_legacy"
    res = run_ref_in_worktree(repo, "champ-w0", suite_dir, [101], out_dir)
    assert len(res) == 1
    payloads = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out_dir.rglob("*.json")))
    assert "marker=LEGACY_CHAMP_W0|omp=1|blas=1|gl=egl" in payloads


# ---------------------------------------------------------------------------
# 5. Phase 1 Drift Fixes: solver_converged, DLJ fallback, min_rim_clearance_m,
#    assets/ reanchor hash, paired-mean secondary metrics, and canary screen
# ---------------------------------------------------------------------------


def test_solver_converged_false_is_class0_failure() -> None:
    """solver_converged=False triggers a Class 0 violation and fails the trial; True/absent does not."""
    cfg = _load_exp_cfg()
    spec = _make_spec()

    gt_fail = _make_gt(in_bowl_g=50.0)
    gt_fail["solver_converged"] = False
    ev_fail = evaluate_trial(gt_fail, _make_smooth_recording(), spec, cfg)
    assert ev_fail.passed is False
    assert any("solver_converged=False" in v for v in ev_fail.class0_violations)

    gt_ok = _make_gt(in_bowl_g=50.0)
    gt_ok["solver_converged"] = True
    ev_ok = evaluate_trial(gt_ok, _make_smooth_recording(), spec, cfg)
    assert ev_ok.passed is True
    assert ev_ok.class0_violations == []


def test_dlj_fallback_from_ground_truth_when_recording_none() -> None:
    """evaluate_trial falls back to ground_truth['dlj'] when recording is None, and prefers recording when present."""
    cfg = _load_exp_cfg()
    spec = _make_spec()

    gt = _make_gt(in_bowl_g=50.0)
    gt["dlj"] = -42.5
    ev_no_rec = evaluate_trial(gt, None, spec, cfg)
    assert ev_no_rec.dlj == pytest.approx(-42.5)

    # When recording is present, compute_dlj(recording) takes precedence over ground_truth['dlj']
    rec = _make_smooth_recording(jerk_spike=0.0)
    ev_with_rec = evaluate_trial(gt, rec, spec, cfg)
    assert ev_with_rec.dlj != pytest.approx(-42.5)
    assert math.isfinite(ev_with_rec.dlj)


def test_min_rim_clearance_in_trial_eval_and_contrastive_diffs() -> None:
    """min_rim_clearance_m populates from ground_truth or recording, round-trips safely, and appears in contrastive diffs."""
    cfg = _load_exp_cfg()
    spec = _make_spec()

    # From ground_truth
    gt_best = _make_gt(in_bowl_g=49.5, total_spilled_g=0.2, elapsed_s=8.0, peak_non_scrape_impulse_ns=0.3)
    gt_best["min_rim_clearance_m"] = 0.045
    ev_best = evaluate_trial(gt_best, None, spec, cfg)
    assert ev_best.min_rim_clearance_m == pytest.approx(0.045)

    # From recording kinematics_summary when absent in ground_truth
    rec_worst = _make_smooth_recording(jerk_spike=0.2, max_impulse=2.8)
    rec_worst["kinematics_summary"]["min_rim_clearance"] = 0.012
    gt_worst = _make_gt(in_bowl_g=38.0, total_spilled_g=4.0, elapsed_s=18.0, peak_non_scrape_impulse_ns=2.8)
    ev_worst = evaluate_trial(gt_worst, rec_worst, spec, cfg)
    assert ev_worst.min_rim_clearance_m == pytest.approx(0.012)

    # Backward-compatible from_dict when min_rim_clearance_m key is missing
    legacy_dict = ev_best.to_dict()
    assert legacy_dict["min_rim_clearance_m"] == pytest.approx(0.045)
    legacy_dict.pop("min_rim_clearance_m")
    restored = TrialEval.from_dict(legacy_dict)
    assert restored.min_rim_clearance_m == pytest.approx(0.0)

    # Contrastive diffs include delta and driver
    diff = compute_contrastive_diffs([ev_worst, ev_best])
    assert diff["deltas"]["min_rim_clearance_m"] == pytest.approx(0.012 - 0.045)
    assert "rim clearance" in diff["takeaway"].lower()


def test_reanchor_hash_covers_all_assets(tmp_path: Path) -> None:
    """compute_reanchor_hash changes when any file under simulation/assets/ is added or modified."""
    mock_repo = tmp_path / "mock_repo"
    _init_mock_reanchor_repo(mock_repo)
    h0 = compute_reanchor_hash(mock_repo)

    # Adding a new mesh/asset file in simulation/assets/ must change hash
    mesh_file = mock_repo / "simulation" / "assets" / "meshes" / "spoon_v1.stl"
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    mesh_file.write_bytes(b"solid spoon\nendsolid spoon\n")
    h1 = compute_reanchor_hash(mock_repo)
    assert h1 != h0

    # Modifying that asset file must change hash again
    mesh_file.write_bytes(b"solid spoon_v2\nendsolid spoon_v2\n")
    h2 = compute_reanchor_hash(mock_repo)
    assert h2 != h1

    # __pycache__ / *.pyc inside assets/ must be ignored
    pycache = mock_repo / "simulation" / "assets" / "__pycache__"
    pycache.mkdir(parents=True, exist_ok=True)
    (pycache / "ignore.pyc").write_bytes(b"\x00\x01")
    assert compute_reanchor_hash(mock_repo) == h2


def test_paired_mean_regressed_secondary_metrics() -> None:
    """_paired_mean_regressed catches spilled_g, peak_impulse_ns, mechanical_work_j, and reflex_triggered regressions."""
    cfg = _load_exp_cfg()
    seeds = [101, 202, 303]
    champ = [
        _eval_trial(
            cfg,
            seed=s,
            in_bowl_g=49.0,
            total_spilled_g=0.5,
            peak_impulse_ns=0.4,
            mechanical_work_j=1.2,
            reflex_count=0,
        )
        for s in seeds
    ]

    # Identical challenger -> no regression
    reg_none, _ = _paired_mean_regressed(list(zip(champ, champ)), eps=0.05)
    assert reg_none is False

    # 1. spilled_g regression (0.5 -> 0.8 > 0.525)
    chal_spill = [_eval_trial(cfg, seed=s, in_bowl_g=49.0, total_spilled_g=0.8) for s in seeds]
    reg_spill, msg_spill = _paired_mean_regressed(list(zip(champ, chal_spill)), eps=0.05)
    assert reg_spill is True and "spilled_g" in msg_spill

    # 2. peak_impulse_ns regression (0.4 -> 0.6 > 0.42)
    chal_imp = [_eval_trial(cfg, seed=s, in_bowl_g=49.0, peak_impulse_ns=0.6) for s in seeds]
    reg_imp, msg_imp = _paired_mean_regressed(list(zip(champ, chal_imp)), eps=0.05)
    assert reg_imp is True and "peak_impulse_ns" in msg_imp

    # 3. mechanical_work_j regression (1.2 -> 1.5 > 1.26)
    chal_work = [_eval_trial(cfg, seed=s, in_bowl_g=49.0, mechanical_work_j=1.5) for s in seeds]
    reg_work, msg_work = _paired_mean_regressed(list(zip(champ, chal_work)), eps=0.05)
    assert reg_work is True and "mechanical_work_j" in msg_work

    # 4. reflex_triggered rate regression (0.0 -> 0.333 > 0.05)
    chal_reflex = [
        _eval_trial(cfg, seed=s, in_bowl_g=49.0, reflex_count=(1 if i == 0 else 0))
        for i, s in enumerate(seeds)
    ]
    reg_ref, msg_ref = _paired_mean_regressed(list(zip(champ, chal_reflex)), eps=0.05)
    assert reg_ref is True and "reflex_triggered" in msg_ref


def test_run_canary_screen_selects_active_plus_pinned_canaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_canary_screen runs 1 seed over all Active YAMLs + up to n_canaries sorted Pinned YAMLs with save_archival=False."""
    active_dir = tmp_path / "active"
    pinned_dir = tmp_path / "pinned"
    active_dir.mkdir()
    pinned_dir.mkdir()

    for name in ("a2.yaml", "a1.yaml"):
        (active_dir / name).write_text("scenario_id: active\n", encoding="utf-8")
    for idx in range(1, 8):
        (pinned_dir / f"p{idx}.yaml").write_text(f"scenario_id: p{idx}\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    def _fake_run_suite_crn(
        suite_dir: Any,
        seeds: Any,
        *,
        policy_root: Any = None,
        out_dir: Any = None,
        cfg: Any = None,
        save_archival: bool = False,
    ) -> list[TrialEval]:
        captured["yamls"] = [Path(p).name for p in suite_dir]
        captured["seeds"] = list(seeds)
        captured["save_archival"] = save_archival
        captured["policy_root"] = policy_root
        captured["out_dir"] = out_dir
        return [
            TrialEval(
                scenario_id=Path(p).stem,
                seed=int(seeds[0]),
                passed=True,
                class0_violations=[],
                portion_err_g=1.0,
                spilled_g=0.2,
                cycle_time_s=8.0,
                dlj=-10.0,
                mechanical_work_j=1.0,
                peak_impulse_ns=0.3,
                reflex_triggered=False,
                llm_calls_per_scoop=0.0,
            )
            for p in suite_dir
        ]

    monkeypatch.setattr("scoop_sim.eval.run_suite_crn", _fake_run_suite_crn)

    out_dir = tmp_path / "canary_out"
    evals = run_canary_screen(active_dir, pinned_dir, seed=202, n_canaries=5, out_dir=out_dir)

    assert captured["yamls"] == ["a1.yaml", "a2.yaml", "p1.yaml", "p2.yaml", "p3.yaml", "p4.yaml", "p5.yaml"]
    assert captured["seeds"] == [202]
    assert captured["save_archival"] is False
    assert captured["out_dir"] == out_dir
    assert len(evals) == 7
    assert [ev.scenario_id for ev in evals] == ["a1", "a2", "p1", "p2", "p3", "p4", "p5"]
