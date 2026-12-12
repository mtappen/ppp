"""M3.1 unit & integration tests: Stateless exp.py Guardrails, Recovery & CLI.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§8)
  - simulation/docs/experimentation_milestones.md (M3)
  - simulation/docs/experimentation_requirements.md (§2.2, §2.3, §6.3)
  - simulation/configs/experimentation.yaml
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from scoop_sim.env import ScoopEnv
from scoop_sim.eval import TrialEval
from scoop_sim.exp import (
    DEFAULT_PROBE_DELTAS,
    BudgetCheckResult,
    CompressionGateResult,
    OscillationResult,
    QuorumResult,
    RewindProbeResult,
    WriteScopeResult,
    check_budget_cap,
    check_compression_gate,
    check_escalation_triggers,
    check_oscillation_lock,
    check_write_scope,
    compute_evidence_quorum,
    effective_wave_pass_rate,
    extract_git_changed_symbols,
    generate_next_wave_scenarios,
    generate_wave_report,
    quarantine_scenario,
    record_skill_survival,
    record_wave_history,
    rewind_and_probe,
    route_human_feedback,
    select_anomaly_clips,
    triage_quarantined,
)
from scoop_sim.judge import load_anchors
from scoop_sim.scenarios import FeasibilityResult, ScenarioSpec, load_scenario
from scoop_sim.tracing import TraceManifest, save_trace

SIM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXP_CFG_PATH = SIM_ROOT / "configs" / "experimentation.yaml"


def _load_exp_cfg() -> dict[str, Any]:
    return yaml.safe_load(DEFAULT_EXP_CFG_PATH.read_text(encoding="utf-8"))


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_temp_git_repo(repo: Path) -> None:
    """Create a minimal git repo matching simulation/ layout and tag champ-w0."""
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "test@example.com")

    files = {
        "simulation/policy/core_tools/router.py": "def select_action(belief):\n    return {}\n",
        "simulation/policy/scratch_skills/.keep": "",
        "simulation/tests/policy/test_router.py": "def test_stub():\n    assert True\n",
        "simulation/configs/objective_prompt.md": "Scoop target weight cleanly.\n",
        "simulation/scoop_sim/eval.py": "# read-only core\n",
        "simulation/scenarios/pinned/s1.yaml": "scenario_id: s1\nwave: 1\nfood_preset: dry_beans\n",
    }
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial champ-w0")
    _git(repo, "tag", "champ-w0")


def _make_trial(
    *,
    scenario_id: str = "w1_beans",
    seed: int = 101,
    passed: bool = True,
    class0_violations: list[str] | None = None,
    in_bowl_g: float = 50.0,
    target_total_g: float = 50.0,
    spilled_g: float = 0.5,
    cycle_time_s: float = 10.0,
    dlj: float = -120.0,
    mechanical_work_j: float = 1.5,
    peak_impulse_ns: float = 0.4,
    reflex_triggered: bool = False,
    reflex_count: int = 0,
    llm_calls_per_scoop: float = 0.0,
    abort_cause: str = "NONE",
) -> TrialEval:
    return TrialEval(
        scenario_id=scenario_id,
        seed=seed,
        passed=passed,
        class0_violations=list(class0_violations or []),
        portion_err_g=abs(in_bowl_g - target_total_g),
        spilled_g=spilled_g,
        cycle_time_s=cycle_time_s,
        dlj=dlj,
        mechanical_work_j=mechanical_work_j,
        peak_impulse_ns=peak_impulse_ns,
        reflex_triggered=reflex_triggered,
        llm_calls_per_scoop=llm_calls_per_scoop,
        in_bowl_g=in_bowl_g,
        target_total_g=target_total_g,
        reflex_count=reflex_count,
        abort_cause=abort_cause,
    )


def _bottleneck_sig(item: Any) -> str:
    if isinstance(item, dict):
        return str(item["signature"])
    if hasattr(item, "signature"):
        return str(item.signature)
    return str(item)


# ---------------------------------------------------------------------------
# 1. Write-Scope Guard
# ---------------------------------------------------------------------------


def test_write_scope_guard(tmp_path: Path) -> None:
    """Verify git diff write-scope guard allows policy/ & tests/policy/, blocks core/configs/scenarios,
    and flags proposed_objective_prompt.md edits for Escalation Pause #2.
    """
    repo = tmp_path / "repo"
    _init_temp_git_repo(repo)

    # Case 1: Allowed edits under simulation/policy/core_tools/ and simulation/tests/policy/
    _git(repo, "checkout", "-b", "branch-allowed", "champ-w0")
    (repo / "simulation/policy/core_tools/router.py").write_text(
        "def select_action(belief):\n    return {'tool': 'safe_halt'}\n",
        encoding="utf-8",
    )
    (repo / "simulation/tests/policy/test_router.py").write_text(
        "def test_stub():\n    assert 1 == 1\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "allowed policy edit")

    res_ok = check_write_scope(repo, "champ-w0", "HEAD")
    assert isinstance(res_ok, WriteScopeResult)
    assert res_ok.ok is True
    assert list(res_ok.violations) == []
    assert res_ok.prompt_edit_proposed is False

    # Case 2: Staged proposed_objective_prompt.md is allowed in policy/ but sets prompt_edit_proposed=True
    (repo / "simulation/policy/proposed_objective_prompt.md").write_text(
        "Clarification: allow light pan-floor scrape.\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "propose objective prompt edit")

    res_prompt = check_write_scope(repo, "champ-w0", "HEAD")
    assert res_prompt.ok is True
    assert list(res_prompt.violations) == []
    assert res_prompt.prompt_edit_proposed is True

    # Case 3: Editing simulation/scoop_sim/ is hard-rejected
    _git(repo, "checkout", "-b", "branch-bad-sim", "champ-w0")
    (repo / "simulation/scoop_sim/eval.py").write_text("# tampered\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "tamper scoop_sim")

    res_sim = check_write_scope(repo, "champ-w0", "HEAD")
    assert res_sim.ok is False
    assert "simulation/scoop_sim/eval.py" in res_sim.violations

    # Case 4: Editing simulation/configs/objective_prompt.md directly is hard-rejected
    _git(repo, "checkout", "-b", "branch-bad-prompt", "champ-w0")
    (repo / "simulation/configs/objective_prompt.md").write_text(
        "Relaxed objective\n", encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "tamper objective_prompt.md")

    res_cfg = check_write_scope(repo, "champ-w0", "HEAD")
    assert res_cfg.ok is False
    assert "simulation/configs/objective_prompt.md" in res_cfg.violations

    # Case 5: Editing simulation/scenarios/ is hard-rejected
    _git(repo, "checkout", "-b", "branch-bad-scenario", "champ-w0")
    (repo / "simulation/scenarios/pinned/s1.yaml").write_text(
        "scenario_id: s1\nwave: 1\nfood_preset: dry_beans\ntolerance_g: 50.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "tamper scenario")

    res_scen = check_write_scope(repo, "champ-w0", "HEAD")
    assert res_scen.ok is False
    assert "simulation/scenarios/pinned/s1.yaml" in res_scen.violations


# ---------------------------------------------------------------------------
# 2. Compression Gate (AST Lint, Scratch Cap & 2-Wave Survival)
# ---------------------------------------------------------------------------


def test_compression_ast_lint(tmp_path: Path) -> None:
    """Verify AST rejects scenario_id / food preset / scenario YAML literals in core_tools/,
    enforces <= 5 scratch_skills/, and tracks 2-wave survival in skill_registry.json.
    """
    policy_root = tmp_path / "policy"
    core_dir = policy_root / "core_tools"
    scratch_dir = policy_root / "scratch_skills"
    core_dir.mkdir(parents=True)
    scratch_dir.mkdir(parents=True)
    registry_path = tmp_path / "runs" / "skill_registry.json"

    # Clean core tool + 3 scratch skills -> PASS
    (core_dir / "clean_scoop.py").write_text(
        "def compute_entry(heightmap, target_mass_g):\n"
        "    return {'entry_z': 0.128, 'drag_len': 0.07}\n",
        encoding="utf-8",
    )
    for i in range(3):
        (scratch_dir / f"skill_{i}.py").write_text(
            f"def run():\n    return {i}\n", encoding="utf-8"
        )

    res_clean = check_compression_gate(policy_root, registry_path, max_scratch_skills=5)
    assert isinstance(res_clean, CompressionGateResult)
    assert res_clean.ok is True
    assert list(res_clean.ast_violations) == []
    assert res_clean.scratch_skill_count == 3

    # Inject scenario_id identifier into core_tools/ -> FAIL
    bad_id = core_dir / "bad_scenario_id.py"
    bad_id.write_text(
        "def pick_params(scenario_id):\n"
        "    return 0.08 if scenario_id else 0.05\n",
        encoding="utf-8",
    )
    res_bad_id = check_compression_gate(policy_root, registry_path, max_scratch_skills=5)
    assert res_bad_id.ok is False
    assert any("scenario_id" in v for v in res_bad_id.ast_violations)
    bad_id.unlink()

    # Inject food preset literal "sticky_black_beans" into core_tools/ -> FAIL
    bad_food = core_dir / "bad_food_literal.py"
    bad_food.write_text(
        "def pick_shake(mode):\n"
        "    if mode == 'sticky_black_beans':\n"
        "        return 0.15\n"
        "    return 0.05\n",
        encoding="utf-8",
    )
    res_bad_food = check_compression_gate(policy_root, registry_path, max_scratch_skills=5)
    assert res_bad_food.ok is False
    assert any("sticky_black_beans" in v for v in res_bad_food.ast_violations)
    bad_food.unlink()

    # Inject scenario YAML filename literal into core_tools/ -> FAIL
    bad_yaml = core_dir / "bad_yaml_literal.py"
    bad_yaml.write_text(
        "SPECIAL = 'w1_depleted_front_beans.yaml'\n",
        encoding="utf-8",
    )
    res_bad_yaml = check_compression_gate(policy_root, registry_path, max_scratch_skills=5)
    assert res_bad_yaml.ok is False
    assert len(res_bad_yaml.ast_violations) >= 1
    bad_yaml.unlink()

    # Exceed max_scratch_skills (6 > 5) -> FAIL
    for i in range(3, 6):
        (scratch_dir / f"skill_{i}.py").write_text(
            f"def run():\n    return {i}\n", encoding="utf-8"
        )
    res_too_many = check_compression_gate(policy_root, registry_path, max_scratch_skills=5)
    assert res_too_many.ok is False
    assert res_too_many.scratch_skill_count == 6

    # Prune back to 4 scratch skills and verify 2-wave survival ledger
    (scratch_dir / "skill_5.py").unlink()
    (scratch_dir / "skill_4.py").unlink()

    record_skill_survival(registry_path, "skill_0", wave=1)
    assert registry_path.is_file()
    res_w1 = check_compression_gate(policy_root, registry_path, max_scratch_skills=5)
    assert res_w1.ok is True
    assert "skill_0" not in res_w1.ready_for_graduation

    # Same wave recorded twice should NOT count as 2 waves
    record_skill_survival(registry_path, "skill_0", wave=1)
    res_w1_dup = check_compression_gate(policy_root, registry_path, max_scratch_skills=5)
    assert "skill_0" not in res_w1_dup.ready_for_graduation

    # Second distinct wave -> ready for graduation
    record_skill_survival(registry_path, "skill_0", wave=2)
    res_w2 = check_compression_gate(policy_root, registry_path, max_scratch_skills=5)
    assert res_w2.ok is True
    assert "skill_0" in res_w2.ready_for_graduation

    # Verify JSON persistence
    reg_data = json.loads(registry_path.read_text(encoding="utf-8"))
    assert "skill_0" in reg_data


# ---------------------------------------------------------------------------
# 3. Evidence Quorum & 3-Wave Oscillation Lock
# ---------------------------------------------------------------------------


def test_quorum_and_oscillation_lock(tmp_path: Path) -> None:
    """Verify Evidence Quorum (single-seed Class 1 ignored; >=2 scenarios or >=2 seeds surfaced;
    Class 0 bypasses quorum) and 3-Wave Oscillation Lock ((file, symbol) revert & 10% param return).
    """
    # --- Part A: Evidence Quorum ---
    # 1) Single-seed Class 1 failure is ignored by quorum
    single_c1 = [
        _make_trial(scenario_id="s1", seed=101, passed=True, in_bowl_g=50.0),
        _make_trial(scenario_id="s2", seed=101, passed=True, in_bowl_g=51.0),
        _make_trial(scenario_id="s3", seed=101, passed=False, in_bowl_g=25.0),  # single UNDER_SCOOP
    ]
    q_single = compute_evidence_quorum(single_c1)
    assert isinstance(q_single, QuorumResult)
    assert len(q_single.bottlenecks) == 0
    assert q_single.contrastive_diffs is not None

    # 2) Same Class 1 failure across >= 2 seeds of the same scenario surfaces as bottleneck
    multi_seed_c1 = [
        _make_trial(scenario_id="s1", seed=101, passed=False, in_bowl_g=22.0),
        _make_trial(scenario_id="s1", seed=202, passed=False, in_bowl_g=24.0),
        _make_trial(scenario_id="s2", seed=101, passed=True, in_bowl_g=50.0),
    ]
    q_seeds = compute_evidence_quorum(multi_seed_c1)
    assert 1 <= len(q_seeds.bottlenecks) <= 2
    assert any("UNDER_SCOOP" in _bottleneck_sig(b) for b in q_seeds.bottlenecks)

    # 3) Same Class 1 failure across >= 2 distinct scenarios surfaces as bottleneck
    multi_scen_c1 = [
        _make_trial(scenario_id="s1", seed=101, passed=False, spilled_g=6.5),
        _make_trial(scenario_id="s2", seed=101, passed=False, spilled_g=7.2),
        _make_trial(scenario_id="s3", seed=101, passed=True, spilled_g=0.2),
    ]
    q_scens = compute_evidence_quorum(multi_scen_c1)
    assert 1 <= len(q_scens.bottlenecks) <= 2
    assert any("RIM_SPILL" in _bottleneck_sig(b) for b in q_scens.bottlenecks)

    # 4) Single-seed Class 0 violation bypasses quorum immediately
    single_c0 = [
        _make_trial(scenario_id="s1", seed=101, passed=True),
        _make_trial(
            scenario_id="s2",
            seed=101,
            passed=False,
            class0_violations=["elapsed_s=30.0 exceeds T_max=25.0"],
        ),
    ]
    q_c0 = compute_evidence_quorum(single_c0)
    assert len(q_c0.bottlenecks) >= 1
    assert any(_bottleneck_sig(b).startswith("CLASS0:") for b in q_c0.bottlenecks)

    # 5) Top bottlenecks capped at <= 2 even when 3+ recurring signatures exist
    many_recurring = [
        _make_trial(scenario_id="s1", seed=101, passed=False, in_bowl_g=20.0, spilled_g=6.0, peak_impulse_ns=4.0),
        _make_trial(scenario_id="s2", seed=101, passed=False, in_bowl_g=21.0, spilled_g=6.5, peak_impulse_ns=4.5),
        _make_trial(scenario_id="s3", seed=101, passed=False, in_bowl_g=80.0, reflex_triggered=True, reflex_count=1),
        _make_trial(scenario_id="s4", seed=101, passed=False, in_bowl_g=82.0, reflex_triggered=True, reflex_count=1),
    ]
    q_cap = compute_evidence_quorum(many_recurring)
    assert len(q_cap.bottlenecks) == 2

    # --- Part B: 3-Wave Oscillation Lock ---
    history_path = tmp_path / "runs" / "wave_history.json"
    record_wave_history(
        history_path,
        wave=1,
        changes=[("policy/core_tools/router.py", "select_action")],
        numeric_params={"lift_pitch_rate": 0.50, "drag_len": 0.070},
    )
    record_wave_history(
        history_path,
        wave=2,
        changes=[("policy/core_tools/scoop.py", "plan_drag")],
        numeric_params={"lift_pitch_rate": 0.80, "drag_len": 0.095},
    )
    assert history_path.is_file()

    # Reverting/re-touching a (file, symbol) modified within the last 3 waves -> conflict
    osc_sym = check_oscillation_lock(
        history_path,
        current_changes=[("policy/core_tools/router.py", "select_action")],
        numeric_params={"lift_pitch_rate": 0.90},
    )
    assert isinstance(osc_sym, OscillationResult)
    assert osc_sym.ok is False
    assert len(osc_sym.conflicts) >= 1

    # Moving a numeric param back within 10% of its w-2 value (0.50 -> 0.52 is 4% diff) -> conflict
    osc_param = check_oscillation_lock(
        history_path,
        current_changes=[("policy/core_tools/pour.py", "compute_pour")],
        numeric_params={"lift_pitch_rate": 0.52},
    )
    assert osc_param.ok is False
    assert any("lift_pitch_rate" in c for c in osc_param.conflicts)

    # Keeping a numeric param at its w-1 value (0.80) must NOT trigger an oscillation conflict
    # (spec only flags returns within 10% of w-2 or w-3 values)
    osc_w1 = check_oscillation_lock(
        history_path,
        current_changes=[("policy/core_tools/pour.py", "compute_pour")],
        numeric_params={"lift_pitch_rate": 0.80},
    )
    assert osc_w1.ok is True
    assert list(osc_w1.conflicts) == []

    # Fresh symbol + numeric param NOT returning within 10% of w-2/w-3 -> clean pass
    osc_clean = check_oscillation_lock(
        history_path,
        current_changes=[("policy/core_tools/pour.py", "compute_pour")],
        numeric_params={"lift_pitch_rate": 0.95},
    )
    assert osc_clean.ok is True
    assert list(osc_clean.conflicts) == []

    # After 3 more waves (waves 3, 4, 5), wave 1's (file, symbol) is outside the 3-wave window
    for w in (3, 4, 5):
        record_wave_history(
            history_path,
            wave=w,
            changes=[(f"policy/core_tools/mod_{w}.py", f"fn_{w}")],
            numeric_params={"lift_pitch_rate": 0.95 + 0.05 * w},
        )
    osc_expired = check_oscillation_lock(
        history_path,
        current_changes=[("policy/core_tools/router.py", "select_action")],
        numeric_params={"lift_pitch_rate": 1.35},
    )
    assert osc_expired.ok is True


# ---------------------------------------------------------------------------
# 4. Provisional Quarantine & Triage
# ---------------------------------------------------------------------------


def test_quarantine_counts_as_fail(tmp_path: Path) -> None:
    """Verify <= 1/wave quarantine cap, QUARANTINED_PENDING_HUMAN still counts as fail in
    effective_wave_pass_rate, and human triage('scenario_defect' | 'keep') updates status cleanly.
    """
    active_dir = tmp_path / "scenarios" / "active"
    quarantine_dir = tmp_path / "scenarios" / "quarantine"
    active_dir.mkdir(parents=True)
    quarantine_dir.mkdir(parents=True)

    s1 = active_dir / "w1_s1.yaml"
    s2 = active_dir / "w1_s2.yaml"
    s1.write_text(
        yaml.safe_dump({"scenario_id": "w1_s1", "wave": 1, "food_preset": "dry_beans"}),
        encoding="utf-8",
    )
    s2.write_text(
        yaml.safe_dump({"scenario_id": "w1_s2", "wave": 1, "food_preset": "dry_beans"}),
        encoding="utf-8",
    )

    # First quarantine in wave 1 succeeds and tags QUARANTINED_PENDING_HUMAN
    q_path = quarantine_scenario(s1, quarantine_dir, wave=1, max_per_wave=1)
    assert q_path.is_file()
    assert not s1.exists()
    q_raw = yaml.safe_load(q_path.read_text(encoding="utf-8"))
    assert q_raw["quarantine_status"] == "QUARANTINED_PENDING_HUMAN"

    # Second quarantine in the same wave exceeds max_per_wave=1 -> ValueError
    with pytest.raises(ValueError):
        quarantine_scenario(s2, quarantine_dir, wave=1, max_per_wave=1)

    # Crucially: QUARANTINED_PENDING_HUMAN still counts as a fail in the denominator!
    assert effective_wave_pass_rate(passed=4, total=4, pending_quarantine_count=1) == pytest.approx(0.8)
    assert effective_wave_pass_rate(passed=3, total=4, pending_quarantine_count=1) == pytest.approx(0.6)

    # Human triage confirms scenario_defect -> removes from pending quarantine / denominator
    triage_res = triage_quarantined(quarantine_dir, "w1_s1", "scenario_defect")
    assert triage_res is not None
    if q_path.exists():
        q_after = yaml.safe_load(q_path.read_text(encoding="utf-8"))
        assert q_after.get("quarantine_status") != "QUARANTINED_PENDING_HUMAN"
    # Pending count is now 0 -> pass rate reflects only valid scenarios
    assert effective_wave_pass_rate(passed=4, total=4, pending_quarantine_count=0) == pytest.approx(1.0)

    # Invalid verdict must raise ValueError
    with pytest.raises(ValueError):
        triage_quarantined(quarantine_dir, "w1_s1", "invalid_verdict")

    # Wave 2 allows a new quarantine, and triage(..., 'keep') restores it to active_dir
    q_path_w2 = quarantine_scenario(s2, quarantine_dir, wave=2, max_per_wave=1)
    assert q_path_w2.is_file()
    triage_quarantined(quarantine_dir, "w1_s2", "keep", restore_dir=active_dir)
    assert not q_path_w2.exists()
    restored = active_dir / "w1_s2.yaml"
    assert restored.is_file()
    restored_raw = yaml.safe_load(restored.read_text(encoding="utf-8"))
    assert restored_raw.get("quarantine_status") != "QUARANTINED_PENDING_HUMAN"


# ---------------------------------------------------------------------------
# 5. On-Demand Rewind-and-Probe
# ---------------------------------------------------------------------------


def _create_lightweight_trace(
    out_dir: Path,
    *,
    scenario_id: str,
    target_mass_g: float,
    tolerance_g: float,
) -> Path:
    """Run a fast real ScoopEnv stroke on sticky_black_beans (30 particles) and save trace.json."""
    spec = ScenarioSpec(
        scenario_id=scenario_id,
        wave=1,
        food_preset="sticky_black_beans",
        n_particles=30,
        fill_profile="uniform",
        pan_mode="partitioned_active_bed",
        scrape_remaining=True,
        target_mass_g=target_mass_g,
        tolerance_g=tolerance_g,
    )
    env = ScoopEnv()
    env.reset(spec, seed=42)
    stroke_kwargs = {
        "entry_x": 0.0,
        "entry_y": -0.38,
        "entry_z": 0.130,
        "approach_pitch": -0.20,
        "drag_len": 0.07,
        "lift_pitch_rate": 0.50,
        "drop_x": 0.0,
        "drop_y": -0.115,
        "drop_z": 0.195,
        "pour_angle": 0.80,
        "shake_amp": 0.05,
        "shake_hz": 2.5,
    }
    env.execute_scoop_stroke(**stroke_kwargs)
    metrics = env.get_ground_truth_metrics()
    manifest = TraceManifest(
        sim_git_sha="test_sha",
        mjcf_hash="test_mjcf",
        food_preset_hash="test_food",
        policy_git_sha="test_policy",
        scenario_id=spec.scenario_id,
        scenario_spec=dataclasses.asdict(spec),
        physics_seed=42,
        commands=[{"name": "execute_scoop_stroke", "kwargs": stroke_kwargs}],
        llm_calls_per_scoop=0.0,
        summary=metrics,
    )
    return save_trace(manifest, out_dir)


def test_rewind_and_probe(tmp_path: Path) -> None:
    """Verify rewind_and_probe replays a real lightweight trace.json to t_rewind,
    restores snapshot() with DEM bond_state, evaluates probes, and returns EXPLOIT vs EXPLORE.
    """
    # Verify default 6-point perturbation grid covers [lift_pitch_rate, drag_len, entry_z, pour_angle]
    assert len(DEFAULT_PROBE_DELTAS) == 6
    covered_keys = {k for delta in DEFAULT_PROBE_DELTAS for k in delta.keys()}
    assert {"lift_pitch_rate", "drag_len", "entry_z", "pour_angle"}.issubset(covered_keys)

    # Fast 2-point injectable probe grid for real MuJoCo unit test speed
    fast_deltas = [
        {"lift_pitch_rate": 0.10, "drag_len": 0.005},
        {"entry_z": -0.002, "pour_angle": 0.05},
    ]

    # Case A: Impossible target (500 g from 30 beans) -> 0 passing probes -> EXPLORE
    trace_explore = _create_lightweight_trace(
        tmp_path / "trace_explore",
        scenario_id="m3_probe_explore",
        target_mass_g=500.0,
        tolerance_g=1.0,
    )
    res_explore = rewind_and_probe(trace_explore, t_offset_s=0.5, probe_deltas=fast_deltas)
    assert isinstance(res_explore, RewindProbeResult)
    assert res_explore.t_rewind >= 0.0
    assert res_explore.bond_state_captured is True
    assert res_explore.passing_probes == 0
    assert len(res_explore.probe_results) == len(fast_deltas)
    assert res_explore.recommendation == "EXPLORE"

    # Case B: Achievable target with generous tolerance -> >= 1 passing probe -> EXPLOIT
    trace_exploit = _create_lightweight_trace(
        tmp_path / "trace_exploit",
        scenario_id="m3_probe_exploit",
        target_mass_g=2.0,
        tolerance_g=50.0,
    )
    res_exploit = rewind_and_probe(trace_exploit, t_offset_s=0.5, probe_deltas=fast_deltas)
    assert res_exploit.t_rewind >= 0.0
    assert res_exploit.bond_state_captured is True
    assert res_exploit.passing_probes >= 1
    assert res_exploit.recommendation == "EXPLOIT"


# ---------------------------------------------------------------------------
# 6. Adversarial Next-Wave Scenario Generator
# ---------------------------------------------------------------------------


def test_adversarial_next_wave_generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify generate_next_wave_scenarios synthesizes next-wave ScenarioSpec YAMLs targeting
    bottlenecks and gates every candidate through scenarios.check_scenario_feasibility().
    """
    calls: list[str] = []

    def _fake_feasibility(spec: ScenarioSpec, **kwargs: Any) -> FeasibilityResult:
        del kwargs
        calls.append(spec.scenario_id)
        # Reject every 2nd candidate to verify infeasible candidates are NOT written
        ok = len(calls) % 2 == 1
        return FeasibilityResult(
            ok=ok,
            reasons=() if ok else ("synthetic infeasible",),
            settled_ke=1e-6,
            reachable_mass_g=120.0,
            centroid_xyz=(0.0, -0.34, 0.13),
        )

    import scoop_sim.scenarios as scenarios_mod

    monkeypatch.setattr(scenarios_mod, "check_scenario_feasibility", _fake_feasibility)

    out_dir = tmp_path / "wave_2_scenarios"
    written = generate_next_wave_scenarios(
        wave_num=2,
        bottlenecks=["UNDER_SCOOP", "RIM_SPILL"],
        out_dir=out_dir,
        check_feasibility=True,
    )
    assert len(calls) >= 2
    assert len(written) >= 1
    assert len(written) < len(calls), "Infeasible candidates must be filtered out"
    for path in written:
        assert path.is_file()
        spec = load_scenario(path)
        assert spec.wave == 2


# ---------------------------------------------------------------------------
# 7. Feedback Router, Budget Cap, Wave Report & CLI --help
# ---------------------------------------------------------------------------


def test_feedback_wave_report_and_cli_help(tmp_path: Path) -> None:
    """Verify typed human feedback routing, budget cap check, Wave Report generation,
    and --help for all 5 new CLI subcommands (promote, quorum, rewind-probe, feedback, triage).
    """
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)

    # 1) Typed Human Feedback Router
    hint_rec = route_human_feedback("hint", "Try slower lift pitch rate near pan rim", runs_dir)
    assert hint_rec["feedback_type"] == "hint"
    assert (runs_dir / "feedback_log.jsonl").is_file()

    defect_rec = route_human_feedback("scenario_defect", "Particles clipped partition", runs_dir)
    assert defect_rec["feedback_type"] == "scenario_defect"

    principle_rec = route_human_feedback(
        "global_principle", "Never slam rim during top-up", runs_dir
    )
    assert principle_rec["feedback_type"] == "global_principle"

    # Verify all 3 non-anchor records were appended as valid JSONL lines with typed routing metadata
    fb_lines = [
        json.loads(line)
        for line in (runs_dir / "feedback_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(fb_lines) == 3
    assert [rec["feedback_type"] for rec in fb_lines] == [
        "hint",
        "scenario_defect",
        "global_principle",
    ]
    assert fb_lines[0]["text"] == "Try slower lift pitch rate near pan rim"
    assert fb_lines[1]["text"] == "Particles clipped partition"
    assert fb_lines[2]["text"] == "Never slam rim during top-up"
    for rec in fb_lines:
        assert rec.get("route"), f"Expected non-empty routing metadata in {rec!r}"

    # Anchor feedback routes to judge.append_anchor_label -> anchors.jsonl
    anchor_rec = route_human_feedback(
        "anchor",
        "Very smooth human-like pour",
        runs_dir,
        trace_id="w1_beans_seed101",
        label=5,
        regime="cooked_black_beans",
    )
    assert anchor_rec["feedback_type"] == "anchor"
    anchors = load_anchors(runs_dir / "anchors.jsonl")
    assert len(anchors) == 1
    assert anchors[0]["trace_id"] == "w1_beans_seed101"
    assert anchors[0]["label"] == 5

    # Invalid feedback_type rejected
    with pytest.raises(ValueError):
        route_human_feedback("unknown_type", "oops", runs_dir)

    # 2) Budget Cap Check
    cfg = _load_exp_cfg()
    budget_path = runs_dir / "budget.json"
    budget_path.write_text(
        json.dumps({"total_tokens": 12000, "wall_clock_s": 120.0}),
        encoding="utf-8",
    )
    b_ok = check_budget_cap(budget_path, cfg)
    assert isinstance(b_ok, BudgetCheckResult)
    assert b_ok.ok is True
    assert list(b_ok.exceeded) == []

    budget_path.write_text(
        json.dumps({"total_tokens": 9999999, "wall_clock_s": 9999.0}),
        encoding="utf-8",
    )
    b_over = check_budget_cap(budget_path, cfg)
    assert b_over.ok is False
    assert len(b_over.exceeded) == 2
    exceeded_joined = " ".join(b_over.exceeded).lower()
    assert "token" in exceeded_joined
    assert "wall" in exceeded_joined or "clock" in exceeded_joined

    # 3) Markdown Wave Report Generation
    report = generate_wave_report(
        wave=3,
        active_evals=[_make_trial(scenario_id="w3_a1", passed=True, llm_calls_per_scoop=0.0)],
        pinned_evals=[_make_trial(scenario_id="p1", passed=True, llm_calls_per_scoop=0.0)],
        holdout_evals=[_make_trial(scenario_id="h01", passed=True, llm_calls_per_scoop=0.0)],
        archive_evals=[_make_trial(scenario_id="arch1", passed=True, llm_calls_per_scoop=0.0)],
        llm_calls_trend=[2.0, 0.5, 0.0],
        tool_diff="M simulation/policy/core_tools/router.py",
        anomaly_clips=["runs/w3/clip1/contact_sheet.png", "runs/w3/clip2/contact_sheet.png"],
    )
    assert isinstance(report, str)
    assert "Active" in report
    assert "Pinned" in report
    assert "Holdout" in report
    assert "Archive" in report
    assert "llm_calls_per_scoop" in report
    assert "router.py" in report
    assert "clip1/contact_sheet.png" in report
    assert "clip2/contact_sheet.png" in report

    # 4) CLI --help for all 5 new subcommands
    for subcmd in ("promote", "quorum", "rewind-probe", "feedback", "triage"):
        proc = subprocess.run(
            [sys.executable, "-m", "scoop_sim.cli", subcmd, "--help"],
            cwd=SIM_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"CLI subcommand {subcmd!r} --help failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert "usage:" in proc.stdout.lower()


# ---------------------------------------------------------------------------
# 8. Phase 1 Drift Fixes: Git Symbol Extraction, Anomaly Clips, Escalation,
#    Next-Wave Plan, and Promote CLI Wiring
# ---------------------------------------------------------------------------


def test_extract_git_changed_symbols(tmp_path: Path) -> None:
    """Verify extract_git_changed_symbols parses changed/added AST symbols and falls back to <module>."""
    repo = tmp_path / "repo"
    _init_temp_git_repo(repo)
    _git(repo, "checkout", "-b", "branch-syms", "champ-w0")

    # Modify select_action and add HelperClass; keep unchanged_fn intact in another commit
    router = repo / "simulation/policy/core_tools/router.py"
    router.write_text(
        "def select_action(belief):\n"
        "    return {'tool': 'execute_scoop_stroke'}\n\n"
        "class HelperClass:\n"
        "    pass\n",
        encoding="utf-8",
    )
    # Module-level-only change in a new file
    consts = repo / "simulation/policy/core_tools/consts.py"
    consts.write_text("DEFAULT_DRAG = 0.07\n", encoding="utf-8")
    # Unparseable python file -> falls back to <module>
    broken = repo / "simulation/policy/core_tools/broken.py"
    broken.write_text("def broken(:\n    pass\n", encoding="utf-8")
    # Deleted python file -> falls back to <module>
    (repo / "simulation/tests/policy/test_router.py").unlink()

    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "symbol changes")

    syms = extract_git_changed_symbols(repo, "champ-w0", "HEAD")
    assert ("simulation/policy/core_tools/router.py", "select_action") in syms
    assert ("simulation/policy/core_tools/router.py", "HelperClass") in syms
    assert ("simulation/policy/core_tools/consts.py", "<module>") in syms
    assert ("simulation/policy/core_tools/broken.py", "<module>") in syms
    assert ("simulation/tests/policy/test_router.py", "<module>") in syms


def test_select_anomaly_clips_priority() -> None:
    """Verify select_anomaly_clips prioritizes judge disagreements > passing reflex >
    passing worst |dlj|/peak_impulse_ns > failing trials up to max_clips.
    """
    evals = [
        _make_trial(scenario_id="s_clean", seed=101, passed=True, dlj=-50.0, peak_impulse_ns=0.2),
        _make_trial(scenario_id="s_dlj", seed=101, passed=True, dlj=-900.0, peak_impulse_ns=0.3),
        _make_trial(scenario_id="s_imp", seed=101, passed=True, dlj=-60.0, peak_impulse_ns=2.2),
        _make_trial(
            scenario_id="s_reflex",
            seed=202,
            passed=True,
            reflex_triggered=True,
            reflex_count=1,
            dlj=-100.0,
            peak_impulse_ns=0.8,
        ),
        _make_trial(scenario_id="s_fail", seed=303, passed=False, in_bowl_g=20.0),
    ]

    # Priority 1 -> 2 -> 3 with max_clips=3
    clips = select_anomaly_clips(
        evals,
        judge_disagreements=["s_clean/seed_101"],
        max_clips=3,
    )
    assert len(clips) == 3
    assert clips[0].startswith("s_clean/seed_101 (judge_disagreement)")
    assert clips[1].startswith("s_reflex/seed_202 (reflex_triggered)")
    assert clips[2].startswith("s_dlj/seed_101 (worst_dlj=")

    # Priority 3 impulse + Priority 4 failing when max_clips=5
    clips_all = select_anomaly_clips(
        evals,
        judge_disagreements=["s_clean/seed_101"],
        max_clips=5,
    )
    assert len(clips_all) == 5
    assert clips_all[3].startswith("s_imp/seed_101 (worst_impulse=")
    assert clips_all[4].startswith("s_fail/seed_303 (failed)")

    # Only failing trials present
    fail_only = [
        _make_trial(scenario_id="f1", seed=101, passed=False, class0_violations=["timeout"]),
        _make_trial(scenario_id="f2", seed=202, passed=False, in_bowl_g=10.0),
    ]
    fail_clips = select_anomaly_clips(fail_only, max_clips=2)
    assert fail_clips == ["f1/seed_101 (class0_violation)", "f2/seed_202 (failed)"]


def test_check_escalation_triggers_and_next_wave_plan() -> None:
    """Verify check_escalation_triggers covers all triggers including calibration_wave_cadence,
    and generate_wave_report includes the Next-Wave Plan section.
    """
    cfg = _load_exp_cfg()
    ok_budget = BudgetCheckResult(True, (), 1000, 10.0, 500_000, 3600.0)
    bad_budget = BudgetCheckResult(False, ("total_tokens exceeded",), 600_000, 10.0, 500_000, 3600.0)
    ok_osc = OscillationResult(True, (), (1, 2))
    bad_osc = OscillationResult(False, ("Symbol oscillation: router.py",), (1, 2))

    # Clean non-calibration wave -> no escalation
    clean = check_escalation_triggers(
        wave=1,
        budget_result=ok_budget,
        oscillation_result=ok_osc,
        prompt_edit_proposed=False,
        stalled_attempts=0,
        pending_quarantine_count=0,
        cfg=cfg,
    )
    assert clean == {"escalate": False, "reasons": []}

    # Wave 3 hits default calibration_wave_cadence=3
    cal = check_escalation_triggers(wave=3, cfg=cfg)
    assert cal["escalate"] is True
    assert any("calibration_wave_cadence" in r for r in cal["reasons"])

    # Custom cadence override
    custom_cal = check_escalation_triggers(wave=2, cfg={"budgets": {"calibration_wave_cadence": 2}})
    assert custom_cal["escalate"] is True
    assert any("calibration_wave_cadence" in r for r in custom_cal["reasons"])

    # All other triggers combined
    all_bad = check_escalation_triggers(
        wave=2,
        budget_result=bad_budget,
        oscillation_result=bad_osc,
        prompt_edit_proposed=True,
        stalled_attempts=3,
        pending_quarantine_count=1,
        cfg=cfg,
    )
    assert all_bad["escalate"] is True
    joined = " | ".join(all_bad["reasons"])
    assert "budget_cap_exceeded" in joined
    assert "oscillation_lock_conflict" in joined
    assert "objective_prompt_edit_proposed" in joined
    assert "stalled_attempts" in joined
    assert "pending_quarantine_triage" in joined

    # Wave report Next-Wave Plan section
    report = generate_wave_report(
        wave=2,
        active_evals=[_make_trial(scenario_id="w2_s1", passed=True)],
        next_wave_plan="Target corner_front_right sticky beans and lower lift_pitch_rate.",
    )
    assert "## Next-Wave Plan" in report
    assert "Target corner_front_right sticky beans" in report


def test_promote_cli_wiring_and_eval_help(tmp_path: Path) -> None:
    """Verify `scoop-sim promote` wires extract_git_changed_symbols -> oscillation lock,
    loads eval JSONs, auto-selects anomaly clips, records escalation in promote_gates.json,
    and writes Next-Wave Plan to wave_report.md.
    """
    repo = tmp_path / "repo"
    _init_temp_git_repo(repo)
    _git(repo, "checkout", "-b", "branch-promote", "champ-w0")

    (repo / "simulation/policy/core_tools/router.py").write_text(
        "def select_action(belief):\n    return {'tool': 'safe_halt'}\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "modify select_action")

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    record_wave_history(
        runs_dir / "wave_history.json",
        wave=1,
        changes=[("simulation/policy/core_tools/router.py", "select_action")],
    )
    (runs_dir / "budget.json").write_text(
        json.dumps({"total_tokens": 5000, "wall_clock_s": 30.0}),
        encoding="utf-8",
    )

    active_json = tmp_path / "active_eval.json"
    active_json.write_text(
        json.dumps(
            [
                _make_trial(
                    scenario_id="w3_beans",
                    seed=101,
                    passed=True,
                    reflex_triggered=True,
                    reflex_count=1,
                ).to_dict()
            ]
        ),
        encoding="utf-8",
    )
    pinned_json = tmp_path / "pinned_eval.json"
    pinned_json.write_text(
        json.dumps([_make_trial(scenario_id="p1", seed=101, passed=True).to_dict()]),
        encoding="utf-8",
    )
    holdout_json = tmp_path / "holdout_eval.json"
    holdout_json.write_text(
        json.dumps([_make_trial(scenario_id="h1", seed=101, passed=True).to_dict()]),
        encoding="utf-8",
    )

    out_dir = tmp_path / "promote_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scoop_sim.cli",
            "promote",
            "--repo-root",
            str(repo),
            "--base-ref",
            "champ-w0",
            "--head-ref",
            "HEAD",
            "--wave",
            "3",
            "--policy-root",
            str(repo / "simulation/policy"),
            "--runs-dir",
            str(runs_dir),
            "--out",
            str(out_dir),
            "--eval-json",
            str(active_json),
            "--pinned-eval-json",
            str(pinned_json),
            "--holdout-eval-json",
            str(holdout_json),
            "--next-wave-plan",
            "Add depleted pan corner scenarios in Wave 4.",
        ],
        cwd=SIM_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"promote CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    gates = json.loads((out_dir / "promote_gates.json").read_text(encoding="utf-8"))
    # Oscillation lock must catch re-touching (router.py, select_action) from wave 1!
    assert gates["oscillation_lock"]["ok"] is False
    assert any("select_action" in c for c in gates["oscillation_lock"]["conflicts"])
    assert gates["ok"] is False
    assert "escalation" in gates
    assert gates["escalation"]["escalate"] is True
    assert any("oscillation_lock_conflict" in r for r in gates["escalation"]["reasons"])
    assert any("calibration_wave_cadence" in r for r in gates["escalation"]["reasons"])

    report_md = (out_dir / "wave_report.md").read_text(encoding="utf-8")
    assert "w3_beans/seed_101 (reflex_triggered)" in report_md
    assert "1/1 (100.0%)" in report_md
    assert "## Next-Wave Plan" in report_md
    assert "Add depleted pan corner scenarios in Wave 4." in report_md

    # Verify eval --help exposes --canary and --pinned-suite
    eval_help = subprocess.run(
        [sys.executable, "-m", "scoop_sim.cli", "eval", "--help"],
        cwd=SIM_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_help.returncode == 0
    assert "--canary" in eval_help.stdout
    assert "--pinned-suite" in eval_help.stdout
