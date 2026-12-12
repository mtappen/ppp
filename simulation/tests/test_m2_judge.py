"""M2.2 unit tests: Blinded Order-Swapped VLM Judge & External Sealed Holdout.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§2, §7.3)
  - simulation/docs/experimentation_milestones.md (M2)
  - simulation/docs/experimentation_requirements.md (§2.2, §2.3, §6.2)

All tests run 100% offline using mocked VLMClient implementations (zero live API calls).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from scoop_sim.cohesion import load_food_preset
from scoop_sim.eval import TrialEval
from scoop_sim.judge import (
    HttpVLMClient,
    PairwiseJudgeResult,
    VLMClient,
    append_anchor_label,
    build_blinded_judge_payload,
    judge_champion_vs_challenger,
    load_anchors,
    resolve_holdout_dir,
    seed_holdout_scenarios,
    select_judge_sample,
)
from scoop_sim.scenarios import VALID_FILL_PROFILES, ScenarioSpec, load_scenario

# Minimal valid 1x1 PNG bytes for offline contact-sheet fixtures
_PNG_A = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)
_PNG_B = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
    b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)

_OBJECTIVE = (
    "Scoop the target weight of food from the hotel pan and deposit it cleanly "
    "into the bowl using smooth, fluid, human-like motion."
)

_FORBIDDEN_TOKENS = (
    "policy_version",
    "wave_id",
    "scenario_id",
    "cot",
    "tool_trace",
    "pass_fail",
    "champ",
    "challenger",
)


def _kin(
    *,
    peak_jerk: float = 12.5,
    max_impulse: float = 0.85,
    min_rim_clearance: float = 0.024,
    ik_cond_max: float = 8.2,
) -> dict[str, float]:
    return {
        "peak_jerk": peak_jerk,
        "max_impulse": max_impulse,
        "min_rim_clearance": min_rim_clearance,
        "ik_cond_max": ik_cond_max,
    }


def _make_trial_eval(
    scenario_id: str,
    *,
    seed: int = 101,
    passed: bool = True,
    dlj: float = -50.0,
    reflex_triggered: bool = False,
    peak_impulse_ns: float = 0.4,
    portion_err_g: float = 1.0,
) -> TrialEval:
    return TrialEval(
        scenario_id=scenario_id,
        seed=seed,
        passed=passed,
        class0_violations=[],
        portion_err_g=portion_err_g,
        spilled_g=0.2,
        cycle_time_s=9.5,
        dlj=dlj,
        mechanical_work_j=1.1,
        peak_impulse_ns=peak_impulse_ns,
        reflex_triggered=reflex_triggered,
        llm_calls_per_scoop=0.0,
        in_bowl_g=50.0 - portion_err_g,
        target_total_g=50.0,
        reflex_count=1 if reflex_triggered else 0,
    )


class _ScriptedVLMClient:
    """Mock VLMClient that records every payload and replays scripted responses."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def judge_pair(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(payload)
        if not self._responses:
            raise AssertionError("Unexpected extra call to VLMClient.judge_pair()")
        return self._responses.pop(0)


def _vlm_resp(
    winner: str,
    *,
    smoothness_a: int = 4,
    smoothness_b: int = 3,
    humanness_a: int = 4,
    humanness_b: int = 3,
    reason: str = "Smooth lift and clean pour.",
) -> dict[str, Any]:
    return {
        "winner": winner,
        "smoothness_a": smoothness_a,
        "smoothness_b": smoothness_b,
        "humanness_a": humanness_a,
        "humanness_b": humanness_b,
        "reason": reason,
    }


def _serialize_payload_lower(payload: dict[str, Any]) -> str:
    return json.dumps(payload, default=str, sort_keys=True).lower()


# ---------------------------------------------------------------------------
# 1. Strict Blinding
# ---------------------------------------------------------------------------


def test_judge_blinding_strips_forbidden_metadata(tmp_path: Path) -> None:
    """Blinded payload must strip all forbidden metadata, paths, CoT, and pass/fail tags."""
    # Place contact sheets inside directories whose names contain forbidden identifiers
    champ_dir = tmp_path / "champ_w3_policy_version_v1"
    chal_dir = tmp_path / "challenger_w4_scenario_id_beans"
    champ_dir.mkdir(parents=True)
    chal_dir.mkdir(parents=True)
    sheet_a_path = champ_dir / "contact_sheet.png"
    sheet_b_path = chal_dir / "contact_sheet.png"
    sheet_a_path.write_bytes(_PNG_A)
    sheet_b_path.write_bytes(_PNG_B)

    dirty_kin_a: dict[str, Any] = {
        **_kin(peak_jerk=11.0, max_impulse=0.5, min_rim_clearance=0.031, ik_cond_max=6.5),
        "policy_version": "champ-w3",
        "wave_id": "wave_03",
        "scenario_id": "w3_cooked_beans_corner",
        "cot": "Internal chain of thought: try steeper drag",
        "tool_trace": [{"tool": "execute_scoop_stroke", "args": {"entry_z": 0.12}}],
        "pass_fail": "PASS",
        "champ": True,
        "challenger": False,
        "passed": True,
    }
    dirty_kin_b: dict[str, Any] = {
        **_kin(peak_jerk=29.5, max_impulse=1.7, min_rim_clearance=0.012, ik_cond_max=19.2),
        "policy_version": "challenger-branch-exp7",
        "wave_id": "wave_04",
        "scenario_id": "w3_cooked_beans_corner",
        "cot": "Chain of thought for candidate B",
        "tool_trace": [{"tool": "execute_shake_retry", "args": {"n_cycles": 2}}],
        "pass_fail": "FAIL",
        "champ": False,
        "challenger": True,
        "passed": False,
    }

    payload_from_paths = build_blinded_judge_payload(
        sheet_a_path,
        sheet_b_path,
        dirty_kin_a,
        dirty_kin_b,
        _OBJECTIVE,
    )
    assert isinstance(payload_from_paths, dict)

    serialized = _serialize_payload_lower(payload_from_paths)

    # Zero forbidden metadata keys or values anywhere in the prompt/payload
    for forbidden in _FORBIDDEN_TOKENS:
        assert forbidden not in serialized, f"Forbidden token {forbidden!r} leaked into blinded payload"
    for leaked_value in (
        "champ-w3",
        "wave_03",
        "wave_04",
        "w3_cooked_beans_corner",
        "internal chain of thought",
        "execute_scoop_stroke",
        "execute_shake_retry",
        "challenger-branch-exp7",
    ):
        assert leaked_value not in serialized, f"Leaked metadata value {leaked_value!r} found in payload"

    # Raw filesystem paths containing policy names must not leak either
    assert str(champ_dir).lower() not in serialized
    assert str(chal_dir).lower() not in serialized

    # Allowed objective text and 4-number kinematic summaries for both neutral labels must be present
    assert _OBJECTIVE.lower() in serialized
    for expected_num in ("11.0", "0.5", "0.031", "6.5", "29.5", "1.7", "0.012", "19.2"):
        assert expected_num in serialized

    # Raw bytes input must also work cleanly and match path-loaded output
    payload_from_bytes = build_blinded_judge_payload(
        _PNG_A,
        _PNG_B,
        _kin(peak_jerk=11.0, max_impulse=0.5, min_rim_clearance=0.031, ik_cond_max=6.5),
        _kin(peak_jerk=29.5, max_impulse=1.7, min_rim_clearance=0.012, ik_cond_max=19.2),
        _OBJECTIVE,
    )
    assert payload_from_bytes == payload_from_paths

    # Both contact-sheet images must be encoded into distinct A/B slots
    same_kin = _kin()
    payload_ab = build_blinded_judge_payload(_PNG_A, _PNG_B, same_kin, same_kin, _OBJECTIVE)
    payload_ba = build_blinded_judge_payload(_PNG_B, _PNG_A, same_kin, same_kin, _OBJECTIVE)
    assert payload_ab != payload_ba

    # Passing objective_text containing forbidden metadata must either strip it or raise ValueError
    tainted_objective = (
        f"{_OBJECTIVE}\npolicy_version=champ-w3 wave_id=4 scenario_id=s1 "
        "pass_fail=PASS cot=secret tool_trace=[] challenger=true"
    )
    try:
        scrubbed_payload = build_blinded_judge_payload(
            _PNG_A,
            _PNG_B,
            _kin(),
            _kin(),
            tainted_objective,
        )
    except ValueError:
        pass
    else:
        scrubbed_serialized = _serialize_payload_lower(scrubbed_payload)
        for forbidden in _FORBIDDEN_TOKENS:
            assert forbidden not in scrubbed_serialized, (
                f"Forbidden token {forbidden!r} leaked from objective_text into blinded payload"
            )


# ---------------------------------------------------------------------------
# 2. Provider-Agnostic Protocol, Lazy httpx & Strict Response Validation
# ---------------------------------------------------------------------------


def test_judge_imports_without_httpx_and_exposes_protocol() -> None:
    """scoop_sim.judge must import cleanly without eagerly importing httpx."""
    # Verify VLMClient protocol and HttpVLMClient exist and expose judge_pair
    assert hasattr(VLMClient, "judge_pair")
    assert hasattr(HttpVLMClient, "judge_pair")
    # httpx must not be eagerly imported just by importing scoop_sim.judge
    assert "httpx" not in sys.modules


@pytest.mark.parametrize(
    "bad_response",
    [
        # Invalid winner token
        _vlm_resp("C"),
        _vlm_resp("WIN"),
        _vlm_resp(""),
        # Out-of-range scores (must be 1..5)
        _vlm_resp("A", smoothness_a=0),
        _vlm_resp("A", smoothness_b=6),
        _vlm_resp("A", humanness_a=-1),
        _vlm_resp("A", humanness_b=99),
        # Boolean masquerading as int score
        _vlm_resp("A", smoothness_a=True),  # type: ignore[arg-type]
        # Missing required fields
        {"winner": "A", "smoothness_a": 4, "smoothness_b": 3, "humanness_a": 4},
        {"winner": "A", "smoothness_a": 4, "smoothness_b": 3, "humanness_a": 4, "humanness_b": 3},
        # Non-dict response
        "A",
    ],
)
def test_vlm_response_validation_rejects_malformed_outputs(bad_response: Any) -> None:
    """Malformed VLM JSON responses (invalid winner, out-of-range scores, missing keys) raise ValueError."""
    client = _ScriptedVLMClient([bad_response, _vlm_resp("TIE")])
    with pytest.raises(ValueError):
        judge_champion_vs_challenger(
            client,
            _PNG_A,
            _PNG_B,
            _kin(peak_jerk=10.0),
            _kin(peak_jerk=20.0),
            _OBJECTIVE,
        )


# ---------------------------------------------------------------------------
# 3. Order-Swapped Champion-vs-Challenger Reconciliation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pass1_winner", "pass2_winner", "expected_verdict", "expected_disagreement"),
    [
        # Pass 1: (A=Champ, B=Chal) -> B (Chal); Pass 2: (A=Chal, B=Champ) -> A (Chal) => WIN
        ("B", "A", "WIN", False),
        # Pass 1: (A=Champ, B=Chal) -> A (Champ); Pass 2: (A=Chal, B=Champ) -> B (Champ) => LOSS
        ("A", "B", "LOSS", False),
        # Both TIE => consistent TIE
        ("TIE", "TIE", "TIE", False),
        # Position-bias flip (always picks slot A) => TIE + disagreement
        ("A", "A", "TIE", True),
        # Position-bias flip (always picks slot B) => TIE + disagreement
        ("B", "B", "TIE", True),
        # Mixed mismatch => TIE + disagreement
        ("A", "TIE", "TIE", True),
        ("TIE", "B", "TIE", True),
        ("B", "TIE", "TIE", True),
        ("TIE", "A", "TIE", True),
    ],
)
def test_order_swapped_reconciliation(
    pass1_winner: str,
    pass2_winner: str,
    expected_verdict: str,
    expected_disagreement: bool,
) -> None:
    """Reconciles all 4 order-swapped outcomes and verifies (A,B)/(B,A) swap across exactly 2 calls."""
    champ_kin = _kin(peak_jerk=14.25, max_impulse=0.61, min_rim_clearance=0.028, ik_cond_max=7.4)
    chal_kin = _kin(peak_jerk=8.75, max_impulse=0.33, min_rim_clearance=0.041, ik_cond_max=5.1)

    client = _ScriptedVLMClient(
        [
            _vlm_resp(pass1_winner, smoothness_a=3, smoothness_b=5, humanness_a=3, humanness_b=5),
            _vlm_resp(pass2_winner, smoothness_a=5, smoothness_b=3, humanness_a=5, humanness_b=3),
        ]
    )

    result = judge_champion_vs_challenger(
        client,
        _PNG_A,
        _PNG_B,
        champ_kin,
        chal_kin,
        _OBJECTIVE,
    )

    assert isinstance(result, PairwiseJudgeResult)
    assert result.verdict == expected_verdict
    assert result.disagreement is expected_disagreement

    # Exactly two VLM calls: Pass 1 = (A=Champ, B=Chal), Pass 2 = (A=Chal, B=Champ)
    assert len(client.calls) == 2
    expected_pass1 = build_blinded_judge_payload(_PNG_A, _PNG_B, champ_kin, chal_kin, _OBJECTIVE)
    expected_pass2 = build_blinded_judge_payload(_PNG_B, _PNG_A, chal_kin, champ_kin, _OBJECTIVE)
    assert client.calls[0] == expected_pass1
    assert client.calls[1] == expected_pass2
    assert client.calls[0] != client.calls[1]


# ---------------------------------------------------------------------------
# 4. Stratified Wave-Boundary Sampling
# ---------------------------------------------------------------------------


def test_stratified_sample_prioritizes_reflex_and_worst_dlj() -> None:
    """select_judge_sample prioritizes reflex_triggered=True passes and worst-DLJ passes within cap."""
    # 10 passing scenarios: sc_reflex has reflex_triggered=True, sc_jerky has worst DLJ (-9500)
    evals_10 = [
        _make_trial_eval("sc_01", dlj=-20.0),
        _make_trial_eval("sc_02", dlj=-35.0),
        _make_trial_eval("sc_03", dlj=-45.0),
        _make_trial_eval("sc_reflex", dlj=-25.0, reflex_triggered=True),
        _make_trial_eval("sc_05", dlj=-15.0),
        _make_trial_eval("sc_jerky", dlj=-9500.0),
        _make_trial_eval("sc_07", dlj=-30.0),
        _make_trial_eval("sc_08", dlj=-40.0),
        _make_trial_eval("sc_09", dlj=-22.0),
        _make_trial_eval("sc_10", dlj=-18.0),
    ]

    sample_2 = select_judge_sample(evals_10, sample_fraction=0.20, min_samples=2, max_samples=4)
    assert len(sample_2) == 2
    assert len(set(sample_2)) == 2
    assert sample_2[0] == "sc_reflex"
    assert sample_2[1] == "sc_jerky"

    # With 20 scenarios and multiple seeds per scenario, 20% = 4 (respecting max_samples=4)
    # and deduplicating scenario_ids while prioritizing reflex passes then worst-DLJ passes.
    evals_20: list[TrialEval] = []
    for i in range(1, 21):
        sc_id = f"sc_{i:02d}"
        is_reflex = sc_id in ("sc_04", "sc_17")
        dlj = -12000.0 if sc_id == "sc_11" else (-6000.0 if sc_id == "sc_08" else -10.0 * i)
        # Add 2 seeds per scenario to verify deduplication
        evals_20.append(_make_trial_eval(sc_id, seed=101, dlj=dlj, reflex_triggered=is_reflex))
        evals_20.append(_make_trial_eval(sc_id, seed=202, dlj=dlj * 0.5, reflex_triggered=False))

    # Also add a failed trial with reflex_triggered=True and terrible DLJ; passing reflex/worst-DLJ must come first
    evals_20.append(
        _make_trial_eval("sc_failed_reflex", seed=101, passed=False, dlj=-99999.0, reflex_triggered=True)
    )

    sample_4 = select_judge_sample(evals_20, sample_fraction=0.20, min_samples=2, max_samples=4)
    assert len(sample_4) == 4
    assert len(set(sample_4)) == 4
    # Both reflex_triggered=True passing scenarios must be selected first
    assert set(sample_4[:2]) == {"sc_04", "sc_17"}
    # Next two slots must go to the two worst-DLJ passing scenarios
    assert sample_4[2] == "sc_11"
    assert sample_4[3] == "sc_08"

    # Hard cap at max_samples even when 20% of 30 = 6
    evals_30 = [_make_trial_eval(f"big_{i:02d}", dlj=-float(i * 10)) for i in range(1, 31)]
    sample_capped = select_judge_sample(evals_30, sample_fraction=0.20, min_samples=2, max_samples=4)
    assert len(sample_capped) == 4
    assert "big_30" in sample_capped

    # Floor at min_samples when n * sample_fraction < min_samples (5 * 0.20 = 1 -> clamped to 2)
    evals_5 = [
        _make_trial_eval("small_01", dlj=-10.0),
        _make_trial_eval("small_02", dlj=-20.0),
        _make_trial_eval("small_reflex", dlj=-15.0, reflex_triggered=True),
        _make_trial_eval("small_jerky", dlj=-4000.0),
        _make_trial_eval("small_05", dlj=-12.0),
    ]
    sample_floor = select_judge_sample(evals_5, sample_fraction=0.20, min_samples=2, max_samples=4)
    assert len(sample_floor) == 2
    assert sample_floor[0] == "small_reflex"
    assert sample_floor[1] == "small_jerky"

    # Single scenario clamps to available count (1 < min_samples)
    sample_one = select_judge_sample(
        [_make_trial_eval("solo_01", dlj=-25.0)],
        sample_fraction=0.20,
        min_samples=2,
        max_samples=4,
    )
    assert sample_one == ["solo_01"]

    # Empty input returns empty list
    assert select_judge_sample([], sample_fraction=0.20, min_samples=2, max_samples=4) == []


# ---------------------------------------------------------------------------
# 5. Passive Anchor Logger
# ---------------------------------------------------------------------------


def test_passive_anchors_jsonl_roundtrip(tmp_path: Path) -> None:
    """append_anchor_label / load_anchors append JSONL lines cleanly without overwriting."""
    anchors_path = tmp_path / "runs" / "anchors.jsonl"

    # Missing file loads cleanly as empty list
    assert load_anchors(anchors_path) == []

    append_anchor_label(
        anchors_path,
        trace_id="trace_w1_s101",
        label=5,
        regime="cooked_black_beans",
        notes="Very smooth lift and clean pour.",
    )
    append_anchor_label(
        anchors_path,
        trace_id="trace_w1_s202",
        label=2,
        regime="sticky_black_beans",
        notes="Jerky wrist reversal near rim.",
    )
    append_anchor_label(
        anchors_path,
        trace_id="trace_w2_s303",
        label=4,
        regime="dry_beans",
    )

    assert anchors_path.is_file()
    raw_lines = [ln for ln in anchors_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_lines) == 3

    loaded = load_anchors(anchors_path)
    assert len(loaded) == 3

    assert loaded[0]["trace_id"] == "trace_w1_s101"
    assert loaded[0]["label"] == 5
    assert loaded[0]["regime"] == "cooked_black_beans"
    assert loaded[0]["notes"] == "Very smooth lift and clean pour."
    assert loaded[0].get("timestamp")

    assert loaded[1]["trace_id"] == "trace_w1_s202"
    assert loaded[1]["label"] == 2
    assert loaded[1]["regime"] == "sticky_black_beans"
    assert loaded[1]["notes"] == "Jerky wrist reversal near rim."
    assert loaded[1].get("timestamp")

    assert loaded[2]["trace_id"] == "trace_w2_s303"
    assert loaded[2]["label"] == 4
    assert loaded[2]["regime"] == "dry_beans"
    assert loaded[2]["notes"] == ""
    assert loaded[2].get("timestamp")


@pytest.mark.parametrize("bad_label", [0, 6, -1, 10])
def test_passive_anchors_rejects_out_of_range_label(tmp_path: Path, bad_label: int) -> None:
    """Anchor labels outside 1..5 must raise ValueError."""
    anchors_path = tmp_path / "anchors.jsonl"
    with pytest.raises(ValueError):
        append_anchor_label(anchors_path, trace_id="t1", label=bad_label, regime="dry_beans")


# ---------------------------------------------------------------------------
# 6. External Sealed Holdout Helper
# ---------------------------------------------------------------------------


def test_holdout_isolation_rejects_inside_repo_and_seeds_5_scenarios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_holdout_dir rejects paths inside repo_root and seed_holdout_scenarios writes 5 valid YAMLs."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    inside_dir = repo_root / "simulation" / "holdout"
    inside_dir.mkdir(parents=True)

    # Pointing inside repo_root must raise PermissionError
    monkeypatch.setenv("SCOOP_SIM_HOLDOUT_DIR", str(inside_dir))
    with pytest.raises(PermissionError):
        resolve_holdout_dir(repo_root)

    # Pointing directly at repo_root itself must also raise PermissionError
    monkeypatch.setenv("SCOOP_SIM_HOLDOUT_DIR", str(repo_root))
    with pytest.raises(PermissionError):
        resolve_holdout_dir(repo_root)

    # Symlink outside repo_root resolving inside repo_root must also raise PermissionError
    symlink_escape = tmp_path / "sneaky_link"
    symlink_escape.symlink_to(inside_dir)
    monkeypatch.setenv("SCOOP_SIM_HOLDOUT_DIR", str(symlink_escape))
    with pytest.raises(PermissionError):
        resolve_holdout_dir(repo_root)

    # Pointing to an external directory outside repo_root must succeed
    external_holdout = tmp_path / "sealed_holdout"
    monkeypatch.setenv("SCOOP_SIM_HOLDOUT_DIR", str(external_holdout))
    resolved = resolve_holdout_dir(repo_root)
    assert resolved == external_holdout.resolve()

    # Unset env var defaults to Path.home() / ".scoop_sim_holdout"
    monkeypatch.delenv("SCOOP_SIM_HOLDOUT_DIR", raising=False)
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    default_resolved = resolve_holdout_dir(repo_root)
    assert default_resolved == (fake_home / ".scoop_sim_holdout").resolve()

    # Seed 5 diverse, feasible holdout scenarios into external_holdout
    seeded_paths = seed_holdout_scenarios(external_holdout)
    expected_filenames = {
        "h01_dry_beans_corner.yaml",
        "h02_cooked_beans_mound.yaml",
        "h03_sticky_beans_uniform.yaml",
        "h04_jasmine_rice_corner.yaml",
        "h05_cooked_beans_crater.yaml",
    }
    assert len(seeded_paths) == 5
    assert {p.name for p in seeded_paths} == expected_filenames

    seen_ids: set[str] = set()
    seen_presets: set[str] = set()
    seen_profiles: set[str] = set()
    for path in seeded_paths:
        assert path.is_file()
        spec = load_scenario(path)
        assert isinstance(spec, ScenarioSpec)
        assert spec.scenario_id not in seen_ids
        seen_ids.add(spec.scenario_id)

        # Must reference a valid food preset and valid fill profile on the partitioned active bed
        preset = load_food_preset(spec.food_preset, particle_diameter_scale=spec.particle_diameter_scale)
        seen_presets.add(spec.food_preset)
        assert spec.fill_profile in VALID_FILL_PROFILES
        seen_profiles.add(spec.fill_profile)
        assert spec.pan_mode == "partitioned_active_bed"
        assert spec.target_mass_g > 0.0
        assert spec.tolerance_g > 0.0

        # Mass sufficiency pre-check (>= 1.5x target mass unless scrape_remaining)
        if not spec.scrape_remaining:
            total_mass_g = spec.n_particles * preset.mass_kg * 1000.0
            assert total_mass_g >= 1.5 * spec.target_mass_g, (
                f"{path.name}: total_mass_g={total_mass_g:.1f}g < 1.5 * target={spec.target_mass_g:.1f}g"
            )

    # Diversity check across presets and fill profiles
    assert len(seen_presets) >= 4
    assert len(seen_profiles) >= 4
