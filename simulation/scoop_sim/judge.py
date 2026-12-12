"""Blinded order-swapped VLM Judge, passive anchor logger, and external Sealed Holdout helper.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§2, §7.3)
  - simulation/docs/experimentation_milestones.md (M2)
  - simulation/docs/experimentation_requirements.md (§2.2, §2.3, §6.2)
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml

from scoop_sim.eval import TrialEval

_ALLOWED_KINEMATIC_KEYS: tuple[str, ...] = (
    "peak_jerk",
    "max_impulse",
    "min_rim_clearance",
    "ik_cond_max",
)

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "policy_version",
    "wave_id",
    "scenario_id",
    "tool_trace",
    "pass_fail",
    "challenger",
    "champ",
)

_FORBIDDEN_WORD_RE = re.compile(r"(?<![a-z0-9])cot(?![a-z0-9])", re.IGNORECASE)

_VALID_WINNERS: frozenset[str] = frozenset({"A", "B", "TIE"})

_REQUIRED_SCORE_KEYS: tuple[str, ...] = (
    "smoothness_a",
    "smoothness_b",
    "humanness_a",
    "humanness_b",
)

_BLINDED_JUDGE_INSTRUCTIONS = (
    "You are evaluating two blinded robotic scooping trajectories labeled A and B. "
    "Each candidate provides a 10-tile contact sheet image and a 4-number kinematic summary "
    "(peak_jerk, max_impulse, min_rim_clearance, ik_cond_max). "
    "Compare A and B strictly on smoothness, safety margin, and human-like fluid motion "
    "for the stated objective. Respond with strict JSON containing keys: "
    "winner ('A', 'B', or 'TIE'), smoothness_a (1-5), smoothness_b (1-5), "
    "humanness_a (1-5), humanness_b (1-5), and reason (concise string)."
)

HOLDOUT_ENV_VAR = "SCOOP_SIM_HOLDOUT_DIR"


# ---------------------------------------------------------------------------
# 1. Strict Blinding
# ---------------------------------------------------------------------------


def _load_contact_sheet_bytes(sheet: Path | str | bytes) -> bytes:
    if isinstance(sheet, (bytes, bytearray)):
        data = bytes(sheet)
    elif isinstance(sheet, (Path, str)):
        data = Path(sheet).read_bytes()
    else:
        raise TypeError(
            f"contact_sheet must be Path, str, or bytes, got {type(sheet).__name__}"
        )
    if not data:
        raise ValueError("contact_sheet image bytes must be non-empty")
    return data


def _extract_allowed_kinematics(kinematics: Mapping[str, Any], label: str) -> dict[str, float]:
    if not isinstance(kinematics, Mapping):
        raise ValueError(f"kinematics_{label} must be a mapping")
    cleaned: dict[str, float] = {}
    for key in _ALLOWED_KINEMATIC_KEYS:
        if key not in kinematics:
            raise ValueError(f"kinematics_{label} missing required key {key!r}")
        raw_val = kinematics[key]
        if isinstance(raw_val, bool):
            raise ValueError(f"kinematics_{label}[{key!r}] must be numeric, not bool")
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"kinematics_{label}[{key!r}] must be finite, got {raw_val!r}")
        cleaned[key] = val
    return cleaned


def _validate_blinded_objective(objective_text: str) -> str:
    if not isinstance(objective_text, str) or not objective_text.strip():
        raise ValueError("objective_text must be a non-empty string")
    lower = objective_text.lower()
    for token in _FORBIDDEN_SUBSTRINGS:
        if token in lower:
            raise ValueError(
                f"objective_text contains forbidden metadata token {token!r}"
            )
    if _FORBIDDEN_WORD_RE.search(objective_text):
        raise ValueError("objective_text contains forbidden metadata token 'cot'")
    return objective_text.strip()


def build_blinded_judge_payload(
    contact_sheet_a: Path | str | bytes,
    contact_sheet_b: Path | str | bytes,
    kinematics_a: Mapping[str, Any],
    kinematics_b: Mapping[str, Any],
    objective_text: str,
) -> dict[str, Any]:
    """Build a strictly blinded pairwise VLM payload with neutral labels 'A' and 'B'.

    Only includes the two contact-sheet PNG images (base64-encoded), the 4 whitelisted
    kinematic summary metrics per candidate, and the sanitized objective text.
    """
    clean_objective = _validate_blinded_objective(objective_text)
    bytes_a = _load_contact_sheet_bytes(contact_sheet_a)
    bytes_b = _load_contact_sheet_bytes(contact_sheet_b)
    kin_a = _extract_allowed_kinematics(kinematics_a, "a")
    kin_b = _extract_allowed_kinematics(kinematics_b, "b")

    b64_a = base64.b64encode(bytes_a).decode("ascii")
    b64_b = base64.b64encode(bytes_b).decode("ascii")

    prompt = (
        f"{_BLINDED_JUDGE_INSTRUCTIONS}\n\n"
        f"Objective: {clean_objective}\n\n"
        f"Candidate A kinematics: "
        f"peak_jerk={kin_a['peak_jerk']}, max_impulse={kin_a['max_impulse']}, "
        f"min_rim_clearance={kin_a['min_rim_clearance']}, ik_cond_max={kin_a['ik_cond_max']}\n"
        f"Candidate B kinematics: "
        f"peak_jerk={kin_b['peak_jerk']}, max_impulse={kin_b['max_impulse']}, "
        f"min_rim_clearance={kin_b['min_rim_clearance']}, ik_cond_max={kin_b['ik_cond_max']}"
    )

    return {
        "objective": clean_objective,
        "prompt": prompt,
        "candidates": {
            "A": {
                "contact_sheet_png_b64": b64_a,
                "kinematics": kin_a,
            },
            "B": {
                "contact_sheet_png_b64": b64_b,
                "kinematics": kin_b,
            },
        },
        "response_schema": {
            "winner": ["A", "B", "TIE"],
            "smoothness_a": "int 1..5",
            "smoothness_b": "int 1..5",
            "humanness_a": "int 1..5",
            "humanness_b": "int 1..5",
            "reason": "str",
        },
    }


# ---------------------------------------------------------------------------
# 2. Provider-Agnostic VLMClient Protocol, Validation & Lazy HttpVLMClient
# ---------------------------------------------------------------------------


@runtime_checkable
class VLMClient(Protocol):
    """Provider-agnostic VLM judge interface."""

    def judge_pair(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Evaluate a blinded pairwise payload and return strict verdict JSON."""
        ...


def validate_vlm_response(response: Any) -> dict[str, Any]:
    """Strictly validate and normalize a VLM judge JSON response."""
    if not isinstance(response, Mapping):
        raise ValueError(f"VLM response must be a JSON object, got {type(response).__name__}")

    if "winner" not in response:
        raise ValueError("VLM response missing required key 'winner'")
    winner = response["winner"]
    if not isinstance(winner, str) or winner not in _VALID_WINNERS:
        raise ValueError(
            f"VLM response 'winner' must be one of {sorted(_VALID_WINNERS)}, got {winner!r}"
        )

    scores: dict[str, int] = {}
    for key in _REQUIRED_SCORE_KEYS:
        if key not in response:
            raise ValueError(f"VLM response missing required key {key!r}")
        val = response[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(
                f"VLM response {key!r} must be an int in 1..5, got {type(val).__name__}: {val!r}"
            )
        if val < 1 or val > 5:
            raise ValueError(f"VLM response {key!r} out of range 1..5: {val}")
        scores[key] = val

    if "reason" not in response:
        raise ValueError("VLM response missing required key 'reason'")
    reason = response["reason"]
    if not isinstance(reason, str):
        raise ValueError(f"VLM response 'reason' must be a string, got {type(reason).__name__}")

    return {
        "winner": winner,
        **scores,
        "reason": reason,
    }


def _extract_json_object(raw: Any) -> Any:
    """Parse JSON from a raw HTTP body or string response (stripping optional code fences)."""
    if isinstance(raw, Mapping):
        if "winner" in raw:
            return raw
        # Support OpenAI-compatible chat/completions wrapper
        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message", {}) if isinstance(choices[0], Mapping) else {}
            content = msg.get("content")
            if isinstance(content, str):
                raw = content
        # Support Anthropic-style content blocks
        elif isinstance(raw.get("content"), list) and raw["content"]:
            first = raw["content"][0]
            if isinstance(first, Mapping) and isinstance(first.get("text"), str):
                raw = first["text"]

    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed VLM JSON output: {exc}") from exc

    return raw


class HttpVLMClient:
    """Default HTTP VLM client with lazy httpx import and retry/backoff."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.5,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.endpoint_url = str(endpoint_url)
        self.api_key = api_key
        self.model = model
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.backoff_base_s = max(0.0, float(backoff_base_s))
        self.extra_headers = dict(extra_headers) if extra_headers is not None else {}

    def judge_pair(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST blinded payload to configured HTTP VLM endpoint with retry/backoff."""
        import httpx  # Lazy import so offline CI works without httpx installed

        headers: dict[str, str] = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers.setdefault("Authorization", f"Bearer {self.api_key}")

        body: dict[str, Any] = dict(payload)
        if self.model is not None:
            body["model"] = self.model

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(self.endpoint_url, json=body, headers=headers)
                    resp.raise_for_status()
                    parsed = _extract_json_object(resp.json())
                    return validate_vlm_response(parsed)
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries and self.backoff_base_s > 0.0:
                    time.sleep(self.backoff_base_s * (2**attempt))

        raise ValueError(
            f"HttpVLMClient failed after {self.max_retries} attempt(s): {last_exc}"
        ) from last_exc


# ---------------------------------------------------------------------------
# 3. Order-Swapped Champion-vs-Challenger Reconciliation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairwiseJudgeResult:
    """Reconciled result of an order-swapped Champion-vs-Challenger VLM comparison."""

    verdict: str
    disagreement: bool
    pass1_winner: str
    pass2_winner: str
    pass1_response: dict[str, Any]
    pass2_response: dict[str, Any]
    champion_smoothness: float
    challenger_smoothness: float
    champion_humanness: float
    challenger_humanness: float
    reason: str


def judge_champion_vs_challenger(
    vlm_client: VLMClient,
    champ_sheet: Path | str | bytes,
    chal_sheet: Path | str | bytes,
    champ_kin: Mapping[str, Any],
    chal_kin: Mapping[str, Any],
    objective_text: str,
) -> PairwiseJudgeResult:
    """Run two blinded order-swapped VLM passes and reconcile position bias.

    Pass 1: (A=Champion, B=Challenger)
    Pass 2: (A=Challenger, B=Champion)
    """
    payload_pass1 = build_blinded_judge_payload(
        champ_sheet,
        chal_sheet,
        champ_kin,
        chal_kin,
        objective_text,
    )
    payload_pass2 = build_blinded_judge_payload(
        chal_sheet,
        champ_sheet,
        chal_kin,
        champ_kin,
        objective_text,
    )

    resp1 = validate_vlm_response(vlm_client.judge_pair(payload_pass1))
    resp2 = validate_vlm_response(vlm_client.judge_pair(payload_pass2))

    w1 = resp1["winner"]
    w2 = resp2["winner"]

    if w1 == "B" and w2 == "A":
        verdict = "WIN"
        disagreement = False
    elif w1 == "A" and w2 == "B":
        verdict = "LOSS"
        disagreement = False
    elif w1 == "TIE" and w2 == "TIE":
        verdict = "TIE"
        disagreement = False
    else:
        verdict = "TIE"
        disagreement = True

    champion_smoothness = 0.5 * (resp1["smoothness_a"] + resp2["smoothness_b"])
    challenger_smoothness = 0.5 * (resp1["smoothness_b"] + resp2["smoothness_a"])
    champion_humanness = 0.5 * (resp1["humanness_a"] + resp2["humanness_b"])
    challenger_humanness = 0.5 * (resp1["humanness_b"] + resp2["humanness_a"])

    reason = f"Pass 1 ({w1}): {resp1['reason']} | Pass 2 ({w2}): {resp2['reason']}"

    return PairwiseJudgeResult(
        verdict=verdict,
        disagreement=disagreement,
        pass1_winner=w1,
        pass2_winner=w2,
        pass1_response=resp1,
        pass2_response=resp2,
        champion_smoothness=champion_smoothness,
        challenger_smoothness=challenger_smoothness,
        champion_humanness=champion_humanness,
        challenger_humanness=challenger_humanness,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 4. Stratified Wave-Boundary Sampling
# ---------------------------------------------------------------------------


def select_judge_sample(
    trial_evals: Sequence[TrialEval],
    sample_fraction: float = 0.20,
    min_samples: int = 2,
    max_samples: int = 4,
) -> list[str]:
    """Select 15-20% stratified scenario_ids for wave-boundary VLM judging.

    Always prioritizes passing scenarios with reflex_triggered=True first, then
    worst-DLJ passing scenarios, before filling any remaining slots.
    """
    if not trial_evals or max_samples <= 0:
        return []

    by_scenario: dict[str, list[TrialEval]] = defaultdict(list)
    for ev in trial_evals:
        by_scenario[ev.scenario_id].append(ev)

    n_scenarios = len(by_scenario)
    raw_target = int(round(n_scenarios * float(sample_fraction)))
    clamped = min(int(max_samples), max(int(min_samples), raw_target))
    target_n = min(n_scenarios, clamped)
    if target_n <= 0:
        return []

    def _priority_key(sc_id: str) -> tuple[int, float, str]:
        evs = by_scenario[sc_id]
        passing = [ev for ev in evs if ev.passed]
        if passing:
            has_reflex = any(ev.reflex_triggered for ev in passing)
            worst_dlj_mag = max(abs(float(ev.dlj)) for ev in passing)
            tier = 0 if has_reflex else 1
            return (tier, -worst_dlj_mag, sc_id)
        has_reflex_fail = any(ev.reflex_triggered for ev in evs)
        worst_dlj_mag = max(abs(float(ev.dlj)) for ev in evs)
        tier = 2 if has_reflex_fail else 3
        return (tier, -worst_dlj_mag, sc_id)

    ordered = sorted(by_scenario.keys(), key=_priority_key)
    return ordered[:target_n]


# ---------------------------------------------------------------------------
# 5. Passive Anchor Logger
# ---------------------------------------------------------------------------


def append_anchor_label(
    anchors_path: Path | str,
    trace_id: str,
    label: int,
    regime: str,
    notes: str = "",
) -> dict[str, Any]:
    """Append a human anchor rating (1-5) as a JSONL line without overwriting."""
    if isinstance(label, bool) or not isinstance(label, int) or not (1 <= label <= 5):
        raise ValueError(f"Anchor label must be an int in 1..5, got {label!r}")

    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trace_id": str(trace_id),
        "label": int(label),
        "regime": str(regime),
        "notes": str(notes),
    }

    path = Path(anchors_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, allow_nan=False) + "\n")
    return entry


def load_anchors(anchors_path: Path | str) -> list[dict[str, Any]]:
    """Load all passive anchor JSONL records, returning [] if the file does not exist."""
    path = Path(anchors_path)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(json.loads(stripped))
    return records


# ---------------------------------------------------------------------------
# 6. External Sealed Holdout Helper
# ---------------------------------------------------------------------------


def resolve_holdout_dir(repo_root: Path | str) -> Path:
    """Resolve external Sealed Holdout directory and enforce isolation outside repo_root."""
    repo = Path(repo_root).resolve()
    env_val = os.environ.get(HOLDOUT_ENV_VAR, "").strip()
    if env_val:
        candidate = Path(env_val).expanduser().resolve()
    else:
        candidate = (Path.home() / ".scoop_sim_holdout").resolve()

    if candidate == repo or candidate.is_relative_to(repo):
        raise PermissionError(
            f"Sealed holdout directory {candidate} must be strictly outside repo_root {repo}"
        )
    return candidate


_HOLDOUT_SCENARIOS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "h01_dry_beans_corner.yaml",
        {
            "scenario_id": "h01_dry_beans_corner",
            "wave": 2,
            "food_preset": "dry_beans",
            "particle_diameter_scale": 1.0,
            "n_particles": 360,
            "fill_profile": "corner_front_right",
            "pan_mode": "partitioned_active_bed",
            "scrape_remaining": False,
            "target_mass_g": 50.0,
            "tolerance_g": 5.0,
            "multi_scoop_k": 1,
            "hidden_food_preset": False,
            "disturbances": [],
        },
    ),
    (
        "h02_cooked_beans_mound.yaml",
        {
            "scenario_id": "h02_cooked_beans_mound",
            "wave": 2,
            "food_preset": "cooked_black_beans",
            "particle_diameter_scale": 1.0,
            "n_particles": 360,
            "fill_profile": "mound",
            "pan_mode": "partitioned_active_bed",
            "scrape_remaining": False,
            "target_mass_g": 50.0,
            "tolerance_g": 5.0,
            "multi_scoop_k": 1,
            "hidden_food_preset": False,
            "disturbances": [],
        },
    ),
    (
        "h03_sticky_beans_uniform.yaml",
        {
            "scenario_id": "h03_sticky_beans_uniform",
            "wave": 2,
            "food_preset": "sticky_black_beans",
            "particle_diameter_scale": 1.0,
            "n_particles": 360,
            "fill_profile": "uniform",
            "pan_mode": "partitioned_active_bed",
            "scrape_remaining": False,
            "target_mass_g": 50.0,
            "tolerance_g": 5.0,
            "multi_scoop_k": 1,
            "hidden_food_preset": False,
            "disturbances": [],
        },
    ),
    (
        "h04_jasmine_rice_corner.yaml",
        {
            "scenario_id": "h04_jasmine_rice_corner",
            "wave": 2,
            "food_preset": "cooked_jasmine_rice",
            "particle_diameter_scale": 1.0,
            "n_particles": 360,
            "fill_profile": "corner_back_left",
            "pan_mode": "partitioned_active_bed",
            "scrape_remaining": False,
            "target_mass_g": 50.0,
            "tolerance_g": 5.0,
            "multi_scoop_k": 1,
            "hidden_food_preset": False,
            "disturbances": [],
        },
    ),
    (
        "h05_cooked_beans_crater.yaml",
        {
            "scenario_id": "h05_cooked_beans_crater",
            "wave": 2,
            "food_preset": "cooked_black_beans",
            "particle_diameter_scale": 1.0,
            "n_particles": 360,
            "fill_profile": "crater",
            "pan_mode": "partitioned_active_bed",
            "scrape_remaining": False,
            "target_mass_g": 50.0,
            "tolerance_g": 5.0,
            "multi_scoop_k": 1,
            "hidden_food_preset": False,
            "disturbances": [],
        },
    ),
)


def seed_holdout_scenarios(target_dir: Path | str) -> list[Path]:
    """Write the 5 fixed, diverse, feasible Sealed Holdout scenario YAMLs to target_dir."""
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, spec_dict in _HOLDOUT_SCENARIOS:
        path = out_dir / filename
        path.write_text(
            yaml.safe_dump(spec_dict, sort_keys=False),
            encoding="utf-8",
        )
        written.append(path)
    return written
