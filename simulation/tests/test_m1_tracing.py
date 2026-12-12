"""M1.2 unit & integration tests: Two-Level Tracing, Archival .npz & 10-Tile Renderer.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§6, §7.3)
  - simulation/docs/experimentation_milestones.md (M1)
  - simulation/docs/experimentation_requirements.md (§5, §6.2)
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import pytest
from PIL import Image, ImageDraw

from scoop_sim.env import ScoopEnv
from scoop_sim.scenarios import DEFAULT_BASE_XML, ScenarioSpec, build_scene_xml_string
from scoop_sim.tracing import (
    ArchiveData,
    TraceManifest,
    load_archive,
    load_trace,
    render_contact_sheet_from_archive,
    render_video_from_archive,
    replay_trace,
    save_archive,
    save_trace,
)

CANONICAL_PHASES: tuple[str, ...] = (
    "settled",
    "entry",
    "scoop_drag",
    "lift",
    "transit",
    "pour",
    "shake",
    "post_drop",
)

PEAK_INDEX_KEYS: tuple[str, ...] = (
    "peak_jerk_frame",
    "peak_impulse_or_min_clearance_frame",
)

KINEMATIC_SUMMARY_KEYS: tuple[str, ...] = (
    "peak_jerk",
    "max_impulse",
    "min_rim_clearance",
    "ik_cond_max",
)

EXPECTED_MANIFEST_FIELDS: tuple[str, ...] = (
    "sim_git_sha",
    "mjcf_hash",
    "food_preset_hash",
    "policy_git_sha",
    "scenario_id",
    "scenario_spec",
    "physics_seed",
    "sensor_seed",
    "control_latency_ms",
    "commands",
    "llm_calls_per_scoop",
    "summary",
)

SAMPLE_STROKE_KWARGS: dict[str, float] = {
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
    "shake_amp": 0.08,
    "shake_hz": 3.0,
}


def _make_lightweight_spec(
    scenario_id: str = "m1_tracing_lightweight",
    n_particles: int = 80,
    food_preset: str = "cooked_black_beans",
) -> ScenarioSpec:
    return ScenarioSpec(
        scenario_id=scenario_id,
        wave=1,
        food_preset=food_preset,
        n_particles=n_particles,
        fill_profile="uniform",
        scrape_remaining=True,
    )


def _get_field(obj: Any, key: str) -> Any:
    """Read key from either a mapping or a dataclass/object."""
    if isinstance(obj, dict):
        assert key in obj, f"Expected key {key!r} in recording dict (got {list(obj.keys())})"
        return obj[key]
    assert hasattr(obj, key), f"Expected attribute {key!r} on {type(obj).__name__}"
    return getattr(obj, key)


def _spec_field(spec_obj: Any, key: str) -> Any:
    if isinstance(spec_obj, dict):
        return spec_obj[key]
    return getattr(spec_obj, key)


def _cmd_args(cmd: dict[str, Any]) -> dict[str, Any]:
    """Extract SI argument mapping from a recorded command dict."""
    for subkey in ("kwargs", "args", "params"):
        sub = cmd.get(subkey)
        if isinstance(sub, dict):
            return sub
    return cmd


# ---------------------------------------------------------------------------
# 1. Level 1 Trace: trace.json + summary.json Roundtrip & Deterministic Replay
# ---------------------------------------------------------------------------


def test_trace_json_roundtrip_and_deterministic_replay(tmp_path: Path) -> None:
    # Verify TraceManifest dataclass schema & defaults
    assert dataclasses.is_dataclass(TraceManifest)
    field_map = {f.name: f for f in dataclasses.fields(TraceManifest)}
    for fname in EXPECTED_MANIFEST_FIELDS:
        assert fname in field_map, f"TraceManifest missing required field {fname!r}"

    spec = _make_lightweight_spec(scenario_id="m1_trace_replay_test", n_particles=80)
    env = ScoopEnv()
    env.reset(spec, seed=42)

    # Freshly reset env must have an empty command log
    assert env.get_command_log() == []

    # Execute 1 scoop stroke + 1 shake retry
    env.execute_scoop_stroke(**SAMPLE_STROKE_KWARGS)
    env.execute_shake_retry(shake_amp_rad=0.12, shake_hz=3.5, n_cycles=2)

    cmd_log = env.get_command_log()
    assert isinstance(cmd_log, list) and len(cmd_log) == 2
    cmd_names = [c.get("name") or c.get("command") or c.get("tool") for c in cmd_log]
    assert cmd_names == ["execute_scoop_stroke", "execute_shake_retry"]

    # Verify exact SI arguments are recorded for both macro commands
    stroke_args = _cmd_args(cmd_log[0])
    for k in ("entry_x", "entry_y", "entry_z", "drag_len", "pour_angle", "drop_x", "drop_y", "drop_z"):
        assert k in stroke_args, f"Missing SI arg {k!r} in recorded execute_scoop_stroke command"
        assert float(stroke_args[k]) == pytest.approx(SAMPLE_STROKE_KWARGS[k], abs=1e-6)
    shake_args = _cmd_args(cmd_log[1])
    assert float(shake_args["shake_amp_rad"]) == pytest.approx(0.12, abs=1e-6)
    assert float(shake_args["shake_hz"]) == pytest.approx(3.5, abs=1e-6)
    assert int(shake_args["n_cycles"]) == 2

    orig_gt = env.get_ground_truth_metrics()
    orig_delivered_g = float(orig_gt["in_bowl_g"])
    orig_spilled_g = float(orig_gt["total_spilled_g"])

    # Verify default values on TraceManifest when optional fields omitted
    default_manifest = TraceManifest(
        sim_git_sha="deadbeef",
        mjcf_hash="a" * 64,
        food_preset_hash="b" * 64,
        policy_git_sha="cafebabe",
        scenario_id=spec.scenario_id,
        scenario_spec=dataclasses.asdict(spec),
        physics_seed=42,
        commands=cmd_log,
        summary={"delivered_mass_g": orig_delivered_g, "spilled_mass_g": orig_spilled_g},
    )
    assert default_manifest.sensor_seed is None
    assert default_manifest.control_latency_ms == 0.0
    assert default_manifest.llm_calls_per_scoop == 0.0

    # Construct full manifest with explicit reserved fields
    manifest = TraceManifest(
        sim_git_sha=getattr(env, "_sim_git_sha", "testsha"),
        mjcf_hash=getattr(env, "_mjcf_hash", "0" * 64),
        food_preset_hash=getattr(env, "_food_preset_hash", "1" * 64),
        policy_git_sha="champ-w0-test",
        scenario_id=spec.scenario_id,
        scenario_spec=dataclasses.asdict(spec),
        physics_seed=42,
        sensor_seed=777,
        control_latency_ms=35.0,
        commands=cmd_log,
        llm_calls_per_scoop=0.0,
        summary={
            "delivered_mass_g": orig_delivered_g,
            "spilled_mass_g": orig_spilled_g,
            "elapsed_s": float(orig_gt["elapsed_s"]),
        },
    )

    trace_dir = tmp_path / "trace_out"
    save_trace(manifest, trace_dir)

    trace_path = trace_dir / "trace.json"
    summary_path = trace_dir / "summary.json"
    assert trace_path.is_file(), "save_trace() must write trace.json"
    assert summary_path.is_file(), "save_trace() must write summary.json"

    # Level 1 trace.json must remain compact (~1 KB, no raw qpos or XML dump)
    assert trace_path.stat().st_size < 16 * 1024, (
        f"trace.json is unexpectedly large ({trace_path.stat().st_size} bytes)"
    )

    # Both files must be valid strict JSON
    raw_trace = json.loads(trace_path.read_text(encoding="utf-8"))
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert isinstance(raw_trace, dict)
    assert isinstance(raw_summary, dict)
    assert raw_summary["delivered_mass_g"] == pytest.approx(orig_delivered_g, abs=1e-6)
    assert raw_summary["spilled_mass_g"] == pytest.approx(orig_spilled_g, abs=1e-6)

    # Roundtrip via load_trace()
    loaded = load_trace(trace_path)
    assert isinstance(loaded, TraceManifest)
    assert loaded.sim_git_sha == manifest.sim_git_sha
    assert loaded.mjcf_hash == manifest.mjcf_hash
    assert loaded.food_preset_hash == manifest.food_preset_hash
    assert loaded.policy_git_sha == manifest.policy_git_sha
    assert loaded.scenario_id == spec.scenario_id
    assert loaded.physics_seed == 42
    assert loaded.sensor_seed == 777
    assert loaded.control_latency_ms == pytest.approx(35.0)
    assert loaded.llm_calls_per_scoop == pytest.approx(0.0)
    assert len(loaded.commands) == 2
    loaded_stroke_args = _cmd_args(loaded.commands[0])
    assert float(loaded_stroke_args["entry_x"]) == pytest.approx(SAMPLE_STROKE_KWARGS["entry_x"], abs=1e-6)
    assert float(loaded_stroke_args["drag_len"]) == pytest.approx(SAMPLE_STROKE_KWARGS["drag_len"], abs=1e-6)
    loaded_shake_args = _cmd_args(loaded.commands[1])
    assert float(loaded_shake_args["shake_amp_rad"]) == pytest.approx(0.12, abs=1e-6)
    assert int(loaded_shake_args["n_cycles"]) == 2
    assert loaded.scenario_spec["scenario_id"] == spec.scenario_id
    assert loaded.summary["delivered_mass_g"] == pytest.approx(orig_delivered_g, abs=1e-6)

    # Deterministic replay without LLM (verify non-degenerate physics replay)
    replayed_1 = replay_trace(trace_path)
    assert isinstance(replayed_1, dict)
    assert "delivered_mass_g" in replayed_1 and "spilled_mass_g" in replayed_1
    assert "elapsed_s" in replayed_1 and float(replayed_1["elapsed_s"]) > 0.0
    assert float(replayed_1["elapsed_s"]) == pytest.approx(float(orig_gt["elapsed_s"]), abs=1e-6)
    assert replayed_1["delivered_mass_g"] == pytest.approx(orig_delivered_g, abs=1e-6)
    assert replayed_1["spilled_mass_g"] == pytest.approx(orig_spilled_g, abs=1e-6)
    if "in_pan_g" in replayed_1:
        assert (
            float(replayed_1["in_pan_g"])
            + float(replayed_1["delivered_mass_g"])
            + float(replayed_1["spilled_mass_g"])
            > 0.0
        )

    # Replay with save_archival=True must also write archive.npz + contact_sheet.png
    replay_dir = tmp_path / "replay_archival"
    replayed_2 = replay_trace(trace_path, out_dir=replay_dir, save_archival=True)
    assert replayed_2["delivered_mass_g"] == pytest.approx(orig_delivered_g, abs=1e-6)
    assert replayed_2["spilled_mass_g"] == pytest.approx(orig_spilled_g, abs=1e-6)
    assert (replay_dir / "archive.npz").is_file()
    assert (replay_dir / "contact_sheet.png").is_file()

    # Resetting env clears the command log
    env.reset(spec, seed=42)
    assert env.get_command_log() == []


# ---------------------------------------------------------------------------
# 2. Level 2 Archival .npz Schema & On-Demand Render Without Physics Stepping
# ---------------------------------------------------------------------------


def test_archive_npz_schema_and_render_without_physics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _make_lightweight_spec(scenario_id="m1_archive_render_test", n_particles=60)
    env = ScoopEnv()
    env.reset(spec, seed=42)
    env.execute_scoop_stroke(**SAMPLE_STROKE_KWARGS)

    rec = env.get_rollout_recording()
    t_s = np.asarray(_get_field(rec, "t"), dtype=np.float32)
    qpos_hist = np.asarray(_get_field(rec, "qpos"), dtype=np.float32)
    kin_summary = dict(_get_field(rec, "kinematics_summary"))
    phase_indices = dict(_get_field(rec, "phase_indices"))
    peak_indices = dict(_get_field(rec, "peak_indices"))

    assert t_s.ndim == 1 and len(t_s) >= 10
    assert qpos_hist.ndim == 2 and qpos_hist.shape[0] == len(t_s)
    assert np.all(np.diff(t_s) >= 0.0), "Timestamps t must be monotonically non-decreasing"
    for p_name in CANONICAL_PHASES:
        assert p_name in phase_indices, f"Missing canonical phase {p_name!r}"
        assert 0 <= int(phase_indices[p_name]) < len(t_s)
    for pk in PEAK_INDEX_KEYS:
        assert pk in peak_indices, f"Missing peak index {pk!r}"
        assert 0 <= int(peak_indices[pk]) < len(t_s)
    for kk in KINEMATIC_SUMMARY_KEYS:
        assert kk in kin_summary and math.isfinite(float(kin_summary[kk]))

    xml_string = build_scene_xml_string(DEFAULT_BASE_XML, spec, seed=42)

    archive_path = tmp_path / "archive.npz"
    save_archive(
        archive_path,
        t_s,
        qpos_hist,
        xml_string,
        spec,
        kin_summary,
        phase_indices=phase_indices,
        peak_indices=peak_indices,
    )
    assert archive_path.is_file()

    # Inspect raw NPZ schema on disk
    with np.load(archive_path) as raw:
        expected_keys = {"t", "qpos", "mjcf_xml_gz", "scenario_spec_json", "metadata_json"}
        assert expected_keys.issubset(set(raw.files)), (
            f"archive.npz missing keys: {expected_keys - set(raw.files)}"
        )
        assert raw["t"].dtype == np.float32 and raw["t"].ndim == 1
        assert raw["qpos"].dtype == np.float32 and raw["qpos"].ndim == 2
        assert raw["qpos"].shape[0] == raw["t"].shape[0]
        assert raw["mjcf_xml_gz"].dtype == np.uint8

        decompressed_xml = gzip.decompress(raw["mjcf_xml_gz"].tobytes()).decode("utf-8")
        assert decompressed_xml == xml_string
        # Verify decompressed XML compiles cleanly in MuJoCo
        reloaded_model = mujoco.MjModel.from_xml_string(decompressed_xml)
        assert reloaded_model.nq == raw["qpos"].shape[1]

        spec_json = json.loads(raw["scenario_spec_json"].tobytes().decode("utf-8"))
        assert spec_json["scenario_id"] == spec.scenario_id
        assert spec_json["food_preset"] == spec.food_preset
        assert spec_json["n_particles"] == spec.n_particles

        meta_json = json.loads(raw["metadata_json"].tobytes().decode("utf-8"))
        assert "kinematics_summary" in meta_json
        assert "phase_indices" in meta_json
        assert "peak_indices" in meta_json

    # Roundtrip via load_archive()
    loaded = load_archive(archive_path)
    assert isinstance(loaded, ArchiveData)
    assert loaded.t.dtype == np.float32
    assert loaded.qpos.dtype == np.float32
    assert loaded.mjcf_xml == xml_string
    assert _spec_field(loaded.scenario_spec, "scenario_id") == spec.scenario_id
    assert _spec_field(loaded.scenario_spec, "n_particles") == spec.n_particles
    assert set(loaded.metadata["phase_indices"].keys()) >= set(CANONICAL_PHASES)
    assert set(loaded.metadata["peak_indices"].keys()) >= set(PEAK_INDEX_KEYS)

    # Strictly forbid physics stepping during archive rendering!
    def _forbid_mj_step(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("mujoco.mj_step() must NEVER be called during archive rendering")

    monkeypatch.setattr(mujoco, "mj_step", _forbid_mj_step)

    # Spy on PIL text draws to verify blinding and tile/strip annotations
    drawn_texts: list[str] = []
    orig_draw_text = ImageDraw.ImageDraw.text

    def _spy_text(self: ImageDraw.ImageDraw, xy: Any, text: str, *args: Any, **kwargs: Any) -> Any:
        drawn_texts.append(str(text))
        return orig_draw_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", _spy_text)

    # 1. Render 10-tile (2x5) blinded contact sheet purely from archive.npz
    tile_w, tile_h = 200, 150
    sheet_out = tmp_path / "contact_sheet.png"
    ret_sheet = render_contact_sheet_from_archive(archive_path, sheet_out, width=tile_w, height=tile_h)
    assert Path(ret_sheet) == sheet_out
    assert sheet_out.is_file()

    with Image.open(sheet_out) as img:
        assert img.width >= 5 * tile_w, f"Expected width >= {5 * tile_w}, got {img.width}"
        assert img.height > 2 * tile_h, (
            f"Expected height > {2 * tile_h} (2 rows + bottom kinematic strip), got {img.height}"
        )
        arr = np.asarray(img.convert("RGB"))
        assert float(np.std(arr)) > 5.0, "Contact sheet appears blank/uniform"

        # Check every one of the 10 tiles (2 rows x 5 cols) has non-blank content
        for row in range(2):
            for col in range(5):
                tile = arr[row * tile_h : (row + 1) * tile_h, col * tile_w : (col + 1) * tile_w]
                assert float(np.std(tile)) > 3.0, f"Tile ({row}, {col}) appears blank"

    # Strict blinding check: NO policy version, wave ID, or pass/fail text
    all_drawn_lower = "\n".join(drawn_texts).lower()
    for forbidden in ("champ", "challenger", "wave", "pass", "fail", "policy_git_sha"):
        assert forbidden not in all_drawn_lower, (
            f"Contact sheet leaked unblinded token {forbidden!r} in drawn text: {drawn_texts}"
        )

    # 2. Render side-by-side MP4 purely from archive.npz (zero physics stepping)
    mp4_out = tmp_path / "rollout.mp4"
    ret_mp4 = render_video_from_archive(archive_path, mp4_out, fps=15, width=tile_w, height=tile_h)
    assert Path(ret_mp4) == mp4_out
    assert mp4_out.is_file()
    assert mp4_out.stat().st_size > 1024, "Rendered MP4 must be > 1 KB"

    reader = imageio.get_reader(mp4_out)
    try:
        first_frame = reader.get_data(0)
        assert first_frame.ndim == 3 and first_frame.shape[2] == 3
        assert first_frame.shape[1] >= 2 * tile_w, "MP4 frame should be side-by-side overhead + side"
        assert first_frame.shape[0] >= tile_h
        assert float(np.std(first_frame)) > 5.0, "Rendered MP4 frame appears blank"
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# 3. Peak-Event Frame Extraction & 4-Number Kinematic Strip
# ---------------------------------------------------------------------------


def test_peak_event_extraction_and_kinematic_strip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Part A: Synthetic trajectory with known jerk spike verifies peak_jerk_frame argmax
    spec_syn = _make_lightweight_spec(scenario_id="m1_synthetic_peak_test", n_particles=20)
    xml_syn = build_scene_xml_string(DEFAULT_BASE_XML, spec_syn, seed=42)
    model_syn = mujoco.MjModel.from_xml_string(xml_syn)
    data_syn = mujoco.MjData(model_syn)
    mujoco.mj_forward(model_syn, data_syn)

    n_frames = 45
    fps = 15.0
    t_syn = np.arange(n_frames, dtype=np.float32) / np.float32(fps)
    qpos_syn = np.tile(data_syn.qpos.astype(np.float32), (n_frames, 1))

    # Linear ramp on joint 0 (zero jerk everywhere) + sharp jerk impulse at target_idx
    target_jerk_idx = 22
    qpos_syn[:, 0] += np.linspace(0.0, 0.04, n_frames, dtype=np.float32)
    qpos_syn[target_jerk_idx, 0] += np.float32(0.08)

    syn_kin = {
        "peak_jerk": 123.45,
        "max_impulse": 0.42,
        "min_rim_clearance": 0.018,
        "ik_cond_max": 12.3,
    }
    syn_archive = tmp_path / "syn_archive.npz"
    save_archive(
        syn_archive,
        t_syn,
        qpos_syn,
        xml_syn,
        spec_syn,
        syn_kin,
        phase_indices=None,
        peak_indices=None,
    )
    loaded_syn = load_archive(syn_archive)
    syn_peaks = loaded_syn.metadata["peak_indices"]
    assert abs(int(syn_peaks["peak_jerk_frame"]) - target_jerk_idx) <= 2, (
        f"Expected peak_jerk_frame near {target_jerk_idx}, got {syn_peaks['peak_jerk_frame']}"
    )
    assert 0 <= int(syn_peaks["peak_impulse_or_min_clearance_frame"]) < n_frames
    assert set(loaded_syn.metadata["phase_indices"].keys()) >= set(CANONICAL_PHASES)

    # Part B: Real ScoopEnv rollout peak extraction & kinematic summary validation
    spec_real = _make_lightweight_spec(scenario_id="m1_real_peak_test", n_particles=60)
    env = ScoopEnv()
    env.reset(spec_real, seed=42)
    # Non-shaken stroke so 15 Hz finite-difference jerk aligns cleanly without high-freq aliasing
    smooth_stroke = dict(SAMPLE_STROKE_KWARGS, shake_amp=0.0, shake_hz=0.0)
    env.execute_scoop_stroke(**smooth_stroke)

    rec = env.get_rollout_recording()
    t_real = np.asarray(_get_field(rec, "t"), dtype=np.float64)
    qpos_real = np.asarray(_get_field(rec, "qpos"), dtype=np.float64)
    kin_real = dict(_get_field(rec, "kinematics_summary"))
    peaks_real = dict(_get_field(rec, "peak_indices"))

    for key in KINEMATIC_SUMMARY_KEYS:
        assert key in kin_real, f"Missing kinematic summary key {key!r}"
        val = kin_real[key]
        assert isinstance(val, (int, float)), f"{key} must be numeric, got {type(val).__name__}"
        assert math.isfinite(float(val)), f"{key} must be finite, got {val}"

    assert float(kin_real["peak_jerk"]) > 0.0
    assert float(kin_real["max_impulse"]) >= 0.0
    assert float(kin_real["ik_cond_max"]) >= 1.0

    # Verify peak_jerk_frame directly matches a genuine jerk peak (no tautological escape hatch)
    n_real = len(t_real)
    jerk_idx = int(peaks_real["peak_jerk_frame"])
    imp_clear_idx = int(peaks_real["peak_impulse_or_min_clearance_frame"])
    assert 0 <= jerk_idx < n_real
    assert 0 <= imp_clear_idx < n_real

    assert n_real >= 6, f"Expected >= 6 recorded frames, got {n_real}"
    dt_med = float(np.median(np.diff(t_real)))
    assert dt_med > 0.0
    q_act = qpos_real[:, :6]
    jerk_fd = np.linalg.norm(np.diff(q_act, n=3, axis=0) / (dt_med**3), axis=1)
    global_max_jerk = float(np.max(jerk_fd))
    assert global_max_jerk > 0.0
    # Frame index k corresponds to finite-difference stencil around k-1..k-2
    lo = max(0, jerk_idx - 3)
    hi = min(len(jerk_fd), jerk_idx + 2)
    local_max_jerk = float(np.max(jerk_fd[lo:hi]))
    assert local_max_jerk >= 0.5 * global_max_jerk, (
        f"peak_jerk_frame={jerk_idx} does not point to a jerk peak "
        f"(local_max={local_max_jerk:.3f} vs global_max={global_max_jerk:.3f}, "
        f"fd_argmax={int(np.argmax(jerk_fd)) + 1})"
    )

    # Verify peak_impulse_or_min_clearance_frame points to an actual rim-proximity / contact event
    # rather than an arbitrary or settled-hover frame (frame 0)
    assert imp_clear_idx != 0, (
        "peak_impulse_or_min_clearance_frame must not stay hardcoded at settled frame 0"
    )
    xml_real = build_scene_xml_string(DEFAULT_BASE_XML, spec_real, seed=42)
    model_real = mujoco.MjModel.from_xml_string(xml_real)
    data_real = mujoco.MjData(model_real)
    tip_id = mujoco.mj_name2id(model_real, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip")

    # Compute spoon-tip height above pan rim (z_rim ~ 0.145m) / distance to pan interior per frame
    tip_z_per_frame = np.empty(n_real, dtype=np.float64)
    for i in range(n_real):
        data_real.qpos[:] = qpos_real[i]
        mujoco.mj_forward(model_real, data_real)
        tip_z_per_frame[i] = float(data_real.site_xpos[tip_id][2])

    # At settled frame 0, spoon hovers high; peak impulse / min rim clearance must occur while
    # spoon is near/below pan/bowl rim elevation (significantly lower than initial hover)
    assert tip_z_per_frame[imp_clear_idx] < tip_z_per_frame[0] - 0.02, (
        f"peak_impulse_or_min_clearance_frame={imp_clear_idx} has tip z="
        f"{tip_z_per_frame[imp_clear_idx]:.4f}m, not closer to rim than settled hover "
        f"z={tip_z_per_frame[0]:.4f}m"
    )

    # Part C: Verify 10 tile labels + 4-number kinematic strip on contact_sheet.png
    drawn_texts: list[str] = []
    orig_draw_text = ImageDraw.ImageDraw.text

    def _spy_text(self: ImageDraw.ImageDraw, xy: Any, text: str, *args: Any, **kwargs: Any) -> Any:
        drawn_texts.append(str(text))
        return orig_draw_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", _spy_text)

    sheet_out = tmp_path / "syn_contact_sheet.png"
    render_contact_sheet_from_archive(syn_archive, sheet_out, width=200, height=150)

    joined = " ".join(drawn_texts).lower()
    joined_norm = joined.replace("_", " ")

    # All 8 canonical phase tile labels must be overlaid
    for phase_name in CANONICAL_PHASES:
        assert phase_name in joined or phase_name.replace("_", " ") in joined_norm, (
            f"Missing canonical phase tile label {phase_name!r} in drawn text: {drawn_texts}"
        )

    # Both peak-event tile labels must be overlaid
    assert "peak" in joined and "jerk" in joined, (
        f"Missing peak_jerk tile label in drawn text: {drawn_texts}"
    )
    assert "impulse" in joined or "clearance" in joined or "clear" in joined, (
        f"Missing peak_impulse_or_min_clearance tile label in drawn text: {drawn_texts}"
    )

    # Every one of the 4 kinematic summary metrics + numeric values must appear in the bottom strip
    assert "jerk" in joined
    assert "impulse" in joined
    assert "clear" in joined
    assert "ik" in joined or "cond" in joined
    assert "123." in joined or "123.4" in joined or "123.5" in joined, (
        f"Missing peak_jerk numeric value (123.45) in drawn text: {drawn_texts}"
    )
    assert "0.42" in joined, f"Missing max_impulse numeric value (0.42) in drawn text: {drawn_texts}"
    assert "0.018" in joined or "18.0" in joined or "0.02" in joined, (
        f"Missing min_rim_clearance numeric value (0.018) in drawn text: {drawn_texts}"
    )
    assert "12.3" in joined, f"Missing ik_cond_max numeric value (12.3) in drawn text: {drawn_texts}"


# ---------------------------------------------------------------------------
# 4. High-Rate Downsampling (~15 Hz) & Float32 Quaternion Precision
# ---------------------------------------------------------------------------


def test_archive_downsampling_and_float32_precision(tmp_path: Path) -> None:
    spec = _make_lightweight_spec(scenario_id="m1_downsample_test", n_particles=20)
    xml_str = build_scene_xml_string(DEFAULT_BASE_XML, spec, seed=42)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Simulate 2.0 s at 500 Hz (1001 samples)
    n_high = 1001
    t_high = np.linspace(0.0, 2.0, n_high, dtype=np.float64)
    qpos_high = np.tile(data.qpos.astype(np.float64), (n_high, 1))
    # Inject small 1e-5 perturbation that float16 would lose but float32 preserves
    qpos_high[:, 0] += 1.2345e-5

    high_phases = {
        "settled": 0,
        "entry": 120,
        "scoop_drag": 300,
        "lift": 450,
        "transit": 600,
        "pour": 750,
        "shake": 880,
        "post_drop": 990,
    }
    high_peaks = {
        "peak_jerk_frame": 500,
        "peak_impulse_or_min_clearance_frame": 750,
    }
    kin = {
        "peak_jerk": 10.0,
        "max_impulse": 0.1,
        "min_rim_clearance": 0.02,
        "ik_cond_max": 5.0,
    }

    arch_path = tmp_path / "downsampled.npz"
    save_archive(
        arch_path,
        t_high,
        qpos_high,
        xml_str,
        spec,
        kin,
        phase_indices=high_phases,
        peak_indices=high_peaks,
    )

    loaded = load_archive(arch_path)
    assert loaded.t.dtype == np.float32
    assert loaded.qpos.dtype == np.float32

    # 2.0 s at ~15 Hz should be ~30-32 frames (definitely downsampled from 1001)
    assert 20 <= len(loaded.t) <= 45, f"Expected ~31 frames at 15 Hz, got {len(loaded.t)}"
    assert loaded.qpos.shape == (len(loaded.t), model.nq)

    # Remapped phase & peak indices must preserve timestamps (not just clamped/zeroed)
    for p_name, orig_idx in high_phases.items():
        idx = int(loaded.metadata["phase_indices"][p_name])
        assert 0 <= idx < len(loaded.t), f"Phase {p_name} index {idx} out of range"
        assert abs(float(loaded.t[idx]) - float(t_high[orig_idx])) <= 0.1, (
            f"Phase {p_name} remapped to t={float(loaded.t[idx]):.3f}s, "
            f"expected ~{float(t_high[orig_idx]):.3f}s"
        )
    for pk_name, orig_idx in high_peaks.items():
        idx = int(loaded.metadata["peak_indices"][pk_name])
        assert 0 <= idx < len(loaded.t), f"Peak {pk_name} index {idx} out of range"
        assert abs(float(loaded.t[idx]) - float(t_high[orig_idx])) <= 0.1, (
            f"Peak {pk_name} remapped to t={float(loaded.t[idx]):.3f}s, "
            f"expected ~{float(t_high[orig_idx]):.3f}s"
        )

    # Float32 precision check (float16 would have ~1e-3 error; float32 is < 1e-5)
    assert np.allclose(loaded.qpos[0], qpos_high[0].astype(np.float32), atol=1e-6)
    assert float(np.max(np.abs(loaded.qpos[0].astype(np.float64) - qpos_high[0]))) < 1e-5
