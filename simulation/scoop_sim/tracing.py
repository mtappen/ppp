"""Two-level trace storage, archival .npz dumps, and zero-physics on-demand renderers.

Grounded in:
  - simulation/docs/experimentation_architecture.md (§6, §7.3)
  - simulation/docs/experimentation_milestones.md (M1)
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Ensure headless EGL is configured before importing mujoco
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scoop_sim.env import ScoopEnv
from scoop_sim.scenarios import ScenarioSpec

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

TARGET_ARCHIVE_HZ: float = 15.0
DOWNSAMPLE_TRIGGER_HZ: float = 20.0


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and non-finite floats into strict JSON types."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json_value(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _spec_from_dict(raw: dict[str, Any]) -> ScenarioSpec:
    """Reconstruct a ScenarioSpec from a plain dict."""
    disturbances_raw = raw.get("disturbances", ())
    if disturbances_raw is None:
        disturbances: tuple[Any, ...] = ()
    elif isinstance(disturbances_raw, (list, tuple)):
        disturbances = tuple(disturbances_raw)
    else:
        disturbances = (disturbances_raw,)

    return ScenarioSpec(
        scenario_id=str(raw["scenario_id"]),
        wave=int(raw["wave"]),
        food_preset=str(raw["food_preset"]),
        particle_diameter_scale=float(raw.get("particle_diameter_scale", 1.0)),
        n_particles=int(raw.get("n_particles", 360)),
        fill_profile=str(raw.get("fill_profile", "uniform")),
        pan_mode=str(raw.get("pan_mode", "partitioned_active_bed")),
        scrape_remaining=bool(raw.get("scrape_remaining", False)),
        target_mass_g=float(raw.get("target_mass_g", 50.0)),
        tolerance_g=float(raw.get("tolerance_g", 5.0)),
        multi_scoop_k=int(raw.get("multi_scoop_k", 1)),
        hidden_food_preset=bool(raw.get("hidden_food_preset", False)),
        disturbances=disturbances,
    )


def _load_font(size: int = 12) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Level 1 Trace: Compact ~1 KB trace.json + summary.json & Deterministic Replay
# ---------------------------------------------------------------------------


@dataclass
class TraceManifest:
    """Level 1 compact trace manifest stored for every run (~1 KB)."""

    sim_git_sha: str
    mjcf_hash: str
    food_preset_hash: str
    policy_git_sha: str
    scenario_id: str
    scenario_spec: dict[str, Any]
    physics_seed: int
    sensor_seed: int | None = None
    control_latency_ms: float = 0.0
    commands: list[dict[str, Any]] = field(default_factory=list)
    llm_calls_per_scoop: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)


def save_trace(manifest: TraceManifest, out_dir: Path | str) -> Path:
    """Write Level 1 trace.json and summary.json into out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    trace_payload = _sanitize_json_value(dataclasses.asdict(manifest))
    summary_payload = _sanitize_json_value(manifest.summary)

    trace_path = out_path / "trace.json"
    summary_path = out_path / "summary.json"
    trace_path.write_text(json.dumps(trace_payload, indent=2, allow_nan=False), encoding="utf-8")
    summary_path.write_text(json.dumps(summary_payload, indent=2, allow_nan=False), encoding="utf-8")
    return trace_path


def load_trace(trace_path: Path | str) -> TraceManifest:
    """Load a Level 1 TraceManifest from trace.json."""
    p = Path(trace_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    sensor_seed = raw.get("sensor_seed")
    return TraceManifest(
        sim_git_sha=str(raw["sim_git_sha"]),
        mjcf_hash=str(raw["mjcf_hash"]),
        food_preset_hash=str(raw["food_preset_hash"]),
        policy_git_sha=str(raw["policy_git_sha"]),
        scenario_id=str(raw["scenario_id"]),
        scenario_spec=dict(raw["scenario_spec"]),
        physics_seed=int(raw["physics_seed"]),
        sensor_seed=None if sensor_seed is None else int(sensor_seed),
        control_latency_ms=float(raw.get("control_latency_ms", 0.0)),
        commands=list(raw.get("commands", [])),
        llm_calls_per_scoop=float(raw.get("llm_calls_per_scoop", 0.0)),
        summary=dict(raw.get("summary", {})),
    )


def _extract_cmd_name_and_kwargs(cmd: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    name = str(cmd.get("name") or cmd.get("command") or cmd.get("tool") or "")
    for subkey in ("kwargs", "args", "params"):
        sub = cmd.get(subkey)
        if isinstance(sub, dict):
            return name, dict(sub)
    kwargs = {k: v for k, v in cmd.items() if k not in ("name", "command", "tool")}
    return name, kwargs


def replay_trace(
    trace_path: Path | str,
    out_dir: Path | str | None = None,
    save_archival: bool = False,
) -> dict[str, Any]:
    """Deterministically replay trace.json through ScoopEnv without invoking any LLM."""
    trace_p = Path(trace_path)
    manifest = load_trace(trace_p)
    spec = _spec_from_dict(manifest.scenario_spec)

    env = ScoopEnv()
    env.reset(spec, seed=manifest.physics_seed)

    for cmd in manifest.commands:
        cmd_name, kwargs = _extract_cmd_name_and_kwargs(cmd)
        if cmd_name == "execute_scoop_stroke":
            env.execute_scoop_stroke(**kwargs)
        elif cmd_name == "execute_waypoints":
            env.execute_waypoints(**kwargs)
        elif cmd_name == "execute_shake_retry":
            env.execute_shake_retry(**kwargs)
        elif cmd_name == "clear_camera_view":
            env.clear_camera_view()
        elif cmd_name == "inspect_spoon":
            env.inspect_spoon()
        elif cmd_name == "tare_bowl_scale":
            env.tare_bowl_scale()
        elif cmd_name == "safe_halt":
            break
        else:
            raise ValueError(f"Unsupported command in trace replay: {cmd_name!r}")

    gt = env.get_ground_truth_metrics()
    result: dict[str, Any] = dict(gt)
    result["delivered_mass_g"] = float(gt["in_bowl_g"])
    result["spilled_mass_g"] = float(gt["total_spilled_g"])

    if save_archival:
        target_dir = Path(out_dir) if out_dir is not None else trace_p.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        rec = env.get_rollout_recording()
        archive_path = target_dir / "archive.npz"
        save_archive(
            archive_path,
            rec["t"],
            rec["qpos"],
            env.get_resolved_xml(),
            spec,
            rec["kinematics_summary"],
            phase_indices=rec["phase_indices"],
            peak_indices=rec["peak_indices"],
        )
        render_contact_sheet_from_archive(archive_path, target_dir / "contact_sheet.png")

    return result


# ---------------------------------------------------------------------------
# Level 2 Archival Dump: archive.npz (15 Hz float32 qpos + gzipped MJCF XML)
# ---------------------------------------------------------------------------


@dataclass
class ArchiveData:
    """Loaded Level 2 archival rollout bundle."""

    t: np.ndarray
    qpos: np.ndarray
    mjcf_xml: str
    scenario_spec: ScenarioSpec
    metadata: dict[str, Any]


def _default_phase_indices(n_frames: int) -> dict[str, int]:
    if n_frames <= 1:
        return {p: 0 for p in CANONICAL_PHASES}
    denom = len(CANONICAL_PHASES) - 1
    return {p: int(round(i * (n_frames - 1) / denom)) for i, p in enumerate(CANONICAL_PHASES)}


def _extract_peak_indices_from_trajectory(
    t_arr: np.ndarray,
    qpos_arr: np.ndarray,
) -> dict[str, int]:
    """Compute fallback peak_jerk_frame and peak_impulse_or_min_clearance_frame from (t, qpos)."""
    n = len(t_arr)
    if n <= 1:
        return {
            "peak_jerk_frame": 0,
            "peak_impulse_or_min_clearance_frame": 0,
        }

    n_act = min(6, qpos_arr.shape[1])
    q_act = qpos_arr[:, :n_act].astype(np.float64)

    if n >= 4:
        diffs = np.diff(t_arr.astype(np.float64))
        pos_diffs = diffs[diffs > 0.0]
        dt_med = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else (1.0 / TARGET_ARCHIVE_HZ)
        jerk_fd = np.linalg.norm(np.diff(q_act, n=3, axis=0) / (dt_med**3), axis=1)
        peak_jerk_frame = min(n - 1, int(np.argmax(jerk_fd)) + 2)
    else:
        peak_jerk_frame = n // 2

    if n >= 3:
        acc_fd = np.linalg.norm(np.diff(q_act, n=2, axis=0), axis=1)
        if float(np.max(acc_fd)) > 0.0:
            imp_frame = min(n - 1, int(np.argmax(acc_fd)) + 1)
        else:
            imp_frame = n // 2
    else:
        imp_frame = n - 1

    return {
        "peak_jerk_frame": int(peak_jerk_frame),
        "peak_impulse_or_min_clearance_frame": int(imp_frame),
    }


def _remap_index_map(
    orig_map: dict[str, int],
    t_orig: np.ndarray,
    t_ds: np.ndarray,
) -> dict[str, int]:
    n_orig = len(t_orig)
    n_ds = len(t_ds)
    if n_orig == 0 or n_ds == 0:
        return {str(k): 0 for k in orig_map}
    remapped: dict[str, int] = {}
    for k, v in orig_map.items():
        clamped = int(np.clip(int(v), 0, n_orig - 1))
        target_t = float(t_orig[clamped])
        remapped[str(k)] = int(np.argmin(np.abs(t_ds - target_t)))
    return remapped


def save_archive(
    path: Path | str,
    t_s: np.ndarray | list[float],
    qpos_history: np.ndarray | list[Any],
    xml_string: str,
    spec: ScenarioSpec | dict[str, Any],
    kinematics_summary: dict[str, float],
    phase_indices: dict[str, int] | None = None,
    peak_indices: dict[str, int] | None = None,
) -> Path:
    """Save Level 2 compressed archival .npz with ~15 Hz float32 qpos and gzipped MJCF XML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_orig = np.asarray(t_s, dtype=np.float64).reshape(-1)
    qpos_orig = np.asarray(qpos_history, dtype=np.float64)
    if qpos_orig.ndim != 2 or qpos_orig.shape[0] != len(t_orig):
        raise ValueError(
            f"qpos_history shape {qpos_orig.shape} does not match t_s length {len(t_orig)}"
        )

    # Downsample to ~15 Hz if recorded at a higher sample rate
    keep_idx: np.ndarray | None = None
    if len(t_orig) >= 2:
        diffs = np.diff(t_orig)
        pos_diffs = diffs[diffs > 0.0]
        if len(pos_diffs) > 0:
            dt_med = float(np.median(pos_diffs))
            rate_hz = 1.0 / dt_med
            if rate_hz > DOWNSAMPLE_TRIGGER_HZ:
                stride = max(1, int(round((1.0 / TARGET_ARCHIVE_HZ) / dt_med)))
                idx_list = list(range(0, len(t_orig), stride))
                if idx_list[-1] != len(t_orig) - 1:
                    idx_list.append(len(t_orig) - 1)
                keep_idx = np.asarray(idx_list, dtype=np.int64)

    if keep_idx is not None:
        t_ds = t_orig[keep_idx]
        qpos_ds = qpos_orig[keep_idx]
    else:
        t_ds = t_orig
        qpos_ds = qpos_orig

    t_f32 = t_ds.astype(np.float32)
    qpos_f32 = qpos_ds.astype(np.float32)
    n_frames = len(t_f32)

    # Resolve & remap phase_indices
    default_phases = _default_phase_indices(n_frames)
    if phase_indices is None:
        resolved_phases = default_phases
    else:
        remapped_phases = _remap_index_map(phase_indices, t_orig, t_ds)
        resolved_phases = {**default_phases, **remapped_phases}

    # Resolve & remap peak_indices
    default_peaks = _extract_peak_indices_from_trajectory(t_ds, qpos_ds)
    if peak_indices is None:
        resolved_peaks = default_peaks
    else:
        remapped_peaks = _remap_index_map(peak_indices, t_orig, t_ds)
        resolved_peaks = {**default_peaks, **remapped_peaks}

    # Prepare strict-JSON metadata & ScenarioSpec payloads
    spec_dict = dataclasses.asdict(spec) if dataclasses.is_dataclass(spec) else dict(spec)
    kin_clean = {
        str(k): (float(v) if math.isfinite(float(v)) else 0.0)
        for k, v in kinematics_summary.items()
    }
    metadata = {
        "kinematics_summary": kin_clean,
        "phase_indices": {str(k): int(np.clip(int(v), 0, max(0, n_frames - 1))) for k, v in resolved_phases.items()},
        "peak_indices": {str(k): int(np.clip(int(v), 0, max(0, n_frames - 1))) for k, v in resolved_peaks.items()},
    }

    xml_gz_bytes = gzip.compress(xml_string.encode("utf-8"))
    spec_json_bytes = json.dumps(_sanitize_json_value(spec_dict), allow_nan=False).encode("utf-8")
    meta_json_bytes = json.dumps(_sanitize_json_value(metadata), allow_nan=False).encode("utf-8")

    np.savez_compressed(
        out_path,
        t=t_f32,
        qpos=qpos_f32,
        mjcf_xml_gz=np.frombuffer(xml_gz_bytes, dtype=np.uint8),
        scenario_spec_json=np.frombuffer(spec_json_bytes, dtype=np.uint8),
        metadata_json=np.frombuffer(meta_json_bytes, dtype=np.uint8),
    )
    return out_path


def load_archive(path: Path | str) -> ArchiveData:
    """Load and decompress a Level 2 archival .npz bundle."""
    p = Path(path)
    with np.load(p) as raw:
        t = np.asarray(raw["t"], dtype=np.float32)
        qpos = np.asarray(raw["qpos"], dtype=np.float32)
        mjcf_xml = gzip.decompress(raw["mjcf_xml_gz"].tobytes()).decode("utf-8")
        spec_dict = json.loads(raw["scenario_spec_json"].tobytes().decode("utf-8"))
        metadata = json.loads(raw["metadata_json"].tobytes().decode("utf-8"))

    return ArchiveData(
        t=t,
        qpos=qpos,
        mjcf_xml=mjcf_xml,
        scenario_spec=_spec_from_dict(spec_dict),
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# On-Demand Zero-Physics Renderers (mj_forward only; NEVER mj_step)
# ---------------------------------------------------------------------------


def _ensure_offscreen_size(model: mujoco.MjModel, width: int, height: int) -> None:
    if model.vis.global_.offwidth < width:
        model.vis.global_.offwidth = int(width)
    if model.vis.global_.offheight < height:
        model.vis.global_.offheight = int(height)


def _camera_exists(model: mujoco.MjModel, name: str) -> bool:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) >= 0


def render_contact_sheet_from_archive(
    archive_path: Path | str,
    out_png: Path | str,
    width: int = 320,
    height: int = 240,
) -> Path:
    """Render a strictly blinded 10-tile (2x5) contact sheet + 4-number kinematic strip.

    Uses mj_forward() exclusively (zero physics stepping).
    """
    archive = load_archive(archive_path)
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_string(archive.mjcf_xml)
    _ensure_offscreen_size(model, width, height)
    data = mujoco.MjData(model)

    n_frames = len(archive.t)
    phase_indices = archive.metadata.get("phase_indices", {})
    peak_indices = archive.metadata.get("peak_indices", {})
    kin = archive.metadata.get("kinematics_summary", {})

    # 10 tiles: 8 canonical phases + 2 peak-event tiles (2 rows x 5 cols)
    tile_specs: list[tuple[str, int]] = []
    for p_name in CANONICAL_PHASES:
        idx = int(phase_indices.get(p_name, 0))
        tile_specs.append((p_name, idx))
    tile_specs.append(("peak_jerk", int(peak_indices.get("peak_jerk_frame", 0))))
    tile_specs.append(
        (
            "peak_impulse/clearance",
            int(peak_indices.get("peak_impulse_or_min_clearance_frame", 0)),
        )
    )

    strip_h = 36
    canvas_w = 5 * width
    canvas_h = 2 * height + strip_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    tile_font = _load_font(11)
    strip_font = _load_font(12)

    cam_name = "side_cam" if _camera_exists(model, "side_cam") else None

    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for tile_idx, (label, raw_frame_idx) in enumerate(tile_specs):
            frame_idx = int(np.clip(raw_frame_idx, 0, max(0, n_frames - 1)))
            data.qpos[:] = archive.qpos[frame_idx]
            mujoco.mj_forward(model, data)

            if cam_name is not None:
                renderer.update_scene(data, camera=cam_name)
            else:
                renderer.update_scene(data)
            rgb = renderer.render()

            row, col = divmod(tile_idx, 5)
            x0 = col * width
            y0 = row * height
            canvas.paste(Image.fromarray(rgb), (x0, y0))

            # Dark banner at top of tile for legible blinded label
            t_val = float(archive.t[frame_idx]) if n_frames > 0 else 0.0
            draw.rectangle([(x0, y0), (x0 + width - 1, y0 + 20)], fill=(15, 20, 28))
            draw.text((x0 + 6, y0 + 4), f"{label} t={t_val:.2f}s", fill=(240, 245, 250), font=tile_font)

    # Bottom 4-number kinematic strip (strictly blinded: zero policy/wave/pass/fail tokens)
    strip_y0 = 2 * height
    draw.rectangle([(0, strip_y0), (canvas_w - 1, canvas_h - 1)], fill=(12, 16, 24))
    peak_jerk = float(kin.get("peak_jerk", 0.0))
    max_impulse = float(kin.get("max_impulse", 0.0))
    min_rim_clearance = float(kin.get("min_rim_clearance", 0.0))
    ik_cond_max = float(kin.get("ik_cond_max", 1.0))

    strip_text = (
        f"peak_jerk={peak_jerk:.2f} | "
        f"max_impulse={max_impulse:.2f} N*s | "
        f"min_rim_clearance={min_rim_clearance:.3f} m | "
        f"ik_cond_max={ik_cond_max:.1f}"
    )
    draw.text((12, strip_y0 + 10), strip_text, fill=(235, 242, 250), font=strip_font)

    canvas.save(out_path)
    return out_path


def render_video_from_archive(
    archive_path: Path | str,
    out_mp4: Path | str,
    fps: int = 15,
    width: int = 320,
    height: int = 240,
) -> Path:
    """Render side-by-side overhead_cam + side_cam MP4 purely from archive.npz via mj_forward."""
    archive = load_archive(archive_path)
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_string(archive.mjcf_xml)
    _ensure_offscreen_size(model, width, height)
    data = mujoco.MjData(model)

    has_overhead = _camera_exists(model, "overhead_cam")
    has_side = _camera_exists(model, "side_cam")

    frames: list[np.ndarray] = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for i in range(len(archive.t)):
            data.qpos[:] = archive.qpos[i]
            mujoco.mj_forward(model, data)

            if has_overhead:
                renderer.update_scene(data, camera="overhead_cam")
            else:
                renderer.update_scene(data)
            ov = renderer.render().copy()

            if has_side:
                renderer.update_scene(data, camera="side_cam")
            else:
                renderer.update_scene(data)
            sd = renderer.render().copy()

            frames.append(np.concatenate([ov, sd], axis=1))

    imageio.mimsave(out_path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    return out_path
