"""Local browser manifold explorer with one-click native MuJoCo launch.

Implements Tier A Step 3.2 (Browser Explorer side):
  - Serializes `ManifoldDataset` + GN 1/6 hotel pan geometry into a clean JSON payload.
  - Generates a 100% self-contained dark-theme HTML5 interactive 3D canvas explorer
    (zero external CDN dependencies, XSS-safe JSON embedding) featuring:
      * Orbit/pan/zoom 3D canvas with wireframe hotel pan, color-coded trajectory ribbons,
        and animated 3D spoon wireframe moving synchronously with the time scrubber.
      * Top-down 2D pan coverage mini-map of interior starting poses.
      * Cluster sidebar with visibility toggles, stats, copyable CLI commands, and
        "Open in MuJoCo" / "Open Entry (Rev)" one-click launcher buttons.
      * Direction toggle (Exit vs Entry), contact filter, pan region filter, max cup-tilt
        slider, color-by mode (Cluster vs Contact Mode), and playback controls.
  - Serves the explorer locally on `127.0.0.1` via `http.server.ThreadingHTTPServer` with
    strictly validated `POST /api/launch` spawning `mjpython -m simplified.replay_manifold`.
  - Supports `--export-html` to write a standalone offline HTML file without starting a server.

Usage (from repo root):
  PYTHONPATH=simulation simulation/.venv/bin/python -m simplified.explore_manifold \\
    --manifold simulation/runs/spoon_manifold --port 8765
"""

from __future__ import annotations

import argparse
import colorsys
import http.server
import json
import os
import subprocess
import sys
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from simplified.manifold_search import ManifoldDataset, load_manifold
from simplified.scene import (
    PAN_CENTER_XY,
    PAN_FLOOR_Z_M,
    PAN_HEIGHT_M,
    PAN_INNER_BOUNDS_XY,
    PAN_OUTER_X_M,
    PAN_OUTER_Y_M,
    PAN_WALL_M,
)

SIM_ROOT: Path = Path(__file__).resolve().parent.parent
_MAX_LAUNCH_BODY_BYTES: int = 4096

CLUSTER_PALETTE: tuple[str, ...] = (
    "#38bdf8",  # sky cyan
    "#f59e0b",  # amber
    "#fb7185",  # rose coral
    "#34d399",  # emerald
    "#a78bfa",  # violet
    "#f97316",  # orange
    "#22d3ee",  # bright cyan
    "#facc15",  # yellow
    "#e879f9",  # fuchsia
    "#4ade80",  # green
    "#60a5fa",  # blue
    "#f87171",  # red
    "#2dd4bf",  # teal
    "#c084fc",  # purple
    "#fbbf24",  # gold
    "#818cf8",  # indigo
)


def _cluster_hex_color(index: int) -> str:
    """Return a distinct #RRGGBB hex color for cluster index."""
    if index < len(CLUSTER_PALETTE):
        return CLUSTER_PALETTE[index]
    hue = (index * 0.618033988749895) % 1.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.62, 0.82)
    return f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}"


def _validate_optional_nonneg_int(value: Any, field_name: str) -> int | None:
    """Strictly validate an optional non-negative integer (rejects bool, float, str, negative)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer or None, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}.")
    return value


def _validate_bool(value: Any, field_name: str) -> bool:
    """Strictly validate a boolean flag."""
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a bool, got {type(value).__name__}.")
    return value


def build_explorer_payload(
    dataset: ManifoldDataset,
    manifold_prefix: Path | str,
) -> dict[str, Any]:
    """Build a JSON-serializable payload describing the hotel pan, clusters, and trajectories."""
    prefix_str = str(manifold_prefix)

    pan_dict = {
        "center_xy": [float(PAN_CENTER_XY[0]), float(PAN_CENTER_XY[1])],
        "outer_x_m": float(PAN_OUTER_X_M),
        "outer_y_m": float(PAN_OUTER_Y_M),
        "height_m": float(PAN_HEIGHT_M),
        "wall_m": float(PAN_WALL_M),
        "floor_z_m": float(PAN_FLOOR_Z_M),
        "inner_bounds_xy": [float(v) for v in PAN_INNER_BOUNDS_XY],
    }

    clusters_list: list[dict[str, Any]] = []
    for idx, summary in enumerate(dataset.cluster_summaries):
        clusters_list.append(
            {
                "cluster_id": int(summary.cluster_id),
                "label": str(summary.label),
                "count": int(summary.count),
                "dominant_start_region": str(summary.dominant_start_region),
                "sliding_fraction": float(summary.sliding_fraction),
                "avg_cup_tilt_deg": float(summary.avg_cup_tilt_deg),
                "max_cup_tilt_deg": float(summary.max_cup_tilt_deg),
                "representative_idx": int(summary.representative_idx),
                "color": _cluster_hex_color(idx),
            }
        )

    trajectories_list: list[dict[str, Any]] = []
    for rec in dataset.trajectories:
        modes = [str(m) for m in rec.contact_modes]
        n_modes = max(len(modes), 1)
        sliding_frac = float(sum(1 for m in modes if m != "free") / n_modes)
        tilts = np.asarray(rec.cup_tilt_deg, dtype=np.float64)
        clearances = np.asarray(rec.min_clearances_m, dtype=np.float64)
        max_tilt = float(np.max(tilts)) if tilts.size > 0 else 0.0
        min_clear = float(np.min(clearances)) if clearances.size > 0 else 0.0

        trajectories_list.append(
            {
                "traj_id": int(rec.traj_id),
                "cluster_id": int(rec.cluster_id),
                "start_region": str(rec.start_region),
                "cup_xyz": np.asarray(rec.cup_xyz, dtype=np.float64).tolist(),
                "tip_xyz": np.asarray(rec.tip_xyz, dtype=np.float64).tolist(),
                "poses": np.asarray(rec.poses, dtype=np.float64).tolist(),
                "contact_modes": modes,
                "min_clearances_m": clearances.tolist(),
                "cup_tilt_deg": tilts.tolist(),
                "peak_pan_force_n": None if rec.peak_pan_force_n is None else float(rec.peak_pan_force_n),
                "sliding_fraction": sliding_frac,
                "max_cup_tilt_deg": max_tilt,
                "min_clearance_m": min_clear,
            }
        )

    launch_commands = {
        "cluster": (
            f"PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.replay_manifold "
            f"--manifold {prefix_str} --cluster <CLUSTER_ID>"
        ),
        "cluster_reverse": (
            f"PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.replay_manifold "
            f"--manifold {prefix_str} --cluster <CLUSTER_ID> --reverse"
        ),
        "traj": (
            f"PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.replay_manifold "
            f"--manifold {prefix_str} --traj <TRAJ_ID>"
        ),
        "traj_reverse": (
            f"PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.replay_manifold "
            f"--manifold {prefix_str} --traj <TRAJ_ID> --reverse"
        ),
    }

    return {
        "manifold_prefix": prefix_str,
        "pan": pan_dict,
        "clusters": clusters_list,
        "trajectories": trajectories_list,
        "launch_commands": launch_commands,
    }


def build_launch_command(
    manifold_prefix: Path | str,
    cluster_id: int | None = None,
    traj_id: int | None = None,
    reverse: bool = False,
    python_exe: Path | str | None = None,
) -> list[str]:
    """Construct a safe argv list (never a shell string) to launch `simplified.replay_manifold`."""
    cid = _validate_optional_nonneg_int(cluster_id, "cluster_id")
    tid = _validate_optional_nonneg_int(traj_id, "traj_id")
    rev = _validate_bool(reverse, "reverse")

    resolved_prefix = str(Path(manifold_prefix).resolve())

    if python_exe is not None:
        exe = str(python_exe)
    else:
        mjpython_path = SIM_ROOT / ".venv" / "bin" / "mjpython"
        if mjpython_path.exists() and mjpython_path.is_file():
            exe = str(mjpython_path)
        else:
            exe = sys.executable

    argv: list[str] = [exe, "-m", "simplified.replay_manifold", "--manifold", resolved_prefix]
    if tid is not None:
        argv.extend(["--traj", str(tid)])
    elif cid is not None:
        argv.extend(["--cluster", str(cid)])
    if rev:
        argv.append("--reverse")
    return argv


def _safe_json_for_script(obj: Any) -> str:
    """Serialize `obj` to JSON safely embeddable inside an HTML `<script>` tag."""
    raw = json.dumps(obj, separators=(",", ":"))
    return (
        raw.replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_explorer_html(payload: dict[str, Any], live_server: bool = True) -> str:
    """Render a 100% self-contained, offline-ready dark-theme HTML5 3D manifold explorer."""
    safe_payload_json = _safe_json_for_script(payload)
    live_flag_js = "true" if live_server else "false"
    mode_badge = "Live Server · One-Click MuJoCo Launch" if live_server else "Static Export · Copy CLI to Launch"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Spoon-in-Pan 6-DOF Manifold Explorer</title>
<style>
  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --panel-alt: #1c222b;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #38bdf8;
    --accent-2: #34d399;
    --warn: #f59e0b;
    --danger: #fb7185;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
    overflow: hidden;
  }}
  .app {{
    display: grid;
    grid-template-columns: 330px 1fr;
    grid-template-rows: 48px 1fr 64px;
    height: 100vh;
    width: 100vw;
  }}
  header {{
    grid-column: 1 / -1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 600;
    font-size: 14px;
  }}
  .badge {{
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.4);
    color: var(--accent);
  }}
  .header-filters {{
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .ctrl-group {{
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--muted);
    font-size: 12px;
  }}
  select, button, input[type="range"] {{
    font-family: inherit;
    font-size: 12px;
  }}
  select {{
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
  }}
  button {{
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }}
  button:hover {{
    background: #262e3a;
    border-color: #4b5563;
  }}
  button.primary {{
    background: rgba(56, 189, 248, 0.16);
    border-color: rgba(56, 189, 248, 0.5);
    color: #bae6fd;
  }}
  button.primary:hover {{
    background: rgba(56, 189, 248, 0.28);
  }}
  button.secondary {{
    background: rgba(52, 211, 153, 0.14);
    border-color: rgba(52, 211, 153, 0.45);
    color: #a7f3d0;
  }}
  button.secondary:hover {{
    background: rgba(52, 211, 153, 0.25);
  }}
  button.active {{
    background: rgba(56, 189, 248, 0.24);
    border-color: var(--accent);
    color: #ffffff;
  }}
  aside {{
    grid-row: 2;
    grid-column: 1;
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .sidebar-section {{
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
  }}
  .sidebar-title {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  #minimap-canvas {{
    width: 100%;
    height: 138px;
    display: block;
    background: #0b0f14;
    border: 1px solid var(--border);
    border-radius: 6px;
  }}
  .clusters-scroll {{
    flex: 1;
    overflow-y: auto;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .cluster-card {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .cluster-card.selected {{
    border-color: var(--accent);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
  }}
  .cluster-head {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .swatch {{
    width: 11px;
    height: 11px;
    border-radius: 3px;
    flex-shrink: 0;
  }}
  .cluster-label {{
    font-weight: 600;
    font-size: 12px;
    flex: 1;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .cluster-meta {{
    font-size: 11px;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .cluster-actions {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .cluster-actions button {{
    font-size: 11px;
    padding: 3px 7px;
  }}
  main {{
    grid-row: 2;
    grid-column: 2;
    position: relative;
    background: radial-gradient(circle at 50% 45%, #161d27 0%, #0b0f14 100%);
    overflow: hidden;
  }}
  #viewport-canvas {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }}
  #viewport-canvas:active {{ cursor: grabbing; }}
  .hud-overlay {{
    position: absolute;
    top: 12px;
    left: 12px;
    background: rgba(13, 17, 23, 0.84);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 11px;
    color: var(--muted);
    pointer-events: none;
    line-height: 1.5;
  }}
  .hud-overlay strong {{ color: var(--text); }}
  .traj-inspector {{
    position: absolute;
    top: 12px;
    right: 12px;
    width: 270px;
    background: rgba(22, 27, 34, 0.92);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 11px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .traj-inspector code {{
    display: block;
    background: #0b0f14;
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 5px 6px;
    font-size: 10px;
    word-break: break-all;
    color: #93c5fd;
  }}
  .legend {{
    position: absolute;
    bottom: 12px;
    left: 12px;
    background: rgba(13, 17, 23, 0.86);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 10px;
    display: flex;
    gap: 12px;
    font-size: 11px;
    color: var(--muted);
  }}
  .legend-item {{
    display: flex;
    align-items: center;
    gap: 5px;
  }}
  .legend-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
  }}
  footer {{
    grid-column: 1 / -1;
    grid-row: 3;
    background: var(--panel);
    border-top: 1px solid var(--border);
    padding: 0 16px;
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .scrubber-wrap {{
    flex: 1;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  #time-scrubber {{ flex: 1; accent-color: var(--accent); }}
  #tilt-slider {{ width: 110px; accent-color: var(--warn); }}
  .toast {{
    position: fixed;
    bottom: 76px;
    right: 18px;
    max-width: 440px;
    background: #161b22;
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 9px 13px;
    border-radius: 8px;
    font-size: 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    opacity: 0;
    transform: translateY(8px);
    transition: opacity 0.18s, transform 0.18s;
    pointer-events: none;
    z-index: 50;
  }}
  .toast.show {{ opacity: 1; transform: translateY(0); }}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span>Spoon-in-Pan 6-DOF Manifold Explorer</span>
      <span class="badge" id="mode-badge">{mode_badge}</span>
    </div>
    <div class="header-filters">
      <div class="ctrl-group">
        <span>Direction:</span>
        <button id="dir-exit-btn" class="active" title="Exit: Pan to Air">Exit: Pan &rarr; Air</button>
        <button id="dir-entry-btn" title="Entry (Reversed): Air to Pan">Entry (Reversed): Air &rarr; Pan</button>
      </div>
      <div class="ctrl-group">
        <label for="contact-filter">Contact:</label>
        <select id="contact-filter">
          <option value="all">All</option>
          <option value="sliding">Sliding only</option>
          <option value="free">Free only</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label for="region-filter">Pan Region:</label>
        <select id="region-filter">
          <option value="all">All regions</option>
          <option value="center">center</option>
          <option value="wall_left">wall_left</option>
          <option value="wall_right">wall_right</option>
          <option value="wall_front">wall_front</option>
          <option value="wall_back">wall_back</option>
          <option value="corner">corner</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label for="tilt-slider">Max Cup Tilt:</label>
        <input id="tilt-slider" type="range" min="0" max="180" step="1" value="180" />
        <span id="tilt-val">180&deg;</span>
      </div>
      <div class="ctrl-group">
        <label for="color-mode">Color by:</label>
        <select id="color-mode">
          <option value="cluster">Cluster</option>
          <option value="contact">Contact Mode</option>
        </select>
      </div>
    </div>
  </header>

  <aside>
    <div class="sidebar-section">
      <div class="sidebar-title">
        <span>Top-Down Pan Coverage</span>
        <span id="visible-count">0 / 0</span>
      </div>
      <canvas id="minimap-canvas"></canvas>
    </div>
    <div class="sidebar-section" style="padding-bottom:6px;">
      <div class="sidebar-title" style="margin-bottom:0;">
        <span>Trajectory Clusters</span>
        <div>
          <button id="show-all-btn" style="font-size:11px;padding:2px 6px;">All</button>
          <button id="hide-all-btn" style="font-size:11px;padding:2px 6px;">None</button>
        </div>
      </div>
    </div>
    <div class="clusters-scroll" id="clusters-list"></div>
  </aside>

  <main>
    <canvas id="viewport-canvas"></canvas>
    <div class="hud-overlay">
      <div><strong>3D Pan &amp; Spoon Viewport</strong></div>
      <div>Drag: Orbit &middot; Shift+Drag: Pan &middot; Scroll: Zoom &middot; Click Ribbon: Inspect</div>
      <div id="hud-stats"></div>
    </div>
    <div class="traj-inspector" id="traj-inspector">
      <div style="font-weight:600;font-size:12px;" id="insp-title">Selected Trajectory</div>
      <div id="insp-meta" style="color:var(--muted);">Click any trajectory ribbon or cluster card.</div>
      <div class="cluster-actions">
        <button class="primary" id="insp-launch-exit">Open in MuJoCo</button>
        <button class="secondary" id="insp-launch-entry">Open Entry (Rev)</button>
        <button id="insp-copy-cli">Copy CLI</button>
      </div>
      <code id="insp-cli"></code>
    </div>
    <div class="legend">
      <div class="legend-item"><span class="legend-dot" style="background:#26d9f2"></span>free</div>
      <div class="legend-item"><span class="legend-dot" style="background:#f5b824"></span>floor_slide</div>
      <div class="legend-item"><span class="legend-dot" style="background:#f5573d"></span>wall_slide</div>
      <div class="legend-item"><span class="legend-dot" style="background:#38db6b"></span>floor_and_wall_slide</div>
    </div>
  </main>

  <footer>
    <button id="play-btn" class="primary">Pause</button>
    <div class="scrubber-wrap">
      <span style="color:var(--muted);min-width:56px;" id="dir-label">Exit</span>
      <input id="time-scrubber" type="range" min="0" max="100" step="0.5" value="0" />
      <span id="time-pct" style="min-width:42px;text-align:right;">0%</span>
    </div>
    <button id="reset-cam-btn">Reset Camera</button>
  </footer>
</div>
<div class="toast" id="toast"></div>

<script>
const PAYLOAD = {safe_payload_json};
const LIVE_SERVER = {live_flag_js};

const CONTACT_COLORS = {{
  free: "#26d9f2",
  floor_slide: "#f5b824",
  wall_slide: "#f5573d",
  floor_and_wall_slide: "#38db6b",
}};

const state = {{
  visibleClusters: new Set(PAYLOAD.clusters.map(c => c.cluster_id)),
  reverse: false,
  contactFilter: "all",
  regionFilter: "all",
  maxTiltDeg: 180,
  colorMode: "cluster",
  playing: true,
  progress: 0.0,
  selectedTrajId: PAYLOAD.trajectories.length > 0 ? PAYLOAD.trajectories[0].traj_id : null,
  cam: {{
    yaw: 0.82,
    pitch: 0.48,
    distance: 0.48,
    target: [PAYLOAD.pan.center_xy[0], PAYLOAD.pan.center_xy[1], 0.06],
  }},
}};

const clusterById = new Map(PAYLOAD.clusters.map(c => [c.cluster_id, c]));
const trajById = new Map(PAYLOAD.trajectories.map(t => [t.traj_id, t]));

let toastTimer = null;
function showToast(msg) {{
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
}}

function cliCommandFor(opts) {{
  const base = "PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.replay_manifold --manifold " + PAYLOAD.manifold_prefix;
  let cmd = base;
  if (opts.traj_id !== undefined && opts.traj_id !== null) {{
    cmd += " --traj " + opts.traj_id;
  }} else if (opts.cluster_id !== undefined && opts.cluster_id !== null) {{
    cmd += " --cluster " + opts.cluster_id;
  }}
  if (opts.reverse) cmd += " --reverse";
  return cmd;
}}

async function launchInMuJoCo(opts) {{
  const cmdStr = cliCommandFor(opts);
  if (!LIVE_SERVER) {{
    try {{
      await navigator.clipboard.writeText(cmdStr);
      showToast("Static export mode: copied MuJoCo CLI command to clipboard.");
    }} catch (_) {{
      showToast("Run in terminal: " + cmdStr);
    }}
    return;
  }}
  try {{
    const resp = await fetch("/api/launch", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(opts),
    }});
    const data = await resp.json();
    if (resp.ok && data.ok) {{
      showToast("Launched MuJoCo viewer (PID " + data.pid + ")");
    }} else {{
      showToast("Launch error: " + (data.error || resp.status));
    }}
  }} catch (err) {{
    showToast("Failed to reach /api/launch: " + err);
  }}
}}

function getVisibleTrajectories() {{
  return PAYLOAD.trajectories.filter(t => {{
    if (!state.visibleClusters.has(t.cluster_id)) return false;
    if (state.contactFilter === "sliding" && t.sliding_fraction <= 0) return false;
    if (state.contactFilter === "free" && t.sliding_fraction > 0) return false;
    if (state.regionFilter !== "all" && t.start_region !== state.regionFilter) return false;
    if (t.max_cup_tilt_deg > state.maxTiltDeg) return false;
    return true;
  }});
}}

function quatToRot(q) {{
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  const w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
  return [
    [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
    [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
    [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
  ];
}}

function rotMulVec(R, v) {{
  return [
    R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
    R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
    R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2],
  ];
}}

function interpPose(poses, u, reverse) {{
  const n = poses.length;
  if (n === 0) return [0, 0, 0, 1, 0, 0, 0];
  const uEff = reverse ? (1 - u) : u;
  const clamped = Math.max(0, Math.min(1, uEff));
  const scaled = clamped * (n - 1);
  const i0 = Math.min(Math.floor(scaled), Math.max(0, n - 2));
  const i1 = Math.min(i0 + 1, n - 1);
  const t = scaled - i0;
  const a = poses[i0], b = poses[i1];
  const pos = [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
  let q1 = [b[3], b[4], b[5], b[6]];
  const dot = a[3]*q1[0] + a[4]*q1[1] + a[5]*q1[2] + a[6]*q1[3];
  if (dot < 0) q1 = q1.map(v => -v);
  const q = [
    a[3] + (q1[0] - a[3]) * t,
    a[4] + (q1[1] - a[4]) * t,
    a[5] + (q1[2] - a[5]) * t,
    a[6] + (q1[3] - a[6]) * t,
  ];
  const qn = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [pos[0], pos[1], pos[2], q[0]/qn, q[1]/qn, q[2]/qn, q[3]/qn];
}}

function buildClusterSidebar() {{
  const container = document.getElementById("clusters-list");
  container.textContent = "";
  for (const c of PAYLOAD.clusters) {{
    const card = document.createElement("div");
    card.className = "cluster-card";
    card.dataset.clusterId = String(c.cluster_id);

    const head = document.createElement("div");
    head.className = "cluster-head";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.visibleClusters.has(c.cluster_id);
    cb.addEventListener("change", () => {{
      if (cb.checked) state.visibleClusters.add(c.cluster_id);
      else state.visibleClusters.delete(c.cluster_id);
      renderAll();
    }});

    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = c.color;

    const lbl = document.createElement("span");
    lbl.className = "cluster-label";
    lbl.textContent = c.label;
    lbl.title = c.label;

    head.append(cb, sw, lbl);

    const meta = document.createElement("div");
    meta.className = "cluster-meta";
    meta.textContent =
      "n=" + c.count +
      " · slide " + Math.round(c.sliding_fraction * 100) + "%" +
      " · tilt " + c.avg_cup_tilt_deg.toFixed(0) + "° (max " + c.max_cup_tilt_deg.toFixed(0) + "°)" +
      " · " + c.dominant_start_region;

    const actions = document.createElement("div");
    actions.className = "cluster-actions";

    const btnExit = document.createElement("button");
    btnExit.className = "primary";
    btnExit.textContent = "Open in MuJoCo";
    btnExit.addEventListener("click", (ev) => {{
      ev.stopPropagation();
      launchInMuJoCo({{ cluster_id: c.cluster_id, reverse: false }});
    }});

    const btnEntry = document.createElement("button");
    btnEntry.className = "secondary";
    btnEntry.textContent = "Open Entry (Rev)";
    btnEntry.addEventListener("click", (ev) => {{
      ev.stopPropagation();
      launchInMuJoCo({{ cluster_id: c.cluster_id, reverse: true }});
    }});

    const btnCopy = document.createElement("button");
    btnCopy.textContent = "Copy CLI";
    btnCopy.addEventListener("click", (ev) => {{
      ev.stopPropagation();
      const cmd = cliCommandFor({{ cluster_id: c.cluster_id, reverse: state.reverse }});
      if (navigator.clipboard) navigator.clipboard.writeText(cmd).catch(() => {{}});
      showToast("Copied: " + cmd);
    }});

    actions.append(btnExit, btnEntry, btnCopy);
    card.append(head, meta, actions);
    card.addEventListener("click", () => {{
      const rep = PAYLOAD.trajectories[c.representative_idx] || PAYLOAD.trajectories.find(t => t.cluster_id === c.cluster_id);
      if (rep) {{
        state.selectedTrajId = rep.traj_id;
        updateInspector();
        renderAll();
      }}
    }});
    container.appendChild(card);
  }}
}}

function updateInspector() {{
  const t = trajById.get(state.selectedTrajId);
  const titleEl = document.getElementById("insp-title");
  const metaEl = document.getElementById("insp-meta");
  const cliEl = document.getElementById("insp-cli");
  if (!t) {{
    titleEl.textContent = "No Trajectory Selected";
    metaEl.textContent = "Adjust filters or click a trajectory.";
    cliEl.textContent = "";
    return;
  }}
  const c = clusterById.get(t.cluster_id);
  titleEl.textContent = "Trajectory #" + t.traj_id + " (Cluster " + t.cluster_id + ")";
  const forceTxt = t.peak_pan_force_n === null ? "n/a" : t.peak_pan_force_n.toFixed(2) + " N";
  metaEl.textContent =
    (c ? c.label + " · " : "") +
    "region=" + t.start_region +
    " · slide=" + Math.round(t.sliding_fraction * 100) + "%" +
    " · max tilt=" + t.max_cup_tilt_deg.toFixed(1) + "°" +
    " · min clear=" + (t.min_clearance_m * 1000).toFixed(2) + " mm" +
    " · peak F=" + forceTxt;
  cliEl.textContent = cliCommandFor({{ traj_id: t.traj_id, reverse: state.reverse }});
}}

const vpCanvas = document.getElementById("viewport-canvas");
const vpCtx = vpCanvas.getContext("2d");
const mmCanvas = document.getElementById("minimap-canvas");
const mmCtx = mmCanvas.getContext("2d");

let lastProjectedRibbons = [];

function resizeCanvases() {{
  const dpr = window.devicePixelRatio || 1;
  for (const c of [vpCanvas, mmCanvas]) {{
    const rect = c.getBoundingClientRect();
    c.width = Math.max(1, Math.floor(rect.width * dpr));
    c.height = Math.max(1, Math.floor(rect.height * dpr));
  }}
}}

function makeProjector(w, h) {{
  const cam = state.cam;
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const eye = [
    cam.target[0] + cam.distance * cp * cy,
    cam.target[1] + cam.distance * cp * sy,
    cam.target[2] + cam.distance * sp,
  ];
  const fwd = [cam.target[0] - eye[0], cam.target[1] - eye[1], cam.target[2] - eye[2]];
  const fl = Math.hypot(fwd[0], fwd[1], fwd[2]) || 1;
  fwd[0] /= fl; fwd[1] /= fl; fwd[2] /= fl;
  let right = [fwd[1], -fwd[0], 0];
  const rl = Math.hypot(right[0], right[1], right[2]) || 1;
  right = [right[0]/rl, right[1]/rl, right[2]/rl];
  const up = [
    right[1]*fwd[2] - right[2]*fwd[1],
    right[2]*fwd[0] - right[0]*fwd[2],
    right[0]*fwd[1] - right[1]*fwd[0],
  ];
  const f = Math.min(w, h) * 1.15;
  return function project(p) {{
    const dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
    const cz = dx*fwd[0] + dy*fwd[1] + dz*fwd[2];
    if (cz <= 0.01) return null;
    const cx = dx*right[0] + dy*right[1] + dz*right[2];
    const cy2 = dx*up[0] + dy*up[1] + dz*up[2];
    return {{
      x: w * 0.5 + (cx / cz) * f,
      y: h * 0.5 - (cy2 / cz) * f,
      z: cz,
    }};
  }};
}}

function drawViewport(visible) {{
  const w = vpCanvas.width, h = vpCanvas.height;
  vpCtx.clearRect(0, 0, w, h);
  const project = makeProjector(w, h);
  const segs = [];
  lastProjectedRibbons = [];

  // 1. Hotel pan wireframe (outer & inner rim + vertical corners + floor grid)
  const pan = PAYLOAD.pan;
  const cx = pan.center_xy[0], cy = pan.center_xy[1];
  const hx = pan.outer_x_m * 0.5, hy = pan.outer_y_m * 0.5, hz = pan.height_m;
  const [ix0, ix1, iy0, iy1] = pan.inner_bounds_xy;
  const fz = pan.floor_z_m;

  const panBoxes = [
    {{ x0: cx - hx, x1: cx + hx, y0: cy - hy, y1: cy + hy, z0: 0, z1: hz, color: "rgba(148,163,184,0.45)", lw: 1.4 }},
    {{ x0: ix0, x1: ix1, y0: iy0, y1: iy1, z0: fz, z1: hz, color: "rgba(148,163,184,0.22)", lw: 1.0 }},
  ];
  for (const b of panBoxes) {{
    const c0 = [[b.x0,b.y0,b.z0],[b.x1,b.y0,b.z0],[b.x1,b.y1,b.z0],[b.x0,b.y1,b.z0]];
    const c1 = [[b.x0,b.y0,b.z1],[b.x1,b.y0,b.z1],[b.x1,b.y1,b.z1],[b.x0,b.y1,b.z1]];
    for (let i = 0; i < 4; i++) {{
      const j = (i + 1) % 4;
      segs.push({{ a: c0[i], b: c0[j], color: b.color, lw: b.lw }});
      segs.push({{ a: c1[i], b: c1[j], color: b.color, lw: b.lw }});
      segs.push({{ a: c0[i], b: c1[i], color: b.color, lw: b.lw }});
    }}
  }}

  // 2. Trajectory ribbons + animated 3D spoon wireframe
  const dpr = window.devicePixelRatio || 1;
  for (const t of visible) {{
    const isSel = t.traj_id === state.selectedTrajId;
    const cObj = clusterById.get(t.cluster_id);
    const baseColor = cObj ? cObj.color : "#38bdf8";
    const pts = t.cup_xyz;
    const modes = t.contact_modes;
    const projPts = [];
    for (let k = 0; k < pts.length - 1; k++) {{
      const segColor = state.colorMode === "contact"
        ? (CONTACT_COLORS[modes[k]] || "#38bdf8")
        : baseColor;
      segs.push({{
        a: pts[k],
        b: pts[k + 1],
        color: segColor,
        lw: (isSel ? 3.2 : 1.5) * dpr,
        alpha: isSel ? 0.98 : 0.45,
      }});
      const pp = project(pts[k]);
      if (pp) projPts.push(pp);
    }}
    lastProjectedRibbons.push({{ traj_id: t.traj_id, pts: projPts }});

    // Animated 3D spoon wireframe at state.progress
    const pose = interpPose(t.poses, state.progress, state.reverse);
    const R = quatToRot([pose[3], pose[4], pose[5], pose[6]]);
    const toWorld = (lv) => {{
      const rv = rotMulVec(R, lv);
      return [pose[0] + rv[0], pose[1] + rv[1], pose[2] + rv[2]];
    }};
    const handleTop = toWorld([0, -0.006, -0.015]);
    const neckPt = toWorld([0, -0.004, -0.120]);
    const cupBack = toWorld([0, -0.002, -0.127]);
    const cupTip = toWorld([0, -0.002, -0.217]);
    const cupL = toWorld([-0.032, 0.004, -0.172]);
    const cupR = toWorld([0.032, 0.004, -0.172]);
    const spoonColor = isSel ? "#f8fafc" : baseColor;
    const spoonAlpha = isSel ? 0.98 : 0.55;
    const spoonW = (isSel ? 2.4 : 1.1) * dpr;
    segs.push({{ a: handleTop, b: neckPt, color: spoonColor, lw: spoonW, alpha: spoonAlpha }});
    segs.push({{ a: neckPt, b: cupBack, color: spoonColor, lw: spoonW, alpha: spoonAlpha }});
    segs.push({{ a: cupBack, b: cupL, color: spoonColor, lw: spoonW, alpha: spoonAlpha }});
    segs.push({{ a: cupL, b: cupTip, color: spoonColor, lw: spoonW, alpha: spoonAlpha }});
    segs.push({{ a: cupTip, b: cupR, color: spoonColor, lw: spoonW, alpha: spoonAlpha }});
    segs.push({{ a: cupR, b: cupBack, color: spoonColor, lw: spoonW, alpha: spoonAlpha }});
  }}

  // Depth sort back-to-front
  const projected = [];
  for (const s of segs) {{
    const pa = project(s.a), pb = project(s.b);
    if (!pa || !pb) continue;
    projected.push({{ pa, pb, z: 0.5 * (pa.z + pb.z), color: s.color, lw: s.lw, alpha: s.alpha ?? 1 }});
  }}
  projected.sort((u, v) => v.z - u.z);

  vpCtx.lineCap = "round";
  for (const s of projected) {{
    vpCtx.save();
    vpCtx.globalAlpha = s.alpha;
    vpCtx.strokeStyle = s.color;
    vpCtx.lineWidth = s.lw;
    vpCtx.beginPath();
    vpCtx.moveTo(s.pa.x, s.pa.y);
    vpCtx.lineTo(s.pb.x, s.pb.y);
    vpCtx.stroke();
    vpCtx.restore();
  }}
}}

function drawMinimap(visible) {{
  const w = mmCanvas.width, h = mmCanvas.height;
  mmCtx.clearRect(0, 0, w, h);
  const pan = PAYLOAD.pan;
  const cx = pan.center_xy[0], cy = pan.center_xy[1];
  const pad = 16 * (window.devicePixelRatio || 1);
  const scale = Math.min((w - 2 * pad) / pan.outer_x_m, (h - 2 * pad) / pan.outer_y_m);
  const toXY = (x, y) => [w * 0.5 + (x - cx) * scale, h * 0.5 - (y - cy) * scale];

  // Outer & inner pan rectangles
  const [ox0, oy1] = toXY(cx - pan.outer_x_m * 0.5, cy - pan.outer_y_m * 0.5);
  const [ox1, oy0] = toXY(cx + pan.outer_x_m * 0.5, cy + pan.outer_y_m * 0.5);
  mmCtx.strokeStyle = "#64748b";
  mmCtx.lineWidth = 1.5;
  mmCtx.strokeRect(ox0, oy0, ox1 - ox0, oy1 - oy0);

  const [ix0, iy1] = toXY(pan.inner_bounds_xy[0], pan.inner_bounds_xy[2]);
  const [ix1, iy0] = toXY(pan.inner_bounds_xy[1], pan.inner_bounds_xy[3]);
  mmCtx.fillStyle = "rgba(30, 41, 59, 0.55)";
  mmCtx.fillRect(ix0, iy0, ix1 - ix0, iy1 - iy0);

  const dpr = window.devicePixelRatio || 1;
  for (const t of visible) {{
    if (!t.cup_xyz.length) continue;
    const p0 = t.cup_xyz[0];
    const [px, py] = toXY(p0[0], p0[1]);
    const cObj = clusterById.get(t.cluster_id);
    mmCtx.fillStyle = cObj ? cObj.color : "#38bdf8";
    mmCtx.beginPath();
    mmCtx.arc(px, py, (t.traj_id === state.selectedTrajId ? 4.5 : 3.0) * dpr, 0, Math.PI * 2);
    mmCtx.fill();
  }}
}}

function renderAll() {{
  const visible = getVisibleTrajectories();
  document.getElementById("visible-count").textContent =
    visible.length + " / " + PAYLOAD.trajectories.length;
  document.getElementById("hud-stats").textContent =
    "Visible: " + visible.length + " trajectories · Mode: " + (state.reverse ? "Entry (Reversed)" : "Exit");
  drawViewport(visible);
  drawMinimap(visible);
}}

// Pointer interactions for 3D orbit/pan/zoom/pick
let dragMode = null, lastX = 0, lastY = 0, movedPx = 0;
vpCanvas.addEventListener("pointerdown", (e) => {{
  dragMode = (e.shiftKey || e.button === 2) ? "pan" : "orbit";
  lastX = e.clientX; lastY = e.clientY; movedPx = 0;
  vpCanvas.setPointerCapture(e.pointerId);
}});
vpCanvas.addEventListener("pointermove", (e) => {{
  if (!dragMode) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  movedPx += Math.hypot(dx, dy);
  lastX = e.clientX; lastY = e.clientY;
  if (dragMode === "orbit") {{
    state.cam.yaw -= dx * 0.008;
    state.cam.pitch = Math.max(-1.35, Math.min(1.45, state.cam.pitch + dy * 0.008));
  }} else {{
    const s = state.cam.distance * 0.0018;
    state.cam.target[0] -= Math.sin(state.cam.yaw) * dx * s;
    state.cam.target[1] += Math.cos(state.cam.yaw) * dx * s;
    state.cam.target[2] += dy * s;
  }}
  renderAll();
}});
vpCanvas.addEventListener("pointerup", (e) => {{
  if (movedPx < 5) {{
    const rect = vpCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const mx = (e.clientX - rect.left) * dpr;
    const my = (e.clientY - rect.top) * dpr;
    let bestId = null, bestD = 18 * dpr;
    for (const r of lastProjectedRibbons) {{
      for (const p of r.pts) {{
        const d = Math.hypot(p.x - mx, p.y - my);
        if (d < bestD) {{ bestD = d; bestId = r.traj_id; }}
      }}
    }}
    if (bestId !== null) {{
      state.selectedTrajId = bestId;
      updateInspector();
      renderAll();
    }}
  }}
  dragMode = null;
}});
vpCanvas.addEventListener("wheel", (e) => {{
  e.preventDefault();
  state.cam.distance = Math.max(0.18, Math.min(1.6, state.cam.distance * (1 + e.deltaY * 0.001)));
  renderAll();
}}, {{ passive: false }});

// Wire up UI controls
document.getElementById("dir-exit-btn").addEventListener("click", () => {{
  state.reverse = false;
  document.getElementById("dir-exit-btn").classList.add("active");
  document.getElementById("dir-entry-btn").classList.remove("active");
  document.getElementById("dir-label").textContent = "Exit";
  updateInspector();
  renderAll();
}});
document.getElementById("dir-entry-btn").addEventListener("click", () => {{
  state.reverse = true;
  document.getElementById("dir-entry-btn").classList.add("active");
  document.getElementById("dir-exit-btn").classList.remove("active");
  document.getElementById("dir-label").textContent = "Entry";
  updateInspector();
  renderAll();
}});
document.getElementById("contact-filter").addEventListener("change", (e) => {{
  state.contactFilter = e.target.value;
  renderAll();
}});
document.getElementById("region-filter").addEventListener("change", (e) => {{
  state.regionFilter = e.target.value;
  renderAll();
}});
document.getElementById("tilt-slider").addEventListener("input", (e) => {{
  state.maxTiltDeg = Number(e.target.value);
  document.getElementById("tilt-val").textContent = state.maxTiltDeg + "°";
  renderAll();
}});
document.getElementById("color-mode").addEventListener("change", (e) => {{
  state.colorMode = e.target.value;
  renderAll();
}});
document.getElementById("show-all-btn").addEventListener("click", () => {{
  state.visibleClusters = new Set(PAYLOAD.clusters.map(c => c.cluster_id));
  buildClusterSidebar();
  renderAll();
}});
document.getElementById("hide-all-btn").addEventListener("click", () => {{
  state.visibleClusters.clear();
  buildClusterSidebar();
  renderAll();
}});
document.getElementById("play-btn").addEventListener("click", () => {{
  state.playing = !state.playing;
  document.getElementById("play-btn").textContent = state.playing ? "Pause" : "Play";
}});
document.getElementById("time-scrubber").addEventListener("input", (e) => {{
  state.progress = Number(e.target.value) / 100;
  document.getElementById("time-pct").textContent = Math.round(state.progress * 100) + "%";
  renderAll();
}});
document.getElementById("reset-cam-btn").addEventListener("click", () => {{
  state.cam = {{
    yaw: 0.82, pitch: 0.48, distance: 0.48,
    target: [PAYLOAD.pan.center_xy[0], PAYLOAD.pan.center_xy[1], 0.06],
  }};
  renderAll();
}});
document.getElementById("insp-launch-exit").addEventListener("click", () => {{
  if (state.selectedTrajId !== null) launchInMuJoCo({{ traj_id: state.selectedTrajId, reverse: false }});
}});
document.getElementById("insp-launch-entry").addEventListener("click", () => {{
  if (state.selectedTrajId !== null) launchInMuJoCo({{ traj_id: state.selectedTrajId, reverse: true }});
}});
document.getElementById("insp-copy-cli").addEventListener("click", () => {{
  if (state.selectedTrajId === null) return;
  const cmd = cliCommandFor({{ traj_id: state.selectedTrajId, reverse: state.reverse }});
  if (navigator.clipboard) navigator.clipboard.writeText(cmd).catch(() => {{}});
  showToast("Copied: " + cmd);
}});

window.addEventListener("resize", () => {{ resizeCanvases(); renderAll(); }});

let lastTick = performance.now();
function animate(now) {{
  const dt = (now - lastTick) / 1000;
  lastTick = now;
  if (state.playing) {{
    state.progress = (state.progress + dt * 0.32) % 1.0;
    document.getElementById("time-scrubber").value = (state.progress * 100).toFixed(1);
    document.getElementById("time-pct").textContent = Math.round(state.progress * 100) + "%";
    renderAll();
  }}
  requestAnimationFrame(animate);
}}

resizeCanvases();
buildClusterSidebar();
updateInspector();
renderAll();
requestAnimationFrame(animate);
</script>
</body>
</html>
"""
    return html


class _ExplorerHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _default_launcher(argv: list[str], env: dict[str, str]) -> subprocess.Popen[Any]:
    return subprocess.Popen(argv, env=env, start_new_session=True)


def create_explorer_server(
    dataset: ManifoldDataset,
    manifold_prefix: Path | str,
    host: str = "127.0.0.1",
    port: int = 0,
    launcher: Callable[[list[str], dict[str, str]], Any] | None = None,
) -> http.server.ThreadingHTTPServer:
    """Create a localhost `ThreadingHTTPServer` serving the explorer UI and `/api/launch`."""
    payload = build_explorer_payload(dataset, manifold_prefix)
    html_bytes = render_explorer_html(payload, live_server=True).encode("utf-8")
    data_bytes = json.dumps(payload).encode("utf-8")

    valid_cluster_ids = {int(rec.cluster_id) for rec in dataset.trajectories}
    valid_traj_ids = {int(rec.traj_id) for rec in dataset.trajectories}
    launch_fn = launcher or _default_launcher

    def _build_launch_env() -> dict[str, str]:
        env = dict(os.environ)
        sim_dir = str(SIM_ROOT)
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            parts = existing_pp.split(os.pathsep)
            if sim_dir not in parts:
                env["PYTHONPATH"] = f"{sim_dir}{os.pathsep}{existing_pp}"
        else:
            env["PYTHONPATH"] = sim_dir
        return env

    class ExplorerRequestHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            self._send_bytes(
                status,
                "application/json; charset=utf-8",
                json.dumps(obj).encode("utf-8"),
            )

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", html_bytes)
            elif path == "/api/data":
                self._send_bytes(200, "application/json; charset=utf-8", data_bytes)
            else:
                self._send_json(404, {"ok": False, "error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path != "/api/launch":
                self._send_json(404, {"ok": False, "error": f"Unknown route: {path}"})
                return

            raw_len = self.headers.get("Content-Length")
            try:
                content_length = int(raw_len) if raw_len is not None else 0
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length header."})
                return

            if content_length < 0:
                self._send_json(400, {"ok": False, "error": "Negative Content-Length header."})
                return
            if content_length > _MAX_LAUNCH_BODY_BYTES:
                self._send_json(413, {"ok": False, "error": "Request body exceeds 4096-byte limit."})
                return

            raw_body = self.rfile.read(content_length)
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"ok": False, "error": "Malformed JSON body."})
                return

            if not isinstance(body, dict):
                self._send_json(400, {"ok": False, "error": "JSON body must be an object."})
                return

            try:
                cluster_id = _validate_optional_nonneg_int(body.get("cluster_id"), "cluster_id")
                traj_id = _validate_optional_nonneg_int(body.get("traj_id"), "traj_id")
                reverse = _validate_bool(body.get("reverse", False), "reverse")
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if traj_id is not None and traj_id not in valid_traj_ids:
                self._send_json(404, {"ok": False, "error": f"Unknown traj_id: {traj_id}"})
                return
            if cluster_id is not None and cluster_id not in valid_cluster_ids:
                self._send_json(404, {"ok": False, "error": f"Unknown cluster_id: {cluster_id}"})
                return

            argv = build_launch_command(
                manifold_prefix,
                cluster_id=cluster_id,
                traj_id=traj_id,
                reverse=reverse,
            )
            proc = launch_fn(argv, _build_launch_env())
            pid = getattr(proc, "pid", None)
            self._send_json(200, {"ok": True, "pid": pid, "cmd": argv})

    return _ExplorerHTTPServer((host, int(port)), ExplorerRequestHandler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve or export the interactive 3D spoon-in-pan manifold browser explorer.",
    )
    parser.add_argument(
        "--manifold",
        type=Path,
        default=Path("simulation/runs/spoon_manifold"),
        help="Manifold prefix (<prefix>.npz and <prefix>_meta.json).",
    )
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP server port.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Local HTTP server bind host.")
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the browser when starting the server.",
    )
    parser.add_argument(
        "--export-html",
        type=Path,
        default=None,
        help="Export a standalone offline HTML explorer to this path and exit.",
    )
    args = parser.parse_args(argv)

    dataset = load_manifold(args.manifold)

    if args.export_html is not None:
        payload = build_explorer_payload(dataset, args.manifold)
        html = render_explorer_html(payload, live_server=False)
        out_path = Path(args.export_html)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")
        print(f"Exported standalone manifold explorer -> {out_path}")
        return 0

    server = create_explorer_server(
        dataset,
        manifold_prefix=args.manifold,
        host=args.host,
        port=args.port,
    )
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"Serving Spoon-in-Pan Manifold Explorer at {url} (Ctrl-C to stop)")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
