"""Interactive live parameter tuner for food cohesion & scooping behavior.

Provides two modes:
  1. Web UI (`scoop-sim tune --port 8765`): Zero-dependency browser dashboard with
     sliders for cohesion_jkr, spoon_adhesion, break_dist_mm, friction, damping,
     and food presets — runs a scoop preview and updates the video/contact sheet live.
  2. Native 3D Viewer (`scoop-sim viewer --food cooked_black_beans`): Launches
     MuJoCo's interactive 3D viewer on desktop displays and hot-reloads
     configs/food_presets.yaml whenever you save changes!
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import yaml

from scoop_sim.cohesion import CohesiveDEMKernel, load_food_preset
from scoop_sim.milestone1_scoop import ACTIVE_JOINT_NAMES, build_food_scene_xml, run_milestone1


HTML_PAGE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Gantry Scoop — Live Food Physics Tuner</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
    .grid { display: grid; grid-template-columns: 340px 1fr; gap: 24px; max-width: 1400px; margin: auto; }
    .card { background: #1e293b; border-radius: 12px; padding: 18px; }
    h1 { font-size: 20px; margin: 0 0 12px; }
    label { display: block; font-size: 13px; margin-top: 12px; color: #cbd5e1; }
    input[type=range] { width: 100%; }
    select, button { width: 100%; padding: 9px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 14px; margin-top: 6px; }
    button { background: #2563eb; border: none; font-weight: 600; cursor: pointer; margin-top: 16px; }
    button:disabled { background: #475569; cursor: wait; }
    .val { float: right; font-family: monospace; color: #38bdf8; }
    img, video { width: 100%; border-radius: 8px; background: #020617; margin-top: 10px; }
    pre { background: #020617; padding: 12px; border-radius: 8px; font-size: 12px; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="grid">
    <div class="card">
      <h1>Food Physics Tuner</h1>
      <label>Preset
        <select id="preset" onchange="loadPreset()"></select>
      </label>
      <label>Inter-Particle Clumping (cohesion_jkr, J/m²) <span class="val" id="v_coh"></span>
        <input type="range" id="cohesion_jkr" min="0" max="2.5" step="0.05" oninput="syncVals()" />
      </label>
      <label>Spoon Stickiness (spoon_adhesion, J/m²) <span class="val" id="v_adh"></span>
        <input type="range" id="spoon_adhesion" min="0" max="1.5" step="0.05" oninput="syncVals()" />
      </label>
      <label>Bond Stretch Distance (break_dist_mm) <span class="val" id="v_brk"></span>
        <input type="range" id="break_dist_mm" min="1.0" max="7.0" step="0.25" oninput="syncVals()" />
      </label>
      <label>Sliding Friction (friction_slide) <span class="val" id="v_fric"></span>
        <input type="range" id="friction_slide" min="0.2" max="1.0" step="0.02" oninput="syncVals()" />
      </label>
      <label>Rolling Resistance (friction_roll) <span class="val" id="v_roll"></span>
        <input type="range" id="friction_roll" min="0.01" max="0.40" step="0.01" oninput="syncVals()" />
      </label>
      <label>Softness / Damping (solref_damping) <span class="val" id="v_dmp"></span>
        <input type="range" id="solref_damping" min="0.6" max="2.2" step="0.1" oninput="syncVals()" />
      </label>
      <button id="runBtn" onclick="runSim()">Run Scoop Preview</button>
      <pre id="stats">Click "Run Scoop Preview" to simulate...</pre>
    </div>
    <div class="card">
      <h1>Live Preview (Overhead + Side)</h1>
      <img id="gif" src="/artifact/scoop_preview.gif" alt="Scoop preview GIF" />
      <img id="sheet" src="/artifact/contact_sheet.png" alt="Keyframe contact sheet" />
    </div>
  </div>
<script>
let PRESETS = __PRESETS_JSON__;
const sel = document.getElementById('preset');
for (const k of Object.keys(PRESETS)) {
  const opt = document.createElement('option');
  opt.value = k; opt.textContent = k + ' — ' + PRESETS[k].description;
  sel.appendChild(opt);
}
sel.value = 'cooked_black_beans';
function loadPreset() {
  const p = PRESETS[sel.value];
  for (const id of ['cohesion_jkr','spoon_adhesion','break_dist_mm','friction_slide','friction_roll','solref_damping']) {
    document.getElementById(id).value = p[id];
  }
  syncVals();
}
function syncVals() {
  document.getElementById('v_coh').textContent = document.getElementById('cohesion_jkr').value;
  document.getElementById('v_adh').textContent = document.getElementById('spoon_adhesion').value;
  document.getElementById('v_brk').textContent = document.getElementById('break_dist_mm').value + ' mm';
  document.getElementById('v_fric').textContent = document.getElementById('friction_slide').value;
  document.getElementById('v_roll').textContent = document.getElementById('friction_roll').value;
  document.getElementById('v_dmp').textContent = document.getElementById('solref_damping').value;
}
async function runSim() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true; btn.textContent = 'Simulating... (~30-60s on CPU)';
  const qs = new URLSearchParams({
    food: sel.value,
    cohesion_jkr: document.getElementById('cohesion_jkr').value,
    spoon_adhesion: document.getElementById('spoon_adhesion').value,
    break_dist_mm: document.getElementById('break_dist_mm').value,
    friction_slide: document.getElementById('friction_slide').value,
    friction_roll: document.getElementById('friction_roll').value,
    solref_damping: document.getElementById('solref_damping').value,
  });
  try {
    const res = await fetch('/run?' + qs.toString());
    const data = await res.json();
    document.getElementById('stats').textContent = JSON.stringify(data, null, 2);
    const ts = Date.now();
    document.getElementById('gif').src = '/artifact/scoop_preview.gif?t=' + ts;
    document.getElementById('sheet').src = '/artifact/contact_sheet.png?t=' + ts;
  } finally {
    btn.disabled = false; btn.textContent = 'Run Scoop Preview';
  }
}
loadPreset();
</script>
</body>
</html>
"""


def run_web_tuner(port: int = 8765, out_dir: Path = Path("runs/tuner"), n_beans: int = 240) -> None:
    """Start local web slider UI for interactive food-parameter tuning."""
    out_dir.mkdir(parents=True, exist_ok=True)
    presets = yaml.safe_load(Path("configs/food_presets.yaml").read_text())["presets"]
    html_bytes = HTML_PAGE.replace("__PRESETS_JSON__", json.dumps(presets)).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html_bytes)
            elif parsed.path == "/run":
                q = urllib.parse.parse_qs(parsed.query)
                food = q.get("food", ["cooked_black_beans"])[0]
                overrides = {
                    k: float(q[k][0])
                    for k in ("cohesion_jkr", "spoon_adhesion", "break_dist_mm", "friction_slide", "friction_roll", "solref_damping")
                    if k in q
                }
                summary = run_milestone1(out_dir=out_dir, n_beans=n_beans, food_preset=food, overrides=overrides, fps=18)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(summary).encode("utf-8"))
            elif parsed.path.startswith("/artifact/"):
                fname = Path(parsed.path).name
                fpath = out_dir / fname
                if not fpath.exists():
                    fpath = Path("runs/milestone1") / fname
                if fpath.exists():
                    ctype = "image/gif" if fname.endswith(".gif") else "image/png"
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.end_headers()
                    self.wfile.write(fpath.read_bytes())
                else:
                    self.send_response(404)
                    self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

    print(f"Food Physics Tuner running at http://localhost:{port} (Ctrl+C to stop)")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()


def run_live_viewer(food_preset: str = "cooked_black_beans", n_beans: int = 240, seed: int = 42) -> None:
    """Launch real-time interactive MuJoCo 3D viewer (requires desktop display) with YAML hot-reload."""
    import mujoco
    import mujoco.viewer
    import numpy as np

    cfg_path = Path("configs/food_presets.yaml")
    preset = load_food_preset(food_preset, cfg_path)
    scene_xml = Path("assets/gantry_scoop_beans.xml")
    build_food_scene_xml(Path("assets/gantry_scoop.xml"), scene_xml, preset=preset, n_particles=n_beans, seed=seed)

    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    cohesion = CohesiveDEMKernel(model, preset)
    j_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ACTIVE_JOINT_NAMES]

    q_waypoints = [
        (0.5, np.array([0.0, -0.37, math.radians(-36), math.pi, math.radians(-36), 0.0])),
        (0.7, np.array([0.0, -0.37, math.radians(-24), math.pi, math.radians(-6), 0.0])),
        (0.9, np.array([0.0, -0.30, math.radians(-20), math.pi, math.radians(-12), 0.0])),
        (0.6, np.array([0.0, -0.30, math.radians(-24), math.pi, math.radians(-38), 0.0])),
        (0.7, np.array([0.0, -0.34, math.radians(-38), math.pi, math.radians(-54), 0.0])),
        (0.9, np.array([0.0, -0.06, math.radians(-38), math.pi, math.radians(-54), 0.0])),
        (0.7, np.array([0.0,  0.04, math.radians(-46), math.pi, math.radians(10), 0.0])),
        (0.6, np.array([0.0, -0.06, math.radians(-38), math.pi, math.radians(-40), 0.0])),
    ]
    data.qpos[j_qpos] = q_waypoints[0][1]
    data.ctrl[:] = q_waypoints[0][1]
    mujoco.mj_forward(model, data)

    last_mtime = cfg_path.stat().st_mtime
    dt = model.opt.timestep
    idx, step_in_seg = 0, 0
    q_prev = q_waypoints[0][1].copy()

    print(f"Live MuJoCo Viewer started ({food_preset}). Edit {cfg_path} and save to hot-reload cohesion/friction live!")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()
            # Hot-reload YAML on save
            mtime = cfg_path.stat().st_mtime
            if mtime != last_mtime:
                last_mtime = mtime
                try:
                    new_preset = load_food_preset(food_preset, cfg_path)
                    cohesion.update_preset(new_preset)
                    print(f"Hot-reloaded {food_preset}: JKR={new_preset.cohesion_jkr}, adh={new_preset.spoon_adhesion}, fric={new_preset.friction_slide}")
                except Exception as exc:
                    print(f"Reload failed: {exc}")

            dur, q_target = q_waypoints[idx]
            n_steps = max(1, int(round(dur / dt)))
            alpha = 0.5 * (1.0 - math.cos(math.pi * (step_in_seg + 1) / n_steps))
            data.ctrl[:] = (1.0 - alpha) * q_prev + alpha * q_target
            cohesion.apply(data)
            mujoco.mj_step(model, data)
            step_in_seg += 1
            if step_in_seg >= n_steps:
                q_prev = q_target.copy()
                idx = (idx + 1) % len(q_waypoints)
                step_in_seg = 0

            viewer.sync()
            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)
