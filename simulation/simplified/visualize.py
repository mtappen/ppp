"""Visual inspection & interactive 3D viewer for the Tier A differential-wrist scene.

Usage (from repo root):
  # Render 4-panel labeled component inspection sheet (headless)
  PYTHONPATH=simulation simulation/.venv/bin/python -m simplified.visualize

  # Launch native interactive 3D MuJoCo viewer on macOS (orbit, zoom, toggle J/T/E/C overlays)
  PYTHONPATH=simulation simulation/.venv/bin/mjpython -m simplified.visualize --viewer
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simplified.scene import TierAConfig, TierAEnv


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_component_sheet(
    env: TierAEnv,
    out_path: Path,
    panel_w: int = 640,
    panel_h: int = 480,
) -> Path:
    """Render a 2x2 multi-angle labeled inspection sheet of all Tier A components."""
    cameras = [
        ("cam_iso", "1. Overview (Isometric) — Full Workspace & Settled Food"),
        ("cam_side", "2. Side Profile (+X → -X) — Arm Twist, Pitch/Yaw Diff & Claw"),
        ("cam_wrist", "3. Close-Up: Arm Twist (+Z) & 2-DOF Pitch/Yaw Differential"),
        ("cam_spoon", "4. Close-Up: Horizontal (-Y) Smooth Concave Spoon (1.4 mm Rim)"),
    ]

    vopt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(vopt)
    # Keep bean freejoint glyphs hidden so food bed is crisp (wrist axes are shown via physical shafts/hubs)
    vopt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False

    panels: list[tuple[str, Image.Image]] = []
    with mujoco.Renderer(env.model, height=panel_h, width=panel_w) as renderer:
        for cam_name, title in cameras:
            renderer.update_scene(env.data, camera=cam_name, scene_option=vopt)
            rgb = renderer.render()
            panels.append((title, Image.fromarray(rgb)))

    header_h = 46
    panel_title_h = 28
    legend_h = 92
    pad = 10
    total_w = 2 * panel_w + 3 * pad
    total_h = header_h + 2 * (panel_h + panel_title_h) + 3 * pad + legend_h

    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    f_header = _load_font(18)
    f_title = _load_font(14)
    f_legend = _load_font(13)

    t = env.read_telemetry()
    header_txt = (
        f"Tier A Component Inspection  |  Food: {env.cfg.food_preset} ({env.cfg.n_particles} pcs, "
        f"{t['in_pan_g']:.1f}g in pan)  |  ArmTwist={t['arm_twist_deg']:.1f}°  "
        f"Pitch={t['pitch_deg']:.1f}°  Yaw={t['yaw_deg']:.1f}°"
    )
    draw.text((pad, 13), header_txt, fill=(238, 244, 250), font=f_header)

    for idx, (title, img) in enumerate(panels):
        row = idx // 2
        col = idx % 2
        x0 = pad + col * (panel_w + pad)
        y0 = header_h + pad + row * (panel_h + panel_title_h + pad)
        draw.rectangle([x0, y0, x0 + panel_w, y0 + panel_title_h], fill=(32, 38, 48))
        draw.text((x0 + 8, y0 + 6), title, fill=(230, 238, 248), font=f_title)
        canvas.paste(img, (x0, y0 + panel_title_h))

    # Color-coded component legend bar
    leg_y = total_h - legend_h + 6
    draw.rectangle([pad, leg_y, total_w - pad, total_h - pad], fill=(26, 31, 40), outline=(58, 68, 82))
    legend_items = [
        ((26, 224, 242), "arm_target (Mocap + Soft Weld)"),
        ((143, 77, 199), "arm_twist (+Z Above Wrist)"),
        ((46, 107, 209), "wrist_base (UTopPlate + Yoke)"),
        ((240, 122, 31), "wrist_pitch (+X Diff Carrier)"),
        ((51, 189, 87), "wrist_yaw (+Z Diff Output + Claw)"),
        ((235, 41, 41), "6-Axis F/T Sensor (Spoon Neck)"),
        ((232, 237, 244), "Horizontal (-Y) Stainless Spoon"),
        ((184, 191, 201), "GN 1/6 Pan & Ø150 Ceramic Bowl"),
    ]
    cols = 4
    col_w = (total_w - 2 * pad - 24) // cols
    for i, (rgb_swatch, label) in enumerate(legend_items):
        r = i // cols
        c = i % cols
        sx = pad + 14 + c * col_w
        sy = leg_y + 14 + r * 32
        draw.rectangle([sx, sy + 2, sx + 16, sy + 16], fill=rgb_swatch, outline=(220, 225, 230))
        draw.text((sx + 24, sy + 2), label, fill=(225, 232, 240), font=f_legend)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def run_interactive_viewer(env: TierAEnv) -> None:
    """Launch MuJoCo native interactive 3D viewer (run with `mjpython` on macOS)."""
    import mujoco.viewer

    print("Launching MuJoCo 3D viewer (Tip: double-click arm_target + Ctrl-drag to move mocap target).")
    print("Shortcuts: [J] toggle joint axes, [T] tendons, [E] frames, [C] contacts, [F] contact forces.")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.azimuth = 128.0
        viewer.cam.elevation = -24.0
        viewer.cam.distance = 0.62
        viewer.cam.lookat[:] = [0.0, -0.22, 0.11]
        while viewer.is_running():
            t0 = time.perf_counter()
            env.step(4)
            viewer.sync()
            dt = 4 * env.model.opt.timestep - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and visualize Tier A differential-wrist scooping scene.")
    parser.add_argument("--food", type=str, default="cooked_black_beans", help="Food preset from configs/food_presets.yaml")
    parser.add_argument("--n-particles", type=int, default=160, help="Number of food particles")
    parser.add_argument("--pose", choices=("ready", "home"), default="ready", help="Initial wrist pose")
    parser.add_argument("--out", type=Path, default=Path("runs/tier_a_components.png"), help="Output PNG path")
    parser.add_argument("--save-xml", type=Path, default=Path("runs/tier_a_scene.xml"), help="Save generated MJCF XML")
    parser.add_argument("--viewer", action="store_true", help="Launch interactive 3D viewer (use mjpython on macOS)")
    args = parser.parse_args()

    if args.pose == "home":
        cfg = TierAConfig(
            food_preset=args.food,
            n_particles=args.n_particles,
            init_wrist_pos=(0.0, -0.140, 0.220),
            init_arm_twist_rad=0.0,
            init_pitch_rad=0.0,
            init_yaw_rad=0.0,
        )
    else:
        cfg = TierAConfig(
            food_preset=args.food,
            n_particles=args.n_particles,
            init_wrist_pos=(0.0, -0.140, 0.215),
            init_arm_twist_rad=0.0,
            init_pitch_rad=math.radians(10.0),
            init_yaw_rad=0.0,
        )

    env = TierAEnv(cfg)
    if args.save_xml:
        env.save_xml(args.save_xml)
        print(f"Saved MJCF XML -> {args.save_xml}")

    telem = env.read_telemetry()
    print(
        f"Scene ready | food={cfg.food_preset} ({telem['in_pan_g']:.1f}g in pan, {telem['spilled_g']:.1f}g spill) | "
        f"arm_twist={telem['arm_twist_deg']:.1f}deg pitch={telem['pitch_deg']:.1f}deg yaw={telem['yaw_deg']:.1f}deg | "
        f"wrist_F={telem['wrist_force_mag_n']:.2f}N wrist_T={telem['wrist_torque_mag_nm']:.3f}N*m | "
        f"motor_L={telem['motor_L_nm']:.3f}N*m motor_R={telem['motor_R_nm']:.3f}N*m "
        f"(pitch={telem['diff_pitch_torque_nm']:.3f}, yaw={telem['diff_yaw_torque_nm']:.3f})"
    )

    if args.viewer:
        run_interactive_viewer(env)
    else:
        out = render_component_sheet(env, args.out)
        print(f"Rendered 4-panel component visualization -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
