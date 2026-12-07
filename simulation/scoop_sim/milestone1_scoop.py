#!/usr/bin/env python3
"""Milestone 1: Baseline cooked black bean scoop-and-pour demo + HITL video/contact sheet.

Generates a MuJoCo scene combining the compiled Gantry Scoop Robot with ~360
cooked black bean ellipsoid particles in the quarter hotel pan, executes a
smooth IK-driven scoop-and-pour trajectory into the round bowl, and renders:
  - scoop_preview.mp4 & scoop_preview.gif (side-by-side overhead + side cam with HUD)
  - contact_sheet.png (2x4 keyframe grid)
  - summary.json (portion mass, spillage, cycle time)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from xml.etree import ElementTree as ET

# Ensure headless EGL is set before importing mujoco
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


from scoop_sim.cohesion import CohesiveDEMKernel, FoodPreset, load_food_preset


ACTIVE_JOINT_NAMES = [
    "Gantry_X",
    "Gantry_Y",
    "Shoulder_Pitch",
    "Arm_Twist",
    "Wrist_Pitch",
    "Wrist_Roll",
]


def build_food_scene_xml(
    base_xml: Path,
    out_xml: Path,
    preset: FoodPreset,
    n_particles: int = 360,
    seed: int = 42,
) -> Path:
    """Inject granular food particles (configured from FoodPreset) into a copy of the robot MJCF."""
    tree = ET.parse(base_xml)
    root = tree.getroot()

    # Increase solver arena memory for granular contacts
    size_el = root.find("size")
    if size_el is not None:
        size_el.attrib.clear()
        size_el.set("memory", "256M")
    opt_el = root.find("option")
    if opt_el is not None:
        opt_el.set("timestep", "0.002")
        opt_el.set("iterations", "40")
        opt_el.set("ls_iterations", "10")

    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Partitioned active scoop bed inside Quarter_Hotel_Pan:
    # Raised false-bottom at z=118mm + divider at y=-0.435m so 360 particles form a realistic
    # ~32mm deep bed (z=118..150mm, matching a 3/4-full hotel pan) without extra CPU cost.
    base_frame = worldbody.find("body[@name='Base_Frame']")
    assert base_frame is not None
    ET.SubElement(
        base_frame,
        "geom",
        {
            "name": "pan_active_divider",
            "type": "box",
            "pos": "0.0 -0.435 0.130",
            "size": "0.076 0.002 0.014",
            "rgba": "0.55 0.60 0.66 0.45",
            "contype": "1",
            "conaffinity": "1",
            "group": "0",
        },
    )
    ET.SubElement(
        base_frame,
        "geom",
        {
            "name": "pan_false_bottom",
            "type": "box",
            "pos": "0.0 -0.340 0.108",
            "size": "0.076 0.084 0.010",
            "rgba": "0.48 0.54 0.60 0.90",
            "contype": "1",
            "conaffinity": "1",
            "group": "0",
        },
    )

    rng = np.random.default_rng(seed)
    nx, ny = 9, 8
    xs = np.linspace(-0.062, 0.062, nx)
    ys = np.linspace(-0.412, -0.268, ny)
    sx, sy, sz = preset.semi_axes_m
    lo_c, hi_c = preset.rgba_range
    is_rice = "rice" in preset.name.lower()
    count = 0
    layer = 0
    while count < n_particles:
        z_layer = 0.125 + layer * (2.2 * sz + 0.002)
        for x in xs:
            for y in ys:
                if count >= n_particles:
                    break
                jx = x + rng.uniform(-0.003, 0.003)
                jy = y + rng.uniform(-0.003, 0.003)
                jz = z_layer + rng.uniform(-0.001, 0.001)
                yaw = rng.uniform(0, 2 * math.pi)
                pitch = rng.uniform(-0.4, 0.4)
                shade = rng.uniform(lo_c, hi_c)
                if is_rice:
                    rgba = f"{shade:.3f} {shade * 0.98:.3f} {shade * 0.92:.3f} 1.0"
                else:
                    rgba = f"{shade:.3f} {shade * 0.90:.3f} {shade * 0.95:.3f} 1.0"
                b_el = ET.SubElement(
                    worldbody,
                    "body",
                    {
                        "name": f"bean_{count:03d}",
                        "pos": f"{jx:.5f} {jy:.5f} {jz:.5f}",
                        "euler": f"{pitch:.3f} 0 {yaw:.3f}",
                    },
                )
                ET.SubElement(b_el, "freejoint", {"name": f"bean_j_{count:03d}"})
                ET.SubElement(
                    b_el,
                    "geom",
                    {
                        "name": f"bean_g_{count:03d}",
                        "type": "ellipsoid",
                        "size": f"{sx:.5f} {sy:.5f} {sz:.5f}",
                        "mass": f"{preset.mass_kg:.6f}",
                        "rgba": rgba,
                        "friction": f"{preset.friction_slide:.3f} {preset.friction_roll:.3f} 0.005",
                        "solref": f"{preset.solref_timeconst:.4f} {preset.solref_damping:.2f}",
                        "solimp": "0.85 0.95 0.001",
                        "margin": "0.0",
                        "gap": f"{preset.break_dist_m:.5f}",
                        "condim": "4",
                    },
                )
                count += 1
        layer += 1

    ET.indent(root, space="  ")
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def solve_scoop_ik(
    model: mujoco.MjModel,
    target_pos: np.ndarray,
    target_pitch: float,
    target_roll: float,
    q_init: np.ndarray,
    tip_site_id: int,
    n_iters: int = 80,
) -> np.ndarray:
    """Damped least-squares IK for (x, y, z, spoon_pitch, spoon_roll) over the 6 active DOFs."""
    d_ik = mujoco.MjData(model)
    q = q_init.copy()
    # Joint indices for the 6 active DOFs
    j_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ACTIVE_JOINT_NAMES]
    j_dof = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ACTIVE_JOINT_NAMES]
    j_lo = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in ACTIVE_JOINT_NAMES])
    j_hi = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in ACTIVE_JOINT_NAMES])

    # Keep Arm_Twist near 0 to avoid collinear singularity with Wrist_Roll
    # Nominal spoon points along -Y; pitch around +X tilts nose down when pitch > 0, up when pitch < 0
    # Wait: let's compute orientation error directly using target rotation matrix Rx(target_pitch) @ Ry(target_roll)
    # Note: spoon handle runs along Y, so rolling around spoon axis is rotation around Y!
    # Wait: Wrist_Roll axis is +Z in nominal vertical pose, which swings spoon sideways when vertical,
    # whereas when Wrist_Pitch ~ 0, Wrist_Roll rotates around Z; to dump sideways/forward we can use
    # Shoulder_Pitch + Wrist_Pitch (forward dump) OR Wrist_Roll when Wrist_Pitch is bent!
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(n_iters):
        d_ik.qpos[j_qpos] = q
        mujoco.mj_kinematics(model, d_ik)
        mujoco.mj_comPos(model, d_ik)

        pos = d_ik.site_xpos[tip_site_id]
        pos_err = target_pos - pos

        # Current spoon pitch = Shoulder_Pitch + Wrist_Pitch (since Arm_Twist ~ 0)
        cur_pitch = q[2] + q[4]
        pitch_err = target_pitch - cur_pitch
        twist_err = 0.0 - q[3]
        roll_err = target_roll - q[5]

        if np.linalg.norm(pos_err) < 1e-4 and abs(pitch_err) < 1e-3 and abs(roll_err) < 1e-3:
            break

        mujoco.mj_jacSite(model, d_ik, jacp, jacr, tip_site_id)
        Jp = jacp[:, j_dof]  # (3, 6)

        # Stack position (3) + pitch (1) + twist=0 (1) + roll (1) = 6x6 system
        J = np.zeros((6, 6))
        J[0:3, :] = Jp
        J[3, 2] = 1.0
        J[3, 4] = 1.0
        J[4, 3] = 1.0
        J[5, 5] = 1.0

        err = np.array([pos_err[0], pos_err[1], pos_err[2], 0.35 * pitch_err, 0.5 * twist_err, 0.5 * roll_err])
        # Damped least squares
        lam = 1e-3
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)
        q = np.clip(q + 0.6 * dq, j_lo, j_hi)

    return q


def classify_beans(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bean_body_ids: list[int],
    tip_site_id: int,
    mass_kg: float = 0.0006,
) -> dict[str, float]:
    """Classify each particle by region and return masses in grams."""
    tip_pos = data.site_xpos[tip_site_id]
    tip_mat = data.site_xmat[tip_site_id].reshape(3, 3)

    in_pan = 0
    in_bowl = 0
    on_spoon = 0
    spilled_table = 0
    spilled_floor = 0

    for bid in bean_body_ids:
        p = data.xpos[bid]
        # Local coordinates relative to spoon_tip
        rel = tip_mat.T @ (p - tip_pos)
        # Spoon bowl approx: x in [-0.032, 0.032], y in [-0.048, 0.048], z in [-0.008, 0.038]
        if abs(rel[0]) <= 0.034 and abs(rel[1]) <= 0.050 and -0.008 <= rel[2] <= 0.042:
            on_spoon += 1
            continue
        # Quarter_Hotel_Pan interior: x in [-0.082, 0.082], y in [-0.516, -0.249], z in [0.094, 0.185]
        if -0.082 <= p[0] <= 0.082 and -0.516 <= p[1] <= -0.249 and 0.094 <= p[2] <= 0.185:
            in_pan += 1
        # Table_Bowl cylinder: center (0, -0.115), r <= 0.098, z in [0.094, 0.190]
        elif math.hypot(p[0], p[1] + 0.115) <= 0.098 and 0.094 <= p[2] <= 0.190:
            in_bowl += 1
        elif p[2] >= 0.090:
            spilled_table += 1
        else:
            spilled_floor += 1

    g_per_bean = mass_kg * 1000.0
    return {
        "in_pan_g": round(in_pan * g_per_bean, 1),
        "on_spoon_g": round(on_spoon * g_per_bean, 1),
        "in_bowl_g": round(in_bowl * g_per_bean, 1),
        "spilled_table_g": round(spilled_table * g_per_bean, 1),
        "spilled_floor_g": round(spilled_floor * g_per_bean, 1),
        "total_spilled_g": round((spilled_table + spilled_floor) * g_per_bean, 1),
        "counts": {
            "in_pan": in_pan,
            "on_spoon": on_spoon,
            "in_bowl": in_bowl,
            "spilled_table": spilled_table,
            "spilled_floor": spilled_floor,
        },
    }


def annotate_frame(
    overhead_rgb: np.ndarray,
    side_rgb: np.ndarray,
    phase: str,
    t_sec: float,
    stats: dict,
    subtitle: str = "",
) -> np.ndarray:
    """Compose side-by-side overhead + side view with a crisp HUD header bar."""
    h, w, _ = overhead_rgb.shape
    hud_h = 48
    canvas = Image.new("RGB", (w * 2, h + hud_h), (20, 26, 36))
    canvas.paste(Image.fromarray(overhead_rgb), (0, hud_h))
    canvas.paste(Image.fromarray(side_rgb), (w, hud_h))

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 15)
    except Exception:
        font = ImageFont.load_default()

    hud_text = (
        f"Phase: {phase:<10s} | t={t_sec:4.2f}s | "
        f"Spoon: {stats['on_spoon_g']:4.1f}g | Bowl: {stats['in_bowl_g']:4.1f}g | "
        f"Spill: {stats['total_spilled_g']:4.1f}g"
    )
    if subtitle:
        hud_text += f" | {subtitle}"
    draw.text((12, 14), hud_text, fill=(240, 245, 250), font=font)
    draw.text((10, hud_h + 8), "OVERHEAD_CAM", fill=(255, 255, 180), font=font)
    draw.text((w + 10, hud_h + 8), "SIDE_CAM", fill=(255, 255, 180), font=font)
    return np.asarray(canvas)


def run_milestone1(
    out_dir: Path,
    n_beans: int = 360,
    seed: int = 42,
    food_preset: str = "cooked_black_beans",
    overrides: dict[str, float] | None = None,
    fps: int = 24,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = load_food_preset(food_preset, overrides=overrides)
    base_xml = Path("assets/gantry_scoop.xml")
    scene_xml = Path("assets/gantry_scoop_beans.xml")
    build_food_scene_xml(base_xml, scene_xml, preset=preset, n_particles=n_beans, seed=seed)

    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    cohesion = CohesiveDEMKernel(model, preset)

    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip")
    j_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ACTIVE_JOINT_NAMES]
    bean_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bean_{i:03d}") for i in range(n_beans)]

    # Verified kinematic joint waypoints with Arm_Twist=180 deg + stronger curl-up (+16 deg)
    # during lift and transit so clumped beans stay securely in the spoon bowl!
    joint_waypoints_deg = [
        ("approach",   0.40, [0.0, -0.37, -36.0, 180.0, -36.0, 0.0]),
        ("entry",      0.65, [0.0, -0.37, -24.0, 180.0,  -6.0, 0.0]),
        ("scoop_drag", 0.90, [0.0, -0.30, -20.0, 180.0, -12.0, 0.0]),
        ("curl_up",    0.60, [0.0, -0.30, -24.0, 180.0, -38.0, 0.0]),
        ("lift",       0.65, [0.0, -0.34, -38.0, 180.0, -54.0, 0.0]),
        ("transit",    0.85, [0.0, -0.06, -38.0, 180.0, -54.0, 0.0]),
        ("pour",       0.65, [0.0,  0.04, -46.0, 180.0,  10.0, 0.0]),
        ("shake",      0.35, [0.0,  0.04, -46.0, 180.0,  -8.0, 0.0]),
        ("post_drop",  0.55, [0.0, -0.06, -38.0, 180.0, -40.0, 0.0]),
    ]

    q_waypoints: list[tuple[str, float, np.ndarray]] = []
    for name, dur, vals in joint_waypoints_deg:
        q_rad = np.array([
            vals[0],
            vals[1],
            math.radians(vals[2]),
            math.radians(vals[3]),
            math.radians(vals[4]),
            math.radians(vals[5]),
        ])
        q_waypoints.append((name, dur, q_rad))

    # Start robot at 'approach' pose while particles settle for 0.65s
    q_start = q_waypoints[0][2]
    data.qpos[j_qpos] = q_start
    data.ctrl[:] = q_start
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    for _ in range(int(0.65 / dt)):
        cohesion.apply(data)
        data.ctrl[:] = q_start
        mujoco.mj_step(model, data)

    # Render & execute trajectory
    steps_per_frame = max(1, int(round(1.0 / (fps * dt))))
    frames: list[np.ndarray] = []
    keyframes: dict[str, np.ndarray] = {}
    subtitle = f"{preset.name} (JKR={preset.cohesion_jkr:.2f})"

    with mujoco.Renderer(model, height=368, width=480) as renderer:
        stats0 = classify_beans(model, data, bean_ids, tip_id, mass_kg=preset.mass_kg)
        renderer.update_scene(data, camera="overhead_cam")
        ov0 = renderer.render()
        renderer.update_scene(data, camera="side_cam")
        sd0 = renderer.render()
        f0 = annotate_frame(ov0, sd0, "settled", 0.0, stats0, subtitle=subtitle)
        keyframes["settled"] = f0
        frames.append(f0)

        t_sim = 0.0
        q_prev = q_start.copy()
        peak_spoon_g = 0.0
        peak_bonds = 0

        for phase_name, dur, q_target in q_waypoints:
            n_steps = int(round(dur / dt))
            for step in range(n_steps):
                n_bonds = cohesion.apply(data)
                if n_bonds > peak_bonds:
                    peak_bonds = n_bonds
                alpha = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / n_steps))
                q_cmd = (1.0 - alpha) * q_prev + alpha * q_target
                data.ctrl[:] = q_cmd
                mujoco.mj_step(model, data)
                t_sim += dt

                if (step + 1) % steps_per_frame == 0 or step == n_steps - 1:
                    stats = classify_beans(model, data, bean_ids, tip_id, mass_kg=preset.mass_kg)
                    peak_spoon_g = max(peak_spoon_g, stats["on_spoon_g"])
                    renderer.update_scene(data, camera="overhead_cam")
                    ov = renderer.render()
                    renderer.update_scene(data, camera="side_cam")
                    sd = renderer.render()
                    frame = annotate_frame(ov, sd, phase_name, t_sim, stats, subtitle=subtitle)
                    frames.append(frame)
                    if step == n_steps - 1:
                        keyframes[phase_name] = frame

            q_prev = q_target.copy()

    # Save MP4 & GIF
    mp4_path = out_dir / "scoop_preview.mp4"
    gif_path = out_dir / "scoop_preview.gif"
    imageio.mimsave(mp4_path, frames, fps=fps, codec="libx264", quality=8)
    gif_frames = [np.asarray(Image.fromarray(f).resize((640, 277))) for f in frames[::2]]
    imageio.mimsave(gif_path, gif_frames, fps=max(1, fps // 2), loop=0)

    # Save 2x4 contact sheet
    sheet_order = ["settled", "entry", "scoop_drag", "lift", "transit", "pour", "shake", "post_drop"]
    tiles = [Image.fromarray(keyframes[k]).resize((480, 208)) for k in sheet_order if k in keyframes]
    cols, rows = 2, 4
    sheet = Image.new("RGB", (480 * cols, 208 * rows), (15, 20, 28))
    for idx, tile in enumerate(tiles):
        r_idx, c_idx = divmod(idx, cols)
        sheet.paste(tile, (c_idx * 480, r_idx * 208))
    sheet_path = out_dir / "contact_sheet.png"
    sheet.save(sheet_path)

    final_stats = classify_beans(model, data, bean_ids, tip_id, mass_kg=preset.mass_kg)
    summary = {
        "food_preset": preset.name,
        "physics_params": {
            "cohesion_jkr": preset.cohesion_jkr,
            "spoon_adhesion": preset.spoon_adhesion,
            "break_dist_mm": round(preset.break_dist_m * 1000.0, 2),
            "friction_slide": preset.friction_slide,
            "friction_roll": preset.friction_roll,
            "solref_damping": preset.solref_damping,
            "f_pull_gg_mN": round(preset.pull_off_force_gg() * 1000.0, 2),
            "f_pull_gw_mN": round(preset.pull_off_force_gw() * 1000.0, 2),
        },
        "n_particles": n_beans,
        "particle_mass_g": round(preset.mass_kg * 1000.0, 2),
        "total_food_mass_g": round(n_beans * preset.mass_kg * 1000.0, 1),
        "peak_active_bonds": peak_bonds,
        "peak_spoon_g": round(peak_spoon_g, 1),
        "delivered_bowl_g": final_stats["in_bowl_g"],
        "spilled_table_g": final_stats["spilled_table_g"],
        "spilled_floor_g": final_stats["spilled_floor_g"],
        "total_spilled_g": final_stats["total_spilled_g"],
        "remaining_pan_g": final_stats["in_pan_g"],
        "stuck_on_spoon_g": final_stats["on_spoon_g"],
        "cycle_time_s": round(t_sim, 2),
        "artifacts": {
            "mp4": str(mp4_path),
            "gif": str(gif_path),
            "contact_sheet": str(sheet_path),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gantry Scoop granular simulation")
    parser.add_argument("--out", type=Path, default=Path("runs/milestone1"))
    parser.add_argument("--food", type=str, default="cooked_black_beans")
    parser.add_argument("--n-beans", type=int, default=360)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cohesion", type=float, default=None, help="Override JKR cohesion_jkr (J/m^2)")
    parser.add_argument("--spoon-adhesion", type=float, default=None, help="Override spoon_adhesion (J/m^2)")
    parser.add_argument("--break-dist", type=float, default=None, help="Override break_dist_mm")
    parser.add_argument("--friction", type=float, default=None, help="Override friction_slide")
    parser.add_argument("--roll-friction", type=float, default=None, help="Override friction_roll")
    parser.add_argument("--damping", type=float, default=None, help="Override solref_damping")
    args = parser.parse_args()
    overrides = {
        "cohesion_jkr": args.cohesion,
        "spoon_adhesion": args.spoon_adhesion,
        "break_dist_mm": args.break_dist,
        "friction_slide": args.friction,
        "friction_roll": args.roll_friction,
        "solref_damping": args.damping,
    }
    run_milestone1(args.out, n_beans=args.n_beans, seed=args.seed, food_preset=args.food, overrides=overrides)


if __name__ == "__main__":
    main()
