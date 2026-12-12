"""Cohesive DEM force kernel using MuJoCo's native margin/gap contact detection.

Implements the EGM-recommended architecture:
  - Geoms are configured with margin = gap = d_break so MuJoCo's C narrowphase
    computes exact particle-particle AND particle-concave-spoon surface gaps `dist`
    and normals in `mjData.contact` without activating repulsive constraints while dist > 0.
  - A 1-bit contact-formation hysteresis latch activates a cohesive bond ONLY upon
    true contact (dist <= 0) and breaks it cleanly when stretched past dist > d_break,
    preventing unphysical magnetic clumping across air gaps.
  - Applies quadratic Bond-number coarse-graining scaling:
        delta_gamma_sim = delta_gamma_real * (R_sim / R_real)^2
    so upscaled pseudo-particles preserve the macroscopic clumping regime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml


@dataclass
class FoodPreset:
    name: str
    description: str
    semi_axes_m: tuple[float, float, float]
    real_radius_m: float
    mass_kg: float
    rgba_range: tuple[float, float]
    cohesion_jkr: float  # J/m^2 (real grain scale)
    spoon_adhesion: float  # J/m^2 (real grain scale)
    break_dist_m: float  # meters
    cohesion_damping: float  # N*s/m
    friction_slide: float
    friction_roll: float
    solref_timeconst: float
    solref_damping: float

    @property
    def sim_equiv_radius_m(self) -> float:
        a, b, c = self.semi_axes_m
        return (a * b * c) ** (1.0 / 3.0)

    @property
    def coarse_grain_scale(self) -> float:
        r_ratio = self.sim_equiv_radius_m / max(self.real_radius_m, 1e-6)
        return r_ratio * r_ratio

    def pull_off_force_gg(self) -> float:
        """JKR inter-particle pull-off force (N) with coarse-graining Bond scaling."""
        dg_sim = self.cohesion_jkr * self.coarse_grain_scale
        r_star = 0.5 * self.sim_equiv_radius_m
        return 1.5 * math.pi * dg_sim * r_star

    def pull_off_force_gw(self) -> float:
        """JKR particle-to-spoon/wall pull-off force (N) with coarse-graining scaling."""
        dg_sim = self.spoon_adhesion * self.coarse_grain_scale
        r_star = self.sim_equiv_radius_m
        return 1.5 * math.pi * dg_sim * r_star


DEFAULT_FOOD_PRESETS_PATH = Path(__file__).resolve().parent.parent / "configs" / "food_presets.yaml"


def load_food_preset(
    preset_name: str,
    config_path: Path = DEFAULT_FOOD_PRESETS_PATH,
    overrides: dict[str, float] | None = None,
    particle_diameter_scale: float = 1.0,
) -> FoodPreset:
    """Load a named food preset from YAML with optional live/CLI overrides.

    Args:
        preset_name: Name of the preset in ``food_presets.yaml``.
        config_path: Path to the presets YAML file (defaults to package-relative config).
        overrides: Optional mapping of raw YAML field overrides.
        particle_diameter_scale: Positive linear scale factor ``s`` applied to
            ``semi_axes_m`` (by ``s``) and ``mass_kg`` (by ``s ** 3``), preserving
            particle density and quadratic Bond-number scaling.
    """
    if not math.isfinite(particle_diameter_scale) or particle_diameter_scale <= 0.0:
        raise ValueError(
            f"particle_diameter_scale must be finite and > 0, got {particle_diameter_scale!r}"
        )

    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["presets"]
    if preset_name not in raw:
        raise KeyError(f"Unknown food preset {preset_name!r}. Available: {list(raw.keys())}")
    cfg = dict(raw[preset_name])
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v

    s = float(particle_diameter_scale)
    axes = cfg["semi_axes_mm"]
    return FoodPreset(
        name=preset_name,
        description=str(cfg.get("description", "")),
        semi_axes_m=(axes[0] * 1e-3 * s, axes[1] * 1e-3 * s, axes[2] * 1e-3 * s),
        real_radius_m=float(cfg["real_radius_mm"]) * 1e-3,
        mass_kg=float(cfg["mass_g"]) * 1e-3 * (s**3),
        rgba_range=(float(cfg["rgba_range"][0]), float(cfg["rgba_range"][1])),
        cohesion_jkr=float(cfg["cohesion_jkr"]),
        spoon_adhesion=float(cfg["spoon_adhesion"]),
        break_dist_m=float(cfg["break_dist_mm"]) * 1e-3,
        cohesion_damping=float(cfg["cohesion_damping"]),
        friction_slide=float(cfg["friction_slide"]),
        friction_roll=float(cfg["friction_roll"]),
        solref_timeconst=float(cfg["solref_timeconst"]),
        solref_damping=float(cfg["solref_damping"]),
    )


class CohesiveDEMKernel:
    """Per-step cohesive DEM callback using MuJoCo margin/gap + 1-bit hysteresis."""

    def __init__(self, model: mujoco.MjModel, preset: FoodPreset) -> None:
        self.model = model
        self.preset = preset

        # Identify particle geom IDs and spoon geom IDs
        self.particle_geom_ids: set[int] = set()
        self.spoon_geom_ids: set[int] = set()
        self.particle_body_ids: list[int] = []

        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("bean_g_") or gname.startswith("food_g_"):
                self.particle_geom_ids.add(gid)
                bid = int(model.geom_bodyid[gid])
                self.particle_body_ids.append(bid)
            elif gname.startswith("spoon_cup_") or gname == "spoon_handle_col":
                self.spoon_geom_ids.add(gid)

        # Map geom_id -> body_id for fast lookup
        self.geom_bodyid = model.geom_bodyid.copy()
        self.active_bonds: set[tuple[int, int]] = set()
        self.update_preset(preset)

    def update_preset(self, preset: FoodPreset) -> None:
        """Hot-update physical parameters (supports live tuning without rebuilding XML)."""
        self.preset = preset
        self.f_pull_gg = preset.pull_off_force_gg()
        self.f_pull_gw = preset.pull_off_force_gw()
        self.d_break = max(preset.break_dist_m, 1e-5)
        self.c_damp = preset.cohesion_damping
        # Force cap for numerical stability (<= 25x single-particle weight)
        mg = preset.mass_kg * 9.81
        self.f_max_gg = min(self.f_pull_gg, 25.0 * mg)
        self.f_max_gw = min(self.f_pull_gw, 25.0 * mg)

        # Update MuJoCo geom margin/gap/friction/solref live on particle geoms.
        # In MuJoCo 4.1, setting margin = 0.0 and gap = d_break generates contact records
        # up to dist = d_break with includemargin = 0.0 (efc = -1, zero repulsion while dist > 0!).
        for gid in self.particle_geom_ids:
            self.model.geom_margin[gid] = 0.0
            self.model.geom_gap[gid] = self.d_break
            self.model.geom_friction[gid, 0] = preset.friction_slide
            self.model.geom_friction[gid, 1] = preset.friction_roll
            self.model.geom_solref[gid, 0] = preset.solref_timeconst
            self.model.geom_solref[gid, 1] = preset.solref_damping
        for gid in self.spoon_geom_ids:
            self.model.geom_margin[gid] = 0.0
            self.model.geom_gap[gid] = self.d_break

    def reset(self) -> None:
        self.active_bonds.clear()

    def get_bond_state(self) -> np.ndarray:
        """Return deterministically sorted (N, 2) int32 array of active (gid1, gid2) bond pairs."""
        if not self.active_bonds:
            return np.empty((0, 2), dtype=np.int32)
        sorted_pairs = sorted(self.active_bonds)
        return np.asarray(sorted_pairs, dtype=np.int32)

    def set_bond_state(self, state: np.ndarray) -> None:
        """Restore active_bonds from a (N, 2) integer array of (gid1, gid2) bond pairs."""
        arr = np.asarray(state)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"bond state must have shape (N, 2), got {arr.shape}")
        if arr.shape[0] == 0:
            self.active_bonds.clear()
            return
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"bond state must have integer dtype, got {arr.dtype}")
        restored: set[tuple[int, int]] = set()
        for row in arr:
            g1 = int(row[0])
            g2 = int(row[1])
            restored.add((g1, g2) if g1 <= g2 else (g2, g1))
        self.active_bonds = restored

    def apply(self, data: mujoco.MjData) -> int:
        """Compute and write cohesive forces into data.xfrc_applied for current substep.

        Returns number of active cohesive bonds (useful for telemetry/debugging).
        """
        # Clear previous particle external forces
        if self.particle_body_ids:
            data.xfrc_applied[self.particle_body_ids, :] = 0.0

        if self.f_max_gg <= 0.0 and self.f_max_gw <= 0.0:
            self.active_bonds.clear()
            return 0

        ncon = data.ncon
        if ncon == 0:
            self.active_bonds.clear()
            return 0

        next_bonds: set[tuple[int, int]] = set()
        p_geoms = self.particle_geom_ids
        s_geoms = self.spoon_geom_ids
        g2b = self.geom_bodyid
        d_break = self.d_break
        c_damp = self.c_damp
        xfrc = data.xfrc_applied
        cvel = data.cvel

        for i in range(ncon):
            con = data.contact[i]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            is_p1 = g1 in p_geoms
            is_p2 = g2 in p_geoms

            if is_p1 and is_p2:
                f_max = self.f_max_gg
                if f_max <= 0.0:
                    continue
                both_particles = True
            elif (is_p1 and g2 in s_geoms) or (is_p2 and g1 in s_geoms):
                f_max = self.f_max_gw
                if f_max <= 0.0:
                    continue
                both_particles = False
            else:
                continue

            pair = (g1, g2) if g1 < g2 else (g2, g1)
            dist = float(con.dist)

            # 1-bit contact-formation hysteresis latch:
            # bond forms only on actual contact (dist <= 0), persists until dist > d_break
            if dist <= 0.0:
                next_bonds.add(pair)
                # While compressed (dist <= 0), still apply light viscous damping + baseline cohesion
                gap_frac = 0.0
            elif dist < d_break and pair in self.active_bonds:
                next_bonds.add(pair)
                gap_frac = dist / d_break
            else:
                continue

            # Contact normal points from geom1 -> geom2 (first 3 elements of con.frame)
            nx = float(con.frame[0])
            ny = float(con.frame[1])
            nz = float(con.frame[2])

            b1 = int(g2b[g1])
            b2 = int(g2b[g2])

            # Relative normal velocity (v2 - v1) . n  (cvel[:, 3:6] is linear velocity)
            vn = (
                (float(cvel[b2, 3]) - float(cvel[b1, 3])) * nx
                + (float(cvel[b2, 4]) - float(cvel[b1, 4])) * ny
                + (float(cvel[b2, 5]) - float(cvel[b1, 5])) * nz
            )

            # Smoothly tapered attractive pull-off force + normal damping
            # Force pulls b1 toward +n and b2 toward -n
            f_mag = f_max * (1.0 - gap_frac) + c_damp * vn
            if f_mag < 0.0:
                f_mag = 0.0
            elif f_mag > f_max * 1.5:
                f_mag = f_max * 1.5

            fx = f_mag * nx
            fy = f_mag * ny
            fz = f_mag * nz

            if both_particles:
                xfrc[b1, 0] += fx
                xfrc[b1, 1] += fy
                xfrc[b1, 2] += fz
                xfrc[b2, 0] -= fx
                xfrc[b2, 1] -= fy
                xfrc[b2, 2] -= fz
            elif is_p1:
                xfrc[b1, 0] += fx
                xfrc[b1, 1] += fy
                xfrc[b1, 2] += fz
            else:
                xfrc[b2, 0] -= fx
                xfrc[b2, 1] -= fy
                xfrc[b2, 2] -= fz

        self.active_bonds = next_bonds
        return len(next_bonds)
