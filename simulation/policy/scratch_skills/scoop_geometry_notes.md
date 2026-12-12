# Physical Robot & Workspace Facts (Model-Invariant)

- **Scoop orientation**: The serving spoon cup faces `-Y` (`54 mm` wide, `~35 mm` cup overhang past `spoon_tip` in `-Y`, `185 mm` handle extending in `+Y`). Positive `drag_len` in `execute_scoop_stroke` moves toward `-Y`.
- **Expressive trajectories**: You can use `execute_waypoints` with your own sequence of `{"x", "y", "z", "pitch", "roll", "duration_s"}` waypoints (1–12 waypoints, SI world frame; axial `roll` rolls the spoon cleanly over the bowl without IK singularities) or `execute_scoop_stroke` / `execute_shake_retry`.
- **Joint & obstacle geometry**: Pan floor is at `pan_pose_m[2]`, pan rim at `z ≈ 0.160 m`, bowl rim at `z ≈ 0.170 m`. Avoid `pitch ≈ 0.0` while hovering high over the pan (collinear `Wrist_Pitch ≈ 0` singularity — use `pitch ≈ -0.25` to `-0.45` over the pan), and use `pitch ≈ 0.0` with axial `roll ≈ 1.8–2.2 rad` over the bowl to keep `Gantry_Y` clear of `+0.320 m`.
- **Read targets from `BeliefState`**: Always adapt to `target_mass_g ± tolerance_g`, `bowl_mass_g`, `abort_cause`, and `peak_xy_m` / `peak_height_m`.
