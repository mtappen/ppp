# Distilled Scoop Geometry Notes (Wave 1 Skill Prior)

Learned strictly from `BeliefState` feedback in Episode 01 (zero scenario-specific branching):
- **Forward Scoop Direction**: The spoon cup faces `-Y`. Positive `drag_len` moves from `entry_y` to `entry_y - drag_len` (forward into the food).
- **Front-Rim & Floor Clearance Sweet Spot**:
  - Keeping `approach_pitch` around `-0.42` to `-0.45` rad tilts the 185 mm handle up cleanly over the front pan rim (`y = -0.240 m, z = 0.160 m`).
  - Because nose-down pitch lowers the leading cup edge ~22–26 mm below `spoon_tip`, `entry_z = pan_floor_z + 0.030` to `pan_floor_z + 0.034` (`~0.148–0.152 m` when `pan_floor_z = 0.118 m`) skims right through the food bed while avoiding `FORCE_LIMIT` on the pan floor!
  - Keep `entry_x` inset by ~30 mm from pan X walls (`[-0.038, +0.038]`), and start `entry_y` around `-0.315` to `-0.335` with `drag_len` `0.045–0.060` so `entry_y - drag_len >= -0.380` (staying clear of the `-0.435` back divider).
- **Lift & Axial-Roll Pour**:
  - `lift_pitch_rate = 0.70–0.80` curls the cup level/up to carry food smoothly to `drop_x, drop_y, drop_z ≈ 0.215 m`.
  - `pour_angle = 0.85–1.05` rolls `Wrist_Roll` axially over the bowl without hitting IK singularities; add gentle `shake_amp = 0.10, shake_hz = 3.5` if food clings.
- **Adaptation**:
  - If `abort_cause == "FORCE_LIMIT"` with `peak_non_scrape_impulse_ns == 0.0`: floor contact — raise `entry_z` by `+3–5 mm`.
  - If `abort_cause == "FORCE_LIMIT"` with `peak_non_scrape_impulse_ns > 0.0`: rim/wall contact — steepen `approach_pitch` to `-0.44` and move `entry_x`/`entry_y` slightly toward pan center.
  - If `bowl_mass_g < target_mass_g - tolerance_g` and `abort_cause == "NONE"`: take a top-up stroke (scaling `drag_len` and `entry_z` to remaining mass `target_mass_g - bowl_mass_g`).
