# Pedro One CAD — Agent Quick-Start & File Map (`cad/pedro_one/`)

Detailed printable CAD designs for **Pedro One** (gantry scooping robot arm) live here in **MitCad (`.mitcad`)**, with early high-level motion studies in **SolidCraft (`.json`)**.

> **Read [DESIGN_SPEC.md](DESIGN_SPEC.md) before modifying or reviewing any design.** It is the source of truth for coordinate conventions, joint limits, named `Joint Origin` interface contracts, material/appearance color coding, and intentional engineering decisions.

---

## Directory Structure

```text
cad/pedro_one/
├── GEMINI.md                              # This file — quick directory map for agents
├── DESIGN_SPEC.md                         # Engineering spec, mount frames, limits, checklist
├── README.md                              # High-level overview & CAD tool choice notes
├── designs/                               # Primary printable CAD designs & linked assemblies (MitCad)
│   ├── Gantry_Shoulder.mitcad             # 2020 Y-rails, Y-carriage, 9:1 dual-NEMA17 pitch drive, 4:1 spur twist drive, 30 mm arm tube
│   ├── Differential_Motor_Placement.mitcad# 2-DOF bevel differential wrist (Pitch_YZ, Twist_Z), dual pancake NEMA 17 + SERVO42C
│   ├── Gantry_Arm_Assembly.mitcad         # Top-level linked assembly: Gantry_Shoulder + Arm_Wrist_Adapter + Differential_Motor_Placement
│   ├── Shoulder_Bench_Mount.mitcad        # Bench-test adapter bolting Bull_Gear_Mount to goBilda U-channels (flat upside-down testing)
│   ├── Shoulder_Bench_Assembly.mitcad     # Linked assembly mating Gantry_Shoulder to Shoulder_Bench_Mount
│   ├── Desktop_Gantry_Shoulder.mitcad     # Desktop-adapted shoulder (unchanged pitch/twist/carriage parts, arm_wrist_z=280 mm, rail_len=450 mm)
│   └── Desktop_Test_Rig.mitcad            # 528×450 mm 2020 V-slot X+Y desktop test rig linking Desktop_Gantry_Shoulder + Differential_Motor_Placement + GN 1/6 hotel pan + bowl
├── tests/                                 # Fit checks, jigs, and standalone mechanism experiments (MitCad)
│   ├── Shoulder_Mesh_Test_Jig.mitcad      # Single-side, 1-motor pitch mesh & bearing fit test rig (reuses unchanged Gantry_Shoulder parts + 2 tiny adapters)
│   ├── Dovetail_Bracket_Test.mitcad       # Standalone dovetail joint tolerance coupon
│   ├── Shoulder_Planetary_Twist.mitcad    # Earlier planetary twist exploration (superseded by 4:1 spur in Gantry_Shoulder)
│   └── stl/                               # Local exported print meshes (GITIGNORED — regenerate from .mitcad, never commit)
├── studies/                               # High-level kinematic/motion studies (SolidCraft + early MitCad)
│   ├── README.md                          # Notes on SolidCraft motion studies
│   ├── Gantry_Scoop_Motion_Study.json     # Reference SolidCraft Scoop_and_Dump trajectory + pan/bowl scene
│   ├── Gantry_Scoop_Two_Rail.json         # Early two-rail gantry kinematic study (SolidCraft)
│   └── Gantry_Scoop_Friction_Gantry.mitcad# Early friction-drive gantry concept (MitCad)
└── tmp/                                   # Local scratch workspace (not for committed designs)
```

---

## Key Relationships & Conventions

- **Linked Assemblies:**
  - `designs/Gantry_Arm_Assembly.mitcad` links `Gantry_Shoulder.mitcad` and `Differential_Motor_Placement.mitcad` via named `Joint Origin` mount frames (`Tube_Bottom_Mount`, `Adapter_Tube_Seat`, `Adapter_Wrist_Mount`, `Wrist_Top_Mount`, `Wrist_Output_Mount`).
  - `designs/Shoulder_Bench_Assembly.mitcad` links `Gantry_Shoulder.mitcad` and `Shoulder_Bench_Mount.mitcad`.
  - `designs/Desktop_Test_Rig.mitcad` links `Desktop_Gantry_Shoulder.mitcad` (via `Rails_Front_Mount` and `Tube_Bottom_Mount`) and `Differential_Motor_Placement.mitcad` (via `Wrist_Top_Mount`).
  - After saving a linked subassembly, refresh its parent assembly via `mitcad-cli` (see `DESIGN_SPEC.md` §5).
- **Single-Side Print Test Strategy (`tests/Shoulder_Mesh_Test_Jig.mitcad`):**
  - Uses unchanged production parts from `designs/Gantry_Shoulder.mitcad` (`Side_Plate_R`, `Motor_Pinion_R`, `Layshaft_Main`, `Bull_Gear_Mount`, `Dead_Axle_Pivot`, `Dead_Axle_Layshaft`, `Pivot_Axle_Spacer`, `Layshaft_Bearing_Shim`) plus two tiny test-only adapters (`Left_Axle_Keeper_Plate`, `Layshaft_Left_Bearing_Adapter`) so validated parts go straight into the final build without reprinting.
- **Key Pitch-Drive Hardware & Tolerances (matched verbatim across `Gantry_Shoulder` and `Shoulder_Mesh_Test_Jig`):**
  - **Bearings:** `4× 6001-2RS` (`12 mm ID × 28 mm OD × 8 mm W`), printed seats `Ø28.2 mm` (`fit_bearing = 0.20 mm`).
  - **Dead axles:** `Ø12.0 mm` circumscribed rounded-hex (`axle_hex_af = 10.8 mm`) with matching rounded-hex plate bores (`fit_axle = 0.15 mm`), printing flat horizontally support-free.
  - **Gears:** Stage-1 & Stage-2 `m = 2.0 mm`, `18T → 54T`, `cd = 72.0 mm`, `backlash = 0.20 mm`.
- **Git Hygiene:**
  - **Only commit `.mitcad` CAD sources and docs** — never commit exported print meshes or slicer files (`*.stl`, `*.3mf`, `*.gcode`, `*.bgcode` are ignored in root `.gitignore`). Export local STLs into `tests/stl/` when slicing.
  - Work on your user branch (never directly on `main` unless explicitly asked to merge).
