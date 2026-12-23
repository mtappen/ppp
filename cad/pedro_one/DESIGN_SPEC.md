# Pedro One — Gantry Arm CAD Design Spec

Shared engineering specification, mechanical interface contracts, and agent workflow rules for the Pedro One gantry scooping arm (`cad/pedro_one/`). Both **builder** and **reviewer** agents should read this file before modifying or auditing any `.mitcad` design here.

---

## 1. File Map

| File | Role | Preset | Bodies | Mass |
|---|---|---|---|---|
| `designs/Gantry_Shoulder.mitcad` | 2020 Y-rails, Y-carriage, 9:1 dual-NEMA17 pitch drive, 4:1 compact spur twist drive, 30 mm aluminum arm tube | Hybrid | 65 | 4.55 kg |
| `designs/Differential_Motor_Placement.mitcad` | 2-DOF bevel differential wrist (`Pitch_YZ`, `Twist_Z`), dual pancake NEMA 17 + SERVO42C | Hybrid | 34 | 0.66 kg |
| `designs/Gantry_Arm_Assembly.mitcad` | Top-level linked assembly mating shoulder + `Arm_Wrist_Adapter` + differential wrist | Assembly | 100 | 5.26 kg |
| `designs/Desktop_Gantry_Shoulder.mitcad` | Desktop-adapted shoulder (`arm_wrist_z = 280 mm`, `rail_len = 450 mm`, `Y_Carriage_Slide = -90..0 mm`; all printed pitch/twist/carriage parts unchanged) | Hybrid | 69 | 4.65 kg |
| `designs/Desktop_Test_Rig.mitcad` | 528 × 450 mm 2020 V-slot X+Y desktop scooping test rig (`±130 mm` X-bridge, GN 1/6 hotel pan `176×162×100 mm`, Ø150 bowl, linked desktop shoulder + wrist) | Assembly | 151 | 15.52 kg |
| `studies/Gantry_Scoop_Motion_Study.json` | Reference scooping/dumping motion study (`Scoop_and_Dump`) and table/pan/bowl scene | Reference | — | — |

---

## 2. Coordinate Convention & Active Axes

All coordinates below are in `Gantry_Shoulder` / `Gantry_Arm_Assembly` home pose (`0` on every joint):

- **`+X`**: Right (rotation axis for `Shoulder_Pitch` and wrist `Pitch_YZ`)
- **`+Y`**: Rear (pitch motor counterweight & twist motor side); **`-Y`**: Forward (scooping reach toward hotel pan `Z_rim = 160 mm` and bowl `Z_rim = 170 mm`)
- **`+Z`**: Up (`Gantry_Rails` centered at `Z = +85 mm`, carriage tray bottom `z_carriage_bot = +65 mm`, shoulder pitch pivot at **`Z = 0`**, wrist pitch axis at **`Z = -400.0 mm`**)

| Joint | Design | Type / Axis | Ratio / Drive | CAD Limits | Motion Study (`Scoop_and_Dump`) |
|---|---|---|---|---|---|
| `Y_Carriage_Slide` | `Gantry_Shoulder` | Slider (`Y`) | 2:1 spur + NEMA 17 + SERVO42C | `±85 mm` (on 320 mm rails) | Y translation over pan/bowl |
| `Shoulder_Pitch` | `Gantry_Shoulder` | Revolute (`X`) | 9:1 (3:1 × 3:1 `m=2`), dual NEMA 17 + SERVO42C | **`-45° .. +5°`** | **`-39.4° .. 0°`** |
| `Arm_Twist` | `Gantry_Shoulder` | Revolute (`Z` tube) | 4:1 (`14T→56T`, `m=1.25`, `±0.25` shift), NEMA 17 + SERVO42D CAN | **`±180°`** | **`0° .. +98.9°`** |
| `Pitch_YZ` | `Differential_Motor_Placement` | Revolute (`X`) | 4:1 spur + 1:1 bevel diff, dual 23 mm NEMA 17 + SERVO42C | `±105°` | Wrist pitch |
| `Twist_Z` | `Differential_Motor_Placement` | Revolute (`Z` output) | Differential bevel output | Continuous | Wrist roll/dump |

---

## 3. Mechanical Interface Contracts & Named Mount Frames

Cross-file mating uses **named `Joint Origin` features** (never raw imported face indices or cross-file sketch projections):

| Component / File | Named `Joint Origin` | Local Position & Normal | Interface Geometry |
|---|---|---|---|
| `Gantry_Shoulder.mitcad` → `Arm_Aluminum_Tube` (`C21`) | **`Tube_Bottom_Mount`** | `Z = -323.0 mm`, normal `-Z` | `30.0 mm` OD / `27.0 mm` ID 6061-T6 tube (`263.0 mm` long, `Z = -60..-323`); lower `2× Ø4.2 mm` M4 thru-bolts along `X` at `Z = -302, -314 mm` |
| `Gantry_Arm_Assembly.mitcad` → `Arm_Wrist_Adapter` (`C52`) | **`Adapter_Tube_Seat`** | `Z = -323.0 mm`, normal `+Z` | `Ø30.2 mm × 30 mm` slip-fit bore (`Ø40 mm` OD, `X = ±18.5 mm` bolt flats), `2× Ø4.2 mm` M4 thru-bolts at `Z = -302, -314 mm`, `Ø26.5 mm` center cable bore |
| `Gantry_Arm_Assembly.mitcad` → `Arm_Wrist_Adapter` (`C52`) | **`Adapter_Wrist_Mount`** | `Z = -329.0 mm`, normal `-Z` | `86 × 46 × 8 mm` rounded flange (`R = 6 mm`), `4× Ø4.2 mm` M4 thru holes at **`(±35, ±15) mm`** |
| `Differential_Motor_Placement.mitcad` → `Frame` (`C2`) | **`Wrist_Top_Mount`** | `Z = +71.0 mm` above wrist pivot, normal `+Z` | `UTopPlate` (`119 × 50 × 6 mm`), `4× Ø4.2 mm` M4 holes (`TopMount1..4`) at **`(±35, ±15) mm`**, center `TopVent` slots for tube cable routing |
| `Differential_Motor_Placement.mitcad` → `Output_Rotor` (`C5`) | **`Wrist_Output_Mount`** | `Z = -38.0 mm` below wrist pivot, normal `-Z` | `Output_Base` (`60 × 60 × 6 mm`), `4×` `OutputMount1..4` M4 holes for scoop / end-effector |

### Vertical Arm Stack-Up (`arm_wrist_z = 400.0 mm`)

```
Z =    0.0 mm   Shoulder pitch pivot (Dead_Axle_Pivot)
Z =  -60.0 mm   Arm_Aluminum_Tube top (inside Upper_Retaining_Collar)
Z = -323.0 mm   Tube_Bottom_Mount  <-->  Adapter_Tube_Seat  (6 mm adapter floor)
Z = -329.0 mm   Adapter_Wrist_Mount <--> Wrist_Top_Mount    (UTopPlate top face)
Z = -400.0 mm   Wrist pitch axis (Through_Shaft, Pitch_YZ)
Z = -438.0 mm   Wrist_Output_Mount (Output_Base bottom face)
```

---

## 4. Intentional Engineering Decisions & Known Exceptions

Reviewers should **not** flag these as regressions unless requirements change:

1. **Pitch motors at `Y = +144 mm` (rear of pivot):** Because `Scoop_and_Dump` pitches **negative** (`-39.4°`, arm swinging forward toward `-Y`), the rear pitch motors act as a **`~0.9–1.0 N·m` counterbalance**, reducing peak scooping gravity torque from `~5.2 N·m` down to `~4.2 N·m` (including wrist + 0.5 kg scoop payload).
2. **`+5°` positive pitch limit & `65 mm` mast height (`z_carriage_bot = 65 mm`):** Shortened the `Bull_Gear_Mount` mast by `15 mm` (`80 → 65 mm`, `d12 = z_carriage_bot - 14 mm`) for higher bending stiffness. Constrained by `Layshaft_Main` (`Ø112 mm` 54T gear) approaching `Carriage_Chassis` (`Z = +65 mm`, reaches `62.3 mm` at `+5°`, leaving `2.7 mm` clearance and `9.0 mm` at `0°`), while covering the `-39.4°..0°` scoop trajectory with comfortable homing overshoot margin.
3. **Dual closed-loop pitch servos on one layshaft:** Firmware must synchronize them (e.g., master position / slave torque-current follower or matched open-loop step-dir) so the two SERVO42C units do not fight across gear backlash.
4. **Stage-2 print material:** `Bull_Gear_Mount` and `Layshaft_Main` (`m = 2, 18 mm` face) carry ~80–100 N tangential tooth load. Print in **PETG / PETG-CF / PA-CF** (modeled with `pla` density `1.24 g/cm³`, which matches PETG closely).
5. **Compact printed 4:1 spur twist drive (no belt / no OTS planetary):** Chosen to keep the `Ø27 mm` hollow aluminum tube bore clear for wrist wiring, avoid belt tensioning, and save ~$40 vs. an OTS NEMA 17 planetary. Uses `m = 1.25 mm`, `14T/56T` with **`±0.25` profile shift** (`undercut: false`, `cd = 43.75 mm`, `±1.2 mm` slotted motor mount for backlash tuning).
6. **Known benign interference pairs in `Gantry_Shoulder.mitcad`:**
   - `Mount_Screws_M4` vs. 3.5 mm self-tapping pilot holes (`30–54 mm³`, intentional thread engagement).
   - Stationary dummy NEMA 17 D-flat shafts vs. rotating pinion D-flat inserts (`4.7–8.2 mm³` when driven).
   - Pre-existing solid-cylinder carriage placeholders (`Bearing_6001_*`, `ORing_*`, `VWheel_*`).

---

## 5. Agent Modeling & Review Checklist

- **Joint origins on moving subassemblies:** Anchor every revolute/slider joint inside a moving subassembly directly to geometry (or a `Joint Origin`) on its moving parent component—never to the root/parent origin with `frame_override`.
- **Assembly mating:** Mate linked subassemblies using the named `Joint Origin` mount frames in Section 3 (note: MitCad places imported `mount:*` frames on the linked component's root occurrence `O1`/`O41`, which is ideal for grounded bases like `Wrist_To_Adapter` (`O41` `mount:Wrist_Top_Mount` ↔ `O52` `Adapter_Wrist_Mount`); for mating to a *moving* nested occurrence like `Arm_Aluminum_Tube:1` (`O1/O25/O38/O21`), use a rigid `as_built_joint` on that nested occurrence path so it follows internal motion).
- **Sketch & parameter hygiene:** Keep all new sketches fully constrained (`dof = 0`), hide construction planes and joint origins before saving, and drive dimensions with named parameters.
- **Materials & visual color coding:** Assign physical materials to every body (`without_material: 0` in `center_of_mass`) using the shared palette:
  - Aluminum extrusion/tube: `aluminum_anodized` | Carriage chassis: `filament_grey` | Structural yokes/frames: `filament_blue`
  - Stationary bull/carrier parts: `filament_purple` | Twist housing & tube adapter: `filament_orange` | Output rotors/hubs: `filament_green`
  - Intermediate gears: `filament_red` | Motor pinions & carriage drive gears: `filament_yellow`
  - NEMA 17 bodies: `cast_iron` | SERVO42C/D & M4 fasteners: `paint_black` | Bearings: `chrome` | Steel shafts/axles: `steel_polished`
- **Verification before saving:** Test coupled joint extremes (`drive_joint` + `interference` + visual `model_render`), then reset all driven joints to `null` (free at `0`) before saving.
- **Updating linked subassemblies:** After saving a linked subassembly, refresh `Gantry_Arm_Assembly.mitcad` via `/Applications/MitCad.app/Contents/MacOS/mitcad-cli run <update_links.json> --open ... --save ...` and reload in MitCad (`document_open`).
