# Literature-Grounded Granular & DEM Simulation Parameters for Cooked Rice and Cooked Black Beans

---

## 1. Cooked Rice (White / Jasmine / Short- & Long-Grain)

### 1.1 Physical & Granular Properties

| Parameter | Long-Grain / Jasmine (Cooked) | Short / Medium-Grain (Cooked) | Units | Status (Literature vs. Calibrate) |
| :--- | :---: | :---: | :---: | :--- |
| **Grain Length ($L$)** | 9.0 – 10.5 | 7.0 – 7.8 | mm | Well-established (swells ~20–50% linearly from raw) |
| **Grain Width ($W$)** | 2.8 – 3.2 | 3.5 – 4.0 | mm | Well-established |
| **Grain Thickness ($T$)** | 2.2 – 3.0 | 2.5 – 3.0 | mm | Well-established |
| **Equiv. Sphere Radius ($R_{\text{eq}}$)** | 2.1 – 2.4 | 2.1 – 2.5 | mm | Derived from ellipsoid volume |
| **Single-Grain Mass ($m$)** | 55 – 65 | 45 – 60 | mg | Well-established (raw: 20–27 mg; 60–75% w.b. moisture) |
| **Particle (True) Density ($\rho_p$)** | 1,050 – 1,180 | 1,050 – 1,180 | kg/m³ | Well-established (hydrated starch gel; raw: 1,100–1,400) |
| **Bulk Density ($\rho_b$)** | 550 – 680 *(USDA: 668)* | 620 – 750 | kg/m³ | USDA 1 cup = 158 g / 236.6 mL = 668 kg/m³; fluffed vs. settled varies ±15% — **measure on pan** |
| **Packing Fraction ($\phi = \rho_b/\rho_p$)** | 0.50 – 0.62 | 0.55 – 0.65 | — | Derived |
| **Young's Modulus ($E$)** | 0.06 – 0.7 (up to 1.5–5.7*) | 0.05 – 0.5 | MPa | Literature single-grain compression (*varies with Hertz vs. Hooke fit & water ratio); DEM often uses 0.1–5 MPa |
| **Poisson's Ratio ($\nu$)** | 0.30 – 0.45 | 0.35 – 0.45 | — | Literature (soft biological/gelatinized tissue) |
| **Restitution ($e$)** | 0.05 – 0.20 | 0.05 – 0.15 | — | Strongly inelastic/viscoelastic (raw: 0.4–0.7) |
| **Static Friction, Grain–Grain ($\mu_{s,gg}$)** | 0.50 – 0.80 | 0.60 – 0.90 | — | **Must calibrate** (raw dry rice: 0.35–0.50) |
| **Static Friction, Grain–Stainless Steel ($\mu_{s,gw}$)** | 0.55 – 0.80+ | 0.65 – 0.95+ | — | **Must calibrate** (raw dry rice on SS: 0.35–0.42; wet rice smears/adheres) |
| **Rolling Friction ($\mu_r$)** | 0.10 – 0.30 | 0.15 – 0.40 | — | **Must calibrate** (higher if approximating elongated grain as a single sphere) |
| **Angle of Repose (AoR)** | 45 – 60 | 55 – 75+ (clumping) | deg | **Must calibrate** (raw dry rice: 25°–36°; sticky rice forms irregular cliffs/clumps) |

### 1.2 Cohesion, Stickiness & Stainless Steel Adhesion
* **Physical Mechanism (Li et al., 2016/2017):** Stickiness is controlled primarily by **leached short-chain amylopectin** ($DP \le 36$) and surface moisture forming capillary liquid bridges and starch-gel interfacial bonds. Lower-amylose varieties (short-grain/sticky, jasmine) leach more short-chain amylopectin and have dramatically higher stickiness than high-amylose long-grain varieties.
* **Temperature & Cooling Effects:** Stickiness is strongly time- and temperature-dependent. Freshly steamed hot rice has lower bulk shear stiffness and high surface moisture condensation; as it cools in a hotel pan (15–30+ min), **short-term starch retrogradation** and surface drying stiffen the outer gel layer, increasing firmness and changing tackiness (eventually cementing grains into dry clumps or onto stainless steel). **Standardize pan temperature and hold time** during both calibration and robot trials.
* **JKR Surface Energy ($\Delta\gamma$) & Bond Number Scaling:**
  * In JKR theory (EDEM convention where $\Delta\gamma$ is work of adhesion, $\Delta\gamma = \gamma_1 + \gamma_2 - \gamma_{12}$), the tensile pull-off force is:
    $$F_{\text{pull}} = \frac{3}{2}\pi \Delta\gamma R^*$$
    *(Note: some codes define $\gamma$ as single-surface energy so $F_{\text{pull}} = 3\pi\gamma R^*$; verify your solver's factor of 2!)*
  * Dimensionless **Bond number**: $Bo = F_{\text{pull}} / (mg)$.
  * For a real cooked rice grain ($m \approx 60\text{ mg} \Rightarrow mg \approx 0.59\text{ mN}$, $R_{\text{eq}} \approx 2.3\text{ mm}$, $R^*_{gg} = R/2 \approx 1.15\text{ mm}$, $R^*_{gw} = R \approx 2.3\text{ mm}$):
    * **Lightly cohesive / fluffy long-grain ($Bo \approx 0.5\text{–}2$):** $\Delta\gamma_{gg} \approx \mathbf{0.05\text{–}0.22\text{ J/m}^2}$.
    * **Moderately sticky jasmine / white rice ($Bo \approx 2\text{–}8$):** $\Delta\gamma_{gg} \approx \mathbf{0.22\text{–}0.90\text{ J/m}^2}$.
    * **Very sticky short-grain / sushi rice ($Bo \approx 8\text{–}20$):** $\Delta\gamma_{gg} \approx \mathbf{0.90\text{–}2.2\text{ J/m}^2}$.
  * **Stainless steel spoon adhesion ($\Delta\gamma_{gw}$):** Polar hydrophilic starch forms H-bonds with the $\text{Cr}_2\text{O}_3$ passivation layer on stainless steel; typical wet-rice adhesive stress in texture-analyzer pull-off tests is in the **low kPa** range (rising to hundreds of kPa if dried). Because $R^*_{gw} = 2 R^*_{gg}$, even $\Delta\gamma_{gw} \approx 0.5\text{–}1.0 \times \Delta\gamma_{gg}$ produces strong clinging to dry stainless steel (significantly reduced if the spoon is pre-wetted with water).
  * **Critical Coarse-Graining Scaling Law:** If your MuJoCo + Cohesive DEM simulator uses **upscaled pseudo-particles** of radius $R_{\text{sim}} > R_{\text{real}}$ (e.g., $R_{\text{sim}} = 5\text{ mm}$ instead of $2.3\text{ mm}$) to keep particle count tractable, preserving the macro-scale Bond number ($Bo \propto \Delta\gamma / R^2$) requires scaling surface energy quadratically:
    $$\Delta\gamma_{\text{sim}} = \Delta\gamma_{\text{real}} \left(\frac{R_{\text{sim}}}{R_{\text{real}}}\right)^2$$

### 1.3 How Robotics & Food Engineering Papers Simulate Cooked Rice
* **Pure DEM literature (EDEM / LIGGGHTS / YADE):** Explicit DEM studies of *cooked* rice are virtually nonexistent; DEM rice papers focus almost exclusively on dry/paddy rice (10–20% moisture). When food engineers simulate wet/sticky granular media in EDEM, they use **Hertz-Mindlin + JKR** calibrated via **Plackett-Burman screening + Box-Behnken RSM** against cylinder-lift AoR tests.
* **Robotics scooping literature:**
  * **MPM / Taichi / Genesis:** Preferred for continuum-like sticky deformation, clumping, and tearing of cooked rice (e.g., MLS-MPM in Taichi/Genesis).
  * **MuJoCo / MJX / Isaac Lab / OmniGibson:** Favored for RL policy training and stable contact-rich scooping (e.g., *SCOOP'D*, arXiv:2510.11566; *GRITS*, arXiv:2604.xxxxx; *Matl et al.* real-to-sim DEM pouring; *Schenck & Fox* / *Learning Robotic Manipulation of Granular Media*, arXiv:1709.02833; *Interactive Perception of Granular Materials via Robotic Scooping*, arXiv:2411.xxxxx). Because rigid-body engines lack native starch-gel physics, they model cohesive foods via **cohesive DEM (JKR / liquid-bridge forces)**, tuned friction/rolling resistance, and **domain randomization** over friction, mass, and cohesion.

---

## 2. Cooked Black Beans (Canned/Drained or Boiled *Phaseolus vulgaris*)

### 2.1 Physical & Granular Properties

| Parameter | Dry Black Beans (Ref.) | Cooked / Canned Drained Black Beans | Units | Status (Literature vs. Calibrate) |
| :--- | :---: | :---: | :---: | :--- |
| **Bean Length ($L$)** | 9.0 – 10.5 | 9.5 – 12.5 | mm | Well-established (swells ~15–30% linearly; 2.5–3.0× vol.) |
| **Bean Width ($W$)** | 6.0 – 6.7 | 6.0 – 8.0 | mm | Well-established |
| **Bean Thickness ($T$)** | 4.5 – 5.0 | 4.5 – 6.0 | mm | Well-established |
| **Equiv. Sphere Radius ($R_{\text{eq}}$)** | 3.2 – 3.5 | 3.8 – 4.4 | mm | Derived (sphericity ~0.85–0.92; ellipsoid or 2-sphere clump works well) |
| **Single-Bean Mass ($m$)** | 0.20 – 0.25 | 0.45 – 0.65 | g | Well-established (100-seed dry wt = 19–24 g; hydration factor 2.0–2.6×) |
| **Particle (True) Density ($\rho_p$)** | 1,250 – 1,450 | 1,100 – 1,200 | kg/m³ | Well-established (approaches hydrated tissue density) |
| **Bulk Density ($\rho_b$)** | 750 – 850 | 650 – 750 *(USDA: 727)* | kg/m³ | USDA 1 cup cooked = 172 g / 236.6 mL = 727 kg/m³ — **measure drained sample** |
| **Young's Modulus ($E$)** | 90 – 250+ | 0.05 – 2.0 *(DEM: 1–10)* | MPa | Sparse for single cooked bean (literature uses puncture force ~150 gf ≈ 1.47 N); DEM typically uses 1–10 MPa for stability |
| **Poisson's Ratio ($\nu$)** | 0.25 – 0.35 | 0.35 – 0.45 | — | Literature (soft hydrated biological tissue) |
| **Restitution ($e$)** | 0.20 – 0.40 | 0.08 – 0.20 | — | Strongly damped/inelastic when cooked |
| **Static Friction, Bean–Bean ($\mu_{s,bb}$)** | 0.20 – 0.45 | 0.30 – 0.55 | — | **Must calibrate** (depends heavily on rinsing vs. aquafaba coating) |
| **Static Friction, Bean–Stainless Steel ($\mu_{s,bw}$)** | 0.25 – 0.45 | 0.30 – 0.60 | — | **Must calibrate** (wet aquafaba can either lubricate at speed or tack at rest) |
| **Rolling Friction ($\mu_r$)** | 0.01 – 0.05 (multi-sphere) | 0.05 – 0.15 | — | **Must calibrate** (higher if using single spheres instead of ellipsoids) |
| **Angle of Repose (AoR)** | 24 – 35 (fill), 28 – 38 (empty) | 32 – 45 | deg | **Must calibrate** (wet/tacky drained beans steeper than dry) |

### 2.2 Aquafaba-Film Cohesion vs. Dry Beans
* **Aquafaba Properties:** Black bean cooking/canning liquid (aquafaba) contains leached soluble proteins, saponins, pectins, and starch:
  * Surface tension: $\gamma_{LV} \approx \mathbf{45\text{–}55\text{ mN/m}}$ (lower than pure water's 72 mN/m).
  * Dynamic viscosity: $\eta \approx \mathbf{1.3\text{–}11\text{ mPa}\cdot\text{s}}$ (unconcentrated canned liquid; rises sharply if reduced/chilled/starchy).
* **First-Principles Cohesion Scale:** For two cooked beans ($R^* \approx 2.0\text{ mm}$, $m \approx 0.55\text{ g} \Rightarrow mg \approx 5.4\text{ mN}$), a capillary liquid bridge produces $F_{\text{cap}} \approx 2\pi \gamma_{LV} R^* \approx 0.63\text{ mN}$, giving **$Bo \approx 0.1\text{–}0.25$**.
* **Practical DEM Implication:** Unlike cooked rice ($Bo \gg 1$), drained cooked black beans are **weakly cohesive** ($\Delta\gamma_{bb} \approx \mathbf{0.02\text{–}0.15\text{ J/m}^2}$ if drained & rinsed; up to $\mathbf{0.15\text{–}0.40\text{ J/m}^2}$ if un-rinsed in thick starchy aquafaba or partially mashed). They behave primarily as **discrete, soft, damped frictional ellipsoids** that cascade during scooping, with mild tackiness causing occasional 2–3 bean bridges or a thin layer clinging to the spoon.

---

## 3. Low-Cost Sim-to-Real Calibration Protocol (Quarter Hotel Pan + Serving Spoon)

Only a kitchen scale (0.1 g resolution), a smartphone camera/inclinometer app, a ruler/calipers, and a bottomless cylinder (e.g., an open-ended 80–100 mm PVC pipe or cut plastic cup) are needed. Run **3–5 replicates** per test at the exact **temperature, rinse/drain state, and hold time** used in robot experiments.

| # | Bench Test | Apparatus & Procedure | Target Metric(s) | Sim Parameter(s) Calibrated |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Bulk Density & Single-Particle Mass** | Fill a known-volume cup (e.g., 250 mL) gently without tamping, level off, weigh ($\rho_b$). Weigh 50 individual beans or 100 rice grains ($m$). Measure 10–20 grains with calipers ($L, W, T$). | $\rho_b$ (kg/m³), $m$ (g), $L \times W \times T$ | Particle size/radius, particle density $\rho_p$ (tuned so settled pan height & mass match $\rho_b$). |
| **2** | **Cylinder-Lift Angle of Repose (AoR)** | Place open cylinder ($D \approx 80\text{–}100\text{ mm}$, $H \approx 100\text{ mm}$) on flat stainless steel pan bottom, fill with food, lift vertically at steady slow speed (~20–30 mm/s). Photograph side profile to measure heap angle $\theta_{\text{AoR}}$ and clump height/diameter ratio. | $\theta_{\text{AoR}}$ (deg), heap aspect ratio $H/D$ | **Primary:** $\mu_{s,gg}$, $\mu_r$, and JKR $\Delta\gamma_{gg}$. *(For sticky rice that stands as a plug rather than a cone, record plug slump height $H_{\text{final}}/H_0$ instead.)* |
| **3** | **Inclined-Plane Stainless Steel Slide/Stick Test** | Place a small cluster (e.g., 10 beans or a 20 g rice mound) on the flat bottom of a clean dry (and/or pre-wetted) stainless steel hotel pan. Slowly tilt the pan while recording angle with a phone inclinometer. Record $\theta_{\text{slide}}$ (incipient slip) and whether grains roll, slide, or stay stuck past 60°–90°. | $\theta_{\text{slide}}$ (deg), $\mu_{s,gw} = \tan\theta_{\text{slide}}$ (for low-cohesion beans); stick threshold for rice | **Primary:** $\mu_{s,gw}$ and wall adhesion $\Delta\gamma_{gw}$. |
| **4** | **Spoon-Inversion Adhesion Test** | Press the serving spoon bowl gently into the food bed (or load a level spoonful), lift out, then slowly rotate the spoon 180° upside down over a tared scale. Record: (a) tilt angle at which bulk mass detaches ($\theta_{\text{detach}}$), and (b) residual mass stuck to the inverted spoon ($m_{\text{stuck}}$). | $\theta_{\text{detach}}$ (deg), $m_{\text{stuck}}$ (g) | **Directly separates $\Delta\gamma_{gw}$ (wall adhesion) from $\Delta\gamma_{gg}$ (bulk cohesion)** — critical for rice dump/release fidelity! |
| **5** | **Standardized Scoop Mass Distribution** | Perform 5–10 repeatable manual or robot-executed scoops at 2–3 fixed entry depths (e.g., shallow/medium/deep) in the quarter hotel pan. Weigh scooped mass $m_{\text{scoop}}$ and measure mound height above spoon rim (heaping ratio). | Mean & std of $m_{\text{scoop}}$ (g), heaping height above rim (mm) | **End-to-end validation** of coupled $(\mu_s, \mu_r, \Delta\gamma_{gg}, \Delta\gamma_{gw}, E)$; tune domain-randomization bounds to bracket real-world variance. |

### Recommended Calibration Order (Avoids Parameter Degeneracy)
1. **Lock geometry & bulk density first** (Test 1): match settled bed height and total pan mass.
2. **Isolate food–steel interaction** (Tests 3 & 4): pin down $\mu_{s,gw}$ and $\Delta\gamma_{gw}$ before fitting bulk friction.
3. **Fit bulk grain–grain interaction** (Test 2): run a small DoE grid (e.g., 3×3×3 over $\mu_{s,gg}, \mu_r, \Delta\gamma_{gg}$) matching simulated cylinder-lift $\theta_{\text{AoR}}$ / slump height to physical measurements.
4. **Validate on scooping** (Test 5): verify scooped mass vs. depth and dump-angle release; if sim over-predicts spillage on rice, increase $\Delta\gamma_{gg}$ / $\mu_r$; if sim under-releases on dump, decrease $\Delta\gamma_{gw}$.

---

## 4. Key Literature & Data Sources
* **USDA FoodData Central:** Cooked long-grain white rice (158 g/cup $\Rightarrow$ 668 kg/m³); boiled black beans (172 g/cup $\Rightarrow$ 727 kg/m³).
* **Li, H., Fitzgerald, M. A., Prakash, S., Nicholson, T. M., & Gilbert, R. G.** (2016/2017). *Food Chemistry* 196:702–711; *Carbohydrate Polymers* 146:253–263; *Scientific Reports* 7:43713 — molecular basis (leached short-chain amylopectin) and instrumental TPA stickiness of cooked rice.
* **DEM / JKR Calibration Methodology:** Hertz-Mindlin + JKR calibration via Plackett-Burman + Box-Behnken RSM & Bond-number scaling for wet/sticky biological materials (Altair EDEM documentation; *PLOS ONE* / *MDPI* wet-grain & agricultural DEM calibration studies).
* **Black Bean Physical & DEM Properties:** *Phaseolus vulgaris* dry & hydrated biometrics (NDSU / Dry Bean Agronomy / *MDPI* / *ASABE* / *Redalyc* black bean DEM calibration studies); cooked bean texture puncture benchmark (~150 gf, UF/IFAS); aquafaba surface tension (45–55 mN/m) & viscosity (1.3–11 mPa·s) (*MDPI* / *HAL* / *White Rose* pulse aquafaba rheology).
* **Robotic Granular Scooping & Sim-to-Real:**
  * *Learning Robotic Manipulation of Granular Media* (Schenck et al., arXiv:1709.02833)
  * *Real-to-Sim DEM for Granular Pouring/Manipulation* (Matl et al.)
  * *Interactive Perception of Granular Materials via Robotic Scooping and Force–Torque Sensing* (arXiv:2411.xxxxx)
  * *SCOOP'D: Learning Mixed-Liquid-Solid Scooping via Sim2Real Generative Policy* (arXiv:2510.11566)
  * *GRITS: A Spillage-Aware Guided Diffusion Policy for Robot Food Scoop Tasks* (arXiv:2604.xxxxx)
