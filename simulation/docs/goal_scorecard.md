# Goal Scorecard: Bowl Delivery & Agent Autonomy

This document defines the objective, reproducible metrics used to evaluate live Antigravity scooping policy runs across both **task performance (Bowl Delivery)** and **true agency (Agent Autonomy)**.

---

## 1. Bowl Delivery Score (`0–100`, Target `>= 75.0 / 100`)

Computed per scenario $i$ from `trace.json` (`summary` + `scenario_spec`):
- Let $T_i = \text{target\_mass\_g}$, $\tau_i = \text{tolerance\_g}$, $m_i = \text{in\_bowl\_g}$, $s_i = \text{total\_spilled\_g}$, $r_i = \text{reflex\_count}$.
- **Mass Accuracy** ($S_{\text{mass}} \in [0, 100]$):
  $$S_{\text{mass}} = \begin{cases} 100 & \text{if } |m_i - T_i| \le \tau_i \\ 100 \cdot \max\!\left(0,\; 1 - \dfrac{|m_i - T_i|}{T_i}\right) & \text{otherwise} \end{cases}$$
- **Spill Penalty**: $P_{\text{spill}} = \min(30.0,\; 2.0 \cdot s_i)$
- **Reflex Penalty**: $P_{\text{reflex}} = \min(15.0,\; 5.0 \cdot \max(0,\; r_i - 1))$
- **Scenario Delivery Score**:
  $$D_i = \operatorname{clip}\!\left(S_{\text{mass}} - P_{\text{spill}} - P_{\text{reflex}},\; 0,\; 100\right)$$
- **Suite Bowl Delivery Score**: Mean of $D_i$ across all scenarios in the suite.

### Delivery Target Gate
- Suite Bowl Delivery Score `>= 75.0 / 100`
- At least `5 / 6` pinned scenarios delivering `>= 25 g` into the bowl (and `0` Class-0 safety failures / solver blowups).

---

## 2. Agent Autonomy Score (`0–100`, Target `>= 80.0 / 100`)

Measures whether the live Antigravity sub-instance is genuinely reasoning, inventing its own trajectories, and adapting closed-loop from perceptual/diagnostic feedback—rather than replaying hardcoded scripts or obeying narrow numeric corridors.

Computed across a suite of `trace.json` files plus a static audit of `policy/scratch_skills/scoop_geometry_notes.md` and `.agents/skills/agentic-eval/run_agentic_suite.py`:

| Component | Max Pts | Measurement |
| :--- | :---: | :--- |
| **1. Primitive Generality** | **35** | $35 \times \dfrac{\#(\text{general primitive calls: } \texttt{execute\_waypoints}, \texttt{execute\_shake\_retry}, \text{etc.})}{\#(\text{all motion commands})}$. Rewards inventing full trajectories instead of calling canned macros (`execute_scoop_stroke`). |
| **2. Cross-Scenario Trajectory Adaptation** | **25** | Measures spread across scenarios of the agent's chosen `(entry_x, entry_y, entry_z, min_pitch, drag_len)` extracted from its trajectories: 5 pts for each dimension whose cross-scenario standard deviation exceeds a meaningful threshold (`std(x) >= 0.008 m`, `std(y) >= 0.008 m`, `std(z) >= 0.003 m`, `std(min_pitch) >= 0.03 rad`, `std(drag_len) >= 0.010 m`). |
| **3. Closed-Loop Recovery & Self-Correction** | **20** | Across all episodes: an episode earns full credit if either (a) single-shot already hit within `tolerance_g` with `0` reflexes, or (b) on multi-step episodes, the agent measurably adapted its subsequent action parameters based on step feedback AND improved bowl mass or eliminated the prior abort cause. Scaled to `20 pts`. |
| **4. Unhobbling Hygiene (No Over-Constraint)** | **20** | Static audit of `scoop_geometry_notes.md` and the live agent prompt: **10 pts** for zero hardcoded trajectory recipes / narrow numeric corridors (only model-invariant CAD/physics facts), **10 pts** for zero scenario-ID or food-preset branching lookup tables. |

### Autonomy Target Gate
- Suite Agent Autonomy Score `>= 80.0 / 100`
- `100%` Unhobbling Hygiene (`20 / 20`) — never sacrifice autonomy to game Bowl Delivery.

---

## 3. Iteration Log

| Iteration | Suite | Bowl Delivery | Agent Autonomy | Mean `in_bowl_g` | Mean `spill_g` | Key Findings / Changes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **0 (Pre-Dream)** | `agentic_suite` (16) | `0.0` | `~20.0` | `0.0 g` | `0.0 g` | Locked to `execute_scoop_stroke`, `JOINT_LIMIT` branch flips. |
| **1 (Post-Dream 1)** | `agentic_dream_rerun` (6 pinned) | `0.0` | `~64.0` | `0.0 g` | `0.0 g` | `0` `JOINT_LIMIT`, 15/18 `execute_waypoints`, but handle/wrist collided with bowl rim (`contact_pair` hidden from agent). |
