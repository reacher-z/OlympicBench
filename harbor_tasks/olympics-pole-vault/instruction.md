# Pole Vault (`pole_vault`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** carrying a **7-segment spring-loaded elastic fiberglass vaulting pole** to plant the pole tip cleanly into the recessed plant box, store and recoil genuine elastic bending energy, vault over the physical knockable crossbar (`x = 0.35 m`, base height `h_bar = 0.60 m`), release the pole cleanly so it does not knock the bar, and land on the soft mat (`x in [0.45, 3.20] m`).

## Observation & Action Space
- **Action (`dim=44`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
  - `action[43]`: Bilateral pole release command in `[0, 1]`. Setting `> 0.5` releases both hand welds simultaneously (one-shot).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors: `pole_tip_pos`, `pole_root_pos`, `pole_bend_angles` (6 elastic hinges), `pole_elastic_energy`, `pole_planted`, `pole_released`, `bar_pos`, `bar_height`, `bar_intact`, `wind`.

## Official Rules & Fouls
1. **`BAR_KNOCKED_FOUL`**: Crossbar is dislodged off its pegs (`bar_z < 0.55 m`) by either the athlete or the pole at any time before or during the `0.60 s` post-crossing stability window.
2. **`NO_PLANT_FOUL`**: Pole tip never enters the recessed plant box region (`x in [-0.25, 0.20] m`, `|y| <= 0.45 m`, `z < 0.20 m`).
3. **`NO_CROSSING_FOUL`**: Athlete fails to cross all body segments cleanly over the bar plane (`x = 0.35 m`, between the standards `|y| <= 1.35 m`, lowest body part `>= 0.60 m`) and land on the mat (`x in [0.45, 3.20] m`, `|y| <= 1.50 m`).

## Scoring
- **Raw metric**: Clean vertical clearance height (`m`, higher is better) of the athlete's lowest body part as it crosses the crossbar plane `x = 0.35 m` (only valid when the pole was planted, the bar stays intact for `>= 0.60 s`, and the athlete lands on the mat).
- **Thresholds**: Bronze `0.65 m` | Silver `0.88 m` | Gold `1.00 m` | World Record anchor `1.20 m`.
- **Evaluation**: Best valid attempt across 5 seeds (`0, 101, 202, 303, 404`: 1 nominal + 4 perturbed with wind and initial-pose jitter).

---

## Deliverable & Harbor Verification Contract (Terminal-Bench 4.0)

1. Implement your controller in **`/app/policy.py`** defining a class **`SubmittedPolicy(AthletePolicy)`** (subclassing `olympics.sdk.AthletePolicy` with `reset(self, meta)` and `act(self, obs) -> np.ndarray`).
2. A working starter template is provided at `/app/starter_policy.py`, and a local nominal-seed evaluator is provided at `/app/public_eval.py`:
   ```bash
   python3 /app/public_eval.py /app/policy.py
   # Optional visual debug keyframes (for inspecting falls/gaits/clearances):
   python3 /app/public_eval.py /app/policy.py --keyframes /app/debug_frames --camera side
   ```
3. **Evaluation Protocol**:
   - The offline verifier loads `/app/policy.py:SubmittedPolicy` in a **subprocess-isolated runner** (your policy receives ONLY the legal `obs` dictionary and `meta`, never `MjModel` or `MjData`).
   - Evaluated across **5 seeds** (1 nominal seed `0` + 4 held-out perturbed seeds with realistic wind/pose/friction/current variations).
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`0.88 m`, higher is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `0.65 m` (400 pts), Silver = `0.88 m` (650 pts), Gold = `1.0 m` (850 pts), World Record = `1.2 m` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
