# Javelin Throw (`javelin_throw`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** on a `6.0 m` athletics runway to launch a `1.60 m`, `0.45 kg` G1-scale aerodynamic javelin as far as possible into the official `28.96°` (`±14.48°`) landing sector, achieving a legal **metal-tip-first** nose-down landing.

## Observation & Action Space
- **Action (`dim=44`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
  - `action[43]`: Grip release command in `[0, 1]`. Setting `> 0.5` releases the javelin weld cleanly (one-shot).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors: `javelin_pos`, `javelin_vel`, `javelin_quat`, `javelin_axis`, `javelin_tip_pos`, `javelin_tail_pos`, `released`, `foul_line_x`, `wind`.

## Physics & Aerodynamics
- **Arena**: `6.0 m` runway (`x ∈ [-6.0, 0.0]`, width `1.8 m`), curved white throwing arc foul line tangent to `x = 0.0`, `28.96°` landing sector extending to `45 m` with distance markers every `5 m`.
- **Aerodynamics**: After release, the javelin experiences deterministic 3D wind (`WindField`) and angle-of-attack aerodynamics (`ProjectileAeroHook`) including lift (`cl_alpha`), angle-of-attack drag (`cd0`, `cd_alpha2`), and weathercock pitching stability (`cm_alpha`) around its forward-shifted center of mass.

## Official Rules & Fouls
1. **`FOUL_LINE`**: No foot or fallen body part may touch the ground beyond `x > 0.02 m` before release or during the `0.60 s` post-release stability window.
2. **`SECTOR_FOUL`**: First ground impact must lie beyond `x > 0.0 m` and within `±14.48°` of the `+X` axis.
3. **`FLAT_LANDING_FOUL`**: The metal tip (`javelin_tip`) must strike the ground first with a strictly nose-down pitch angle (`pitch < -2°`, `tip_z < tail_z - 0.04 m`).
4. **`NO_RELEASE` / `NO_IMPACT`**: The javelin must be released and hit the ground before the `7.0 s` episode limit.

## Scoring
- **Raw metric**: Horizontal distance (`m`, higher is better) from the throwing arc (`x = 0.0 m`) to the javelin tip's first ground impact.
- **Medal thresholds**: Bronze `1.6 m`, Silver `3.2 m`, Gold `4.6 m`, World Record anchor `25.0 m`.
- **Evaluation**: Best valid attempt across 5 seeds (1 nominal + 4 perturbed with wind and initial-pose jitter).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`3.2 m`, higher is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `1.6 m` (400 pts), Silver = `3.2 m` (650 pts), Gold = `4.6 m` (850 pts), World Record = `25.0 m` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
