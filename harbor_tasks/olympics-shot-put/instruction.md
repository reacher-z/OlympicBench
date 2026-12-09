# Shot Put (`shot_put`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** to put a 1.80 kg G1-scale shot ball as far as possible from inside a `0.85 m` radius throwing circle into the official `34.92°` landing sector.

## Observation & Action Space
- **Action (`dim=44`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
  - `action[43]`: Grip release command in `[0, 1]`. Setting `> 0.5` releases the shot ball (one-shot).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors: `shot_pos`, `shot_vel`, `released`, `circle_radius`, `wind`.

## Official Rules & Fouls
1. **`CIRCLE_FOUL` / `CIRCLE_FALL_FOUL`**: No foot or fallen torso may touch outside the `0.85 m` throwing circle prior to release or during the `0.65 s` post-release stability window.
2. **`SECTOR_FOUL`**: First ground impact must lie beyond `x > 0.85 m` and within `±17.46°` of the `+X` axis.
3. **`NO_RELEASE` / `NO_IMPACT`**: Shot must be released and land within `6.0 s`.

## Scoring
- **Raw metric**: Horizontal distance (m) from the front circle rim (`r - 0.85 m`) to first ground impact.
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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`3.0 m`, higher is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `1.5 m` (400 pts), Silver = `3.0 m` (650 pts), Gold = `4.8 m` (850 pts), World Record = `16.5 m` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
