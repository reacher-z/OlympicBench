# 100m Sprint (`sprint_100m`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** on a `40 m` synthetic athletics running track (G1-scaled `25.0 m` race distance) to react cleanly to the starting gun, stay inside the `1.22 m` lane (`y ∈ [-0.61, +0.61] m`), and cross the `x = 25.0 m` finish laser plane in the shortest possible time.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `gun_fired`: `1.0` once the deterministic start gun has fired (`go_time ∈ [0.25, 0.55] s`), `0.0` beforehand.
    - `finish_x`: Finish line X coordinate (`25.0 m`).
    - `dist_to_finish`: Remaining horizontal distance from `torso_pos[0]` to `25.0 m`.
    - `lane_half_width`: Official lane half-width (`0.61 m`).
    - `lane_foul_limit`: Lateral foot foul limit (`0.65 m`).
    - `elapsed_sprint_time`: Elapsed time since `gun_fired` (`0.0` prior to gun).

## Official Rules & Fouls
1. **`FALSE_START`**: Pelvis moves forward more than `0.08 m` from its starting position before `gun_fired == 1.0`.
2. **`LANE_FOUL`**: Either foot steps outside `|y| > 0.65 m` (`foot_z < 0.10 m`) prior to crossing the finish plane.
3. **`FALL_DNF`**: Torso falls to the track (`torso_pos[2] < 0.38 m`) or the athlete fails to cross `torso_pos[0] >= 25.0 m` before the `35.0 s` episode time limit.

## Scoring
- **Raw metric**: Elapsed sprint time in seconds (`s`, **lower is better**) from `gun_fired` until `torso_pos[0] >= 25.0 m`.
- **Medal thresholds**: Bronze `≤ 22.0 s` (400 pts), Silver `≤ 15.0 s` (650 pts), Gold `≤ 11.0 s` (850 pts), World Record anchor `7.5 s` (1000 pts).
- **Evaluation**: Best valid attempt across 5 seeds (1 nominal + 4 perturbed with randomized start-gun delay, track friction, and start-pose jitter).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`15.0 s`, lower is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `22.0 s` (400 pts), Silver = `15.0 s` (650 pts), Gold = `11.0 s` (850 pts), World Record = `7.5 s` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
