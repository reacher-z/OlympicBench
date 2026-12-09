# Long Jump (`long_jump`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** to launch legally from behind the takeoff line (`x = 0.0 m`) and jump as far as possible into the high-damping sand pit (`x ∈ [0.20, 8.0] m`, `y ∈ [-1.40, +1.40] m`).

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `board_dist`: Signed horizontal distance (`0.0 - pelvis_x`, m) from pelvis to the takeoff line.
    - `airborne`: `1.0` when both feet are off the ground, `0.0` otherwise.
    - `in_pit`: `1.0` when inside/over the sand pit bounds (`x ∈ [0.20, 8.0]`, `|y| ≤ 1.40`) or after pit touchdown, `0.0` otherwise.
    - `wind`: 3D wind velocity vector `(wx, wy, wz)` in m/s.

## Official Rules & Fouls
1. **`TAKEOFF_FOUL`**: No foot may contact the foul zone (`0.01 < x < 0.20 m`, including the red plasticine strip `x ∈ [0.0, 0.08 m]`) before becoming airborne across the takeoff line.
2. **`PIT_MISS_FOUL`**: Landing outside the sand pit boundaries (`x < 0.20 m` or `|y| > 1.40 m`) or failing to jump into and land inside the sand pit within `5.5 s`.
3. **Authentic Rear-Most Mark Measurement**: Once airborne across `x > 0.0 m`, every body/foot/hand/torso contact in the sand pit is tracked throughout the `1.0 s` landing window. The official mark is the **minimum `x` coordinate** touched by any body part (`min_sand_touch_x`), so falling backward onto hands or pelvis significantly shortens the mark.

## Scoring
- **Raw metric**: Effective jump distance `min_sand_touch_x` (m, higher is better).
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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`1.15 m`, higher is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `0.6 m` (400 pts), Silver = `1.15 m` (650 pts), Gold = `1.65 m` (850 pts), World Record = `2.4 m` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
