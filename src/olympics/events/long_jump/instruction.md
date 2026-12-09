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
