# High Jump (`high_jump`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** to jump cleanly over a real physical dislodgable crossbar (`h_bar = 0.45 m`, resting purely by gravity on upright support pegs at `x = 0.0 m, y = ±1.40 m`) onto a thick soft damped landing mat (`x ∈ [0.15, 2.50] m`, `y ∈ [-1.50, 1.50] m`, `z_top = 0.25 m`), maximizing the minimum clean vertical body clearance height across the bar plane `x = 0.0 m`.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `bar_pos`: 3D center position of the physical crossbar `(3,)`.
    - `bar_height`: nominal crossbar height `0.45 m` `(1,)`.
    - `bar_x`: bar plane position `0.0 m` `(1,)`.
    - `bar_intact`: `1.0` while the crossbar remains on its pegs, `0.0` if knocked `(1,)`.
    - `dist_to_bar`: signed horizontal distance `bar_x - pelvis_x` `(1,)`.
    - `mat_bounds`: `[x_min, x_max, y_min, y_max, z_top]` of the landing mat `(5,)`.

## Official Rules & Fouls
1. **`BAR_KNOCKED_FOUL`**: The physical crossbar is dislodged from its pegs (`bar_z < 0.40 m`) at any point before the `0.60 s` post-landing settle window finishes.
2. **`NO_CROSSING_FOUL`**: The athlete fails to cross cleanly between the upright standards (`|y| ≤ 1.40 m`) over `x = 0.0 m` onto the landing mat (`x > 0.20 m`) and complete the `0.60 s` settle window within the `5.0 s` episode limit.
3. **`UNDER_BAR_FOUL`**: Any body collision geometry crosses the bar plane `x = 0.0 m` below the nominal bar height (`z < 0.45 m`).

## Scoring
- **Raw metric**: Clean minimum vertical clearance height (`m`, higher is better) across all G1 body collision geometries as they cross the vertical bar plane `x = 0.0 m`, valid only if the crossbar remains intact on its pegs for `0.60 s` after landing.
- **Medal thresholds**: Bronze `0.48 m`, Silver `0.68 m`, Gold `0.86 m`, World Record anchor `1.72 m`.
- **Evaluation**: Best valid attempt across 5 seeds (1 nominal + 4 perturbed with initial position, yaw, and joint-angle jitter).
