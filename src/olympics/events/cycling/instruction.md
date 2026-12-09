# Track Cycling Time Trial (`cycling`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** mounted on an articulated G1-scale fixed-gear Olympic track bicycle to complete a `60.0 m` standing-start velodrome straightway time trial (`x = 0.0 m` to `x = 60.0 m`) in the shortest possible time while remaining upright and inside the `3.0 m`-wide lane (`y ∈ [-1.5, +1.5] m`).

## Physics & Equipment
- **Articulated 3D Bicycle (zero bicycle actuators)**:
  - `bike_frame` (`freejoint`, `~6.0 kg`), `bike_fork` (tilted `72°` head-tube steering hinge with positive mechanical trail), `rear_wheel` and `front_wheel` (`0.27 m` radius rubber tires), and `bike_crank` (`0.115 m` crank arms with left/right clipless pedals).
  - Fixed-gear mechanical chain drive (`rear_wheel_joint = 2.8 × crank_joint`) — forward thrust comes strictly from G1's legs pedaling the crankset!
  - Lawful saddle mount (`pelvis` ↔ `bike_frame`), foot-on-pedal couplings, and hand-on-handlebar couplings so G1 physically pedals with its legs, steers with its arms, and shifts/tucks its torso via the 3-DoF waist.
- **Aerodynamics & Wind**:
  - Deterministic seed-dependent headwind/crosswind (`WindField`) and quadratic aerodynamic drag (`ProjectileAeroHook`) on both `bike_frame` and `torso_link`. Pitching `torso_link` forward into an aerodynamic tuck genuinely lowers drag and increases top speed.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors: `bike_pos`, `bike_quat`, `bike_linvel`, `bike_angvel`, `bike_rpy`, `bike_roll_rate`, `crank_angle`, `crank_vel`, `steer_angle`, `steer_vel`, `rear_wheel_vel`, `front_wheel_vel`, `distance_to_finish`, `lane_half_width`, `wind`.

## Official Rules & Fouls
1. **`CRASH_FOUL`**: Bike roll exceeds `±55°` or rider `torso_link` height drops below `0.35 m`.
2. **`TRACK_BOUNDS_FOUL`**: Bicycle exits the velodrome track corridor (`|y| > 1.55 m`).
3. **`DNF`**: Failing to cross the `x = 60.0 m` finish gate within `35.0 s`.

## Scoring
- **Raw metric**: Finish time in seconds (`s`, **lower is better**).
- **Medal thresholds**: Bronze `≤ 13.0 s` (400 pts), Silver `≤ 9.2 s` (650 pts), Gold `≤ 7.2 s` (850 pts), World Record anchor `5.2 s` (1000 pts).
- **Evaluation**: Best (fastest) valid finish time across 5 seeds (1 nominal + 4 perturbed with wind and initial roll/yaw/crank variations).
