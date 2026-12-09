# Olympic Triathlon Sprint (`triathlon`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** across a continuous 3-stage Olympic Triathlon Sprint course along `+X` (`Swim -> T1 -> Bike -> T2 -> Run`) to cross the Olympic finish arch at `x = 56.0 m` in the shortest possible total time while remaining inside the `4.0 m`-wide course corridor (`|y| <= 2.0 m`) and obeying all discipline rules.

## Unified 3-Stage Course & Physics
1. **Leg 1 — Swim (`x in [0.0, 12.0 m]`, water surface `z = 1.40 m`)**:
   - Athlete starts prone in the water at `x = 0.8 m, z = 1.35 m` under `HydrodynamicsHook` (per-body buoyancy, quadratic fluid drag, blade-element arm paddle propulsion, oscillating-fin leg kick thrust, and deterministic pool current).
   - **T1 Transition (`x >= 12.0 m`)**: Reaching the T1 swim-exit ramp records `swim_split_s` / `t1_time_s` and transitions cleanly onto the waiting articulated 3D bicycle at `x = 13.0 m` (`stage` switches from `SWIM` to `BIKE`).
2. **Leg 2 — Cycling (`x in [13.0, 43.0 m]`, `30.0 m` sprint road)**:
   - Articulated 3D G1-scaled bicycle (`bike_frame`, `bike_fork` with tilted `72°` steering axis, `front_wheel`, `rear_wheel`, and `bike_crank` coupled via fixed-gear chain drive `rear_wheel = 2.8 × crank`, zero bike actuators).
   - Subject to deterministic headwind/crosswind (`WindField`) and quadratic aerodynamic drag (`ProjectileAeroHook`) on both `bike_frame` and `torso_link`. Pitching the torso forward into an aero tuck reduces drag and raises speed.
   - **T2 Transition (`x >= 43.0 m`)**: Crossing the T2 dismount line records `bike_split_s` / `t2_time_s`, racks the bicycle in the T2 corral, and places the athlete upright onto the running track at `x = 44.0 m` (`stage` switches from `BIKE` to `RUN`).
3. **Leg 3 — Run (`x in [44.0, 56.0 m]`, `12.0 m` final sprint)**:
   - Synthetic athletics track leading to the Olympic finish arch at `x = 56.0 m`. Crossing `torso_x >= 56.0 m` records `run_split_s` and total triathlon `finish_time_s`.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Core triathlon sensors: `stage` (one-hot `[swim, bike, run]`), `stage_progress` (`[0, 1]`), `total_progress` (`[0, 1]`), `bike_state` (`[roll, yaw, speed]`), `wind` (3D vector), `dist_to_next_transition` (meters).
  - Additional legal stage/vehicle sensors: `stage_time`, `corridor_half_width`, `water_surface_z`, `pool_current`, `bike_pos`, `bike_linvel`, `bike_rpy`, `bike_roll_rate`, `crank_angle`, `crank_vel`, `steer_angle`, `steer_vel`.

## Official Rules & Fouls
1. **`CORRIDOR_FOUL`**: Exiting the course corridor (`|y| > 2.0 m`) during any leg.
2. **`BOTTOM_WALK_FOUL`**: Any G1 body touching/pushing off the pool floor (`z < 0.25 m`) during the Swim leg.
3. **`BIKE_CRASH_FOUL`**: Bicycle roll angle exceeding `±55°` (or torso height `< 0.35 m`) during the Bike leg.
4. **`RUN_FALL_DNF`**: Falling during the Run leg (`torso_z < 0.36 m`) or failing to cross the `x = 56.0 m` finish arch within `65.0 s`.

## Scoring
- **Raw metric**: Total triathlon finish time in seconds (`s`, **lower is better**), with per-leg splits recorded in `metrics` (`swim_split_s`, `bike_split_s`, `run_split_s`, `t1_time_s`, `t2_time_s`).
- **Medal thresholds**: Bronze `<= 35.0 s` (400 pts), Silver `<= 26.0 s` (650 pts), Gold `<= 20.0 s` (850 pts), World Record anchor `15.0 s` (1000 pts).
- **Evaluation**: Best (fastest) valid finish time across 5 seeds (1 nominal + 4 perturbed with pool current, wind, surface friction, and initial/transition pose variations).
