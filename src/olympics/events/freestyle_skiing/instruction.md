# Freestyle Skiing Big Air (`freestyle_skiing`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** mounted on twin-tip freestyle skis to carve down a steep Winter Olympic Big Air in-run ramp (`x = -23.0 m`), launch off the `+25°` upward kicker lip (`x = 0.0 m, z = 7.80 m`) over the gap (`x ∈ [0.0, 2.50] m`), execute high-amplitude aerial rotation (yaw/pitch spin or flip) and compact grab/tuck style, and stomp a clean balanced landing on the `-26°` sloped packed-snow landing deck through a `0.60 s` ride-out settle window.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `dist_to_lip`: signed horizontal distance `0.0 - pelvis_x` to the kicker lip `(1,)`.
    - `lip_pos`: 3D kicker lip coordinate `[0.0, 0.0, 7.80]` `(3,)`.
    - `surface_z`: snow profile height beneath the pelvis `(1,)`.
    - `surface_slope`: local snow slope angle in radians `(1,)`.
    - `surface_slope_ahead`: lookahead snow slope angle in radians `(1,)`.
    - `height_above_snow`: vertical clearance `pelvis_z - surface_z` `(1,)`.
    - `landing_slope`: nominal sloped landing deck angle (`-26°` in radians) `(1,)`.
    - `wind_vec`: current 3D ambient wind velocity `[wx, wy, wz]` in m/s `(3,)`.
    - `airborne`: `1.0` while launched past the kicker lip prior to touchdown, else `0.0` `(1,)`.
    - `landed`: `1.0` after clean ski touchdown on the landing deck, else `0.0` `(1,)`.
    - `course_half_width`: official lateral half-width `2.50 m` `(1,)`.

## Official Rules & Fouls
1. **`NO_TAKEOFF_FOUL`**: Athlete falls on the in-run/kicker before launch or fails to launch airborne past the kicker lip (`x = 0.0 m`).
2. **`LANDING_CRASH_FOUL`**: Any non-ski body part contacts snow during landing/ride-out, torso collapses (`tilt > 80°` relative to slope normal), or the athlete fails to complete the `0.60 s` post-landing settle window within the `7.0 s` episode limit.
3. **`OUT_OF_BOUNDS_FOUL`**: Lateral drift exceeds the official corridor (`|y| > 2.50 m`) at any time.

## Scoring
- **Raw metric**: Official Olympic Big Air judged score (`pts`, `[0, 100]` scale, higher is better), awarded only for foul-free jumps with a completed `0.60 s` upright ride-out:
  - **Clean Jump & Stomp Base (`26 pts`)**: Clean takeoff, gap clearance, and stomped ride-out.
  - **Amplitude (`0–24 pts`)**: Peak minimum foot height above kicker lip `z = 7.80 m` (full credit at `+2.40 m`).
  - **Aerial Rotation (`0–26 pts`)**: Clean integrated mid-air yaw/pitch rotation above `30°` passive arc (full credit at `390°`).
  - **Grab & Tuck Style (`0–10 pts`)**: Compactness combining palm-to-ski grab proximity and mid-air knee tuck.
  - **Landing Stability (`0–14 pts`)**: Low mean slope-relative torso tilt and centered lateral tracking during the `0.60 s` settle window.
- **Medal thresholds**: Bronze `42.0 pts`, Silver `65.0 pts`, Gold `84.0 pts`, World Record anchor `98.0 pts`.
- **Evaluation**: Best valid attempt across 5 deterministic seeds (`0, 101, 202, 303, 404`: 1 nominal + 4 perturbed with per-seed snow friction `μ ∈ [0.025, 0.036]`, crosswind/gusts, and start-pose perturbations).
