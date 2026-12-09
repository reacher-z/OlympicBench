# Ski Jumping (`ski_jumping`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** equipped with two 3D Olympic jumping skis (`1.56 m` length) attached beneath the left and right feet to accelerate down an angled in-run ramp (`28°` upper slope curving smoothly into a `10°` FIS-style takeoff table ending at `x = 0.0 m`), launch cleanly off the takeoff lip, glide in an aerodynamic V-style flight posture over a `28°` snow landing hill, and stick a stable landing for `0.60 s`.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `table_dist`: Signed horizontal distance (`0.0 - pelvis_x`, m) remaining to the takeoff lip.
    - `airborne`: `1.0` when both skis are off the snow/ramp surface, `0.0` otherwise.
    - `phase`: Current jump phase (`0.0` = in-run, `1.0` = flight, `2.0` = landed).
    - `height_above_slope`: Vertical clearance (`pelvis_z - surface_z(pelvis_x)`, m) above the local ramp or landing hill surface.
    - `slope_angle_rad`: Local downward slope angle (rad) beneath the athlete.
    - `v_style_angle`: Current V-style opening angle (rad) between the left and right jumping skis.
    - `lateral_offset`: Lateral position `pelvis_y` (m); legal hill bounds are `|y| <= 2.5 m`.
    - `wind`: 3D wind velocity vector `(wx, wy, wz)` in m/s (`wx > 0` tailwind, `wx < 0` headwind).

## Physics & Aerodynamics
- **In-run**: Deep aerodynamic tuck minimizes frontal drag along the `28° -> 10°` in-run track, maximizing takeoff speed (`~10+ m/s`) while milled ice-track grooves resist lateral skidding.
- **V-Style Flight Aerodynamics (`x > 0`, airborne)**: Real lift & drag forces act on both the jumper's body and each ski individually based on relative airspeed (`v - wind`), angle of attack, thin-airfoil center-of-pressure shift, and V-style ski flare angle (`~30°–40°` outward tip spread maximizes lift-to-drag ratio). Differential ski pitch provides genuine roll-leveling authority in mid-air.
- **Landing**: Packed snow (`28°` slope) rewards closing the V back to parallel skis aligned flush with the slope and absorbing impact smoothly through the knees.

## Official Rules & Fouls
1. **`INRUN_CRASH_FOUL`**: Torso clearance drops below `0.34 m` above the in-run ramp or any non-ski body part contacts the in-run ramp/table before reaching the takeoff lip (`x = 0.0 m`).
2. **`NO_FLIGHT_FOUL`**: Athlete fails to achieve verified airborne flight past the takeoff table (`x > 0.0 m`).
3. **`LANDING_CRASH_FOUL`**: Athlete falls, tumbles (`torso` uprightness `< 0.55` after `+0.25 s`), collapses (`torso` clearance `< 0.34 m`), or touches any non-ski body part onto the landing slope during the `0.60 s` post-landing stability window.
4. **`OUT_OF_BOUNDS_FOUL`**: Lateral drift exceeds `|y| > 2.5 m` off the landing hill.

## Scoring
- **Raw metric**: Jump distance (m, higher is better) measured along the `28°` landing hill surface from the takeoff lip (`x = 0.0 m`) to the first ski touchdown.
- **Thresholds**: Bronze `8.5 m` (400 pts), Silver `14.5 m` (650 pts, P-line), Gold `20.5 m` (850 pts, K-point), World Record anchor `26.5 m` (1000 pts, Hill Size HS).
- **Evaluation**: Best valid attempt across 5 seeds `(0, 101, 202, 303, 404)` (1 nominal + 4 wind and start-gate perturbed).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`14.5 m`, higher is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `8.5 m` (400 pts), Silver = `14.5 m` (650 pts), Gold = `20.5 m` (850 pts), World Record = `26.5 m` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
