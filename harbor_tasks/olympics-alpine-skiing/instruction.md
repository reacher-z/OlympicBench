# Alpine Skiing Slalom (`alpine_skiing`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** mounted on **carving alpine skis** to descend a groomed `44.0 m` snow piste (`12.5 deg` downhill pitch) and weave cleanly through **5 alternating red and blue slalom gates** (`s = 8.0, 16.0, 24.0, 32.0, 39.5 m`, staggered lateral centers `y = +1.0, -1.0, +1.0, -1.0, +0.8 m`, gate width `1.50 m`) to cross the overhead finish arch (`s = 44.0 m`) in the shortest possible time.

## Physics Model
- **Anisotropic Ski-Snow Carving**: Each ski glides with low friction along its longitudinal heading while resisting lateral skidding and generating parabolic sidecut centripetal carving force (`R_sc = 3.8 m`) proportional to the ski's normal snow load, squared forward glide speed, and edging roll angle (`phi`), plus weathercock heading alignment along the carved trajectory.
- **Snowplow vs. Parallel Carving**: Wedging the skis inward (snowplow) increases lateral slip and snow drag for cautious speed control, whereas parallel edged carving maintains high downhill momentum.
- **Aerodynamic Drag & Wind**: Quadratic aerodynamic drag acts on the torso with an altitude-adjusted air density (`1.10 kg/m^3`) and a height-dependent frontal drag area `CdA` (`0.34 m^2` in a deep racing tuck vs. `0.95 m^2` upright), coupled with a deterministic 3D `WindField`.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `slope_pos` `(3,)`: `[s, y, h_perp]` — pelvis along-slope distance (`m`), lateral offset (`m`), and height perpendicular to the snow piste (`m`).
    - `slope_vel` `(3,)`: `[v_s, v_y, v_n]` — pelvis velocity in piste coordinates (`m/s`).
    - `slope_angle` `(1,)`: Piste pitch angle in radians (`12.5 deg`).
    - `next_gate_idx` `(1,)`: Index of upcoming gate (`0..4`, or `5` after all 5 gates are cleared).
    - `next_gate_rel` `(2,)`: Signed `[ds, dy]` displacement (`m`) from pelvis to the upcoming gate center (or finish center after Gate 5).
    - `next_gate_bounds` `(2,)`: Legal `[y_min, y_max]` lateral corridor bounds (`m`) of the upcoming gate.
    - `after_next_gate_rel` `(2,)`: Lookahead `[ds, dy]` displacement (`m`) to the gate after next (or finish center).
    - `gates_passed` `(1,)`: Count of slalom gates cleanly passed (`0..5`).
    - `finish_dist` `(1,)`: Remaining along-slope distance (`m`) to the `44.0 m` finish line.
    - `ski_edge_angles` `(2,)`: `[phi_left, phi_right]` — edging roll angles (`rad`) of the left and right skis relative to the snow surface normal (`> 0` left edge, `< 0` right edge).
    - `wind_vec` `(3,)`: Current 3D wind vector `[wx, wy, wz]` (`m/s`).

## Official Rules & Fouls
1. **`GATE_MISS_FOUL`**: When crossing any slalom gate plane (`s = gate_s`), pelvis, left foot, or right foot passes outside the gate corridor `[y_center - 0.75 m, y_center + 0.75 m]` (catching both missed gates and FIS straddles), or crossing finish without clearing all 5 gates.
2. **`COURSE_OUT_FOUL`**: Pelvis or either foot exits the blue-dyed piste boundary (`|y| > 4.0 m`).
3. **`FALL_DNF`**: Torso perpendicular height above the snow drops below `0.40 m`, any non-foot G1 body contacts `snow_piste`, or the skier fails to cross `s = 44.0 m` within `25.0 s`.

## Scoring
- **Raw metric**: Official finish time (`s`, **lower is better**, `higher_is_better=False`).
- **Medal thresholds**: Bronze `16.5 s` (400 pts), Silver `12.0 s` (650 pts), Gold `9.2 s` (850 pts), World Record anchor `7.8 s` (1000 pts).
- **Partial Progress (DNF)**: Non-disqualified DNF runs (`FALL_DNF` without `GATE_MISS_FOUL` or `COURSE_OUT_FOUL`) that clear at least 1 slalom gate receive smooth partial-progress credit based on gates passed and along-slope distance reached (`0.0` if 0 gates passed or disqualified).
- **Evaluation**: Best valid attempt across 5 seeds (1 nominal + 4 perturbed with deterministic 3D wind, snow glide/edge grip variation, and subtle initial stance jitter).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`12.0 s`, lower is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `16.5 s` (400 pts), Silver = `12.0 s` (650 pts), Gold = `9.2 s` (850 pts), World Record = `7.8 s` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
