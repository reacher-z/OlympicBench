# Curling (`curling`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** to deliver a `3.0 kg` G1-scale Scottish granite curling stone down a pebbled Olympic ice sheet, curving past an opponent yellow guard stone and coming to rest as close as possible to the center **button** at `(x = 12.0 m, y = 0.0 m)` inside the concentric red/white/blue house rings (`1.83 m` outer radius).

## Observation & Action Space
- **Action (`dim=44`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
  - `action[43]`: Grip release command in `[0, 1]`. Setting `> 0.5` releases the curling stone from the right-hand delivery stick (one-shot).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `stone_pos` (3), `stone_vel` (3), `stone_angvel` (3): Player red curling stone kinematics (including vertical handle spin `omega_z`).
    - `guard_pos` (3), `guard_vel` (3): Opponent yellow guard stone kinematics.
    - `released` (1): `1.0` after release, `0.0` while gripped.
    - `target_button` (2): `[12.0, 0.0]` button coordinates (m).
    - `sheet_lines` (4): `[hog_line_x=2.0, back_line_x=14.0, side_board_y=2.2, house_outer_radius=1.83]`.
    - `ice_conditions` (3): `[ice_friction, curl_coeff, ice_drift]` per-seed pebbled ice sheet readings.

## Physics & Curl Mechanics
- Isotropic circular Coulomb friction (`mjCONE_ELLIPTIC`) on pebbled curling ice (`mu_ice ≈ 0.0084–0.0102`), with deterministic per-seed friction, curl strength, and subtle lateral pebble drift.
- While gripped, vertical handle rotation of G1's right wrist couples cleanly into stone Z-spin (`omega_z`) without tilting the stone.
- After release, spin induces a lateral curl force perpendicular to velocity (`F_curl ∝ c_curl * tanh(omega_z / 2) * v_hat_perp`), and real granite-on-granite collisions occur if the player stone contacts the opponent guard stone.

## Official Rules & Fouls
1. **`HOG_LINE_FOUL`**: Neither foot nor the stone may cross the hog line (`x > 2.0 m`) prior to release, and the delivered stone must completely cross the hog line (`final x >= 2.0 m`).
2. **`BACK_LINE_FOUL`**: Stone crosses past the back line (`x > 14.2 m`).
3. **`OUT_OF_BOUNDS_FOUL`**: Stone crosses the side boards (`|y| > 2.2 m`).
4. **`FALL_FOUL`**: Athlete torso drops below `z < 0.38 m` before releasing the stone.
5. **`NO_RELEASE`**: Stone is not released before the `20.0 s` time limit.

## Scoring
- **Raw metric (`pts`, higher is better)**: Precision draw accuracy score in `[0, 100]`:
  `score = max(0.0, 100.0 * (1.0 - dist_to_button / 2.5))`
  where `dist_to_button = hypot(x_final - 12.0, y_final - 0.0)`.
- **Medal thresholds**: Bronze `40.0 pts` (`1.50 m`), Silver `68.0 pts` (`0.80 m`), Gold `86.0 pts` (`0.35 m`), World Record anchor `99.5 pts` (`0.0125 m`).
- **Evaluation**: Best valid attempt across 5 seeds `(0, 101, 202, 303, 404)` (1 nominal + 4 perturbed with ice friction, curl strength, pebble drift, guard position, and initial stance jitter).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`68.0 pts`, higher is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `40.0 pts` (400 pts), Silver = `68.0 pts` (650 pts), Gold = `86.0 pts` (850 pts), World Record = `99.5 pts` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
