# 110m Hurdles (`hurdles_110m`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** to sprint a G1-scaled `22.0 m` synthetic track lane (`width = 1.22 m`) and clear **5 toppleable L-shaped weighted Olympic hurdles** (`x = 4.0, 7.5, 11.0, 14.5, 18.0 m`, height `0.26 m`) in the shortest possible time after the starting gun fires.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `next_hurdle_dist` (1,): Signed horizontal distance (`m`) from pelvis to the upcoming/active hurdle (remains signed down to `-0.35 m` past each hurdle for trail-leg feedback; `99.0` after the final hurdle).
    - `next_hurdle_height` (1,): Crossbar height (`0.26 m`, or `0.0` after the final hurdle).
    - `hurdles_cleared` (1,): Count of passed hurdles that remain upright.
    - `hurdles_knocked` (1,): Count of hurdles knocked down or displaced.
    - `finish_dist` (1,): Remaining horizontal distance (`m`) to the `22.0 m` finish line.
    - `gun_fired` (1,): `0.0` while set at the start line, `1.0` once the starting gun fires.

## Official Rules & Fouls
1. **`FALSE_START`**: Moving pelvis or either foot forward by more than `0.08 m` before `gun_fired == 1.0`.
2. **`LANE_FOUL`**: Pelvis or grounded foot stepping outside the lane boundary (`|y| > 0.65 m`).
3. **`HURDLE_BYPASS_FOUL`**: Failing to stay centered in the lane over each hurdle plane (`|pelvis_y| > 0.45 m` or either foot `|y| > 0.54 m` when crossing a hurdle's `x` plane).
4. **`FALL_DNF`**: Torso height drops below `0.36 m` or the runner fails to cross `x = 22.0 m` within `40.0 s`.

> Per official Olympic hurdles rules, knocking a hurdle does **not** automatically disqualify the runner, but the weighted L-shaped hurdle physically topples forward, drains momentum, and is tracked in `metrics["hurdles_knocked"]`.

## Scoring
- **Raw metric**: Official finish time (`s`, `finish_time - gun_time`, **lower is better**, `higher_is_better=False`).
- **Evaluation**: Best valid attempt across 5 seeds (1 nominal + 4 perturbed with randomized starting-gun delay and subtle initial-pose jitter).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`16.0 s`, lower is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `24.0 s` (400 pts), Silver = `16.0 s` (650 pts), Gold = `11.5 s` (850 pts), World Record = `8.5 s` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
