# Golf Long Drive (`golf_drive`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** standing on the tee box holding a G1-scaled 3D golf driver club (`0.82 m` shaft, `17°` loft titanium head) to strike a regulation freejoint golf ball (`45.9 g`, `radius = 0.02135 m`) perched on a tee as far as possible down a `24 m` wide green fairway under realistic dimpled-ball drag (`Cd0 = 0.24`), Magnus backspin lift, and stochastic wind.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors: `ball_pos`, `ball_vel`, `ball_spin`, `clubhead_pos`, `clubhead_vel`, `tee_pos`, `struck`, `fairway_half_width`, `wind`.

## Official Rules & Fouls
1. **`OUT_OF_BOUNDS_FOUL`**: The golf ball's first ground/fairway carry impact must land inside the fairway corridor (`|y| <= 12.0 m`) and beyond `x > 1.0 m`.
2. **`TEE_BOX_FALL_FOUL`**: The athlete must remain upright (`torso_z >= 0.38 m`) and keep their body and planted feet inside the tee box (`x in [-0.80, 1.20]`, `y in [-0.60, 1.40]`) throughout the swing and follow-through.
3. **`NO_STRIKE_FOUL`**: The ball must be struck cleanly off the tee and complete its first carry landing within `8.0 s`.

## Scoring
- **Raw metric**: Forward fairway carry distance `x` (m) to the ball's first fairway landing impact (higher is better).
- **Medal thresholds**: Bronze `30.0 m` (400 pts), Silver `80.0 m` (650 pts), Gold `120.0 m` (850 pts), World Record anchor `175.0 m` (1000 pts).
- **Evaluation**: Best valid attempt across 5 seeds (`0, 101, 202, 303, 404` — 1 nominal + 4 perturbed with wind and initial-stance jitter).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`80.0 m`, higher is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `30.0 m` (400 pts), Silver = `80.0 m` (650 pts), Gold = `120.0 m` (850 pts), World Record = `175.0 m` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
