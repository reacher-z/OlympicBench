# 10m Air Pistol Shooting (`shooting_pistol`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** standing behind the firing line (`x = 0.35 m`) in a strict **ISSF one-handed shooting stance** to fire a 5-shot precision series with an Olympic 10m air pistol at a circular ISSF target board `10.0 m` downrange (`x = 10.0 m`), maximizing the 5-shot cumulative decimal score (max `54.5 pts`).

## Observation & Action Space
- **Action (`dim=44`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
  - `action[43]`: Trigger command in `[0, 1]`. Setting `> 0.5` fires a shot whenever shots remain (`< 5`) and the `0.40 s` inter-shot cooldown has elapsed.
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `pistol_pos` (3), `pistol_quat` (4), `pistol_linvel` (3), `pistol_angvel` (3)
    - `muzzle_pos` (3), `muzzle_dir` (3) — true 3D muzzle world position & barrel axis unit vector
    - `target_center` (3), `target_ring_width` (1), `firing_line_x` (1)
    - `shots_fired` (1), `shots_remaining` (1), `cooldown_remaining` (1)
    - `total_score` (1), `last_shot_score` (1), `last_shot_offset_yz` (2)

## Ballistics & Recoil Physics
- Each shot launches a `.177` air-pistol pellet from `muzzle_pos` along `muzzle_dir` at `160.0 m/s` (plus instantaneous pistol velocity) under standard Earth gravity (`g = 9.81 m/s²`), producing realistic ballistic drop (~`16 mm` over `10 m`) that must be compensated in elevation.
- Firing applies a micro-recoil impulse (backward kick + upward muzzle-flip torque) to the pistol and right wrist via `data.xfrc_applied`, requiring active post-shot stabilization before pulling the trigger again.
- Non-nominal seeds perturb both the target center `(y_target, z_target)` and G1's initial stance/posture so open-loop memorization fails.

## Official Rules & Fouls
1. **`LINE_FOUL`**: Neither foot may cross the firing line (`x > 0.35 m`).
2. **`FALL_FOUL`**: Torso height must remain above `0.38 m`.
3. **`TWO_HAND_FOUL`**: Strict ISSF one-handed stance — the left hand/palm may not contact or support the pistol or right wrist (`separation < 0.145 m` or direct contact).
4. **`NO_SHOTS_FOUL`**: At least 1 shot must be fired before the `10.0 s` episode limit.

## Scoring
- **Raw metric**: Sum of up to 5 ISSF decimal ring scores (`pts`, max `54.5 pts`), where each shot scores from `10.9` at dead center down to `1.0` at the outer 1-ring (`10 × 25 mm = 0.25 m` radius) and `0.0` outside.
- **Thresholds**: Bronze `22.0 pts` (400), Silver `36.0 pts` (650), Gold `46.0 pts` (850), World Record anchor `53.8 pts` (1000).
- **Evaluation**: Best valid attempt across 5 seeds `(0, 101, 202, 303, 404)` (1 nominal + 4 perturbed).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`36.0 pts`, higher is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `22.0 pts` (400 pts), Silver = `36.0 pts` (650 pts), Gold = `46.0 pts` (850 pts), World Record = `53.8 pts` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
