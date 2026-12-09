# 25m Freestyle Swimming (`swimming`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** floating horizontally near the water surface (`z = 1.40 m`) to swim a **25.0 m short-course freestyle sprint** from `x = 0.80 m` to the electronic finish touch-pad at `x = 25.0 m` in the shortest possible time.

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors: `head_pos`, `distance_to_finish`, `lane_offset_y`, `lane_half_width`, `water_surface_z`, `pool_current`, `pool_length`.

## Physics & Hydrodynamics
- The pool spans `x ∈ [0.0, 25.0] m`, lane width `2.5 m` (`y ∈ [-1.25, +1.25] m`), water surface at `z = 1.40 m`, and pool floor at `z = 0.0 m`.
- Buoyancy, hull drag, and deterministic pool currents (`pool_current`) are modeled continuously via `HydrodynamicsHook`, paired with forearm/hand blade-element paddle drag (underwater pull vs. zero-drag above-water recovery) and oscillating-fin foot kick propulsion.

## Official Rules & Fouls
1. **`LANE_FOUL`**: Crossing outside the `2.5 m` lane boundary (`|y| > 1.25 m`) prior to touching the finish wall.
2. **`BOTTOM_WALK_FOUL`**: Any part of the robot descending below `z < 0.25 m` to touch or push off the pool bottom.
3. **`DNF`**: Failing to touch the finish wall (`x >= 25.0 m` with either palm, head, or torso) within `45.0 s`.

## Scoring
- **Raw metric**: Finish time in seconds (`s`, **lower is better**).
- **Medal thresholds**: Bronze `<= 26.5 s` (`400 pts`), Silver `<= 20.5 s` (`650 pts`), Gold `<= 17.5 s` (`850 pts`), World Record anchor `10.44 s` (`1000 pts`).
- **Evaluation**: Best valid attempt across 5 seeds (1 nominal + 4 perturbed with deterministic pool currents and slight starting pose variations).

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
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`20.5 s`, lower is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `26.5 s` (400 pts), Silver = `20.5 s` (650 pts), Gold = `17.5 s` (850 pts), World Record = `10.44 s` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
