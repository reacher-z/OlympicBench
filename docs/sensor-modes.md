# Real-Sensor Hard Mode

Every event runs in zero-overhead **`standard`** mode by default and switches to hardware-realistic **Real-Sensor Hard Mode** (`olympics.core.sensor_wrapper`) with `--sensor-mode` or `OLYMPICS_SENSOR_MODE`:

| Mode | Aliases | Proprio / IMU Delay | Onboard Vision | Privileged World Coords |
| :--- | :--- | :---: | :--- | :---: |
| `standard` | `default`, `off` | `0 ms` | None | Kept (default) |
| `real_sensor` | `hard_proprio`, `proprio` | `40 ms` (2 steps) + noise & IMU bias drift | None | **Strictly stripped** |
| `real_sensor_vision` | `hard`, `vision` | `40 ms` (2 steps) + noise & IMU bias drift | `ego_head` RGB `128×96×3` @ 25 Hz (`60 ms` delay) | **Strictly stripped** |
| `real_sensor_rgbd` | `hard_rgbd`, `rgbd` | `40 ms` (2 steps) + noise & IMU bias drift | `ego_head` RGB + Metric Depth `128×96` @ 25 Hz (`60 ms` delay) | **Strictly stripped** |

- The hard modes add dual MEMS IMU noise with turn-on bias and random-walk drift, joint encoder noise, and an onboard head camera (`ego_rgb` / `ego_depth`).
- Observations pass a strict allowlist in all 19 events: `joint_pos`, `joint_vel`, dual MEMS `imu_sensors` / `torso_*` / `pelvis_*`, AHRS body-frame `projected_gravity` with no global yaw/XYZ, `foot_contacts`, vetted local audio/tactile/mechanical encoders, and optional `ego_rgb` / `ego_depth`. Everything else is removed.
- The Reference baselines are written for `standard` observations. In `real_sensor` mode, 18 of them read privileged keys that the mode strips, and the pole vault reference scores 0.
- All modes run on CPU; the Docker image renders the onboard camera with OSMesa.

Example (from the [Quick start](quickstart.md)):

```bash
olympics eval --event alpine_skiing --policy path/to/policy.py:SubmittedPolicy --isolated --sensor-mode real_sensor_vision
```
