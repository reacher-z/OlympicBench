"""Tests for pluggable Real-Sensor Hard Mode (`olympics.core.sensor_wrapper`)."""

from __future__ import annotations

import numpy as np
import pytest

from olympics.core.registry import discover_events, make_event
from olympics.core.runner import evaluate_event, run_attempt
from olympics.core.sensor_wrapper import (
    FORBIDDEN_PRIVILEGED_KEYS,
    SensorConfig,
    sensor_config_from_mode,
)
from olympics.sdk.policy_api import AthletePolicy


class _StandPolicy(AthletePolicy):
    name = "test_stand_policy"

    def __init__(self) -> None:
        self._dim = 43
        self.last_obs: dict[str, np.ndarray] = {}
        self.meta: dict = {}

    def reset(self, meta: dict) -> None:
        self.meta = meta
        self._dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.last_obs = obs
        return np.zeros(self._dim, dtype=np.float64)


def test_standard_mode_is_zero_overhead_passthrough() -> None:
    ev_default = make_event("sprint_100m")
    ev_std = make_event("sprint_100m", sensor_config="standard")

    obs_a, meta_a = ev_default.reset(seed=0)
    obs_b, meta_b = ev_std.reset(seed=0)

    assert meta_a["sensor_mode"] == "standard"
    assert meta_b["sensor_mode"] == "standard"
    assert meta_a["sensor_config"]["enabled"] is False
    assert set(obs_a.keys()) == set(obs_b.keys())
    assert "root_pos" in obs_a
    assert "ego_rgb" not in obs_a
    for k in obs_a:
        np.testing.assert_array_equal(obs_a[k], obs_b[k])


@pytest.mark.parametrize("event_id", sorted(discover_events().keys()))
def test_zero_privileged_leakage_across_all_events(event_id: str) -> None:
    ev = make_event(event_id, sensor_config="real_sensor")
    try:
        obs, meta = ev.reset(seed=0)
        assert meta["sensor_mode"] == "real_sensor"
        assert meta["sensor_config"]["enabled"] is True

        # Step once to also test `process()` path
        zero_act = np.zeros(meta["action_dim"], dtype=np.float64)
        obs2, _, info = ev.step(zero_act)
        assert info["sensor_mode"] == "real_sensor"

        for snapshot in (obs, obs2):
            keys = set(snapshot.keys())
            leaked = keys & FORBIDDEN_PRIVILEGED_KEYS
            assert not leaked, f"{event_id}: leaked forbidden keys {leaked}"

            # Pattern defense-in-depth: no world positions, orientations, or ground-truth distances
            for k in keys:
                assert not k.startswith("root_"), f"{event_id}: leaked root key {k}"
                if k != "joint_pos":
                    assert not k.endswith("_pos"), f"{event_id}: leaked world pos key {k}"
                assert not k.endswith("_xmat"), f"{event_id}: leaked world xmat key {k}"
                assert not k.endswith("_quat"), f"{event_id}: leaked world quat key {k}"
                assert not k.endswith("_dist"), f"{event_id}: leaked ground-truth dist key {k}"
                assert not k.endswith("_rel"), f"{event_id}: leaked ground-truth rel key {k}"

            # Universal hardware sensor streams must always exist with valid shapes/values
            assert snapshot["time"].shape == (1,)
            assert snapshot["joint_pos"].shape == (43,)
            assert snapshot["joint_vel"].shape == (43,)
            assert snapshot["imu_sensors"].shape == (12,)
            assert snapshot["torso_gyro"].shape == (3,)
            assert snapshot["torso_accel"].shape == (3,)
            assert snapshot["pelvis_gyro"].shape == (3,)
            assert snapshot["pelvis_accel"].shape == (3,)
            assert snapshot["projected_gravity"].shape == (3,)
            assert abs(float(np.linalg.norm(snapshot["projected_gravity"])) - 1.0) < 1e-6
            assert snapshot["foot_contacts"].shape == (2,)
            assert set(snapshot["foot_contacts"].tolist()).issubset({0.0, 1.0})
    finally:
        ev.close()


def test_causal_observation_latency_and_mutation_safety() -> None:
    cfg = SensorConfig(
        mode="real_sensor",
        enabled=True,
        obs_delay_steps=3,
        enable_camera=False,
    )
    ev = make_event("sprint_100m", sensor_config=cfg)
    try:
        obs, meta = ev.reset(seed=0)
        dt = float(meta["control_dt"])
        assert abs(float(obs["time"][0]) - 0.0) < 1e-9

        # Mutate returned obs in-place to prove internal ring buffer is isolated
        obs["joint_pos"][:] = 999.0

        zero_act = np.zeros(meta["action_dim"], dtype=np.float64)
        observed_times = [float(obs["time"][0])]
        for step_idx in range(1, 7):
            step_obs, _, _ = ev.step(zero_act)
            assert float(np.max(np.abs(step_obs["joint_pos"]))) < 50.0
            observed_times.append(float(step_obs["time"][0]))

        # With delay=3: steps 0,1,2,3 observe t=0.0; step 4->1*dt, step 5->2*dt, step 6->3*dt
        expected = [0.0, 0.0, 0.0, 0.0, dt, 2.0 * dt, 3.0 * dt]
        np.testing.assert_allclose(observed_times, expected, atol=1e-6)
    finally:
        ev.close()


def test_deterministic_seeding_and_sensor_noise_presence() -> None:
    ev1 = make_event("alpine_skiing", sensor_config="real_sensor")
    ev2 = make_event("alpine_skiing", sensor_config="real_sensor")
    ev3 = make_event("alpine_skiing", sensor_config="real_sensor")
    try:
        o1, m1 = ev1.reset(seed=101)
        o2, _ = ev2.reset(seed=101)
        o3, _ = ev3.reset(seed=202)
        act = np.zeros(m1["action_dim"], dtype=np.float64)
        for _ in range(5):
            o1, _, _ = ev1.step(act)
            o2, _, _ = ev2.step(act)
            o3, _, _ = ev3.step(act)

        # Same seed -> bit-exact identical noise & bias trajectory
        for k in ("joint_pos", "joint_vel", "imu_sensors", "projected_gravity"):
            np.testing.assert_array_equal(o1[k], o2[k])

        # Different seed -> distinct noise & bias trajectory
        assert not np.allclose(o1["imu_sensors"], o3["imu_sensors"])
        assert not np.allclose(o1["joint_pos"], o3["joint_pos"])

        # Noise actually perturbs raw MuJoCo joint positions
        assert ev1.data is not None
        assert not np.allclose(o1["joint_pos"], ev1.data.qpos[7:50])
    finally:
        ev1.close()
        ev2.close()
        ev3.close()


def test_onboard_vision_rgb_and_rgbd_modes() -> None:
    cfg_rgb = SensorConfig(
        mode="real_sensor_vision",
        enabled=True,
        obs_delay_steps=1,
        camera_delay_steps=2,
        enable_camera=True,
        enable_depth=False,
        camera_width=64,
        camera_height=48,
        camera_stride=2,
        camera_noise_std=2.0,
    )
    ev = make_event("alpine_skiing", sensor_config=cfg_rgb)
    try:
        obs0, meta = ev.reset(seed=0)
        assert meta["sensor_config"]["camera"]["width"] == 64
        assert meta["sensor_config"]["camera"]["height"] == 48
        assert "ego_rgb" in obs0
        assert "ego_depth" not in obs0
        assert obs0["ego_rgb"].shape == (48, 64, 3)
        assert obs0["ego_rgb"].dtype == np.uint8
        assert float(obs0["ego_rgb"].std()) > 5.0

        act = np.zeros(meta["action_dim"], dtype=np.float64)
        obs1, _, _ = ev.step(act)
        obs2, _, _ = ev.step(act)
        # Because camera_delay_steps=2, steps 0, 1, 2 all observe the initial delayed frame
        np.testing.assert_array_equal(obs0["ego_rgb"], obs1["ego_rgb"])
        np.testing.assert_array_equal(obs0["ego_rgb"], obs2["ego_rgb"])
    finally:
        ev.close()

    # Verify optional RGB-D preset
    cfg_rgbd = SensorConfig(
        mode="real_sensor_rgbd",
        enabled=True,
        enable_camera=True,
        enable_depth=True,
        camera_width=48,
        camera_height=36,
        camera_stride=1,
    )
    ev_d = make_event("hurdles_110m", sensor_config=cfg_rgbd)
    try:
        obs_d, _ = ev_d.reset(seed=0)
        assert obs_d["ego_rgb"].shape == (36, 48, 3)
        assert obs_d["ego_depth"].shape == (36, 48)
        assert obs_d["ego_depth"].dtype == np.float32
        assert np.all(np.isfinite(obs_d["ego_depth"]))
        assert float(obs_d["ego_depth"].min()) >= cfg_rgbd.depth_min_m - 1e-6
        assert float(obs_d["ego_depth"].max()) <= cfg_rgbd.depth_max_m + 1e-6
    finally:
        ev_d.close()


def test_isolated_subprocess_and_env_var_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLYMPICS_SENSOR_MODE", "real_sensor")
    cfg_env = sensor_config_from_mode(None)
    assert cfg_env.enabled is True
    assert cfg_env.mode == "real_sensor"
    monkeypatch.delenv("OLYMPICS_SENSOR_MODE")

    # End-to-end isolated subprocess evaluation with Real-Sensor Vision mode
    res = evaluate_event(
        "shooting_pistol",
        "olympics.events.shooting_pistol.baselines.null_policy:NullPolicy",
        seeds=[0],
        isolated=True,
        sensor_mode=SensorConfig(
            mode="real_sensor_vision",
            enabled=True,
            enable_camera=True,
            camera_width=64,
            camera_height=48,
            camera_stride=4,
        ),
    )
    assert len(res.attempts) == 1
    assert res.attempts[0].integrity_ok is True
    assert res.attempts[0].metrics["sensor_mode"] == "real_sensor_vision"
    assert res.attempts[0].metrics["camera_enabled"] is True

    # In-process runner also attaches sensor telemetry cleanly
    ev = make_event("sprint_100m", sensor_config="hard_proprio")
    pol = _StandPolicy()
    att = run_attempt(ev, pol, seed=0)
    assert att.metrics["sensor_mode"] == "real_sensor"
    assert pol.meta["sensor_mode"] == "real_sensor"
    assert "root_pos" not in pol.last_obs
