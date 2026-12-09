"""Pluggable Real-Sensor Hard Mode wrapper for OlympicBench.

Transforms privileged simulation observations into realistic onboard humanoid sensor
streams comparable to real Unitree G1 hardware deployments:
  1. Observation pipeline latency via causal ring buffers (separate proprio & vision delays).
  2. Joint encoder white noise (position & finite-difference velocity).
  3. Dual-IMU (torso + pelvis) gyro/accelerometer white noise, per-episode bias, and random-walk drift.
  4. Noisy body-frame projected gravity (onboard AHRS attitude estimate; zero global yaw or XYZ).
  5. Sole tactile contact sensors (`foot_contacts`) from MuJoCo contact forces.
  6. Onboard ego-centric head camera (`ego_rgb` uint8 and optional `ego_depth` float32)
     at configurable resolution, FPS stride, latency, and sensor shot noise.
  7. Strict allowlist sanitization that strips all privileged world-frame coordinates,
     root world poses/velocities, target/obstacle vectors, and wind/current ground truth.

In ``standard`` mode (default), the wrapper is a zero-overhead passthrough preserving
bit-for-bit compatibility with all existing evaluations and Harbor packages.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from collections import deque
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from olympics.core.robot_loader import G1_NU

# Strictly vetted non-privileged auxiliary signals an athlete/robot can legally sense
# via audio cues, tactile/force switches, electronic scoreboards, or mechanical encoders.
# Everything NOT in this allowlist (including any future event's custom *_pos / *_dist /
# target / obstacle / wind / world-frame keys) is automatically stripped in Real-Sensor mode.
LEGAL_AUDIO_REFEREE_KEYS: frozenset[str] = frozenset(
    {
        "gun_fired",
        "elapsed_sprint_time",
        "red_cards",
        "stage",
        "stage_time",
        "shots_fired",
        "shots_remaining",
        "cooldown_remaining",
        "last_shot_score",
        "last_shot_offset_yz",
        "total_score",
        "gates_passed",
    }
)

LEGAL_TACTILE_CONTACT_KEYS: frozenset[str] = frozenset(
    {
        "released",
        "struck",
        "pole_planted",
        "pole_released",
        "airborne",
        "landed",
        "left_contact",
        "right_contact",
        "bike_state",
    }
)

LOCAL_MECHANICAL_ENCODER_POS_KEYS: frozenset[str] = frozenset(
    {
        "crank_angle",
        "steer_angle",
    }
)

LOCAL_MECHANICAL_ENCODER_VEL_KEYS: frozenset[str] = frozenset(
    {
        "crank_vel",
        "steer_vel",
        "front_wheel_vel",
        "rear_wheel_vel",
    }
)

LEGAL_REAL_SENSOR_AUX_KEYS: frozenset[str] = (
    LEGAL_AUDIO_REFEREE_KEYS
    | LEGAL_TACTILE_CONTACT_KEYS
    | LOCAL_MECHANICAL_ENCODER_POS_KEYS
    | LOCAL_MECHANICAL_ENCODER_VEL_KEYS
)

# Canonical privileged world-state keys that must NEVER appear when strip_privileged_state=True.
FORBIDDEN_PRIVILEGED_KEYS: frozenset[str] = frozenset(
    {
        "root_pos",
        "root_quat",
        "root_linvel",
        "root_angvel",
        "pelvis_pos",
        "torso_pos",
        "torso_xmat",
        "left_foot_pos",
        "right_foot_pos",
        "left_palm_pos",
        "right_palm_pos",
        "head_pos",
        "next_gate_rel",
        "after_next_gate_rel",
        "next_gate_bounds",
        "finish_dist",
        "dist_to_finish",
        "distance_to_finish",
        "finish_x",
        "target_center",
        "target_button",
        "bar_pos",
        "dist_to_bar",
        "next_hurdle_dist",
        "board_dist",
        "ball_pos",
        "ball_vel",
        "shot_pos",
        "discus_pos",
        "javelin_pos",
        "hammer_head_pos",
        "stone_pos",
        "bike_pos",
        "wind",
        "wind_vec",
        "pool_current",
    }
)

VALID_SENSOR_MODES: tuple[str, ...] = (
    "standard",
    "real_sensor",
    "real_sensor_vision",
    "real_sensor_rgbd",
)

_MODE_ALIASES: dict[str, str] = {
    "standard": "standard",
    "default": "standard",
    "off": "standard",
    "real_sensor": "real_sensor",
    "hard_proprio": "real_sensor",
    "proprio": "real_sensor",
    "real_sensor_vision": "real_sensor_vision",
    "hard": "real_sensor_vision",
    "vision": "real_sensor_vision",
    "real_sensor_rgbd": "real_sensor_rgbd",
    "hard_rgbd": "real_sensor_rgbd",
    "rgbd": "real_sensor_rgbd",
}


@dataclass(frozen=True)
class SensorConfig:
    """Configuration for Real-Sensor Hard Mode."""

    mode: str = "standard"
    enabled: bool = False
    strip_privileged_state: bool = True

    # Causal pipeline latency in control steps (at 50 Hz, 1 step = 20 ms)
    obs_delay_steps: int = 2
    camera_delay_steps: int | None = 3

    # Proprioception encoder white noise
    joint_pos_noise_std: float = 0.005  # rad (~0.29 deg)
    joint_vel_noise_std: float = 0.05  # rad/s

    # Dual MEMS IMU noise, per-episode constant bias, and bias random walk
    imu_gyro_noise_std: float = 0.015  # rad/s
    imu_accel_noise_std: float = 0.15  # m/s^2
    imu_gyro_bias_std: float = 0.005  # rad/s initial turn-on bias
    imu_accel_bias_std: float = 0.05  # m/s^2 initial turn-on bias
    imu_bias_rw_std: float = 0.0005  # random walk std per control step

    # Onboard AHRS attitude estimation error for projected_gravity (pitch/roll only)
    orientation_noise_std: float = 0.015  # rad (~0.86 deg)

    # Tactile sole contact force threshold (N)
    foot_contact_force_n: float = 5.0

    # Onboard ego-centric camera (Unitree G1 head visor camera `ego_head`)
    enable_camera: bool = False
    enable_depth: bool = False
    camera_name: str = "ego_head"
    camera_width: int = 128
    camera_height: int = 96
    camera_stride: int = 2  # render every N control steps (2 -> 25 Hz camera @ 50 Hz control)
    camera_noise_std: float = 2.0  # uint8 Gaussian pixel shot noise
    depth_noise_std: float = 0.015  # meters Gaussian depth noise
    depth_min_m: float = 0.05
    depth_max_m: float = 30.0

    # Keep vetted non-privileged audio/tactile/local-encoder scalar cues
    keep_legal_aux_signals: bool = True

    @property
    def effective_camera_delay_steps(self) -> int:
        if self.camera_delay_steps is not None:
            return max(0, int(self.camera_delay_steps))
        return max(0, int(self.obs_delay_steps))

    def to_public_dict(self, control_dt: float = 0.02) -> dict[str, Any]:
        """Public sensor specification exposed to policies in `policy.reset(meta)`."""
        if not self.enabled:
            return {"mode": "standard", "enabled": False}
        info: dict[str, Any] = {
            "mode": self.mode,
            "enabled": True,
            "strip_privileged_state": self.strip_privileged_state,
            "obs_delay_steps": max(0, int(self.obs_delay_steps)),
            "obs_delay_ms": round(max(0, int(self.obs_delay_steps)) * control_dt * 1000.0, 1),
            "joint_pos_noise_std": self.joint_pos_noise_std,
            "joint_vel_noise_std": self.joint_vel_noise_std,
            "imu_gyro_noise_std": self.imu_gyro_noise_std,
            "imu_accel_noise_std": self.imu_accel_noise_std,
            "orientation_noise_std": self.orientation_noise_std,
            "enable_camera": self.enable_camera,
            "enable_depth": self.enable_depth,
        }
        if self.enable_camera:
            info["camera"] = {
                "name": self.camera_name,
                "width": self.camera_width,
                "height": self.camera_height,
                "stride": max(1, int(self.camera_stride)),
                "fps": round(1.0 / (control_dt * max(1, int(self.camera_stride))), 1),
                "delay_steps": self.effective_camera_delay_steps,
                "delay_ms": round(self.effective_camera_delay_steps * control_dt * 1000.0, 1),
                "fovy_deg": 65.0,
            }
        return info


def sensor_config_from_mode(mode: str | SensorConfig | None = None) -> SensorConfig:
    """Resolve a preset mode string, `SensorConfig`, or `OLYMPICS_SENSOR_MODE` env var."""
    if isinstance(mode, SensorConfig):
        return mode
    raw = os.environ.get("OLYMPICS_SENSOR_MODE", "standard") if mode is None else mode
    key = str(raw).strip().lower()
    if not key:
        key = "standard"
    canonical = _MODE_ALIASES.get(key)
    if canonical is None:
        valid = ", ".join(sorted(_MODE_ALIASES.keys()))
        raise ValueError(f"Unknown sensor mode '{raw}'. Valid modes/aliases: {valid}")

    if canonical == "standard":
        return SensorConfig(mode="standard", enabled=False)
    if canonical == "real_sensor":
        return SensorConfig(
            mode="real_sensor",
            enabled=True,
            strip_privileged_state=True,
            obs_delay_steps=2,
            camera_delay_steps=0,
            enable_camera=False,
            enable_depth=False,
        )
    if canonical == "real_sensor_vision":
        return SensorConfig(
            mode="real_sensor_vision",
            enabled=True,
            strip_privileged_state=True,
            obs_delay_steps=2,
            camera_delay_steps=3,
            enable_camera=True,
            enable_depth=False,
        )
    return SensorConfig(
        mode="real_sensor_rgbd",
        enabled=True,
        strip_privileged_state=True,
        obs_delay_steps=2,
        camera_delay_steps=3,
        enable_camera=True,
        enable_depth=True,
    )


def _derive_sensor_rng(effective_seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"olympics:real_sensor_v1:{effective_seed}".encode()).digest()
    seed_int = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed_int)


def _small_rotation_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrix for a small 3D attitude noise vector."""
    theta = float(np.linalg.norm(axis_angle))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = axis_angle / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    K = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _copy_obs_dict(obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in obs.items()}


class RealSensorWrapper:
    """Stateful per-episode realistic sensor pipeline attached to a `BaseOlympicEvent`."""

    def __init__(self, config: SensorConfig | None = None) -> None:
        self.config: SensorConfig = config or SensorConfig()
        self._rng: np.random.Generator = np.random.default_rng(0)
        self._proprio_buf: deque[dict[str, np.ndarray]] = deque(maxlen=1)
        self._vision_buf: deque[dict[str, np.ndarray]] = deque(maxlen=1)

        # Dual-IMU biases: [torso_gyro(3), torso_accel(3), pelvis_gyro(3), pelvis_accel(3)]
        self._imu_bias: np.ndarray = np.zeros(12, dtype=np.float64)

        # Cached MuJoCo IDs per compiled model
        self._torso_bid: int = -1
        self._left_foot_bids: set[int] = set()
        self._right_foot_bids: set[int] = set()
        self._robot_bids: set[int] = set()
        self._cam_id: int = -1

        # Offscreen renderers for onboard ego camera (lazy-created only if enable_camera=True)
        self._rgb_renderer: mujoco.Renderer | None = None
        self._depth_renderer: mujoco.Renderer | None = None
        self._last_rgb: np.ndarray | None = None
        self._last_depth: np.ndarray | None = None
        self._force_buf: np.ndarray = np.zeros(6, dtype=np.float64)

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def close(self) -> None:
        """Release any offscreen OpenGL renderer resources."""
        if self._rgb_renderer is not None:
            self._rgb_renderer.close()
            self._rgb_renderer = None
        if self._depth_renderer is not None:
            self._depth_renderer.close()
            self._depth_renderer = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _cache_model_ids(self, model: mujoco.MjModel) -> None:
        from olympics.core.physics_hooks import is_g1_robot_body

        self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self._torso_bid < 0:
            self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        self._left_foot_bids = set()
        self._right_foot_bids = set()
        self._robot_bids = set()
        for bid in range(1, model.nbody):
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
            if is_g1_robot_body(bname):
                self._robot_bids.add(bid)
            if "left" in bname and ("ankle" in bname or "foot" in bname or "ski" in bname):
                self._left_foot_bids.add(bid)
            if "right" in bname and ("ankle" in bname or "foot" in bname or "ski" in bname):
                self._right_foot_bids.add(bid)

        self._cam_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, self.config.camera_name
        )

    def reset(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        effective_seed: int,
        raw_obs: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Reset noise generators, IMU turn-on biases, renderers, and causal delay buffers."""
        self.close()
        if not self.config.enabled:
            return raw_obs

        self._rng = _derive_sensor_rng(effective_seed)
        self._cache_model_ids(model)

        # Sample realistic turn-on constant IMU biases per episode
        self._imu_bias = np.zeros(12, dtype=np.float64)
        self._imu_bias[0:3] = self._rng.normal(0.0, self.config.imu_gyro_bias_std, size=3)
        self._imu_bias[3:6] = self._rng.normal(0.0, self.config.imu_accel_bias_std, size=3)
        self._imu_bias[6:9] = self._rng.normal(0.0, self.config.imu_gyro_bias_std, size=3)
        self._imu_bias[9:12] = self._rng.normal(0.0, self.config.imu_accel_bias_std, size=3)

        self._last_rgb = None
        self._last_depth = None
        if self.config.enable_camera:
            if self._cam_id < 0:
                raise RuntimeError(
                    f"Onboard camera '{self.config.camera_name}' not found in compiled MuJoCo model. "
                    "Ensure load_g1_spec(add_ego_camera=True) was used."
                )
            self._rgb_renderer = mujoco.Renderer(
                model,
                height=self.config.camera_height,
                width=self.config.camera_width,
            )
            if self.config.enable_depth:
                self._depth_renderer = mujoco.Renderer(
                    model,
                    height=self.config.camera_height,
                    width=self.config.camera_width,
                )
                self._depth_renderer.enable_depth_rendering()

        p_delay = max(0, int(self.config.obs_delay_steps))
        v_delay = self.config.effective_camera_delay_steps

        proprio_0 = self._build_proprio_packet(model, data, raw_obs, update_bias_rw=False)
        self._proprio_buf = deque([proprio_0] * (p_delay + 1), maxlen=p_delay + 1)

        if self.config.enable_camera:
            vision_0 = self._build_vision_packet(data, step_idx=0)
            self._vision_buf = deque([vision_0] * (v_delay + 1), maxlen=v_delay + 1)
        else:
            self._vision_buf = deque(maxlen=1)

        return self._emit_delayed_obs()

    def process(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        raw_obs: dict[str, np.ndarray],
        step_idx: int,
    ) -> dict[str, np.ndarray]:
        """Process one control step through noise, sanitization, vision, and delay queues."""
        if not self.config.enabled:
            return raw_obs

        proprio = self._build_proprio_packet(model, data, raw_obs, update_bias_rw=True)
        self._proprio_buf.append(proprio)

        if self.config.enable_camera:
            vision = self._build_vision_packet(data, step_idx=step_idx)
            self._vision_buf.append(vision)

        return self._emit_delayed_obs()

    def _emit_delayed_obs(self) -> dict[str, np.ndarray]:
        out = _copy_obs_dict(self._proprio_buf[0])
        if self.config.enable_camera and len(self._vision_buf) > 0:
            for k, v in self._vision_buf[0].items():
                out[k] = v.copy()
        return out

    def _sense_foot_contacts(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        left_hit = 0.0
        right_hit = 0.0
        thresh = float(self.config.foot_contact_force_n)
        for c_idx in range(data.ncon):
            con = data.contact[c_idx]
            if con.dist > 0.005:
                continue
            b1 = int(model.geom_bodyid[con.geom1])
            b2 = int(model.geom_bodyid[con.geom2])
            # Require contact with an external surface (not self-collision between G1 links)
            b1_robot = b1 in self._robot_bids
            b2_robot = b2 in self._robot_bids
            if b1_robot and b2_robot:
                continue
            is_left = (b1 in self._left_foot_bids) or (b2 in self._left_foot_bids)
            is_right = (b1 in self._right_foot_bids) or (b2 in self._right_foot_bids)
            if not (is_left or is_right):
                continue
            mujoco.mj_contactForce(model, data, c_idx, self._force_buf)
            normal_force = float(self._force_buf[0])
            if normal_force >= thresh:
                if is_left:
                    left_hit = 1.0
                if is_right:
                    right_hit = 1.0
                if left_hit > 0.5 and right_hit > 0.5:
                    break
        return np.array([left_hit, right_hit], dtype=np.float64)

    def _build_proprio_packet(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        raw_obs: dict[str, np.ndarray],
        *,
        update_bias_rw: bool,
    ) -> dict[str, np.ndarray]:
        cfg = self.config

        # 1. Bias random walk on dual IMUs
        if update_bias_rw and cfg.imu_bias_rw_std > 0.0:
            self._imu_bias = self._imu_bias + self._rng.normal(0.0, cfg.imu_bias_rw_std, size=12)

        # 2. Joint encoders (strictly body-local proprioception)
        q_pos = data.qpos[7 : 7 + G1_NU].astype(np.float64, copy=True)
        q_vel = data.qvel[6 : 6 + G1_NU].astype(np.float64, copy=True)
        if cfg.joint_pos_noise_std > 0.0:
            q_pos = q_pos + self._rng.normal(0.0, cfg.joint_pos_noise_std, size=q_pos.shape)
        if cfg.joint_vel_noise_std > 0.0:
            q_vel = q_vel + self._rng.normal(0.0, cfg.joint_vel_noise_std, size=q_vel.shape)

        # 3. Dual hardware IMUs from MuJoCo sensordata
        imu_raw = np.zeros(12, dtype=np.float64)
        n_copy = min(12, int(model.nsensordata))
        if n_copy > 0:
            imu_raw[:n_copy] = data.sensordata[:n_copy]
        imu_noisy = imu_raw + self._imu_bias
        if cfg.imu_gyro_noise_std > 0.0:
            imu_noisy[0:3] += self._rng.normal(0.0, cfg.imu_gyro_noise_std, size=3)
            imu_noisy[6:9] += self._rng.normal(0.0, cfg.imu_gyro_noise_std, size=3)
        if cfg.imu_accel_noise_std > 0.0:
            imu_noisy[3:6] += self._rng.normal(0.0, cfg.imu_accel_noise_std, size=3)
            imu_noisy[9:12] += self._rng.normal(0.0, cfg.imu_accel_noise_std, size=3)

        # 4. Onboard AHRS projected gravity in torso frame (pitch & roll only, zero global yaw/XYZ)
        if self._torso_bid >= 0:
            rot_torso = data.xmat[self._torso_bid].reshape(3, 3)
            g_body = rot_torso.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            g_body = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if cfg.orientation_noise_std > 0.0:
            delta = self._rng.normal(0.0, cfg.orientation_noise_std, size=3)
            g_body = _small_rotation_matrix(delta) @ g_body
            norm = float(np.linalg.norm(g_body))
            if norm > 1e-12:
                g_body = g_body / norm

        # 5. Tactile foot contact sensors
        foot_contacts = self._sense_foot_contacts(model, data)

        # Assemble observation dictionary
        if cfg.strip_privileged_state:
            packet: dict[str, np.ndarray] = {
                "time": np.array([float(data.time)], dtype=np.float64),
                "joint_pos": q_pos,
                "joint_vel": q_vel,
                "imu_sensors": imu_noisy,
                "torso_gyro": imu_noisy[0:3].copy(),
                "torso_accel": imu_noisy[3:6].copy(),
                "pelvis_gyro": imu_noisy[6:9].copy(),
                "pelvis_accel": imu_noisy[9:12].copy(),
                "projected_gravity": g_body,
                "foot_contacts": foot_contacts,
            }
            if cfg.keep_legal_aux_signals:
                for k, v in raw_obs.items():
                    if k not in LEGAL_REAL_SENSOR_AUX_KEYS:
                        continue
                    arr = np.asarray(v, dtype=np.float64).copy()
                    if k in LOCAL_MECHANICAL_ENCODER_POS_KEYS and cfg.joint_pos_noise_std > 0.0:
                        arr = arr + self._rng.normal(0.0, cfg.joint_pos_noise_std, size=arr.shape)
                    elif k in LOCAL_MECHANICAL_ENCODER_VEL_KEYS and cfg.joint_vel_noise_std > 0.0:
                        arr = arr + self._rng.normal(0.0, cfg.joint_vel_noise_std, size=arr.shape)
                    packet[k] = arr
        else:
            # Non-stripping mode (for ablating noise + latency alone while keeping raw keys)
            packet = _copy_obs_dict(raw_obs)
            packet["time"] = np.array([float(data.time)], dtype=np.float64)
            packet["joint_pos"] = q_pos
            packet["joint_vel"] = q_vel
            packet["imu_sensors"] = imu_noisy
            packet["torso_gyro"] = imu_noisy[0:3].copy()
            packet["torso_accel"] = imu_noisy[3:6].copy()
            packet["pelvis_gyro"] = imu_noisy[6:9].copy()
            packet["pelvis_accel"] = imu_noisy[9:12].copy()
            packet["projected_gravity"] = g_body
            packet["foot_contacts"] = foot_contacts

        return packet

    def _build_vision_packet(self, data: mujoco.MjData, step_idx: int) -> dict[str, np.ndarray]:
        cfg = self.config
        stride = max(1, int(cfg.camera_stride))
        need_render = (self._last_rgb is None) or (step_idx % stride == 0)

        if need_render:
            assert self._rgb_renderer is not None
            self._rgb_renderer.update_scene(data, camera=self._cam_id)
            rgb = self._rgb_renderer.render()
            if cfg.camera_noise_std > 0.0:
                noisy = rgb.astype(np.float32) + self._rng.normal(
                    0.0, cfg.camera_noise_std, size=rgb.shape
                ).astype(np.float32)
                rgb = np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8)
            else:
                rgb = np.asarray(rgb, dtype=np.uint8).copy()
            self._last_rgb = rgb

            if cfg.enable_depth and self._depth_renderer is not None:
                self._depth_renderer.update_scene(data, camera=self._cam_id)
                depth = self._depth_renderer.render().astype(np.float32, copy=True)
                if cfg.depth_noise_std > 0.0:
                    depth = depth + self._rng.normal(
                        0.0, cfg.depth_noise_std, size=depth.shape
                    ).astype(np.float32)
                depth = np.clip(depth, cfg.depth_min_m, cfg.depth_max_m).astype(np.float32)
                self._last_depth = depth

        assert self._last_rgb is not None
        out: dict[str, np.ndarray] = {"ego_rgb": self._last_rgb.copy()}
        if cfg.enable_depth and self._last_depth is not None:
            out["ego_depth"] = self._last_depth.copy()
        return out
