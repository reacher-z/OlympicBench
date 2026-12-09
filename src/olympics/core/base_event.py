"""Base event contract for all OlympicBench events."""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from olympics.core.integrity import PhysicsIntegrityGuard
from olympics.core.sensor_wrapper import RealSensorWrapper, SensorConfig, sensor_config_from_mode


def derive_salted_seed(seed: int, nominal_seed: int = 0, salt: str | None = None) -> int:
    """Deterministically salt non-nominal seeds when `OLYMPICS_SEED_SALT` is set by verifier.

    Keeps the nominal seed (usually 0) untouched so public nominal debugging remains identical,
    while preventing agents from brute-forcing or overfitting held-out verifier perturbations.
    """
    effective_salt = os.environ.get("OLYMPICS_SEED_SALT", "") if salt is None else salt
    if not effective_salt or seed == nominal_seed:
        return int(seed)
    digest = hashlib.sha256(f"{effective_salt}:{seed}".encode()).digest()
    salted = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    if salted == nominal_seed:
        salted = (salted + 1) & 0x7FFFFFFF
    return int(salted)


@dataclass
class FoulRecord:
    time: float
    code: str
    message: str


@dataclass
class EventMeta:
    event_id: str
    name: str
    category: str  # throwing | track | jumping | aquatics | cycling | multisport
    unit: str  # m | s
    higher_is_better: bool
    max_episode_seconds: float
    control_dt: float = 0.02  # 50 Hz control rate
    physics_dt: float = 0.002  # 500 Hz physics rate (10 substeps per control step)
    n_attempts: int = 3
    nominal_seed: int = 0
    eval_seeds: tuple[int, ...] = (0, 101, 202, 303, 404)
    bronze_threshold: float = 0.0
    silver_threshold: float = 0.0
    gold_threshold: float = 0.0
    world_record_anchor: float = 0.0
    description: str = ""


@dataclass
class AttemptResult:
    event_id: str
    seed: int
    valid: bool
    raw_score: float
    unit: str
    higher_is_better: bool
    fouls: list[FoulRecord] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    sim_steps: int = 0
    integrity_ok: bool = True
    integrity_errors: list[str] = field(default_factory=list)
    partial_progress: float = 0.0


@dataclass
class EventResult:
    event_id: str
    policy_name: str
    attempts: list[AttemptResult]
    best_raw_score: float
    normalized_score: float
    medal: str
    valid_attempts: int
    total_attempts: int
    mean_raw_score: float | None = None
    std_raw_score: float | None = None
    mean_normalized_score: float = 0.0
    std_normalized_score: float = 0.0
    mean_cost_of_transport: float | None = None


class BaseOlympicEvent(ABC):
    """Unified base class for every 3D full-body Olympic event.

    Each event plugin lives in `src/olympics/events/<event_id>/event.py`,
    subclasses `BaseOlympicEvent`, and exports `EVENT_CLS`.
    """

    META: EventMeta

    def __init__(
        self,
        integrity_guard: PhysicsIntegrityGuard | None = None,
        sensor_config: SensorConfig | str | None = None,
    ) -> None:
        self.guard = integrity_guard or PhysicsIntegrityGuard()
        self.sensor_config: SensorConfig = sensor_config_from_mode(sensor_config)
        self.sensor_wrapper: RealSensorWrapper = RealSensorWrapper(self.sensor_config)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.seed: int = 0
        self._effective_seed: int = 0
        self.step_count: int = 0
        self.fouls: list[FoulRecord] = []
        self._terminated: bool = False
        self._extra_action_dim: int = 0
        self._action_low: np.ndarray = np.zeros(0, dtype=np.float64)
        self._action_high: np.ndarray = np.zeros(0, dtype=np.float64)
        self._mech_work_j: float = 0.0
        self._action_delta_sq_sum: float = 0.0
        self._action_delta_count: int = 0
        self._prev_action: np.ndarray | None = None
        self._start_pelvis_xy: np.ndarray | None = None
        self._pelvis_bid_telemetry: int = -1
        self._robot_mass_kg: float = 35.0

    @property
    def n_substeps(self) -> int:
        return max(1, round(self.META.control_dt / self.META.physics_dt))

    @property
    def action_dim(self) -> int:
        assert self.model is not None
        return int(self.model.nu + self._extra_action_dim)

    @property
    def action_low(self) -> np.ndarray:
        return self._action_low

    @property
    def action_high(self) -> np.ndarray:
        return self._action_high

    def record_foul(self, code: str, message: str) -> None:
        t = float(self.data.time) if self.data is not None else 0.0
        if not any(f.code == code for f in self.fouls):
            self.fouls.append(FoulRecord(time=t, code=code, message=message))

    def has_foul(self) -> bool:
        return len(self.fouls) > 0

    @abstractmethod
    def build_spec(self, seed: int) -> mujoco.MjSpec:
        """Build the complete MuJoCo MjSpec (G1 humanoid + arena + equipment)."""
        raise NotImplementedError

    def configure_extra_actions(self) -> tuple[np.ndarray, np.ndarray]:
        """Optional extra scalar action channels beyond MuJoCo actuators (e.g. grip release)."""
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        """Initialize qpos/qvel, hooks, and event tracking state after compile."""

    def apply_action(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        action: np.ndarray,
    ) -> None:
        """Map clipped action vector to `data.ctrl` and any extra channels."""
        data.ctrl[:] = action[: model.nu]

    def pre_substep(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        action: np.ndarray,
    ) -> None:
        """Called before every physics substep (`mj_step`). Apply custom external forces here."""

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Called after every physics substep (`mj_step`). Track contacts, fouls, and metrics."""

    @abstractmethod
    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        """Return strictly legal numpy observations for the policy."""
        raise NotImplementedError

    @abstractmethod
    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """Return True if the attempt has concluded (e.g. landed, crossed finish, fouled out)."""
        raise NotImplementedError

    @abstractmethod
    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        """Evaluate the final outcome of the attempt."""
        raise NotImplementedError

    def get_cameras(self) -> list[str]:
        """Named cameras defined in arena.xml for multi-angle replay rendering."""
        return ["broadcast"]

    def configure_sensors(self, sensor_config: SensorConfig | str | None) -> None:
        """Enable or reconfigure Real-Sensor Hard Mode on this event instance."""
        self.sensor_wrapper.close()
        self.sensor_config = sensor_config_from_mode(sensor_config)
        self.sensor_wrapper = RealSensorWrapper(self.sensor_config)

    def close(self) -> None:
        """Release any offscreen sensor renderers held by this event."""
        self.sensor_wrapper.close()

    def get_attempt_meta(self) -> dict[str, Any]:
        """Read-only metadata handed to `policy.reset(meta)`."""
        assert self.model is not None
        return {
            "event_id": self.META.event_id,
            "name": self.META.name,
            "category": self.META.category,
            "unit": self.META.unit,
            "higher_is_better": self.META.higher_is_better,
            "seed": self.seed,
            "control_dt": self.META.control_dt,
            "physics_dt": self.META.physics_dt,
            "max_episode_seconds": self.META.max_episode_seconds,
            "nu": int(self.model.nu),
            "action_dim": self.action_dim,
            "action_low": self.action_low.copy(),
            "action_high": self.action_high.copy(),
            "actuator_names": [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}"
                for i in range(self.model.nu)
            ],
            "sensor_mode": self.sensor_config.mode,
            "sensor_config": self.sensor_config.to_public_dict(self.META.control_dt),
        }

    def get_hud_lines(self) -> list[str]:
        """Optional extra HUD lines rendered onto replay videos."""
        return []

    def _compute_action_bounds(self, model: mujoco.MjModel) -> None:
        low = np.full(model.nu, -1.0, dtype=np.float64)
        high = np.full(model.nu, 1.0, dtype=np.float64)
        for i in range(model.nu):
            if model.actuator_ctrllimited[i]:
                low[i] = float(model.actuator_ctrlrange[i, 0])
                high[i] = float(model.actuator_ctrlrange[i, 1])
            else:
                low[i] = -100.0
                high[i] = 100.0
        extra_low, extra_high = self.configure_extra_actions()
        self._extra_action_dim = int(extra_low.shape[0])
        self._action_low = np.concatenate([low, extra_low.astype(np.float64)])
        self._action_high = np.concatenate([high, extra_high.astype(np.float64)])

    def reset(self, seed: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self.seed = self.META.nominal_seed if seed is None else int(seed)
        self._effective_seed = derive_salted_seed(self.seed, nominal_seed=self.META.nominal_seed)
        self.step_count = 0
        self.fouls = []
        self._terminated = False
        self._mech_work_j = 0.0
        self._action_delta_sq_sum = 0.0
        self._action_delta_count = 0
        self._prev_action = None
        self._start_pelvis_xy = None
        self._pelvis_bid_telemetry = -1
        self._robot_mass_kg = 35.0
        self.guard.reset()

        spec = self.build_spec(self._effective_seed)
        spec.option.timestep = self.META.physics_dt
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._compute_action_bounds(self.model)

        self.on_reset(self.model, self.data, self._effective_seed)
        mujoco.mj_forward(self.model, self.data)
        self._pelvis_bid_telemetry = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )
        if self._pelvis_bid_telemetry >= 0:
            self._start_pelvis_xy = self.data.xpos[self._pelvis_bid_telemetry, :2].copy()
        # Approximate athlete mass (G1 bodies typically ~35 kg) for Cost-of-Transport
        from olympics.core.physics_hooks import is_g1_robot_body

        g1_mass = 0.0
        for bid in range(1, self.model.nbody):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if is_g1_robot_body(bname):
                g1_mass += float(self.model.body_mass[bid])
        if g1_mass > 5.0:
            self._robot_mass_kg = g1_mass

        self.guard.check_state(self.model, self.data)
        raw_obs = self.get_obs(self.model, self.data)
        obs = self.sensor_wrapper.reset(self.model, self.data, self._effective_seed, raw_obs)
        return obs, self.get_attempt_meta()

    def step(
        self,
        action: np.ndarray,
        policy_elapsed_ms: float = 0.0,
    ) -> tuple[dict[str, np.ndarray], bool, dict[str, Any]]:
        assert self.model is not None and self.data is not None
        clipped = self.guard.validate_action(
            action,
            expected_dim=self.action_dim,
            low=self.action_low,
            high=self.action_high,
            step_elapsed_ms=policy_elapsed_ms,
        )
        if self._prev_action is not None and clipped.shape == self._prev_action.shape:
            diff = clipped - self._prev_action
            self._action_delta_sq_sum += float(np.mean(diff * diff))
            self._action_delta_count += 1
        self._prev_action = clipped.copy()

        self.apply_action(self.model, self.data, clipped)

        for _ in range(self.n_substeps):
            self.data.xfrc_applied[:] = 0.0
            self.pre_substep(self.model, self.data, clipped)
            mujoco.mj_step(self.model, self.data)
            if self.model.nu > 0:
                power = float(np.sum(np.abs(self.data.actuator_force * self.data.actuator_velocity)))
                self._mech_work_j += power * float(self.model.opt.timestep)
            self.post_substep(self.model, self.data)
            if not self.guard.check_state(self.model, self.data):
                self._terminated = True
                break
            if self.is_terminated(self.model, self.data):
                self._terminated = True
                break

        self.step_count += 1
        if self.data.time >= self.META.max_episode_seconds:
            self._terminated = True

        raw_obs = self.get_obs(self.model, self.data)
        obs = self.sensor_wrapper.process(self.model, self.data, raw_obs, self.step_count)
        info = {
            "time": float(self.data.time),
            "fouls": len(self.fouls),
            "integrity_ok": self.guard.report.ok,
            "sensor_mode": self.sensor_config.mode,
        }
        return obs, self._terminated, info

    def finalize(self) -> AttemptResult:
        assert self.model is not None and self.data is not None
        res = self.judge(self.model, self.data)
        res.duration_s = float(self.data.time)
        res.sim_steps = int(self.step_count)
        res.integrity_ok = self.guard.report.ok
        res.integrity_errors = list(self.guard.report.errors)

        # Attach universal biomechanical efficiency & integrity telemetry
        g = abs(float(self.model.opt.gravity[2])) if self.model.opt.gravity[2] != 0.0 else 9.81
        travel_m = 0.0
        if self._pelvis_bid_telemetry >= 0 and self._start_pelvis_xy is not None:
            end_xy = self.data.xpos[self._pelvis_bid_telemetry, :2]
            travel_m = float(np.linalg.norm(end_xy - self._start_pelvis_xy))
        cot = self._mech_work_j / (self._robot_mass_kg * g * max(travel_m, 0.5))
        jitter_rms = (
            float(np.sqrt(self._action_delta_sq_sum / self._action_delta_count))
            if self._action_delta_count > 0
            else 0.0
        )
        res.metrics.setdefault("mechanical_work_j", round(self._mech_work_j, 2))
        res.metrics.setdefault("cost_of_transport", round(cot, 3))
        res.metrics.setdefault("action_jitter_rms", round(jitter_rms, 4))
        res.metrics.setdefault(
            "max_rigid_penetration_mm",
            round(self.guard.report.max_rigid_penetration_mm_seen, 2),
        )
        if self.guard.report.warnings:
            res.metrics.setdefault("integrity_warnings", list(self.guard.report.warnings))

        res.metrics.setdefault("sensor_mode", self.sensor_config.mode)
        if self.sensor_config.enabled:
            res.metrics.setdefault("obs_delay_steps", int(self.sensor_config.obs_delay_steps))
            res.metrics.setdefault("camera_enabled", bool(self.sensor_config.enable_camera))
        self.sensor_wrapper.close()

        res.partial_progress = float(np.clip(res.partial_progress, 0.0, 1.0))
        if not res.integrity_ok:
            res.valid = False
            res.raw_score = 0.0 if self.META.higher_is_better else float("inf")
            res.partial_progress = 0.0
        return res
