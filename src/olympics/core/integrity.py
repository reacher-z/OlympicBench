"""Physics Integrity Guard to catch exploits, NaNs, and numerical blowups."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class IntegrityReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    max_qvel_seen: float = 0.0
    max_body_speed_seen: float = 0.0
    max_rigid_penetration_mm_seen: float = 0.0
    step_timeouts: int = 0


_SOFT_OR_EQUIP_GEOM_TOKENS = (
    "mat",
    "sand",
    "pit",
    "pad",
    "foam",
    "shot",
    "discus",
    "javelin",
    "hammer",
    "pole",
)


class PhysicsIntegrityGuard:
    """Monitors MuJoCo state each step for physics explosions or illegal inputs."""

    def __init__(
        self,
        max_qvel: float = 120.0,
        max_body_speed: float = 80.0,
        max_ctrl_abs: float = 1e4,
        max_step_time_ms: float = 25.0,
        max_timeouts_allowed: int = 5,
        max_rigid_penetration_mm: float = 65.0,
        warn_rigid_penetration_mm: float = 35.0,
    ) -> None:
        self.max_qvel = max_qvel
        self.max_body_speed = max_body_speed
        self.max_ctrl_abs = max_ctrl_abs
        self.max_step_time_ms = max_step_time_ms
        self.max_timeouts_allowed = max_timeouts_allowed
        self.max_rigid_penetration_mm = max_rigid_penetration_mm
        self.warn_rigid_penetration_mm = warn_rigid_penetration_mm
        self._soft_geom_cache_key: tuple[int, int] | None = None
        self._soft_geom_ids: set[int] = set()
        self._pen_warned: bool = False
        self.report = IntegrityReport()

    def reset(self) -> None:
        self.report = IntegrityReport()
        self._soft_geom_cache_key = None
        self._soft_geom_ids = set()
        self._pen_warned = False

    def _get_soft_geom_ids(self, model: mujoco.MjModel) -> set[int]:
        key = (id(model), int(model.ngeom))
        if self._soft_geom_cache_key != key:
            soft: set[int] = set()
            for gid in range(model.ngeom):
                gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
                if any(tok in gname for tok in _SOFT_OR_EQUIP_GEOM_TOKENS):
                    soft.add(gid)
            self._soft_geom_ids = soft
            self._soft_geom_cache_key = key
        return self._soft_geom_ids

    def validate_action(
        self,
        action: np.ndarray,
        expected_dim: int,
        low: np.ndarray,
        high: np.ndarray,
        step_elapsed_ms: float = 0.0,
    ) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.shape[0] != expected_dim:
            self.report.ok = False
            self.report.errors.append(
                f"Action dim mismatch: got {arr.shape[0]}, expected {expected_dim}"
            )
            return np.zeros(expected_dim, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            self.report.ok = False
            self.report.errors.append("Action contains NaN or Inf")
            return np.zeros(expected_dim, dtype=np.float64)
        if np.max(np.abs(arr)) > self.max_ctrl_abs:
            self.report.ok = False
            self.report.errors.append(
                f"Action magnitude exceeds limit: {float(np.max(np.abs(arr))):.2f}"
            )
        if step_elapsed_ms > self.max_step_time_ms:
            self.report.step_timeouts += 1
            if self.report.step_timeouts > self.max_timeouts_allowed:
                self.report.ok = False
                self.report.errors.append(
                    f"Policy exceeded per-step time limit ({self.max_step_time_ms} ms) "
                    f"{self.report.step_timeouts} times"
                )
        return np.clip(arr, low, high)

    def check_state(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(data.qacc))
        ):
            self.report.ok = False
            self.report.errors.append(f"Non-finite MuJoCo state at t={data.time:.3f}s")
            return False

        if data.qvel.size > 0:
            max_qv = float(np.max(np.abs(data.qvel)))
            self.report.max_qvel_seen = max(self.report.max_qvel_seen, max_qv)
            if max_qv > self.max_qvel:
                self.report.ok = False
                self.report.errors.append(
                    f"Physics velocity explosion: max|qvel|={max_qv:.2f} > {self.max_qvel} at t={data.time:.3f}s"
                )
                return False

        # Check Cartesian linear speeds of bodies (skip world body 0)
        if model.nbody > 1:
            lin_speeds = np.linalg.norm(data.cvel[1:, 3:6], axis=1)
            max_spd = float(np.max(lin_speeds)) if lin_speeds.size else 0.0
            self.report.max_body_speed_seen = max(self.report.max_body_speed_seen, max_spd)
            if max_spd > self.max_body_speed:
                self.report.ok = False
                self.report.errors.append(
                    f"Body speed explosion: {max_spd:.2f} m/s > {self.max_body_speed} at t={data.time:.3f}s"
                )
                return False

        # Check rigid world-ground contact penetration depth to catch catapult/tunneling exploits
        if data.ncon > 0 and self.max_rigid_penetration_mm > 0.0:
            soft_ids = self._get_soft_geom_ids(model)
            for c_idx in range(data.ncon):
                con = data.contact[c_idx]
                dist = float(con.dist)
                if dist >= 0.0:
                    continue
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 in soft_ids or g2 in soft_ids:
                    continue
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                # Only check contacts involving rigid world/floor (body 0)
                if (b1 == 0) == (b2 == 0):
                    continue
                pen_mm = -dist * 1000.0
                self.report.max_rigid_penetration_mm_seen = max(
                    self.report.max_rigid_penetration_mm_seen,
                    pen_mm,
                )
                if pen_mm > self.warn_rigid_penetration_mm and not self._pen_warned:
                    self._pen_warned = True
                    self.report.warnings.append(
                        f"Elevated rigid ground penetration: {pen_mm:.1f} mm (> {self.warn_rigid_penetration_mm:.1f} mm) at t={data.time:.3f}s"
                    )
                if pen_mm > self.max_rigid_penetration_mm:
                    self.report.ok = False
                    self.report.errors.append(
                        f"Rigid penetration exploit: {pen_mm:.1f} mm > {self.max_rigid_penetration_mm:.1f} mm at t={data.time:.3f}s"
                    )
                    return False

        return self.report.ok
