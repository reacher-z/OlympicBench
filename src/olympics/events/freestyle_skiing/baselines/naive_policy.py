"""Naive baseline for Freestyle Skiing Big Air: balanced in-run, straight-air jump & clean stomp (BRONZE)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw


class NaivePolicy(AthletePolicy):
    """Carves cleanly down the Big Air in-run, executes a straight-air jump, and stomps a balanced landing."""

    name = "freestyle_skiing_naive"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self._takeoff_t: float | None = None
        self._landing_t: float | None = None
        self._knee_peak: float = 0.65

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        px = float(obs["pelvis_pos"][0])
        R_p = _quat_to_mat(obs["root_quat"])
        roll, pitch, _yaw = _mat_to_rpy(R_p)
        wx, wy, _wz = (float(v) for v in obs["root_angvel"])
        airborne = float(obs["airborne"][0]) > 0.5
        landed = float(obs["landed"][0]) > 0.5
        sa = float(obs["surface_slope_ahead"][0])
        theta_land = float(obs["landing_slope"][0])

        if airborne and self._takeoff_t is None:
            self._takeoff_t = t
        if landed and self._landing_t is None:
            self._landing_t = t

        act = self.h.stand_action.copy()
        updates: dict[str, float] = {
            "left_hand_thumb_1_joint": 0.0,
            "right_hand_thumb_1_joint": 0.0,
        }

        if not airborne and not landed:
            a = min(1.0, t / 0.25)
            lip_cue = float(np.clip((px + 1.6) / 1.6, 0.0, 1.0)) * 0.22
            tp = -sa - (0.02 if px > -12.1 else 0.0) + lip_cue
            u_p = -0.75 * (tp - pitch) + 0.12 * wy
            u_r = 0.22 * roll + 0.03 * wx
            updates.update(
                {
                    "left_hip_pitch_joint": a * (-0.35 + 0.45 * u_p),
                    "right_hip_pitch_joint": a * (-0.35 + 0.45 * u_p),
                    "left_knee_joint": a * 0.60,
                    "right_knee_joint": a * 0.60,
                    "left_ankle_pitch_joint": a * (-0.25 + 0.85 * u_p),
                    "right_ankle_pitch_joint": a * (-0.25 + 0.85 * u_p),
                    "left_hip_roll_joint": a * u_r,
                    "right_hip_roll_joint": a * u_r,
                    "left_ankle_roll_joint": -a * u_r,
                    "right_ankle_roll_joint": -a * u_r,
                    "waist_pitch_joint": a * (0.06 - 0.35 * u_p),
                }
            )
        elif airborne:
            t_air = t - (self._takeoff_t or t)
            n_w = np.array([-math.sin(theta_land), 0.0, math.cos(theta_land)], dtype=np.float64)
            n_b = R_p.T @ n_w
            rp = math.atan2(float(n_b[0]), float(n_b[2]))
            rr = math.atan2(float(n_b[1]), float(n_b[2]))
            ank_l = float(np.clip(rp + 0.40 - 0.65, -0.75, 0.45)) if t_air > 0.25 else -0.25
            updates.update(
                {
                    "left_hip_pitch_joint": -0.40,
                    "right_hip_pitch_joint": -0.40,
                    "left_knee_joint": 0.65,
                    "right_knee_joint": 0.65,
                    "left_ankle_pitch_joint": ank_l,
                    "right_ankle_pitch_joint": ank_l,
                    "left_ankle_roll_joint": float(np.clip(-rr, -0.24, 0.24)),
                    "right_ankle_roll_joint": float(np.clip(-rr, -0.24, 0.24)),
                    "waist_pitch_joint": 0.08,
                    "left_shoulder_roll_joint": 0.45,
                    "right_shoulder_roll_joint": -0.45,
                }
            )
        else:
            t_land = t - (self._landing_t or t)
            q_j = obs["joint_pos"]
            lk = self.h.idx("left_knee_joint")
            rk = self.h.idx("right_knee_joint")
            q_k = 0.5 * (float(q_j[lk]) + float(q_j[rk]))
            if t_land < 0.22:
                self._knee_peak = max(self._knee_peak, min(1.28, q_k + 0.05))
                knee_t = self._knee_peak
            else:
                rec = min(1.0, (t_land - 0.22) / 0.35)
                knee_t = (1.0 - rec) * self._knee_peak + rec * 0.62
            hip_t = -0.58 * knee_t
            ank_base = -0.42 * knee_t

            n_w = np.array([-math.sin(sa), 0.0, math.cos(sa)], dtype=np.float64)
            n_b = R_p.T @ n_w
            pe = math.atan2(float(n_b[0]), float(n_b[2]))
            re = math.atan2(float(n_b[1]), float(n_b[2]))
            u_p = -0.82 * pe + 0.14 * wy
            u_r = 0.24 * re + 0.04 * wx
            dk = float(np.clip(0.65 * re + 0.10 * wx, -0.30, 0.30))

            updates.update(
                {
                    "left_hip_pitch_joint": hip_t + 0.45 * u_p - 0.5 * dk,
                    "right_hip_pitch_joint": hip_t + 0.45 * u_p + 0.5 * dk,
                    "left_knee_joint": knee_t + dk,
                    "right_knee_joint": knee_t - dk,
                    "left_ankle_pitch_joint": ank_base + 0.85 * u_p - 0.5 * dk,
                    "right_ankle_pitch_joint": ank_base + 0.85 * u_p + 0.5 * dk,
                    "left_hip_roll_joint": u_r,
                    "right_hip_roll_joint": u_r,
                    "left_ankle_roll_joint": -u_r,
                    "right_ankle_roll_joint": -u_r,
                    "waist_pitch_joint": 0.08 - 0.30 * u_p,
                    "left_shoulder_roll_joint": 0.45,
                    "right_shoulder_roll_joint": -0.45,
                }
            )

        return self.h.set_joints(act, updates)
