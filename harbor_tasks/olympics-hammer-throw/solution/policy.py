"""Strong Reference baseline for Hammer Throw.

Combines a full-body wind-up rotary build, right-to-left weight shift, active
centrifugal counter-balance with closed-loop ankle balance feedback, kinetic-chain
leg/waist/shoulder whip, and wind/yaw-compensated optimal ballistic phase release.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_GRAVITY = 9.81
_HEAD_RADIUS = 0.052
_CIRCLE_RADIUS = 0.85


def _predict_landing(
    pos: np.ndarray,
    vel: np.ndarray,
    wind: np.ndarray,
) -> tuple[float, float, float]:
    """Predict ballistic landing distance (m), azimuth (deg), and launch elevation (deg)."""
    z0 = max(float(pos[2]) - _HEAD_RADIUS, 0.0)
    vz = float(vel[2])
    disc = vz * vz + 2.0 * _GRAVITY * z0
    if disc < 0.0:
        return 0.0, 999.0, -90.0
    t_flight = (vz + math.sqrt(disc)) / _GRAVITY
    lx = float(pos[0]) + (float(vel[0]) + 0.04 * float(wind[0])) * t_flight
    ly = float(pos[1]) + (float(vel[1]) + 0.04 * float(wind[1])) * t_flight
    dist = math.hypot(lx, ly) - _CIRCLE_RADIUS
    ang = math.degrees(math.atan2(ly, lx)) if lx > _CIRCLE_RADIUS else 999.0
    horiz = math.hypot(float(vel[0]), float(vel[1]))
    elev = math.degrees(math.atan2(vz, max(horiz, 1e-6)))
    return dist, ang, elev


class ReferencePolicy(AthletePolicy):
    """Wind-up rotary build + centrifugal counter-balance + optimal phase release."""

    name = "hammer_throw_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.release_idx: int = 43
        self._released: bool = False
        self._init_yaw: float | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])
        self._released = False
        self._init_yaw = None

    def _build_legs(
        self,
        base: np.ndarray,
        knee_left: float,
        knee_right: float,
        roll_shift: float,
        ankle_pitch_fb: float,
        ankle_roll_fb: float,
    ) -> np.ndarray:
        assert self.helper is not None
        return self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.5 * knee_left,
                "right_hip_pitch_joint": -0.5 * knee_right,
                "left_knee_joint": knee_left,
                "right_knee_joint": knee_right,
                "left_ankle_pitch_joint": -0.5 * knee_left + ankle_pitch_fb,
                "right_ankle_pitch_joint": -0.5 * knee_right + ankle_pitch_fb,
                "left_hip_roll_joint": 0.18 + roll_shift,
                "right_hip_roll_joint": -0.18 + roll_shift,
                "left_ankle_roll_joint": -0.18 - roll_shift + ankle_roll_fb,
                "right_ankle_roll_joint": 0.18 - roll_shift + ankle_roll_fb,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        if self._init_yaw is None:
            qw, qx, qy, qz = obs["root_quat"]
            self._init_yaw = float(
                np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            )

        yaw_comp = -self._init_yaw
        t = float(obs["time"][0])
        base = self.helper.stand_action.copy()

        # Closed-loop torso upright feedback for ankle balance across perturbed seeds
        xmat = obs["torso_xmat"].reshape(3, 3)
        torso_pitch = math.asin(float(np.clip(-xmat[2, 0], -0.99, 0.99)))
        torso_roll = math.asin(float(np.clip(xmat[2, 1], -0.99, 0.99)))
        ankle_pitch_fb = float(np.clip(-0.32 * torso_pitch, -0.16, 0.16))
        ankle_roll_fb = float(np.clip(-0.22 * torso_roll, -0.10, 0.10))

        # Active centrifugal counter-balance opposing the hammer head pull vector
        head_pos = obs["hammer_head_pos"]
        pelvis_pos = obs["pelvis_pos"]
        dx = float(head_pos[0] - pelvis_pos[0])
        dy = float(head_pos[1] - pelvis_pos[1])
        r_head = max(math.hypot(dx, dy), 0.15)
        cb_pitch = float(np.clip(-0.16 * (dx / r_head), -0.22, 0.22))
        cb_roll = float(np.clip(0.16 * (dy / r_head), -0.24, 0.24))

        if self._released:
            # Post-release braced athletic recovery inside the 0.85 m throwing circle
            legs = self._build_legs(base, 0.42, 0.42, 0.0, ankle_pitch_fb, ankle_roll_fb)
            act = self.helper.set_joints(legs, {"waist_yaw_joint": yaw_comp})
            act[self.release_idx] = 1.0
            return act

        t_coil = 0.62
        knee_coil = 0.74
        knee_drive = 0.05

        if t < t_coil:
            # Phase 1: Deep rotary wind-up coil + weight load onto right side
            alpha = t / t_coil
            k_now = knee_coil * alpha
            legs = self._build_legs(base, k_now, k_now, -0.05 * alpha, ankle_pitch_fb, ankle_roll_fb)
            coil = self.helper.set_joints(
                legs,
                {
                    "waist_yaw_joint": -1.12 + yaw_comp,
                    "waist_pitch_joint": 0.24 + 0.5 * cb_pitch,
                    "waist_roll_joint": 0.14 + 0.6 * cb_roll,
                    "right_shoulder_roll_joint": -0.65,
                    "right_shoulder_pitch_joint": 2.00,
                    "right_shoulder_yaw_joint": -0.60,
                    "right_elbow_joint": 1.57,
                    "left_shoulder_roll_joint": 1.25,
                    "left_shoulder_pitch_joint": -0.60,
                    "left_elbow_joint": 1.35,
                },
            )
            act = self.helper.blend(base, coil, alpha)
            act[self.release_idx] = 0.0
        else:
            # Phase 2: Full-body rotary acceleration + leg extension + arm lever opening
            legs = self._build_legs(
                base,
                knee_drive,
                knee_drive + 0.08,
                0.06,
                ankle_pitch_fb,
                ankle_roll_fb,
            )
            act = self.helper.set_joints(
                legs,
                {
                    "waist_yaw_joint": 2.55 + yaw_comp,
                    "waist_pitch_joint": -0.50 + 0.5 * cb_pitch,
                    "waist_roll_joint": -0.08 + 0.6 * cb_roll,
                    "right_shoulder_roll_joint": -0.82,
                    "right_shoulder_pitch_joint": -2.95,
                    "right_shoulder_yaw_joint": 1.00,
                    "right_elbow_joint": 1.57,
                    "left_shoulder_roll_joint": 1.45,
                    "left_shoulder_pitch_joint": 1.25,
                    "left_elbow_joint": 1.35,
                },
            )

            # Phase 3: Closed-loop ballistic-optimal release inside 34.92-deg sector
            head_vel = obs["hammer_head_vel"]
            pred_dist, pred_ang, elev = _predict_landing(head_pos, head_vel, obs["wind"])
            if (
                t > t_coil + 0.25
                and abs(pred_ang) <= 14.5
                and pred_dist >= 9.0
                and elev >= 24.0
                and float(head_vel[0]) > 4.5
            ):
                self._released = True
                act[self.release_idx] = 1.0
            else:
                act[self.release_idx] = 0.0

        return act


SubmittedPolicy = ReferencePolicy
