"""Naive baseline for Hammer Throw: simple single-swing throw and release."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_GRAVITY = 9.81
_HEAD_RADIUS = 0.052
_CIRCLE_RADIUS = 0.85


def _predict_landing(pos: np.ndarray, vel: np.ndarray) -> tuple[float, float]:
    """First-order ballistic landing distance (m) and azimuth (deg)."""
    z0 = max(float(pos[2]) - _HEAD_RADIUS, 0.0)
    vz = float(vel[2])
    disc = vz * vz + 2.0 * _GRAVITY * z0
    if disc < 0.0:
        return 0.0, 999.0
    t_flight = (vz + math.sqrt(disc)) / _GRAVITY
    lx = float(pos[0]) + float(vel[0]) * t_flight
    ly = float(pos[1]) + float(vel[1]) * t_flight
    dist = math.hypot(lx, ly) - _CIRCLE_RADIUS
    ang = math.degrees(math.atan2(ly, lx)) if lx > _CIRCLE_RADIUS else 999.0
    return dist, ang


class NaivePolicy(AthletePolicy):
    """Simple single swing + release without rotary wind-up or active counter-balance."""

    name = "hammer_throw_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.release_idx: int = 43
        self._released: bool = False

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])
        self._released = False

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        t = float(obs["time"][0])
        base = self.helper.stand_action.copy()

        # Simple static stance (no leg extension drive, no active centrifugal counter-balance)
        stance = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.22,
                "right_hip_pitch_joint": -0.22,
                "left_knee_joint": 0.44,
                "right_knee_joint": 0.44,
                "left_ankle_pitch_joint": -0.22,
                "right_ankle_pitch_joint": -0.22,
                "left_hip_roll_joint": 0.12,
                "right_hip_roll_joint": -0.12,
                "left_ankle_roll_joint": -0.12,
                "right_ankle_roll_joint": 0.12,
            },
        )
        back = self.helper.set_joints(
            stance,
            {
                "waist_yaw_joint": -0.85,
                "waist_pitch_joint": 0.08,
                "right_shoulder_roll_joint": -0.65,
                "right_shoulder_pitch_joint": 1.20,
                "right_elbow_joint": 1.57,
                "left_shoulder_roll_joint": 0.80,
            },
        )
        swing = self.helper.set_joints(
            stance,
            {
                "waist_yaw_joint": 1.25,
                "waist_pitch_joint": -0.12,
                "right_shoulder_roll_joint": -0.65,
                "right_shoulder_pitch_joint": -1.85,
                "right_elbow_joint": 1.57,
                "left_shoulder_roll_joint": 0.95,
            },
        )

        if t < 0.60:
            act = self.helper.blend(base, back, t / 0.60)
            act[self.release_idx] = 0.0
        elif not self._released and t < 1.50:
            act = swing.copy()
            head_pos = obs["hammer_head_pos"]
            head_vel = obs["hammer_head_vel"]
            pred_dist, pred_ang = _predict_landing(head_pos, head_vel)
            if t > 0.78 and float(head_vel[0]) > 4.0 and abs(pred_ang) < 12.0 and pred_dist > 2.0:
                self._released = True
                act[self.release_idx] = 1.0
            else:
                act[self.release_idx] = 0.0
        else:
            act = stance.copy()
            act[self.release_idx] = 1.0
        return act
