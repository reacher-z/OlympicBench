"""Reference baseline for Golf Long Drive: full coordinated kinetic chain + pose/wind compensation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_NOMINAL_GOLFER_XY = np.array([0.359139, 0.473940], dtype=np.float64)
_NOMINAL_GOLFER_YAW = -1.980949
_NOMINAL_REACH = float(
    np.dot(
        -_NOMINAL_GOLFER_XY,
        np.array([math.cos(_NOMINAL_GOLFER_YAW), math.sin(_NOMINAL_GOLFER_YAW)]),
    )
)

_STANCE = {
    "left_hip_roll_joint": 0.08,
    "right_hip_roll_joint": -0.08,
    "left_ankle_roll_joint": -0.08,
    "right_ankle_roll_joint": 0.08,
    "left_hip_pitch_joint": -0.11,
    "right_hip_pitch_joint": -0.11,
    "left_knee_joint": 0.22,
    "right_knee_joint": 0.22,
    "left_ankle_pitch_joint": -0.13,
    "right_ankle_pitch_joint": -0.13,
}


class ReferencePolicy(AthletePolicy):
    name = "golf_drive_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._rsp_target: float | None = None
        self._yaw_adj: float = 0.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self._rsp_target = None
        self._yaw_adj = 0.0

    def _calibrate_from_obs(self, obs: dict[str, np.ndarray]) -> None:
        rpos = obs["root_pos"][:2]
        qw, qx, qy, qz = obs["root_quat"]
        yaw_now = math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz),
        )
        bpos = obs["ball_pos"][:2]
        rel = bpos - rpos
        fwd = np.array([math.cos(yaw_now), math.sin(yaw_now)], dtype=np.float64)
        reach_now = float(np.dot(rel, fwd))
        d_reach = reach_now - _NOMINAL_REACH

        # Adjust arm reach to square the sweet spot on perturbed stance seeds
        self._rsp_target = 0.018 + 1.0 * d_reach

        # Compensate initial yaw perturbation and crosswind drift
        wind_y = float(obs["wind"][1])
        self._yaw_adj = -(yaw_now - _NOMINAL_GOLFER_YAW) - 0.025 * wind_y

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        if self._rsp_target is None:
            self._calibrate_from_obs(obs)
        assert self._rsp_target is not None

        t = float(obs["time"][0])
        base = self.helper.stand_action.copy()
        finish = self.helper.set_joints(base, _STANCE)

        # Deep full-body coil: waist yaw + shoulder roll/yaw + wrist cock
        back = self.helper.set_joints(
            finish,
            {
                "waist_yaw_joint": -0.80 + self._yaw_adj,
                "right_shoulder_roll_joint": -1.05,
                "right_shoulder_yaw_joint": -0.55,
                "right_shoulder_pitch_joint": self._rsp_target,
                "right_wrist_yaw_joint": -0.85,
            },
        )

        # Explosive kinetic-chain downswing: waist -> shoulder -> wrist release
        follow = self.helper.set_joints(
            finish,
            {
                "waist_yaw_joint": 0.68 + self._yaw_adj,
                "right_shoulder_roll_joint": 1.05,
                "right_shoulder_yaw_joint": 0.65,
                "right_shoulder_pitch_joint": self._rsp_target,
                "right_wrist_yaw_joint": 0.90,
            },
        )

        back_t = 0.56
        swing_dur = 0.22
        ramp_t = 0.06
        if t < back_t:
            return self.helper.blend(base, back, t / (back_t * 0.85))
        if t < back_t + swing_dur:
            return self.helper.blend(back, follow, (t - back_t) / ramp_t)
        return self.helper.blend(follow, finish, (t - (back_t + swing_dur)) / 0.60)


SubmittedPolicy = ReferencePolicy
