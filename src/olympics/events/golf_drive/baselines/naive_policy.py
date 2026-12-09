"""Naive baseline for Golf Long Drive: simple uncompensated half-swing onto the fairway."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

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


class NaivePolicy(AthletePolicy):
    name = "golf_drive_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        t = float(obs["time"][0])
        base = self.helper.stand_action.copy()
        finish = self.helper.set_joints(base, _STANCE)

        # Modest uncompensated half-swing without stance-reach or wind adaptation
        back = self.helper.set_joints(
            finish,
            {
                "waist_yaw_joint": -0.78,
                "right_shoulder_roll_joint": -1.03,
                "right_shoulder_yaw_joint": -0.52,
                "right_shoulder_pitch_joint": 0.030,
                "right_wrist_yaw_joint": -0.80,
            },
        )
        follow = self.helper.set_joints(
            finish,
            {
                "waist_yaw_joint": 0.66,
                "right_shoulder_roll_joint": 1.03,
                "right_shoulder_yaw_joint": 0.62,
                "right_shoulder_pitch_joint": 0.030,
                "right_wrist_yaw_joint": 0.86,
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
