"""Naive baseline for 10m Air Pistol Shooting: rough open-loop arm raise and timed 5-shot burst."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    """Raises right arm with coarse open-loop heading/elevation aim and fires 5 timed shots."""

    name = "shooting_pistol_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.trigger_idx: int = 43
        self._fire_times: tuple[float, ...] = (2.60, 3.15, 3.70, 4.25, 4.80)

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.trigger_idx = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        t = float(obs["time"][0])

        # Rough open-loop heading & elevation from pelvis pose toward target
        # (no muzzle feedback, no gravity-drop compensation, no balance/recoil recovery)
        qw, qx, qy, qz = obs["root_quat"]
        cur_yaw = float(
            math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        )
        target = obs["target_center"]
        root = obs["root_pos"]
        dx = max(1.0, float(target[0] - root[0] - 0.80))
        dy = float(target[1] - root[1] + 0.08)
        dz = float(target[2] - 1.11)

        yaw_angle = math.atan2(dy, dx) - cur_yaw
        pitch_angle = math.atan2(dz, dx)

        aim_pose = self.helper.set_joints(
            self.helper.stand_action,
            {
                "waist_yaw_joint": -0.205 + yaw_angle,
                "waist_pitch_joint": -0.06,
                "left_ankle_pitch_joint": 0.02,
                "right_ankle_pitch_joint": 0.02,
                "right_shoulder_pitch_joint": -1.555 - pitch_angle,
                "right_shoulder_roll_joint": -0.08,
                "right_shoulder_yaw_joint": 0.0,
                "right_elbow_joint": 1.48,
                "right_wrist_roll_joint": -0.22,
                "right_wrist_pitch_joint": 0.0,
                "right_wrist_yaw_joint": 0.0,
                "left_shoulder_pitch_joint": 0.55,
                "left_shoulder_roll_joint": 0.25,
                "left_elbow_joint": 1.25,
            },
        )

        alpha = min(1.0, t / 1.15)
        act = self.helper.blend(self.helper.stand_action, aim_pose, alpha)

        shots_fired = round(float(obs["shots_fired"][0]))
        trigger = 0.0
        if shots_fired < len(self._fire_times) and t >= self._fire_times[shots_fired]:
            trigger = 1.0
        act[self.trigger_idx] = trigger
        return act
