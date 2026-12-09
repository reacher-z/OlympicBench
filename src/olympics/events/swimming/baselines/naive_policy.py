"""Naive baseline for Swimming: slow symmetric breaststroke + gentle kick (BRONZE tier)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "swimming_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._base_pose: np.ndarray | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        zero = np.zeros(self.helper.action_dim, dtype=np.float64)
        self._base_pose = self.helper.set_joints(
            zero,
            {
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 1.40,
                "right_elbow_joint": 1.40,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None and self._base_pose is not None
        t = float(obs["time"][0])

        # Compute yaw heading error from torso local +Z axis in world XY plane
        r_torso = obs["torso_xmat"].reshape(3, 3)
        heading = r_torso[:, 2]
        yaw_err = math.atan2(float(heading[1]), max(float(heading[0]), 0.1))
        y_err = float(obs["lane_offset_y"][0])

        # Closed-loop lane-centering steering (waist rudder + differential arm pull)
        current_y = float(obs["pool_current"][1])
        steer = float(np.clip(-2.1 * yaw_err - 1.0 * y_err - 2.4 * current_y, -0.55, 0.55))
        rudder = float(np.clip(-0.80 * steer, -0.45, 0.45))

        # Slow symmetric circular paddle (1.30 Hz) with modest recovery lift
        ph = 2.0 * math.pi * 1.30 * t
        scale_l = float(np.clip(1.0 - 0.35 * steer, 0.55, 1.05))
        scale_r = float(np.clip(1.0 + 0.35 * steer, 0.55, 1.05))
        sy_l = 1.60 * scale_l * math.cos(ph)
        sy_r = -1.60 * scale_r * math.cos(ph)
        sp = 0.90 - 0.70 * math.sin(ph)
        el = 0.65 if math.sin(ph) >= 0.0 else 0.95

        # Gentle alternating flutter kick (2.15 Hz)
        kph_l = 2.0 * math.pi * 2.15 * t
        kph_r = kph_l + math.pi

        targets = {
            "left_shoulder_roll_joint": 1.38,
            "right_shoulder_roll_joint": -1.38,
            "left_shoulder_yaw_joint": sy_l,
            "right_shoulder_yaw_joint": sy_r,
            "left_shoulder_pitch_joint": sp,
            "right_shoulder_pitch_joint": sp,
            "left_elbow_joint": el,
            "right_elbow_joint": el,
            "left_hip_pitch_joint": 0.36 * math.sin(kph_l),
            "right_hip_pitch_joint": 0.36 * math.sin(kph_r),
            "left_knee_joint": max(0.0, 0.32 + 0.28 * math.cos(kph_l)),
            "right_knee_joint": max(0.0, 0.32 + 0.28 * math.cos(kph_r)),
            "left_ankle_pitch_joint": 0.45,
            "right_ankle_pitch_joint": 0.45,
            "waist_roll_joint": rudder,
        }
        cmd = self.helper.set_joints(self._base_pose, targets)
        return self.helper.blend(self._base_pose, cmd, min(1.0, t / 0.30))
