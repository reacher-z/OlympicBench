"""Strong Reference baseline for Shot Put: optimized crouch + kinetic-chain drive + yaw compensation."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "shot_put_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.release_idx: int = 43
        self._init_yaw: float | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])
        self._init_yaw = None

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        if self._init_yaw is None:
            qw, qx, qy, qz = obs["root_quat"]
            self._init_yaw = float(
                np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            )

        t = float(obs["time"][0])
        base = self.helper.stand_action.copy()
        yaw_comp = -self._init_yaw
        knee_c = 1.10

        coil = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.5 * knee_c,
                "right_hip_pitch_joint": -0.5 * knee_c,
                "left_knee_joint": knee_c,
                "right_knee_joint": knee_c,
                "left_ankle_pitch_joint": -0.5 * knee_c,
                "right_ankle_pitch_joint": -0.5 * knee_c,
                "waist_yaw_joint": -0.465 + yaw_comp,
                "waist_pitch_joint": 0.363,
                "right_shoulder_pitch_joint": 1.359,
                "right_shoulder_roll_joint": 0.775,
                "right_elbow_joint": 0.045,
                "left_shoulder_pitch_joint": -0.40,
            },
        )

        drive = self.helper.set_joints(
            base,
            {
                "waist_yaw_joint": -0.916 + yaw_comp,
                "waist_pitch_joint": -0.52,
                "right_shoulder_pitch_joint": -1.797,
                "right_shoulder_roll_joint": -0.30,
                "right_elbow_joint": -1.04,
                "right_wrist_pitch_joint": -0.80,
                "left_shoulder_pitch_joint": 1.20,
            },
        )

        t_rel = 0.62
        if t < 0.45:
            act = self.helper.blend(base, coil, t / 0.45)
            act[self.release_idx] = 0.0
        elif t < t_rel + 0.12:
            act = drive.copy()
            act[self.release_idx] = 1.0 if t >= t_rel else 0.0
        else:
            act = base.copy()
            act[self.release_idx] = 1.0
        return act


SubmittedPolicy = ReferencePolicy
