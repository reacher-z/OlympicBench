"""Strong Reference baseline for Javelin Throw: full-body coil + pitch-aligned whip + yaw compensation."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "javelin_throw_reference"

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
        knee_c = 1.35

        # Full-body crouch coil + torso twist + pitch-cocked right arm
        coil = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.5 * knee_c,
                "right_hip_pitch_joint": -0.5 * knee_c,
                "left_knee_joint": knee_c,
                "right_knee_joint": knee_c,
                "left_ankle_pitch_joint": -0.5 * knee_c,
                "right_ankle_pitch_joint": -0.5 * knee_c,
                "waist_yaw_joint": -0.672 + yaw_comp,
                "waist_pitch_joint": 0.475,
                "right_shoulder_pitch_joint": 2.442,
                "right_shoulder_roll_joint": 0.172,
                "right_elbow_joint": -0.319,
                "right_wrist_pitch_joint": -0.80,
                "left_shoulder_pitch_joint": -0.50,
            },
        )

        # Kinetic-chain leg extension + waist whip + pitch-aligned arm & wrist delivery
        drive = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.131,
                "right_hip_pitch_joint": -0.131,
                "left_knee_joint": 0.0,
                "right_knee_joint": 0.0,
                "left_ankle_pitch_joint": 0.312,
                "right_ankle_pitch_joint": 0.312,
                "waist_yaw_joint": 0.290 + yaw_comp,
                "waist_pitch_joint": -0.227,
                "right_shoulder_pitch_joint": -2.222,
                "right_shoulder_roll_joint": -0.037,
                "right_elbow_joint": -0.506,
                "right_wrist_pitch_joint": -1.00,
                "left_shoulder_pitch_joint": 1.30,
            },
        )

        t_rel = 0.675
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
