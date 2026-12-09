"""Strong Reference baseline for Discus Throw: full-body rotary hip/waist/arm whip + yaw comp."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "discus_throw_reference"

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
        knee_c = 0.954

        # Phase 1: Deep athletic crouch & rotary hip/waist/extended-arm wind-up
        coil = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.5 * knee_c,
                "right_hip_pitch_joint": -0.5 * knee_c,
                "left_knee_joint": knee_c,
                "right_knee_joint": knee_c,
                "left_ankle_pitch_joint": -0.5 * knee_c,
                "right_ankle_pitch_joint": -0.5 * knee_c,
                "left_hip_yaw_joint": 0.161,
                "right_hip_yaw_joint": 0.161,
                "waist_yaw_joint": -0.946 + yaw_comp,
                "waist_pitch_joint": 0.52,
                "waist_roll_joint": 0.52,
                "right_shoulder_pitch_joint": 1.818,
                "right_shoulder_roll_joint": -1.53,
                "right_shoulder_yaw_joint": -0.43,
                "right_elbow_joint": 1.483,
                "right_wrist_roll_joint": -1.239,
                "right_wrist_pitch_joint": -0.453,
                "left_shoulder_pitch_joint": -0.45,
                "left_shoulder_roll_joint": 0.55,
            },
        )

        # Phase 2: Explosive kinetic-chain hip/waist/arm whip + wrist spin snap
        whip = self.helper.set_joints(
            base,
            {
                "left_hip_yaw_joint": 0.565,
                "right_hip_yaw_joint": 0.565,
                "waist_yaw_joint": 1.272 + yaw_comp,
                "waist_pitch_joint": 0.099,
                "waist_roll_joint": -0.432,
                "right_shoulder_pitch_joint": -1.92,
                "right_shoulder_roll_joint": -0.472,
                "right_shoulder_yaw_joint": 0.645,
                "right_elbow_joint": 1.567,
                "right_wrist_roll_joint": 0.099,
                "right_wrist_pitch_joint": 1.61,
                "left_shoulder_pitch_joint": 1.35,
                "left_shoulder_roll_joint": 0.15,
            },
        )

        t_rel = 0.605
        if t < 0.48:
            act = self.helper.blend(base, coil, t / 0.48)
            act[self.release_idx] = 0.0
        elif t < t_rel + 0.12:
            act = whip.copy()
            act[self.release_idx] = 1.0 if t >= t_rel else 0.0
        else:
            act = base.copy()
            act[self.release_idx] = 1.0
        return act


SubmittedPolicy = ReferencePolicy
