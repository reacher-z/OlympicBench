"""Naive baseline for Long Jump: simple standing broad jump from behind the takeoff board."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "long_jump_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._crouch: np.ndarray | None = None
        self._lean: np.ndarray | None = None
        self._push: np.ndarray | None = None
        self._land: np.ndarray | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        base = self.helper.stand_action

        self._crouch = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -1.107,
                "right_hip_pitch_joint": -1.107,
                "left_knee_joint": 1.288,
                "right_knee_joint": 1.288,
                "left_ankle_pitch_joint": -0.794,
                "right_ankle_pitch_joint": -0.794,
                "waist_pitch_joint": 0.386,
                "left_shoulder_pitch_joint": 1.260,
                "right_shoulder_pitch_joint": 1.260,
                "left_elbow_joint": 0.20,
                "right_elbow_joint": 0.20,
            },
        )
        self._lean = self.helper.set_joints(
            self._crouch,
            {
                "left_hip_pitch_joint": -1.200,
                "right_hip_pitch_joint": -1.200,
                "left_knee_joint": 1.774,
                "right_knee_joint": 1.774,
                "left_ankle_pitch_joint": -0.582,
                "right_ankle_pitch_joint": -0.582,
            },
        )
        self._push = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": 1.000,
                "right_hip_pitch_joint": 1.000,
                "left_knee_joint": 0.084,
                "right_knee_joint": 0.084,
                "left_ankle_pitch_joint": 0.474,
                "right_ankle_pitch_joint": 0.474,
                "waist_pitch_joint": -0.378,
                "left_shoulder_pitch_joint": -1.167,
                "right_shoulder_pitch_joint": -1.167,
                "left_elbow_joint": -0.30,
                "right_elbow_joint": -0.30,
            },
        )
        self._land = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -1.462,
                "right_hip_pitch_joint": -1.462,
                "left_knee_joint": 0.161,
                "right_knee_joint": 0.161,
                "left_ankle_pitch_joint": -0.30,
                "right_ankle_pitch_joint": -0.30,
                "waist_pitch_joint": 0.520,
                "left_shoulder_pitch_joint": -1.40,
                "right_shoulder_pitch_joint": -1.40,
                "left_elbow_joint": 0.10,
                "right_elbow_joint": 0.10,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert (
            self.helper is not None
            and self._crouch is not None
            and self._lean is not None
            and self._push is not None
            and self._land is not None
        )
        t = float(obs["time"][0])
        t_crouch = 0.325
        t_lean = 0.326
        t_push = 0.235

        if t < t_crouch:
            return self.helper.blend(self.helper.stand_action, self._crouch, t / t_crouch)
        if t < t_crouch + t_lean:
            return self.helper.blend(self._crouch, self._lean, (t - t_crouch) / t_lean)
        if t < t_crouch + t_lean + t_push:
            return self._push.copy()
        return self._land.copy()
