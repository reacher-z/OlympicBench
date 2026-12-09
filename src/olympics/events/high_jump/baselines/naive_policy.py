"""Naive baseline for High Jump: modest crouch-and-jump over the crossbar."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "high_jump_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._phase: str = "crouch"
        self._t_push: float = 999.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self._phase = "crouch"
        self._t_push = 999.0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        t = float(obs["time"][0])
        vx = float(obs["root_linvel"][0])
        base = self.helper.stand_action.copy()

        kc = 1.35
        crouch = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.62 * kc,
                "right_hip_pitch_joint": -0.62 * kc,
                "left_knee_joint": kc,
                "right_knee_joint": kc,
                "left_ankle_pitch_joint": -0.87,
                "right_ankle_pitch_joint": -0.87,
                "waist_pitch_joint": 0.48,
                "left_shoulder_pitch_joint": 1.30,
                "right_shoulder_pitch_joint": 1.30,
                "left_shoulder_roll_joint": 0.25,
                "right_shoulder_roll_joint": -0.25,
                "left_elbow_joint": 1.20,
                "right_elbow_joint": 1.20,
            },
        )
        push = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": 0.35,
                "right_hip_pitch_joint": 0.35,
                "left_knee_joint": -0.04,
                "right_knee_joint": -0.04,
                "left_ankle_pitch_joint": 0.48,
                "right_ankle_pitch_joint": 0.48,
                "waist_pitch_joint": -0.25,
                "left_shoulder_pitch_joint": -0.30,
                "right_shoulder_pitch_joint": -0.30,
                "left_shoulder_roll_joint": 0.30,
                "right_shoulder_roll_joint": -0.30,
                "left_elbow_joint": 1.20,
                "right_elbow_joint": 1.20,
            },
        )
        tuck = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -1.25,
                "right_hip_pitch_joint": -1.25,
                "left_knee_joint": 1.70,
                "right_knee_joint": 1.70,
                "left_ankle_pitch_joint": -0.55,
                "right_ankle_pitch_joint": -0.55,
                "waist_pitch_joint": 0.10,
                "left_shoulder_pitch_joint": -0.30,
                "right_shoulder_pitch_joint": -0.30,
                "left_shoulder_roll_joint": 0.30,
                "right_shoulder_roll_joint": -0.30,
                "left_elbow_joint": 1.20,
                "right_elbow_joint": 1.20,
            },
        )

        if self._phase == "crouch":
            act = self.helper.blend(base, crouch, t / 0.35)
            if t >= 0.35 and vx >= 0.70:
                self._phase = "push"
                self._t_push = t
        if self._phase == "push":
            dt = t - self._t_push
            act = self.helper.blend(crouch, push, dt / 0.02)
            if dt >= 0.14:
                self._phase = "tuck"
        if self._phase == "tuck":
            dt = t - (self._t_push + 0.14)
            act = self.helper.blend(push, tuck, dt / 0.04)
        return act
