"""Strong Reference baseline for High Jump: deep-crouch explosive takeoff, yaw compensation, aggressive hip/knee tuck, and torso arch/layout over the crossbar."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "high_jump_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._phase: str = "crouch"
        self._t_push: float = 999.0
        self._init_yaw: float | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self._phase = "crouch"
        self._t_push = 999.0
        self._init_yaw = None

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        if self._init_yaw is None:
            qw, qx, qy, qz = obs["root_quat"]
            self._init_yaw = float(
                np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            )

        t = float(obs["time"][0])
        vx = float(obs["root_linvel"][0])
        base = self.helper.stand_action.copy()
        yaw_comp = -0.60 * self._init_yaw

        kc = 1.45
        crouch = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.62 * kc,
                "right_hip_pitch_joint": -0.62 * kc,
                "left_knee_joint": kc,
                "right_knee_joint": kc,
                "left_ankle_pitch_joint": -0.87,
                "right_ankle_pitch_joint": -0.87,
                "waist_pitch_joint": 0.52,
                "waist_yaw_joint": yaw_comp,
                "left_shoulder_pitch_joint": 1.80,
                "right_shoulder_pitch_joint": 1.80,
                "left_shoulder_roll_joint": 0.50,
                "right_shoulder_roll_joint": -0.50,
                "left_elbow_joint": 1.20,
                "right_elbow_joint": 1.20,
            },
        )
        push = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": 0.45,
                "right_hip_pitch_joint": 0.45,
                "left_knee_joint": -0.08,
                "right_knee_joint": -0.08,
                "left_ankle_pitch_joint": 0.52,
                "right_ankle_pitch_joint": 0.52,
                "waist_pitch_joint": -0.52,
                "waist_yaw_joint": yaw_comp,
                "left_shoulder_pitch_joint": 2.50,
                "right_shoulder_pitch_joint": 2.50,
                "left_shoulder_roll_joint": 2.20,
                "right_shoulder_roll_joint": -2.20,
                "left_elbow_joint": 0.20,
                "right_elbow_joint": 0.20,
            },
        )
        tuck_layout = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -2.30,
                "right_hip_pitch_joint": -2.30,
                "left_knee_joint": 2.87,
                "right_knee_joint": 2.87,
                "left_ankle_pitch_joint": -0.87,
                "right_ankle_pitch_joint": -0.87,
                "waist_pitch_joint": -0.50,
                "waist_yaw_joint": yaw_comp,
                "left_shoulder_pitch_joint": 2.50,
                "right_shoulder_pitch_joint": 2.50,
                "left_shoulder_roll_joint": 2.20,
                "right_shoulder_roll_joint": -2.20,
                "left_elbow_joint": 0.20,
                "right_elbow_joint": 0.20,
            },
        )

        if self._phase == "crouch":
            act = self.helper.blend(base, crouch, t / 0.32)
            if t >= 0.32 and vx >= 0.68:
                self._phase = "push"
                self._t_push = t
        if self._phase == "push":
            dt = t - self._t_push
            act = self.helper.blend(crouch, push, dt / 0.04)
            if dt >= 0.14:
                self._phase = "tuck"
        if self._phase == "tuck":
            dt = t - (self._t_push + 0.14)
            act = self.helper.blend(push, tuck_layout, dt / 0.04)
        return act


SubmittedPolicy = ReferencePolicy
