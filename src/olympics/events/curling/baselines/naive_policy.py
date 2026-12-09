"""Naive baseline for Curling: fixed open-loop arm/waist push without ice compensation."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "curling_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.release_idx: int = 43
        self._base: np.ndarray | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])
        self._base = self.helper.set_joints(
            self.helper.stand_action,
            {
                "left_shoulder_pitch_joint": 0.2,
                "right_shoulder_pitch_joint": 0.2,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None and self._base is not None
        t = float(obs["time"][0])
        base = self._base

        # Simple fixed open-loop wind-up and push (ignores ice friction, drift, curl, and yaw)
        back = self.helper.set_joints(
            base,
            {
                "waist_yaw_joint": -0.34,
                "waist_pitch_joint": -0.08,
                "right_shoulder_pitch_joint": 0.40,
                "right_elbow_joint": 1.00,
                "left_shoulder_pitch_joint": -0.30,
            },
        )
        fwd = self.helper.set_joints(
            base,
            {
                "waist_yaw_joint": 0.22,
                "waist_pitch_joint": 0.32,
                "right_shoulder_pitch_joint": -0.90,
                "right_shoulder_roll_joint": -0.22,
                "right_elbow_joint": 1.66,
                "right_wrist_roll_joint": 0.06,
                "left_shoulder_pitch_joint": 0.78,
            },
        )

        if t < 0.45:
            act = self.helper.blend(base, back, t / 0.45)
            act[self.release_idx] = 0.0
        elif t < 0.56:
            act = fwd.copy()
            act[self.release_idx] = 0.0
        else:
            act = base.copy()
            act[self.release_idx] = 1.0
        return act
