"""Naive baseline for Javelin Throw: stationary single-arm throw with no leg drive."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "javelin_throw_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.release_idx: int = 43

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        t = float(obs["time"][0])
        base = self.helper.stand_action.copy()

        # Simple stationary arm drawback and forward throw (no leg crouch, no yaw compensation)
        back = self.helper.set_joints(
            base,
            {
                "waist_yaw_joint": -0.02,
                "right_shoulder_pitch_joint": 1.77,
                "right_shoulder_roll_joint": -0.03,
                "right_elbow_joint": -0.13,
                "right_wrist_pitch_joint": -0.35,
            },
        )
        fwd = self.helper.set_joints(
            base,
            {
                "waist_yaw_joint": 0.16,
                "right_shoulder_pitch_joint": -1.60,
                "right_shoulder_roll_joint": -0.35,
                "right_elbow_joint": -0.44,
                "right_wrist_pitch_joint": -0.29,
            },
        )

        t_rel = 0.65
        if t < 0.45:
            act = self.helper.blend(base, back, t / 0.45)
            act[self.release_idx] = 0.0
        elif t < t_rel + 0.12:
            act = fwd.copy()
            act[self.release_idx] = 1.0 if t >= t_rel else 0.0
        else:
            act = base.copy()
            act[self.release_idx] = 1.0
        return act
