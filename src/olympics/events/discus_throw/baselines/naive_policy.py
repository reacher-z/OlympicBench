"""Naive baseline for Discus Throw: simple stationary arm sling into the sector."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "discus_throw_naive"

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

        # Simple stationary arm draw-back & forward sling (no crouch or full-body rotary drive)
        back = self.helper.set_joints(
            base,
            {
                "waist_yaw_joint": -0.30,
                "right_shoulder_pitch_joint": 1.10,
                "right_shoulder_roll_joint": -0.65,
                "right_elbow_joint": 1.45,
            },
        )
        sling = self.helper.set_joints(
            base,
            {
                "waist_yaw_joint": 0.35,
                "right_shoulder_pitch_joint": -1.70,
                "right_shoulder_roll_joint": -0.65,
                "right_elbow_joint": 1.45,
            },
        )

        t_rel = 0.70
        if t < 0.45:
            act = self.helper.blend(base, back, t / 0.45)
            act[self.release_idx] = 0.0
        elif t < t_rel + 0.14:
            act = sling.copy()
            act[self.release_idx] = 1.0 if t >= t_rel else 0.0
        else:
            act = base.copy()
            act[self.release_idx] = 1.0
        return act
