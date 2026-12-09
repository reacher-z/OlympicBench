"""Null baseline for Pole Vault: stands on the runway holding the pole."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NullPolicy(AthletePolicy):
    name = "pole_vault_null"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.release_idx: int = 43

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        act = self.helper.set_joints(
            self.helper.stand_action,
            {
                "right_shoulder_pitch_joint": -1.00,
                "right_shoulder_roll_joint": 0.06,
                "right_elbow_joint": -0.10,
                "left_shoulder_pitch_joint": -1.00,
                "left_shoulder_roll_joint": -0.06,
                "left_elbow_joint": -0.10,
            },
        )
        act[self.release_idx] = 0.0
        return act
