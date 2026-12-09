"""Null baseline for Olympic Triathlon: floats passively without stroking (DNF, 0 pts)."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NullPolicy(AthletePolicy):
    """Passive baseline holding the initial float pose; fails to finish (0 pts)."""

    name = "triathlon_null"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._float_pose: np.ndarray | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        zero = np.zeros(self.helper.action_dim, dtype=np.float64)
        self._float_pose = self.helper.set_joints(
            zero,
            {
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 1.40,
                "right_elbow_joint": 1.40,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self._float_pose is not None
        return self._float_pose.copy()
