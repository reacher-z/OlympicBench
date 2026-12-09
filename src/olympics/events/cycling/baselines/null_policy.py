"""Null baseline for Track Cycling: sits still without pedaling or balancing."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NullPolicy(AthletePolicy):
    name = "cycling_null"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._hold_action: np.ndarray | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self._hold_action = None

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        if self._hold_action is None:
            q = np.asarray(obs["joint_pos"], dtype=np.float64).copy()
            self._hold_action = np.clip(q, self.helper.low, self.helper.high)
        return self._hold_action.copy()
