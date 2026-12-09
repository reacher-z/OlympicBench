"""Null baseline for 10m Air Pistol Shooting: stands still and never pulls the trigger."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NullPolicy(AthletePolicy):
    name = "shooting_pistol_null"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.trigger_idx: int = 43

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.trigger_idx = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        act = self.helper.stand_action.copy()
        act[self.trigger_idx] = 0.0
        return act
