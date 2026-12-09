"""Null baseline for Alpine Skiing Slalom: holds default standing posture and fails."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NullPolicy(AthletePolicy):
    name = "alpine_skiing_null"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        return self.helper.stand_action.copy()
