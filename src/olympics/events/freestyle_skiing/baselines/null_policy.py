"""Null baseline for Freestyle Skiing Big Air: holds static upright posture without ski balance."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NullPolicy(AthletePolicy):
    """Holds static standing joint targets without active ramp-slope balance or takeoff pop."""

    name = "freestyle_skiing_null"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.h.stand_action.copy()
