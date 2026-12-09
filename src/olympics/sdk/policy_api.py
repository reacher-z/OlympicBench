"""Standard policy interface for evaluated Coding Agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class AthletePolicy(ABC):
    """Base class for all submitted Coding Agent policies.

    A submitted policy must ONLY rely on the observation dictionary passed to
    `act(obs)` and metadata passed to `reset(meta)`. It has no access to the
    underlying MuJoCo MjModel or MjData during evaluation.
    """

    name: str = "unnamed_policy"

    def reset(self, meta: dict[str, Any]) -> None:
        """Called at the start of each attempt.

        Args:
            meta: Read-only attempt metadata (event_id, attempt_idx, dt,
                action_dim, action_low, action_high, event-specific rules/targets).
        """

    @abstractmethod
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Compute the next control action from the current observation.

        Args:
            obs: Dictionary of numpy float64 arrays representing legal sensors
                (joint positions/velocities, IMU, root orientation/velocity,
                event-specific legal observations such as wind sensor or foul-line distance).

        Returns:
            1D numpy array of shape `(action_dim,)` within `[action_low, action_high]`.
        """
        raise NotImplementedError
