"""Starter standing balance & joint-indexing helper for Unitree G1 (43 DoF)."""

from __future__ import annotations

from typing import Any

import numpy as np


class G1StandingHelper:
    """Clean helper exposing named joint indexing and nominal standing targets for G1."""

    def __init__(self, meta: dict[str, Any]) -> None:
        self.action_dim = int(meta["action_dim"])
        self.nu = int(meta["nu"])
        self.low = np.asarray(meta["action_low"], dtype=np.float64)
        self.high = np.asarray(meta["action_high"], dtype=np.float64)
        self.names: list[str] = list(meta["actuator_names"])
        self.name_to_idx: dict[str, int] = {n: i for i, n in enumerate(self.names)}
        self.stand_action = np.zeros(self.action_dim, dtype=np.float64)
        self._init_nominal_stand()

    def _init_nominal_stand(self) -> None:
        # Matches G1 Menagerie stand keyframe (clamped safely inside ctrlrange)
        defaults = {
            "left_shoulder_roll_joint": 0.2,
            "left_elbow_joint": 1.28,
            "right_shoulder_roll_joint": -0.2,
            "right_elbow_joint": 1.28,
            "left_hand_thumb_1_joint": 1.04,
            "right_hand_thumb_1_joint": 1.04,
        }
        for k, v in defaults.items():
            if k in self.name_to_idx:
                self.stand_action[self.name_to_idx[k]] = v
        self.stand_action = np.clip(self.stand_action, self.low, self.high)

    def idx(self, joint_name: str) -> int:
        return self.name_to_idx[joint_name]

    def set_joints(self, action: np.ndarray, targets: dict[str, float]) -> np.ndarray:
        out = action.copy()
        for name, val in targets.items():
            if name in self.name_to_idx:
                i = self.name_to_idx[name]
                out[i] = float(np.clip(val, self.low[i], self.high[i]))
        return out

    def blend(self, base: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
        a = float(np.clip(alpha, 0.0, 1.0))
        return np.clip((1.0 - a) * base + a * target, self.low, self.high)
