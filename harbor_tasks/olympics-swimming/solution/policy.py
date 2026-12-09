"""Reference baseline for Swimming: high-efficiency alternating freestyle crawl (GOLD tier)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "swimming_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._base_pose: np.ndarray | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        zero = np.zeros(self.helper.action_dim, dtype=np.float64)
        self._base_pose = self.helper.set_joints(
            zero,
            {
                "left_shoulder_roll_joint": 1.48,
                "right_shoulder_roll_joint": -1.48,
                "left_elbow_joint": 0.30,
                "right_elbow_joint": 0.30,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None and self._base_pose is not None
        t = float(obs["time"][0])

        # Closed-loop heading, lane-centering, and pitch feedback from legal sensors
        r_torso = obs["torso_xmat"].reshape(3, 3)
        heading = r_torso[:, 2]
        yaw_err = math.atan2(float(heading[1]), max(float(heading[0]), 0.1))
        pitch_err = float(heading[2])
        y_err = float(obs["lane_offset_y"][0])
        current_y = float(obs["pool_current"][1])

        # Positive steer turns left (+Y); feed-forward compensates cross-current
        steer = float(np.clip(-2.2 * yaw_err - 1.05 * y_err - 2.5 * current_y, -0.55, 0.55))
        pitch_trim = float(np.clip(0.35 * pitch_err, -0.28, 0.28))

        targets: dict[str, float] = {
            # Prone waist_roll rotates around local +X (world -Z) -> crisp yaw steering
            "waist_roll_joint": float(np.clip(-0.80 * steer, -0.45, 0.45)),
            "waist_pitch_joint": pitch_trim,
        }

        # Alternating circular freestyle crawl (2.75 Hz):
        # Underwater pull phase (sin >= 0): shoulder_yaw sweeps wrist rapidly backward deep underwater
        # Above-water recovery phase (sin < 0): shoulder_pitch lifts arm clear above WATER_Z (zero drag)
        afreq = 2.75
        sp_pull = 0.05
        sp_rec = 1.95
        sp_mid = 0.5 * (sp_pull + sp_rec)
        sp_amp = 0.5 * (sp_rec - sp_pull)
        for side, sign, phase_off in (("left", 1.0, 0.0), ("right", -1.0, 0.5)):
            ph = 2.0 * math.pi * afreq * t + 2.0 * math.pi * phase_off
            scale = float(np.clip(1.0 - 0.35 * sign * steer, 0.55, 1.05))
            sy = sign * (2.60 * scale * math.cos(ph))
            sp = sp_mid - sp_amp * math.sin(ph)
            el = 0.08 if math.sin(ph) >= 0.0 else 0.72
            targets[f"{side}_shoulder_roll_joint"] = sign * 1.48
            targets[f"{side}_shoulder_yaw_joint"] = sy
            targets[f"{side}_shoulder_pitch_joint"] = sp
            targets[f"{side}_elbow_joint"] = el

        # Coordinated 6-beat flutter kick (4.50 Hz) with pitch stabilization trim
        kfreq = 4.50
        for side, phase_off in (("left", 0.0), ("right", math.pi)):
            ph = 2.0 * math.pi * kfreq * t + phase_off
            c = math.cos(ph)
            s = math.sin(ph)
            targets[f"{side}_hip_pitch_joint"] = 0.56 * s + 0.20 * pitch_trim
            targets[f"{side}_knee_joint"] = max(0.0, 0.46 + 0.40 * c)
            targets[f"{side}_ankle_pitch_joint"] = 0.50

        cmd = self.helper.set_joints(self._base_pose, targets)
        return self.helper.blend(self._base_pose, cmd, min(1.0, t / 0.25))


SubmittedPolicy = ReferencePolicy
