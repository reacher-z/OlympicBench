"""Strong Reference baseline for Long Jump: explosive crouch-spring + arm swing + forward landing tuck."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "long_jump_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._load_pose: np.ndarray | None = None
        self._coil_pose: np.ndarray | None = None
        self._drive_pose: np.ndarray | None = None
        self._flight_pike: np.ndarray | None = None
        self._landing_tuck: np.ndarray | None = None
        self._launched: bool = False
        self._landed: bool = False

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        base = self.helper.stand_action

        # Phase 1: Initial counter-movement crouch with arms cocked back
        self._load_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.9568,
                "right_hip_pitch_joint": -0.9568,
                "left_knee_joint": 0.8200,
                "right_knee_joint": 0.8200,
                "left_ankle_pitch_joint": -0.5845,
                "right_ankle_pitch_joint": -0.5845,
                "waist_pitch_joint": 0.3101,
                "left_shoulder_pitch_joint": 1.1558,
                "right_shoulder_pitch_joint": 1.1558,
                "left_elbow_joint": 0.10,
                "right_elbow_joint": 0.10,
            },
        )

        # Phase 2: Deep spring coil with forward CoM shift over the takeoff board
        self._coil_pose = self.helper.set_joints(
            self._load_pose,
            {
                "left_hip_pitch_joint": -1.7304,
                "right_hip_pitch_joint": -1.7304,
                "left_knee_joint": 2.5000,
                "right_knee_joint": 2.5000,
                "left_ankle_pitch_joint": -0.7263,
                "right_ankle_pitch_joint": -0.7263,
                "waist_pitch_joint": 0.2136,
            },
        )

        # Phase 3: Explosive full-body triple extension + upward-forward arm punch
        self._drive_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": 0.2753,
                "right_hip_pitch_joint": 0.2753,
                "left_knee_joint": 0.1772,
                "right_knee_joint": 0.1772,
                "left_ankle_pitch_joint": 0.3109,
                "right_ankle_pitch_joint": 0.3109,
                "waist_pitch_joint": -0.2743,
                "left_shoulder_pitch_joint": -1.8187,
                "right_shoulder_pitch_joint": -1.8187,
                "left_elbow_joint": -0.60,
                "right_elbow_joint": -0.60,
            },
        )

        # Phase 4: Airborne leg-extension pike reaching feet forward ahead of pelvis
        self._flight_pike = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -1.4101,
                "right_hip_pitch_joint": -1.4101,
                "left_knee_joint": 0.3394,
                "right_knee_joint": 0.3394,
                "left_ankle_pitch_joint": -0.30,
                "right_ankle_pitch_joint": -0.30,
                "waist_pitch_joint": 0.2344,
                "left_shoulder_pitch_joint": -1.2167,
                "right_shoulder_pitch_joint": -1.2167,
                "left_elbow_joint": -0.20,
                "right_elbow_joint": -0.20,
            },
        )

        # Phase 5: Forward landing tuck (drives torso & hands forward so feet leave rear-most mark)
        self._landing_tuck = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -1.9116,
                "right_hip_pitch_joint": -1.9116,
                "left_knee_joint": 0.6470,
                "right_knee_joint": 0.6470,
                "left_ankle_pitch_joint": -0.45,
                "right_ankle_pitch_joint": -0.45,
                "waist_pitch_joint": 0.3569,
                "left_shoulder_pitch_joint": -0.4000,
                "right_shoulder_pitch_joint": -0.4000,
                "left_elbow_joint": 0.20,
                "right_elbow_joint": 0.20,
            },
        )

        self._launched = False
        self._landed = False

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert (
            self.helper is not None
            and self._load_pose is not None
            and self._coil_pose is not None
            and self._drive_pose is not None
            and self._flight_pike is not None
            and self._landing_tuck is not None
        )
        t = float(obs["time"][0])
        airborne = float(obs["airborne"][0]) > 0.5
        in_pit = float(obs["in_pit"][0]) > 0.5
        vz = float(obs["root_linvel"][2])
        board_dist = float(obs["board_dist"][0])

        t_load = 0.3289
        t_coil = 0.3550
        vz_tuck = -0.9712

        if t < t_load:
            return self.helper.blend(self.helper.stand_action, self._load_pose, t / t_load)
        if t < t_load + t_coil:
            return self.helper.blend(self._load_pose, self._coil_pose, (t - t_load) / t_coil)

        # Latch takeoff once airborne near/across the board
        if airborne and board_dist < 0.05:
            self._launched = True
        if self._launched and (not airborne) and in_pit:
            self._landed = True

        if not self._launched:
            return self._drive_pose.copy()
        if (not self._landed) and vz > vz_tuck:
            return self._flight_pike.copy()
        return self._landing_tuck.copy()


SubmittedPolicy = ReferencePolicy
