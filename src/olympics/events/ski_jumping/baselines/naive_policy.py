"""Naive baseline for Ski Jumping: moderate in-run crouch, simple parallel-ski jump, and safe landing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


def _quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo [w, x, y, z] quaternion to (roll, pitch, yaw) in radians."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class NaivePolicy(AthletePolicy):
    """Bronze-tier ski jumper: moderate crouch, modest push-off, parallel skis (no V-style)."""

    name = "ski_jumping_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._crouch_pose: np.ndarray | None = None
        self._push_pose: np.ndarray | None = None
        self._flight_pose: np.ndarray | None = None
        self._land_pose: np.ndarray | None = None
        self._land_time: float = 0.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        base = self.helper.stand_action
        self._land_time = 0.0

        # Modest upright-ish in-run crouch (hip + knee + ankle = 0.0 -> skis flat on ramp)
        self._crouch_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.50,
                "right_hip_pitch_joint": -0.50,
                "left_knee_joint": 0.90,
                "right_knee_joint": 0.90,
                "left_ankle_pitch_joint": -0.40,
                "right_ankle_pitch_joint": -0.40,
                "waist_pitch_joint": 0.12,
                "left_shoulder_pitch_joint": 0.30,
                "right_shoulder_pitch_joint": 0.30,
                "left_shoulder_roll_joint": 0.25,
                "right_shoulder_roll_joint": -0.25,
                "left_elbow_joint": 0.90,
                "right_elbow_joint": 0.90,
            },
        )

        # Modest takeoff push at the lip
        self._push_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.22,
                "right_hip_pitch_joint": -0.22,
                "left_knee_joint": 0.34,
                "right_knee_joint": 0.34,
                "left_ankle_pitch_joint": -0.10,
                "right_ankle_pitch_joint": -0.10,
                "waist_pitch_joint": 0.06,
                "left_shoulder_pitch_joint": -0.10,
                "right_shoulder_pitch_joint": -0.10,
                "left_shoulder_roll_joint": 0.22,
                "right_shoulder_roll_joint": -0.22,
                "left_elbow_joint": 0.70,
                "right_elbow_joint": 0.70,
            },
        )

        # Basic parallel-ski flight posture (no V-style flare, limited forward lean)
        self._flight_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.35,
                "right_hip_pitch_joint": -0.35,
                "left_hip_yaw_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "left_knee_joint": 0.55,
                "right_knee_joint": 0.55,
                "left_ankle_pitch_joint": -0.18,
                "right_ankle_pitch_joint": -0.18,
                "waist_pitch_joint": 0.05,
                "left_shoulder_pitch_joint": 0.15,
                "right_shoulder_pitch_joint": 0.15,
                "left_shoulder_roll_joint": 0.30,
                "right_shoulder_roll_joint": -0.30,
                "left_elbow_joint": 0.70,
                "right_elbow_joint": 0.70,
            },
        )

        # Upright-torso, flush-ski landing base stance for 28-deg snow slope
        self._land_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.30,
                "right_hip_pitch_joint": -0.30,
                "left_knee_joint": 0.72,
                "right_knee_joint": 0.72,
                "left_ankle_pitch_joint": -0.18,
                "right_ankle_pitch_joint": -0.18,
                "waist_pitch_joint": -0.12,
                "left_shoulder_pitch_joint": -0.75,
                "right_shoulder_pitch_joint": -0.75,
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 0.40,
                "right_elbow_joint": 0.40,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert (
            self.helper is not None
            and self._crouch_pose is not None
            and self._push_pose is not None
            and self._flight_pose is not None
            and self._land_pose is not None
        )
        t = float(obs["time"][0])
        table_dist = float(obs["table_dist"][0])
        phase = float(obs["phase"][0])
        h_slope = float(obs["height_above_slope"][0])
        slope_rad = float(obs["slope_angle_rad"][0])
        vz = float(obs["root_linvel"][2])

        roll, pitch, _ = _quat_to_euler(obs["root_quat"])
        wx, wy, _ = (
            float(obs["root_angvel"][0]),
            float(obs["root_angvel"][1]),
            float(obs["root_angvel"][2]),
        )

        if phase < 0.5:
            # In-run phase: gentle crouch -> modest push at lip
            if t < 0.45:
                act = self.helper.blend(self.helper.stand_action, self._crouch_pose, t / 0.45)
            elif table_dist < 0.85:
                alpha = float(np.clip((0.85 - table_dist) / 0.70, 0.0, 1.0))
                act = self.helper.blend(self._crouch_pose, self._push_pose, alpha)
            else:
                act = self._crouch_pose.copy()

            pitch_err = pitch - slope_rad
            ankle_corr = float(np.clip(0.32 * pitch_err + 0.06 * wy, -0.20, 0.20))
            return self.helper.set_joints(
                act,
                {
                    "left_ankle_pitch_joint": float(act[self.helper.idx("left_ankle_pitch_joint")]) + ankle_corr,
                    "right_ankle_pitch_joint": float(act[self.helper.idx("right_ankle_pitch_joint")]) + ankle_corr,
                    "left_ankle_roll_joint": 0.0,
                    "right_ankle_roll_joint": 0.0,
                    "waist_pitch_joint": float(np.clip(0.12 - 0.25 * pitch_err - 0.05 * wy, -0.30, 0.35)),
                    "waist_roll_joint": float(np.clip(-0.40 * roll - 0.08 * wx, -0.25, 0.25)),
                },
            )

        if phase < 1.5:
            # Airborne flight: parallel skis, align skis with 28-deg landing slope before touchdown
            if h_slope < 1.85 and vz < -0.3:
                alpha = float(np.clip((1.85 - h_slope) / 0.90, 0.0, 1.0))
                act = self.helper.blend(self._flight_pose, self._land_pose, alpha)
            else:
                act = self._flight_pose.copy()

            hip_k_sum = (
                float(act[self.helper.idx("left_hip_pitch_joint")])
                + float(act[self.helper.idx("left_knee_joint")])
            )
            desired_ankle = float(np.clip(slope_rad - pitch - hip_k_sum, -0.78, 0.42))
            return self.helper.set_joints(
                act,
                {
                    "left_ankle_pitch_joint": desired_ankle,
                    "right_ankle_pitch_joint": desired_ankle,
                    "left_ankle_roll_joint": 0.0,
                    "right_ankle_roll_joint": 0.0,
                    "waist_roll_joint": float(np.clip(-0.60 * roll - 0.12 * wx, -0.40, 0.40)),
                },
            )

        # Post-landing shock absorption & upright balance on the 28-deg snow slope
        self._land_time += 0.02
        if self._land_time < 0.16:
            knee = 0.68 + 0.40 * (self._land_time / 0.16)
        else:
            knee = 1.08 - 0.26 * min(1.0, (self._land_time - 0.16) / 0.35)

        # Target pelvis ~ 0.24 rad (~14 deg) more upright than slope so torso stays proudly upright
        target_pelvis = slope_rad - 0.24
        pitch_err = pitch - target_pelvis
        hip_p = -0.36 * knee
        # Nominal ankle keeps skis flush on slope_rad when pelvis == target_pelvis
        ankle_nom = slope_rad - target_pelvis - hip_p - knee
        ankle_p = float(np.clip(ankle_nom + 0.55 * pitch_err + 0.12 * wy, -0.84, 0.45))
        waist_p = float(np.clip(-0.14 - 0.55 * pitch_err - 0.12 * wy, -0.50, 0.35))
        return self.helper.set_joints(
            self._land_pose,
            {
                "left_hip_pitch_joint": hip_p,
                "right_hip_pitch_joint": hip_p,
                "left_knee_joint": knee,
                "right_knee_joint": knee,
                "left_ankle_pitch_joint": ankle_p,
                "right_ankle_pitch_joint": ankle_p,
                "waist_pitch_joint": waist_p,
                "left_ankle_roll_joint": 0.0,
                "right_ankle_roll_joint": 0.0,
                "left_hip_roll_joint": 0.0,
                "right_hip_roll_joint": 0.0,
                "waist_roll_joint": float(np.clip(-0.75 * roll - 0.15 * wx, -0.45, 0.45)),
                "left_shoulder_pitch_joint": float(np.clip(-0.75 - 0.9 * pitch_err, -1.6, 0.4)),
                "right_shoulder_pitch_joint": float(np.clip(-0.75 - 0.9 * pitch_err, -1.6, 0.4)),
            },
        )
