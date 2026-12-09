"""Reference baseline for Ski Jumping: low-drag egg tuck, explosive takeoff, V-style PID glide, and telemark landing."""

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


class ReferencePolicy(AthletePolicy):
    """Gold-tier V-style Olympic ski jumper with wind-adaptive PID flight control & ski-aileron leveling."""

    name = "ski_jumping_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._tuck_pose: np.ndarray | None = None
        self._explode_pose: np.ndarray | None = None
        self._v_flight_pose: np.ndarray | None = None
        self._land_prep_pose: np.ndarray | None = None
        self._land_pose: np.ndarray | None = None
        self._land_time: float = 0.0
        self._pitch_int: float = 0.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        base = self.helper.stand_action
        self._land_time = 0.0
        self._pitch_int = 0.0

        # Phase 1: Deep aerodynamic Olympic egg tuck (minimizes frontal drag on in-run)
        self._tuck_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -1.02,
                "right_hip_pitch_joint": -1.02,
                "left_knee_joint": 1.42,
                "right_knee_joint": 1.42,
                "left_ankle_pitch_joint": -0.58,
                "right_ankle_pitch_joint": -0.58,
                "waist_pitch_joint": 0.48,
                "left_shoulder_pitch_joint": 1.15,
                "right_shoulder_pitch_joint": 1.15,
                "left_shoulder_roll_joint": 0.08,
                "right_shoulder_roll_joint": -0.08,
                "left_elbow_joint": 0.15,
                "right_elbow_joint": 0.15,
            },
        )

        # Phase 2: Timed takeoff extension across final 0.90 m of the takeoff table
        self._explode_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.40,
                "right_hip_pitch_joint": -0.40,
                "left_knee_joint": 0.14,
                "right_knee_joint": 0.14,
                "left_ankle_pitch_joint": -0.20,
                "right_ankle_pitch_joint": -0.20,
                "waist_pitch_joint": 0.45,
                "left_shoulder_pitch_joint": 0.85,
                "right_shoulder_pitch_joint": 0.85,
                "left_shoulder_roll_joint": 0.16,
                "right_shoulder_roll_joint": -0.16,
                "left_elbow_joint": 0.05,
                "right_elbow_joint": 0.05,
            },
        )

        # Phase 3: Olympic V-style aerodynamic flight posture (~34 deg V-spread, forward torso lean)
        self._v_flight_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.32,
                "right_hip_pitch_joint": -0.32,
                "left_hip_roll_joint": 0.14,
                "right_hip_roll_joint": -0.14,
                "left_hip_yaw_joint": 0.30,
                "right_hip_yaw_joint": -0.30,
                "left_knee_joint": 0.05,
                "right_knee_joint": 0.05,
                "left_ankle_pitch_joint": -0.58,
                "right_ankle_pitch_joint": -0.58,
                "waist_pitch_joint": 0.52,
                "left_shoulder_pitch_joint": 1.05,
                "right_shoulder_pitch_joint": 1.05,
                "left_shoulder_roll_joint": 0.20,
                "right_shoulder_roll_joint": -0.20,
                "left_elbow_joint": 0.02,
                "right_elbow_joint": 0.02,
            },
        )

        # Phase 4a: Pre-landing transition (close V back to parallel, arms out for balance)
        self._land_prep_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.32,
                "right_hip_pitch_joint": -0.32,
                "left_hip_roll_joint": 0.0,
                "right_hip_roll_joint": 0.0,
                "left_hip_yaw_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "left_knee_joint": 0.70,
                "right_knee_joint": 0.70,
                "left_ankle_pitch_joint": -0.16,
                "right_ankle_pitch_joint": -0.16,
                "waist_pitch_joint": -0.16,
                "left_shoulder_pitch_joint": 0.15,
                "right_shoulder_pitch_joint": 0.15,
                "left_shoulder_roll_joint": 0.80,
                "right_shoulder_roll_joint": -0.80,
                "left_elbow_joint": 1.20,
                "right_elbow_joint": 1.20,
            },
        )

        # Phase 4b: Upright-torso telemark landing base on 28-deg snow slope
        self._land_pose = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.36,
                "right_hip_pitch_joint": -0.28,
                "left_hip_roll_joint": 0.0,
                "right_hip_roll_joint": 0.0,
                "left_hip_yaw_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "left_knee_joint": 0.76,
                "right_knee_joint": 0.68,
                "left_ankle_pitch_joint": -0.18,
                "right_ankle_pitch_joint": -0.18,
                "waist_pitch_joint": -0.18,
                "left_shoulder_pitch_joint": 0.15,
                "right_shoulder_pitch_joint": 0.15,
                "left_shoulder_roll_joint": 0.80,
                "right_shoulder_roll_joint": -0.80,
                "left_elbow_joint": 1.20,
                "right_elbow_joint": 1.20,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert (
            self.helper is not None
            and self._tuck_pose is not None
            and self._explode_pose is not None
            and self._v_flight_pose is not None
            and self._land_prep_pose is not None
            and self._land_pose is not None
        )
        t = float(obs["time"][0])
        table_dist = float(obs["table_dist"][0])
        phase = float(obs["phase"][0])
        h_slope = float(obs["height_above_slope"][0])
        slope_rad = float(obs["slope_angle_rad"][0])
        vx, _, vz = (
            float(obs["root_linvel"][0]),
            float(obs["root_linvel"][1]),
            float(obs["root_linvel"][2]),
        )
        wind = obs["wind"]
        roll, pitch, yaw = _quat_to_euler(obs["root_quat"])
        wx, wy, wz = (
            float(obs["root_angvel"][0]),
            float(obs["root_angvel"][1]),
            float(obs["root_angvel"][2]),
        )

        if phase < 0.5:
            # Phase 1 & 2: Deep aerodynamic egg tuck -> timed takeoff extension at lip
            if t < 0.50:
                act = self.helper.blend(self.helper.stand_action, self._tuck_pose, t / 0.50)
                target_pelvis_pitch = slope_rad + 0.18 * (t / 0.50)
            elif table_dist > 0.90:
                act = self._tuck_pose.copy()
                target_pelvis_pitch = slope_rad + 0.18
            else:
                alpha = float(np.clip((0.90 - table_dist) / 0.60, 0.0, 1.0))
                act = self.helper.blend(self._tuck_pose, self._explode_pose, alpha)
                return self.helper.set_joints(
                    act,
                    {
                        "left_ankle_roll_joint": 0.0,
                        "right_ankle_roll_joint": 0.0,
                        "waist_roll_joint": float(np.clip(-0.40 * roll - 0.08 * wx, -0.25, 0.25)),
                    },
                )

            pitch_err = pitch - target_pelvis_pitch
            ankle_corr = float(np.clip(0.30 * pitch_err + 0.06 * wy, -0.18, 0.18))
            return self.helper.set_joints(
                act,
                {
                    "left_ankle_pitch_joint": float(act[self.helper.idx("left_ankle_pitch_joint")]) + ankle_corr,
                    "right_ankle_pitch_joint": float(act[self.helper.idx("right_ankle_pitch_joint")]) + ankle_corr,
                    "left_ankle_roll_joint": 0.0,
                    "right_ankle_roll_joint": 0.0,
                    "waist_roll_joint": float(np.clip(-0.40 * roll - 0.08 * wx, -0.25, 0.25)),
                },
            )

        if phase < 1.5:
            # Phase 3: Wind-adaptive V-Style PID Glide -> Pre-landing flare & ski alignment
            w_tail = float(wind[0])  # >0 tailwind, <0 headwind
            h_flare = 3.0
            h_prep = 1.90
            if h_slope < h_prep and vz < -0.5:
                alpha = float(np.clip((h_prep - h_slope) / (h_prep - 0.65), 0.0, 1.0))
                act = self.helper.blend(self._v_flight_pose, self._land_prep_pose, alpha)
                hip_k_sum = (
                    float(act[self.helper.idx("left_hip_pitch_joint")])
                    + float(act[self.helper.idx("left_knee_joint")])
                )
                des_a = float(np.clip(slope_rad - pitch - hip_k_sum, -0.82, 0.44))
                ail = float(np.clip(1.00 * roll + 0.24 * wx, -0.22, 0.22))
                return self.helper.set_joints(
                    act,
                    {
                        "left_ankle_pitch_joint": float(np.clip(des_a + ail, -0.84, 0.45)),
                        "right_ankle_pitch_joint": float(np.clip(des_a - ail, -0.84, 0.45)),
                        "waist_pitch_joint": float(np.clip(0.52 * (1.0 - alpha) - 0.28 * alpha, -0.45, 0.52)),
                        "left_ankle_roll_joint": 0.0,
                        "right_ankle_roll_joint": 0.0,
                        "waist_roll_joint": 0.0,
                    },
                )

            v_rel_x = max(1.5, vx - w_tail)
            v_rel_z = vz - float(wind[2])
            gamma = math.atan2(v_rel_z, v_rel_x)
            # Wind-compensated pitch setpoint with smooth pre-landing flare
            target_p = 0.58 + 0.040 * w_tail
            if h_slope < h_flare and vz < -0.5:
                f_alpha = float(np.clip((h_flare - h_slope) / (h_flare - h_prep), 0.0, 1.0))
                target_p = target_p + (0.34 - target_p) * f_alpha

            p_err = pitch - target_p
            self._pitch_int = float(np.clip(self._pitch_int + p_err * 0.02, -0.30, 0.30))
            target_aoa = float(np.clip(0.46 - 1.12 * p_err - 1.22 * self._pitch_int - 0.35 * wy, 0.08, 0.72))
            ski_pitch_des = -gamma - target_aoa
            hip_des = -0.32
            knee_des = 0.05
            ankle_base = float(np.clip(ski_pitch_des - pitch - hip_des - knee_des, -0.82, 0.38))
            # Differential ski-aileron roll leveling
            ail = float(np.clip(1.40 * roll + 0.35 * wx, -0.28, 0.28))

            act = self._v_flight_pose.copy()
            yaw_c = float(np.clip(-0.20 * yaw - 0.06 * wz, -0.15, 0.15))
            return self.helper.set_joints(
                act,
                {
                    "left_hip_pitch_joint": hip_des,
                    "right_hip_pitch_joint": hip_des,
                    "left_ankle_pitch_joint": float(np.clip(ankle_base + ail, -0.84, 0.42)),
                    "right_ankle_pitch_joint": float(np.clip(ankle_base - ail, -0.84, 0.42)),
                    "left_ankle_roll_joint": 0.0,
                    "right_ankle_roll_joint": 0.0,
                    "waist_roll_joint": 0.0,
                    "waist_yaw_joint": yaw_c,
                },
            )

        # Phase 4: Shock-absorbing upright landing on 28-deg snow slope
        self._land_time += 0.02
        if self._land_time < 0.16:
            knee = 0.66 + 0.36 * (self._land_time / 0.16)
        else:
            knee = 1.02 - 0.26 * min(1.0, (self._land_time - 0.16) / 0.35)

        target_pelvis = slope_rad - 0.24
        pitch_err = pitch - target_pelvis
        hip_p = -0.36 * knee
        ankle_nom = slope_rad - target_pelvis - hip_p - knee
        ankle_p = float(np.clip(ankle_nom + 0.55 * pitch_err + 0.12 * wy, -0.84, 0.45))
        waist_p = float(np.clip(-0.20 - 0.55 * pitch_err - 0.12 * wy, -0.50, 0.35))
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
            },
        )


SubmittedPolicy = ReferencePolicy
