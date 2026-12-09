"""Naive baseline for Track Cycling: gentle pedaling + simple proportional steering balance."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.events.cycling.kinematics import arm_ik_for_grip, leg_ik_for_pedal
from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "cycling_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        act = self.helper.stand_action.copy()

        bike_pos = obs["bike_pos"]
        bike_vel = obs["bike_linvel"]
        roll, _pitch, yaw = obs["bike_rpy"]
        roll_rate = float(obs["bike_roll_rate"][0])
        crank_q = float(obs["crank_angle"][0])
        steer_q = float(obs["steer_angle"][0])

        speed = math.hypot(float(bike_vel[0]), float(bike_vel[1]))

        # Gentle fixed-phase pedaling in upright touring posture
        phase_lead = 0.34
        waist_pitch = 0.04
        lh, lk, la = leg_ik_for_pedal(crank_q + phase_lead, is_left=True)
        rh, rk, ra = leg_ik_for_pedal(crank_q + phase_lead, is_left=False)

        # Simple proportional lane centering & steering-into-fall roll balance
        yaw_des = float(np.clip(-0.18 * float(bike_pos[1]) - 0.08 * float(bike_vel[1]), -0.22, 0.22))
        phi_des = float(np.clip(-0.35 * (yaw_des - float(yaw)), -0.15, 0.15))

        v_eff = max(speed, 1.5)
        k_p = min(2.6, 5.2 / v_eff)
        k_d = min(0.60, 1.2 / v_eff)
        delta_des = float(np.clip(-k_p * (float(roll) - phi_des) - k_d * roll_rate, -0.45, 0.45))

        steer_cmd = float(np.clip(delta_des + 0.55 * (delta_des - steer_q), -0.58, 0.58))
        lsh, lsr, lel = arm_ik_for_grip(steer_cmd, waist_pitch, is_left=True)
        rsh, rsr, rel = arm_ik_for_grip(steer_cmd, waist_pitch, is_left=False)

        return self.helper.set_joints(
            act,
            {
                "left_hip_pitch_joint": lh,
                "left_knee_joint": lk,
                "left_ankle_pitch_joint": la,
                "right_hip_pitch_joint": rh,
                "right_knee_joint": rk,
                "right_ankle_pitch_joint": ra,
                "waist_pitch_joint": waist_pitch,
                "waist_roll_joint": 0.0,
                "left_shoulder_pitch_joint": lsh,
                "left_shoulder_roll_joint": lsr,
                "left_elbow_joint": lel,
                "right_shoulder_pitch_joint": rsh,
                "right_shoulder_roll_joint": rsr,
                "right_elbow_joint": rel,
            },
        )
