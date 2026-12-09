"""Strong Reference baseline for Track Cycling: power pedaling + aero tuck + closed-loop steering."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.events.cycling.kinematics import arm_ik_for_grip, leg_ik_for_pedal
from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "cycling_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        act = self.helper.stand_action.copy()

        t = float(obs["time"][0])
        bike_pos = obs["bike_pos"]
        bike_vel = obs["bike_linvel"]
        roll, _pitch, yaw = obs["bike_rpy"]
        roll_rate = float(obs["bike_roll_rate"][0])
        crank_q = float(obs["crank_angle"][0])
        crank_qd = float(obs["crank_vel"][0])
        steer_q = float(obs["steer_angle"][0])
        steer_qd = float(obs["steer_vel"][0])
        wind = obs["wind"]

        speed = math.hypot(float(bike_vel[0]), float(bike_vel[1]))

        # High-cadence power pedaling: optimal phase lead adapts cleanly with cadence
        phase_lead = float(np.clip(1.12 + 0.012 * max(crank_qd, 0.0), 1.12, 1.32))
        lh, lk, la = leg_ik_for_pedal(crank_q + phase_lead, is_left=True)
        rh, rk, ra = leg_ik_for_pedal(crank_q + phase_lead, is_left=False)

        # Deep Olympic aerodynamic torso tuck (ramped smoothly after launch to keep start stable)
        tuck_alpha = float(np.clip(t / 0.55, 0.0, 1.0))
        waist_pitch = 0.10 + 0.42 * tuck_alpha  # reaches full +0.52 rad aero tuck

        # Cascaded closed-loop counter-steering: lane -> heading -> roll -> fork steer
        y = float(bike_pos[1])
        vy = float(bike_vel[1])
        yaw_des = float(np.clip(-0.30 * y - 0.16 * vy, -0.26, 0.26))
        e_yaw = yaw_des - float(yaw)
        # Subtle crosswind feedforward lean into wind (+wy pushes left -> slight right lean > 0)
        wind_lean_ff = float(np.clip(0.012 * float(wind[1]), -0.04, 0.04))
        phi_des = float(np.clip(-0.52 * e_yaw + wind_lean_ff, -0.18, 0.18))

        # Speed-scheduled inner roll stabilization with steer-rate damping
        v_eff = max(speed, 1.4)
        k_p = min(2.9, 6.2 / v_eff)
        k_d = min(0.68, 1.45 / v_eff)
        delta_des = float(
            np.clip(-k_p * (float(roll) - phi_des) - k_d * roll_rate - 0.05 * steer_qd, -0.52, 0.52)
        )

        # Crisp handlebar tracking via analytical 2-link arm IK
        steer_cmd = float(np.clip(delta_des + 0.65 * (delta_des - steer_q), -0.62, 0.62))
        lsh, lsr, lel = arm_ik_for_grip(steer_cmd, waist_pitch, is_left=True)
        rsh, rsr, rel = arm_ik_for_grip(steer_cmd, waist_pitch, is_left=False)

        # Gentle torso roll coordination aligned with target turn lean
        waist_roll = float(np.clip(0.35 * phi_des, -0.10, 0.10))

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
                "waist_roll_joint": waist_roll,
                "left_shoulder_pitch_joint": lsh,
                "left_shoulder_roll_joint": lsr,
                "left_elbow_joint": lel,
                "right_shoulder_pitch_joint": rsh,
                "right_shoulder_roll_joint": rsr,
                "right_elbow_joint": rel,
            },
        )


SubmittedPolicy = ReferencePolicy
