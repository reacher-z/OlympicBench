"""Naive baseline for Olympic Triathlon: simple 3-stage state machine (BRONZE tier).

Leg 1 (Swim): slow symmetric breaststroke + gentle kick.
Leg 2 (Bike): gentle upright pedaling + simple proportional roll/lane balance.
Leg 3 (Run):  steady closed-loop bipedal walking gait to the finish arch.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.events.triathlon.kinematics import (
    arm_ik_for_grip,
    leg_ik_for_pedal,
    quat_to_euler,
    run_leg_ik,
)
from olympics.sdk import AthletePolicy, G1StandingHelper

_RUN_SETTLE_S = 0.25

_WALK_PARAMS: dict[str, float] = {
    "z_nom": 0.603272028186558,
    "ramp_s": 0.9385094914065883,
    "freq_start": 2.1277313534789517,
    "freq": 2.319794662838544,
    "vx_des": 2.361693195926571,
    "pitch_des": 0.09971010284638286,
    "lift": 0.09377744322539015,
    "push_z": -0.008284853063730627,
    "k_rx": 0.290074613695516,
    "k_vx": 0.02,
    "k_p_td": 0.3915267753966416,
    "k_d_td": 0.008880016086823086,
    "x_td_bias": 0.006666628915612482,
    "rear_k": 0.3473377767495654,
    "x_push": 0.1476223013782284,
    "k_ry": 0.4497779698981116,
    "k_vy": 0.09216786883651772,
    "k_r_td": 0.027031207911816135,
    "sw_width": 0.008636633010080894,
    "sw_p_comp": 0.7420168876972184,
    "ank_dorsi": 0.06919043702001768,
    "ank_push": 0.0699086135096622,
    "ank_bias": -0.00868951935216444,
    "k_ap": 0.03714726741385894,
    "k_p_st": 0.38202775588115656,
    "k_d_st": 0.022137293148269045,
    "sway": 0.03810131907133473,
    "k_r_st": 0.2560852404869559,
    "k_dr_st": 0.019974433475256723,
    "ar_ratio": 0.4742896119093486,
    "k_y_vy": 0.15,
    "k_y_yaw": 0.3410399811011122,
    "k_vy_yaw": 0.07062698965231995,
    "k_yaw": 0.16893752688206046,
    "k_wz": 0.003309641329160196,
    "waist_p": -0.05,
    "k_wr": 0.08839165240264613,
    "waist_yaw_amp": 0.07904912685763377,
    "arm_amp": 0.3819346801130656,
    "arm_bias": 0.23883047404497204,
    "elbow_bend": 0.9418122503287395,
}


class NaivePolicy(AthletePolicy):
    """Simple 3-stage state machine completing Swim -> Bike -> Run cleanly (Bronze tier)."""

    name = "triathlon_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._swim_base: np.ndarray | None = None
        self.dt: float = 0.02
        self._run_phase: float = 0.0
        self._run_elapsed: float = 0.0
        self._run_entered: bool = False
        self._wx_f: float = 0.0
        self._wy_f: float = 0.0
        self._wz_f: float = 0.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.dt = float(meta["control_dt"])
        zero = np.zeros(self.helper.action_dim, dtype=np.float64)
        self._swim_base = self.helper.set_joints(
            zero,
            {
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 1.40,
                "right_elbow_joint": 1.40,
            },
        )
        self._run_phase = 0.0
        self._run_elapsed = 0.0
        self._run_entered = False
        self._wx_f = 0.0
        self._wy_f = 0.0
        self._wz_f = 0.0

    def _act_swim(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None and self._swim_base is not None
        t = float(obs["stage_time"][0])

        r_torso = obs["torso_xmat"].reshape(3, 3)
        heading = r_torso[:, 2]
        yaw_err = math.atan2(float(heading[1]), max(float(heading[0]), 0.1))
        y_err = float(obs["pelvis_pos"][1])

        # Slow symmetric underwater breaststroke sweep (0.85 Hz)
        ph = 2.0 * math.pi * 0.85 * t
        c = math.cos(ph)
        s = math.sin(ph)
        sr = 1.30 + 0.70 * c
        sp = -0.10 - 0.10 * s
        el = 1.45 if s >= 0.0 else 0.85

        # Gentle symmetric kick (1.80 Hz)
        kph = 2.0 * math.pi * 1.80 * t
        ks = math.sin(kph)
        kc = math.cos(kph)
        hp = 0.32 * ks
        kn = max(0.0, 0.34 + 0.28 * kc)

        rudder = float(np.clip(0.55 * yaw_err + 0.22 * y_err, -0.28, 0.28))

        targets = {
            "left_shoulder_roll_joint": sr,
            "right_shoulder_roll_joint": -sr,
            "left_shoulder_pitch_joint": sp,
            "right_shoulder_pitch_joint": sp,
            "left_elbow_joint": el,
            "right_elbow_joint": el,
            "left_hip_pitch_joint": hp,
            "right_hip_pitch_joint": hp,
            "left_knee_joint": kn,
            "right_knee_joint": kn,
            "left_ankle_pitch_joint": 0.45,
            "right_ankle_pitch_joint": 0.45,
            "waist_roll_joint": rudder,
        }
        cmd = self.helper.set_joints(self._swim_base, targets)
        return self.helper.blend(self._swim_base, cmd, min(1.0, t / 0.30))

    def _act_bike(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        act = self.helper.stand_action.copy()

        bike_pos = obs["bike_pos"]
        bike_vel = obs["bike_linvel"]
        roll, _pitch, yaw = obs["bike_rpy"]
        roll_rate = float(obs["bike_roll_rate"][0])
        crank_q = float(obs["crank_angle"][0])
        steer_q = float(obs["steer_angle"][0])

        speed = math.hypot(float(bike_vel[0]), float(bike_vel[1]))

        # Gentle fixed-phase upright pedaling
        phase_lead = 0.32
        waist_pitch = 0.04
        lh, lk, la = leg_ik_for_pedal(crank_q + phase_lead, is_left=True)
        rh, rk, ra = leg_ik_for_pedal(crank_q + phase_lead, is_left=False)

        # Simple proportional corridor centering & roll balance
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

    def _act_run(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        p = _WALK_PARAMS
        if not self._run_entered:
            self._run_entered = True
            self._run_phase = 0.0
            self._run_elapsed = 0.0
            self._wx_f = 0.0
            self._wy_f = 0.0
            self._wz_f = 0.0

        z_nom = p["z_nom"]
        hp0, kn0 = run_leg_ik(0.0, z_nom, margin=0.008)
        ap0 = -(hp0 + kn0)

        stage_t = float(obs["stage_time"][0])
        if stage_t < _RUN_SETTLE_S:
            return self.helper.set_joints(
                self.helper.stand_action,
                {
                    "left_hip_pitch_joint": hp0,
                    "right_hip_pitch_joint": hp0,
                    "left_knee_joint": kn0,
                    "right_knee_joint": kn0,
                    "left_ankle_pitch_joint": ap0,
                    "right_ankle_pitch_joint": ap0,
                },
            )

        roll, pitch, yaw = quat_to_euler(obs["root_quat"])
        vx_w, vy_w, _ = obs["root_linvel"]
        wx, wy, wz = obs["root_angvel"]
        y_pos = float(obs["pelvis_pos"][1])

        self._wx_f = 0.7 * self._wx_f + 0.3 * float(wx)
        self._wy_f = 0.7 * self._wy_f + 0.3 * float(wy)
        self._wz_f = 0.7 * self._wz_f + 0.3 * float(wz)

        cy, sy = math.cos(yaw), math.sin(yaw)
        vx = cy * float(vx_w) + sy * float(vy_w)
        vy = -sy * float(vx_w) + cy * float(vy_w)

        self._run_elapsed += self.dt
        ramp = min(1.0, self._run_elapsed / p["ramp_s"])
        freq = p["freq_start"] + (p["freq"] - p["freq_start"]) * ramp
        self._run_phase = (self._run_phase + freq * self.dt) % 1.0
        step_period = 0.5 / freq

        v_tgt = p["vx_des"] * ramp
        p_tgt = p["pitch_des"] * ramp

        vy_des = max(-0.28, min(0.28, -p["k_y_vy"] * y_pos))
        yaw_des = max(-0.30, min(0.30, -p["k_y_yaw"] * y_pos - p["k_vy_yaw"] * float(vy_w)))
        yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
        hy_cmd = max(-0.18, min(0.18, p["k_yaw"] * yaw_err - p["k_wz"] * self._wz_f))

        x_td = (
            p["k_rx"] * vx * step_period
            + p["k_vx"] * (vx - v_tgt)
            + p["k_p_td"] * (pitch - p_tgt)
            + p["k_d_td"] * self._wy_f
            + p["x_td_bias"] * ramp
        )
        x_td = max(-0.25, min(0.38, x_td))

        y_td = p["k_ry"] * vy * step_period + p["k_vy"] * (vy - vy_des) - p["k_r_td"] * roll
        y_td = max(-0.16, min(0.16, y_td))

        x_rear = max(-0.35, min(0.05, -x_td * p["rear_k"] - p["x_push"] * ramp))

        targets: dict[str, float] = {}
        for side, sign, phase_off in (("left", 1.0, 0.0), ("right", -1.0, 0.5)):
            pl = (self._run_phase + phase_off) % 1.0
            if pl < 0.5:
                u = pl / 0.5
                s_h = 0.5 * (1.0 - math.cos(math.pi * u))
                su = math.sin(math.pi * u)
                xf = x_rear + (x_td - x_rear) * s_h
                zf = z_nom - p["lift"] * su
                hp, kn = run_leg_ik(xf, zf, margin=0.008)
                hp -= pitch * p["sw_p_comp"]
                ap = -(hp + kn) - p["ank_dorsi"] * su
                hr = math.atan2(y_td + sign * p["sw_width"], max(0.2, zf)) - roll
                ar = -hr
            else:
                u = (pl - 0.5) / 0.5
                su = math.sin(math.pi * u)
                xf = x_td + (x_rear - x_td) * u
                zf = z_nom + p["push_z"] * su * ramp
                hp, kn = run_leg_ik(xf, zf, margin=0.008)
                hp += p["k_p_st"] * (pitch - p_tgt) + p["k_d_st"] * self._wy_f
                push = (
                    p["ank_push"]
                    * (math.sin(math.pi * max(0.0, (u - 0.3) / 0.7)) if u > 0.3 else 0.0)
                    * ramp
                )
                ap = -(hp + kn) + p["ank_bias"] * ramp + push + p["k_ap"] * (pitch - p_tgt)
                hr = -sign * p["sway"] * su + p["k_r_st"] * roll + p["k_dr_st"] * self._wx_f
                ar = -hr * p["ar_ratio"]

            targets[f"{side}_hip_pitch_joint"] = hp
            targets[f"{side}_knee_joint"] = kn
            targets[f"{side}_ankle_pitch_joint"] = ap
            targets[f"{side}_hip_roll_joint"] = hr
            targets[f"{side}_ankle_roll_joint"] = ar
            targets[f"{side}_hip_yaw_joint"] = hy_cmd

        c0 = math.cos(2.0 * math.pi * self._run_phase)
        targets["waist_pitch_joint"] = p["waist_p"] * ramp
        targets["waist_roll_joint"] = -p["k_wr"] * roll
        targets["waist_yaw_joint"] = p["waist_yaw_amp"] * ramp * c0
        targets["left_shoulder_pitch_joint"] = p["arm_bias"] - p["arm_amp"] * ramp * c0
        targets["right_shoulder_pitch_joint"] = p["arm_bias"] + p["arm_amp"] * ramp * c0
        targets["left_shoulder_roll_joint"] = 0.22
        targets["right_shoulder_roll_joint"] = -0.22
        targets["left_elbow_joint"] = p["elbow_bend"]
        targets["right_elbow_joint"] = p["elbow_bend"]

        return self.helper.set_joints(self.helper.stand_action, targets)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        stage = int(np.argmax(obs["stage"]))
        if stage == 0:
            return self._act_swim(obs)
        if stage == 1:
            return self._act_bike(obs)
        return self._act_run(obs)
