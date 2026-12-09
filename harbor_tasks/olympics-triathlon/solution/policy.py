"""Reference baseline for Olympic Triathlon: optimized multi-discipline controller (GOLD tier).

Leg 1 (Swim): high-efficiency alternating freestyle crawl + 6-beat flutter kick + current compensation.
Leg 2 (Bike): high-cadence power pedaling + deep aero tuck + cascaded counter-steering.
Leg 3 (Run):  brisk closed-loop Raibert capture-point bipedal sprint to the Olympic finish arch.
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

_RUN_SETTLE_S = 0.20

_SPRINT_PARAMS: dict[str, float] = {
    "z_stand": 0.5750551047413449,
    "z_run": 0.56,
    "ramp_s": 0.7800374814181938,
    "freq_start": 2.5589889928769,
    "freq": 2.8557624866451765,
    "vx_des": 3.338818229500145,
    "pitch_des": 0.12822438963020555,
    "lift": 0.13696362966275402,
    "push_z": 0.02926706227875419,
    "k_rx": 0.15,
    "k_vx": 0.045034602773449735,
    "k_p_td": 0.21740995961094356,
    "k_d_td": 0.014074092509877227,
    "x_td_bias": -0.03411039724356343,
    "rear_k": 0.2,
    "x_push": 0.18,
    "k_ry": 0.3685981947954685,
    "k_vy": 0.0426486229172841,
    "k_r_td": 0.026528059444803336,
    "sw_width": 0.016856894446988617,
    "sw_p_comp": 0.5,
    "ank_dorsi": 0.04,
    "ank_push": 0.15356326963929726,
    "ank_bias": -0.0300910695905223,
    "k_ap": 0.11811319971752887,
    "k_p_st": 0.2899260399069086,
    "k_d_st": 0.04654238195453736,
    "sway": 0.046076355095367304,
    "k_r_st": 0.16833913093775105,
    "k_dr_st": 0.03408944514838114,
    "ar_ratio": 0.4742896119093486,
    "k_y_vy": 0.2787947014562494,
    "k_y_yaw": 0.6425602247397502,
    "k_vy_yaw": 0.06080632657018851,
    "k_yaw": 0.2439637327156599,
    "k_wz": 0.006600757064230616,
    "waist_p": 0.11026326887838275,
    "k_wr": 0.0,
    "waist_yaw_amp": -0.141789457445993,
    "arm_amp": 0.4,
    "arm_bias": 0.2254697218346776,
    "elbow_bend": 1.0273153490560503,
}


class ReferencePolicy(AthletePolicy):
    """Optimized 3-stage multi-discipline controller (Gold tier)."""

    name = "triathlon_reference"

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
        pitch_err = float(heading[2])
        y_err = float(obs["pelvis_pos"][1])
        current_y = float(obs["pool_current"][1])

        steer = float(np.clip(-1.9 * yaw_err - 0.95 * y_err - 2.5 * current_y, -0.55, 0.55))
        pitch_trim = float(np.clip(0.30 * pitch_err, -0.25, 0.25))

        targets: dict[str, float] = {
            "waist_roll_joint": float(np.clip(-0.75 * steer, -0.45, 0.45)),
            "waist_pitch_joint": pitch_trim,
        }

        # High-leverage alternating freestyle crawl (2.10 Hz)
        afreq = 2.10
        for side, sign, phase_off in (("left", 1.0, 0.0), ("right", -1.0, 0.5)):
            u = (afreq * t + phase_off) % 1.0
            scale = 1.0 - max(0.0, sign * steer)
            amp = 0.85 * scale
            if u < 0.42:
                a = u / 0.42
                sr = 1.36 + amp * math.cos(math.pi * a)
                sp = -0.22 * math.sin(math.pi * a)
                el = 1.48
            else:
                a = (u - 0.42) / 0.58
                sr = 1.36 - amp * math.cos(math.pi * a)
                sp = 1.05 * math.sin(math.pi * a)
                el = 1.25
            targets[f"{side}_shoulder_roll_joint"] = sign * sr
            targets[f"{side}_shoulder_pitch_joint"] = sp
            targets[f"{side}_elbow_joint"] = el

        # Rapid 6-beat flutter kick (4.65 Hz)
        kfreq = 4.65
        for side, phase_off in (("left", 0.0), ("right", math.pi)):
            ph = 2.0 * math.pi * kfreq * t + phase_off
            c = math.cos(ph)
            s = math.sin(ph)
            targets[f"{side}_hip_pitch_joint"] = 0.62 * s + 0.20 * pitch_trim
            targets[f"{side}_knee_joint"] = max(0.0, 0.48 + 0.42 * c)
            targets[f"{side}_ankle_pitch_joint"] = 0.50

        cmd = self.helper.set_joints(self._swim_base, targets)
        return self.helper.blend(self._swim_base, cmd, min(1.0, t / 0.25))

    def _act_bike(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        act = self.helper.stand_action.copy()

        stage_t = float(obs["stage_time"][0])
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

        # High-cadence adaptive power pedaling
        phase_lead = float(np.clip(1.12 + 0.012 * max(crank_qd, 0.0), 1.12, 1.32))
        lh, lk, la = leg_ik_for_pedal(crank_q + phase_lead, is_left=True)
        rh, rk, ra = leg_ik_for_pedal(crank_q + phase_lead, is_left=False)

        # Deep aerodynamic torso tuck ramped smoothly after T1 mount
        tuck_alpha = float(np.clip(stage_t / 0.50, 0.0, 1.0))
        waist_pitch = 0.10 + 0.42 * tuck_alpha

        # Cascaded closed-loop counter-steering with speed-scheduled outer loop
        # At launch speed (v < 3.5 m/s), prioritize crisp upright roll stability before sharp lane turns
        y = float(bike_pos[1])
        vy = float(bike_vel[1])
        outer_scale = float(np.clip((speed - 1.0) / 2.8, 0.20, 1.0))
        yaw_des = float(np.clip((-0.26 * y - 0.14 * vy) * outer_scale, -0.22, 0.22))
        e_yaw = yaw_des - float(yaw)
        wind_lean_ff = float(np.clip(0.010 * float(wind[1]) * outer_scale, -0.035, 0.035))
        phi_lim = 0.07 + 0.10 * outer_scale
        phi_des = float(np.clip(-0.42 * outer_scale * e_yaw + wind_lean_ff, -phi_lim, phi_lim))

        v_eff = max(speed, 1.4)
        k_p = min(3.1, 6.4 / v_eff)
        k_d = min(0.82, 1.75 / v_eff)
        delta_des = float(
            np.clip(-k_p * (float(roll) - phi_des) - k_d * roll_rate - 0.05 * steer_qd, -0.52, 0.52)
        )

        steer_cmd = float(np.clip(delta_des + 0.65 * (delta_des - steer_q), -0.62, 0.62))
        lsh, lsr, lel = arm_ik_for_grip(steer_cmd, waist_pitch, is_left=True)
        rsh, rsr, rel = arm_ik_for_grip(steer_cmd, waist_pitch, is_left=False)

        waist_roll = float(np.clip(0.25 * outer_scale * phi_des, -0.08, 0.08))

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

    def _act_run(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        p = _SPRINT_PARAMS
        if not self._run_entered:
            self._run_entered = True
            self._run_phase = 0.0
            self._run_elapsed = 0.0
            self._wx_f = 0.0
            self._wy_f = 0.0
            self._wz_f = 0.0

        z_stand = p["z_stand"]
        hp0, kn0 = run_leg_ik(0.0, z_stand, margin=0.005)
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

        self._wx_f = 0.65 * self._wx_f + 0.35 * float(wx)
        self._wy_f = 0.65 * self._wy_f + 0.35 * float(wy)
        self._wz_f = 0.65 * self._wz_f + 0.35 * float(wz)

        cy, sy = math.cos(yaw), math.sin(yaw)
        vx = cy * float(vx_w) + sy * float(vy_w)
        vy = -sy * float(vx_w) + cy * float(vy_w)

        self._run_elapsed += self.dt
        ramp = min(1.0, self._run_elapsed / p["ramp_s"])
        z_nom = z_stand + (p["z_run"] - z_stand) * ramp

        freq = p["freq_start"] + (p["freq"] - p["freq_start"]) * ramp
        self._run_phase = (self._run_phase + freq * self.dt) % 1.0
        step_period = 0.5 / freq

        v_tgt = p["vx_des"] * ramp
        p_tgt = p["pitch_des"] * ramp

        vy_des = max(-0.30, min(0.30, -p["k_y_vy"] * y_pos))
        yaw_des = max(-0.30, min(0.30, -p["k_y_yaw"] * y_pos - p["k_vy_yaw"] * float(vy_w)))
        yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
        hy_cmd = max(-0.22, min(0.22, p["k_yaw"] * yaw_err - p["k_wz"] * self._wz_f))

        x_td = (
            p["k_rx"] * vx * step_period
            + p["k_vx"] * (vx - v_tgt)
            + p["k_p_td"] * (pitch - p_tgt)
            + p["k_d_td"] * self._wy_f
            + p["x_td_bias"] * ramp
        )
        x_td = max(-0.30, min(0.45, x_td))

        y_td = p["k_ry"] * vy * step_period + p["k_vy"] * (vy - vy_des) - p["k_r_td"] * roll
        y_td = max(-0.18, min(0.18, y_td))

        x_rear = max(-0.46, min(0.05, -x_td * p["rear_k"] - p["x_push"] * ramp))

        targets: dict[str, float] = {}
        for side, sign, phase_off in (("left", 1.0, 0.0), ("right", -1.0, 0.5)):
            pl = (self._run_phase + phase_off) % 1.0
            if pl < 0.5:
                u = pl / 0.5
                s_h = 0.5 * (1.0 - math.cos(math.pi * u))
                su = math.sin(math.pi * u)
                xf = x_rear + (x_td - x_rear) * s_h
                zf = z_nom - p["lift"] * su
                hp, kn = run_leg_ik(xf, zf, margin=0.005)
                hp -= pitch * p["sw_p_comp"]
                ap = -(hp + kn) - p["ank_dorsi"] * su
                hr = math.atan2(y_td + sign * p["sw_width"], max(0.2, zf)) - roll
                ar = -hr
            else:
                u = (pl - 0.5) / 0.5
                su = math.sin(math.pi * u)
                xf = x_td + (x_rear - x_td) * u
                ext = (
                    p["push_z"]
                    * (math.sin(math.pi * max(0.0, (u - 0.2) / 0.8)) if u > 0.2 else 0.0)
                    * ramp
                )
                zf = z_nom + ext
                hp, kn = run_leg_ik(xf, zf, margin=0.005)
                hp += p["k_p_st"] * (pitch - p_tgt) + p["k_d_st"] * self._wy_f
                push = (
                    p["ank_push"]
                    * (math.sin(math.pi * max(0.0, (u - 0.25) / 0.75)) if u > 0.25 else 0.0)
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


SubmittedPolicy = ReferencePolicy
