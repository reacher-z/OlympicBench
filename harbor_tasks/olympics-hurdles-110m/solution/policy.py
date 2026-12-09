"""Reference baseline for 110m Hurdles: rhythmic fast sprinting gait with phase-locked hurdle clearance."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_L_THIGH = 0.336
_L_SHIN = 0.300

_PARAMS: dict[str, float] = {
    "z_stand": 0.5750551047413449,
    "z_run": 0.564,
    "ramp_s": 0.7800374814181938,
    "freq_start": 2.5589889928769,
    "freq": 2.8071366181028807,
    "vx_des": 3.403932997407133,
    "pitch_des": 0.12822438963020555,
    "lift": 0.14316048399037135,
    "push_z": 0.02926706227875419,
    "k_rx": 0.15,
    "k_vx": 0.045034602773449735,
    "k_p_td": 0.20079323118761286,
    "k_d_td": 0.014074092509877227,
    "x_td_bias": -0.021271324875634767,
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
    "k_p_st": 0.22110289536703256,
    "k_d_st": 0.04654238195453736,
    "sway": 0.046076355095367304,
    "k_r_st": 0.1613522287388119,
    "k_dr_st": 0.03408944514838114,
    "ar_ratio": 0.4742896119093486,
    "k_y_vy": 0.2787947014562494,
    "k_y_yaw": 0.7595305170937882,
    "k_vy_yaw": 0.06080632657018851,
    "k_yaw": 0.29434693629199415,
    "k_wz": 0.006600757064230616,
    "waist_p": 0.11026326887838275,
    "k_wr": 0.0,
    "waist_yaw_amp": -0.141789457445993,
    "arm_amp": 0.4,
    "arm_bias": 0.2254697218346776,
    "elbow_bend": 1.0273153490560503,
    "h_dorsi": 0.10,
    "h_front": 0.55,
    "h_back": 0.30,
    "k_plock": 0.34,
    "d_to": 0.40556931852342193,
    "ph_tgt": 0.29,
    "df_max": 0.2973311968772935,
}


def _smoothstep(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


def _ik_leg(x: float, z: float) -> tuple[float, float]:
    """Planar 2-link sagittal leg IK returning (hip_pitch, knee) in radians."""
    r_max = _L_THIGH + _L_SHIN - 0.005
    r_min = 0.16
    r = math.sqrt(max(r_min * r_min, min(r_max * r_max, x * x + z * z)))
    cos_k = max(
        -1.0,
        min(1.0, (r * r - _L_THIGH * _L_THIGH - _L_SHIN * _L_SHIN) / (2.0 * _L_THIGH * _L_SHIN)),
    )
    knee = math.acos(cos_k)
    hip_pitch = -(
        math.atan2(x, max(1e-4, z))
        + math.atan2(_L_SHIN * math.sin(knee), _L_THIGH + _L_SHIN * math.cos(knee))
    )
    return hip_pitch, knee


def _quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class ReferencePolicy(AthletePolicy):
    """Rhythmic closed-loop fast gait with phase-locked hurdle cadence and lane lock (Gold tier)."""

    name = "hurdles_110m_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.dt: float = 0.02
        self.phase: float = 0.0
        self.go_elapsed: float = 0.0
        self.wait_elapsed: float = 0.0
        self._wx_f: float = 0.0
        self._wy_f: float = 0.0
        self._wz_f: float = 0.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.dt = float(meta["control_dt"])
        self.phase = 0.0
        self.go_elapsed = 0.0
        self.wait_elapsed = 0.0
        self._wx_f = 0.0
        self._wy_f = 0.0
        self._wz_f = 0.0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        p = _PARAMS
        z_stand = p["z_stand"]

        # Smoothly coil into athletic start crouch before the starting gun without false-starting
        if float(obs["gun_fired"][0]) < 0.5:
            self.wait_elapsed += self.dt
            alpha = min(1.0, self.wait_elapsed / 0.25)
            z_cur = 0.625 + (z_stand - 0.625) * alpha
            hp0, kn0 = _ik_leg(0.0, z_cur)
            ap0 = -(hp0 + kn0)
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

        roll, pitch, yaw = _quat_to_euler(obs["root_quat"])
        vx_w, vy_w, _ = obs["root_linvel"]
        wx, wy, wz = obs["root_angvel"]
        y_pos = float(obs["pelvis_pos"][1])
        d_h = float(obs["next_hurdle_dist"][0])

        self._wx_f = 0.65 * self._wx_f + 0.35 * float(wx)
        self._wy_f = 0.65 * self._wy_f + 0.35 * float(wy)
        self._wz_f = 0.65 * self._wz_f + 0.35 * float(wz)

        cy, sy = math.cos(yaw), math.sin(yaw)
        vx = cy * float(vx_w) + sy * float(vy_w)
        vy = -sy * float(vx_w) + cy * float(vy_w)

        self.go_elapsed += self.dt
        ramp = min(1.0, self.go_elapsed / p["ramp_s"])
        z_nom = z_stand + (p["z_run"] - z_stand) * ramp

        # High-cadence sprinting with smooth phase-locking on hurdle approach
        freq = p["freq_start"] + (p["freq"] - p["freq_start"]) * ramp
        if 0.20 < d_h < 2.6:
            w_pl = _smoothstep((d_h - 0.20) / 0.30) * _smoothstep((2.6 - d_h) / 0.40)
            d_to = d_h - p["d_to"]
            t_rem = max(0.0, d_to / max(1.0, vx))
            ph_pred = (self.phase + freq * t_rem) % 0.5
            err = (p["ph_tgt"] % 0.5 - ph_pred + 0.25) % 0.5 - 0.25
            df = max(-p["df_max"], min(p["df_max"], p["k_plock"] * err / max(0.25, t_rem)))
            freq += df * w_pl

        w_h = (
            _smoothstep((p["h_front"] - d_h) / 0.18) * _smoothstep((d_h + p["h_back"]) / 0.15)
            if -p["h_back"] < d_h < p["h_front"]
            else 0.0
        )

        self.phase = (self.phase + freq * self.dt) % 1.0
        step_period = 0.5 / freq

        v_tgt = p["vx_des"] * ramp
        p_tgt = p["pitch_des"] * ramp

        # Tight lane centering and heading regulation over every hurdle plane
        vy_des = max(-0.30, min(0.30, -p["k_y_vy"] * y_pos))
        yaw_des = max(-0.30, min(0.30, -p["k_y_yaw"] * y_pos - p["k_vy_yaw"] * float(vy_w)))
        yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
        hy_cmd = max(-0.22, min(0.22, p["k_yaw"] * yaw_err - p["k_wz"] * self._wz_f))

        # Closed-loop Raibert capture-point touchdown placement
        x_td = (
            p["k_rx"] * vx * step_period
            + p["k_vx"] * (vx - v_tgt)
            + p["k_p_td"] * (pitch - p_tgt)
            + p["k_d_td"] * self._wy_f
            + p["x_td_bias"] * ramp
        )
        x_td = max(-0.30, min(0.46, x_td))

        y_td = p["k_ry"] * vy * step_period + p["k_vy"] * (vy - vy_des) - p["k_r_td"] * roll
        y_td = max(-0.18, min(0.18, y_td))

        x_rear = max(-0.46, min(0.05, -x_td * p["rear_k"] - p["x_push"] * ramp))

        targets: dict[str, float] = {}
        for side, sign, phase_off in (("left", 1.0, 0.0), ("right", -1.0, 0.5)):
            pl = (self.phase + phase_off) % 1.0
            if pl < 0.5:
                u = pl / 0.5
                s_h = 0.5 * (1.0 - math.cos(math.pi * u))
                su = math.sin(math.pi * u)
                xf = x_rear + (x_td - x_rear) * s_h
                zf = max(0.22, z_nom - p["lift"] * su)
                hp, kn = _ik_leg(xf, zf)
                hp -= pitch * p["sw_p_comp"]
                ap = -(hp + kn) - (p["ank_dorsi"] + p["h_dorsi"] * w_h) * su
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
                hp, kn = _ik_leg(xf, zf)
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

        c0 = math.cos(2.0 * math.pi * self.phase)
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


SubmittedPolicy = ReferencePolicy
