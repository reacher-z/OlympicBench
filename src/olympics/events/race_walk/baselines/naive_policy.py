"""Naive baseline for Olympic Race Walk: slow careful straight-knee double-support walk (Bronze tier)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_L_THIGH = 0.336
_L_SHIN = 0.300

_PARAMS: dict[str, float] = {
    "z_nom": 0.62177179,
    "ramp_s": 0.90000000,
    "freq_start": 2.03466053,
    "freq": 2.32486307,
    "vx_des": 1.79429834,
    "pitch_des": 0.05857591,
    "lift": 0.09450244,
    "push_z": 0.00695847,
    "k_rx": 0.33409050,
    "k_vx": 0.06316856,
    "k_p_td": 0.32754040,
    "k_d_td": 0.01000000,
    "x_td_bias": 0.00236201,
    "rear_k": 0.22755624,
    "x_push": 0.11495838,
    "k_ry": 0.45000000,
    "k_vy": 0.09200000,
    "k_r_td": 0.02700000,
    "sw_width": 0.01000000,
    "sw_p_comp": 0.72000000,
    "ank_dorsi": 0.05759181,
    "ank_push": 0.07907283,
    "ank_bias": -0.00800000,
    "k_ap": 0.04000000,
    "k_p_st": 0.33116162,
    "k_d_st": 0.02200000,
    "sway": 0.02502238,
    "k_r_st": 0.19434355,
    "k_dr_st": 0.02000000,
    "ar_ratio": 0.47400000,
    "k_y_vy": 0.19094201,
    "k_y_yaw": 0.70398380,
    "k_vy_yaw": 0.07500000,
    "k_yaw": 0.15883184,
    "k_wz": 0.00500000,
    "waist_p": -0.05543678,
    "k_wr": 0.08000000,
    "waist_yaw_amp": 0.17447358,
    "hip_yaw_swivel": 0.09591781,
    "arm_amp": 0.48095088,
    "arm_bias": 0.24000000,
    "elbow_bend": 1.32000000,
}


def _ik_leg(x: float, z: float) -> tuple[float, float]:
    """Planar 2-link sagittal leg IK returning (hip_pitch, knee) in radians."""
    r_max = _L_THIGH + _L_SHIN - 0.004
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


class NaivePolicy(AthletePolicy):
    """Careful continuous-contact straight-knee race-walking baseline (Bronze tier)."""

    name = "race_walk_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.dt: float = 0.02
        self.phase: float = 0.0
        self.go_elapsed: float = 0.0
        self._wx_f: float = 0.0
        self._wy_f: float = 0.0
        self._wz_f: float = 0.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.dt = float(meta["control_dt"])
        self.phase = 0.0
        self.go_elapsed = 0.0
        self._wx_f = 0.0
        self._wy_f = 0.0
        self._wz_f = 0.0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        p = _PARAMS

        z_ready = min(0.626, p["z_nom"] + 0.006)
        hp0, kn0 = _ik_leg(0.0, z_ready)
        ap0 = -(hp0 + kn0)

        # Hold motionless upright stance until the starting gun fires
        if float(obs["gun_fired"][0]) < 0.5:
            return self.helper.set_joints(
                self.helper.stand_action,
                {
                    "left_hip_pitch_joint": hp0,
                    "right_hip_pitch_joint": hp0,
                    "left_knee_joint": kn0,
                    "right_knee_joint": kn0,
                    "left_ankle_pitch_joint": ap0,
                    "right_ankle_pitch_joint": ap0,
                    "left_elbow_joint": p["elbow_bend"],
                    "right_elbow_joint": p["elbow_bend"],
                },
            )

        roll, pitch, yaw = _quat_to_euler(obs["root_quat"])
        vx_w, vy_w, _ = obs["root_linvel"]
        wx, wy, wz = obs["root_angvel"]
        y_pos = float(obs["pelvis_pos"][1])

        self._wx_f = 0.7 * self._wx_f + 0.3 * float(wx)
        self._wy_f = 0.7 * self._wy_f + 0.3 * float(wy)
        self._wz_f = 0.7 * self._wz_f + 0.3 * float(wz)

        cy, sy = math.cos(yaw), math.sin(yaw)
        vx = cy * float(vx_w) + sy * float(vy_w)
        vy = -sy * float(vx_w) + cy * float(vy_w)

        self.go_elapsed += self.dt
        ramp = min(1.0, self.go_elapsed / p["ramp_s"])
        freq = p["freq_start"] + (p["freq"] - p["freq_start"]) * ramp
        self.phase = (self.phase + freq * self.dt) % 1.0
        step_period = 0.5 / freq

        v_tgt = p["vx_des"] * ramp
        p_tgt = p["pitch_des"] * ramp

        # Lane centering & heading control inside the 1.40 m track lane
        vy_des = max(-0.30, min(0.30, -p["k_y_vy"] * y_pos))
        yaw_des = max(-0.32, min(0.32, -p["k_y_yaw"] * y_pos - p["k_vy_yaw"] * float(vy_w)))
        yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
        hy_steer = max(-0.22, min(0.22, p["k_yaw"] * yaw_err - p["k_wz"] * self._wz_f))

        # Closed-loop capture-point foot placement (sagittal + lateral)
        x_td = (
            p["k_rx"] * vx * step_period
            + p["k_vx"] * (vx - v_tgt)
            + p["k_p_td"] * (pitch - p_tgt)
            + p["k_d_td"] * self._wy_f
            + p["x_td_bias"] * ramp
        )
        x_td = max(-0.25, min(0.42, x_td))

        y_td = p["k_ry"] * vy * step_period + p["k_vy"] * (vy - vy_des) - p["k_r_td"] * roll
        y_td = max(-0.18, min(0.18, y_td))

        x_rear = max(-0.42, min(0.05, -x_td * p["rear_k"] - p["x_push"] * ramp))

        z_nom = p["z_nom"]
        c0 = math.cos(2.0 * math.pi * self.phase)
        swiv_hip = p["hip_yaw_swivel"] * ramp * c0

        targets: dict[str, float] = {}
        for side, sign, phase_off in (("left", 1.0, 0.0), ("right", -1.0, 0.5)):
            pl = (self.phase + phase_off) % 1.0
            if pl < 0.5:
                u = pl / 0.5
                s_h = 0.5 * (1.0 - math.cos(math.pi * u))
                su = math.sin(math.pi * u)
                xf = x_rear + (x_td - x_rear) * s_h
                zf = z_nom - p["lift"] * su
                hp, kn = _ik_leg(xf, zf)
                hp -= pitch * p["sw_p_comp"]
                ap = -(hp + kn) - p["ank_dorsi"] * su
                hr = math.atan2(y_td + sign * p["sw_width"], max(0.2, zf)) - roll
                ar = -hr
            else:
                u = (pl - 0.5) / 0.5
                su = math.sin(math.pi * u)
                xf = x_td + (x_rear - x_td) * u
                # Positive push_z in mid-stance locks the leading support leg straight
                zf = z_nom + p["push_z"] * su * ramp
                hp, kn = _ik_leg(xf, zf)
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
            targets[f"{side}_hip_yaw_joint"] = hy_steer - swiv_hip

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
