"""Reference baseline for Alpine Skiing Slalom: deep tucked parallel carving along tight inside line."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_L_THIGH = 0.336
_L_SHIN = 0.300


def _ik_leg(x: float, z: float) -> tuple[float, float]:
    """Planar 2-link sagittal leg IK returning (hip_pitch, knee) in radians."""
    r_max = _L_THIGH + _L_SHIN - 0.005
    r = math.sqrt(max(0.18 * 0.18, min(r_max * r_max, x * x + z * z)))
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


def _quat_to_slope_euler(q: np.ndarray, slope_rad: float) -> tuple[float, float, float]:
    """Convert world [w, x, y, z] pelvis quaternion to (roll, pitch, yaw) relative to snow piste."""
    c = math.cos(-0.5 * slope_rad)
    s = math.sin(-0.5 * slope_rad)
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    w = c * qw - s * qy
    x = c * qx + s * qz
    y = c * qy + s * qw
    z = c * qz - s * qx
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _eval_cosine_segment(
    s_query: float,
    s0: float,
    y0: float,
    s1: float,
    y1: float,
) -> tuple[float, float, float]:
    """Evaluate smooth C1 cosine curve from (s0, y0) to (s1, y1)."""
    length = max(1.0, s1 - s0)
    u = float(np.clip((s_query - s0) / length, 0.0, 1.0))
    dy = y1 - y0
    y_ref = y0 + 0.5 * dy * (1.0 - math.cos(math.pi * u))
    dyds = 0.5 * dy * (math.pi / length) * math.sin(math.pi * u)
    d2yds2 = 0.5 * dy * ((math.pi / length) ** 2) * math.cos(math.pi * u)
    return y_ref, dyds, d2yds2


class ReferencePolicy(AthletePolicy):
    """Aggressive World-Cup tucked parallel carver hugging inside slalom poles (Gold tier)."""

    name = "alpine_skiing_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._phi_smooth: float = 0.0
        self._dz_smooth: float = 0.0
        self._prev_gate_idx: int = 0
        self._seg_s0: float = 0.0
        self._seg_y0: float = 0.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self._phi_smooth = 0.0
        self._dz_smooth = 0.0
        self._prev_gate_idx = 0
        self._seg_s0 = 0.0
        self._seg_y0 = 0.0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        t = float(obs["time"][0])
        s, y, _ = (float(obs["slope_pos"][0]), float(obs["slope_pos"][1]), float(obs["slope_pos"][2]))
        vs, vy, _ = (float(obs["slope_vel"][0]), float(obs["slope_vel"][1]), float(obs["slope_vel"][2]))
        slope_rad = float(obs["slope_angle"][0])
        roll, pitch, _ = _quat_to_slope_euler(obs["root_quat"], slope_rad)
        wx, wy, _ = (float(obs["root_angvel"][0]), float(obs["root_angvel"][1]), float(obs["root_angvel"][2]))

        # Deep aerodynamic alpine racing tuck (lowers head height -> minimal CdA drag)
        ramp = min(1.0, t / 0.45)
        z_base = 0.62 - 0.20 * ramp

        ds_g, dy_g = float(obs["next_gate_rel"][0]), float(obs["next_gate_rel"][1])
        ds_2, dy_2 = float(obs["after_next_gate_rel"][0]), float(obs["after_next_gate_rel"][1])
        g_idx = int(obs["next_gate_idx"][0])

        # Tight racing line hugging inside turning poles (inside_bias = 0.38 m leaves ~24 cm margin)
        inside_bias = 0.38
        s1 = s + ds_g
        y_gate1 = y + dy_g
        y1 = (y_gate1 - math.copysign(inside_bias, y_gate1)) if g_idx < 5 else 0.0
        s2 = s + ds_2
        y_gate2 = y + dy_2
        y2 = (y_gate2 - math.copysign(inside_bias, y_gate2)) if (g_idx + 1 < 5) else 0.0

        if g_idx != self._prev_gate_idx:
            self._seg_s0 = s
            self._seg_y0 = y
            self._prev_gate_idx = g_idx

        # Continuous multi-segment lookahead flowing smoothly into the next gate for early turn initiation
        s_look = s + 0.23 * max(0.0, vs)
        if s_look <= s1 or g_idx >= 5:
            y_ref, dyds, d2yds2 = _eval_cosine_segment(s_look, self._seg_s0, self._seg_y0, s1, y1)
        else:
            y_ref, dyds, d2yds2 = _eval_cosine_segment(s_look, s1, y1, s2, y2)

        y_now_ref, _, _ = _eval_cosine_segment(s, self._seg_s0, self._seg_y0, s1, y1)
        y_err = 0.55 * (y_now_ref - y) + 0.45 * (y_ref - y)
        vy_ref = dyds * max(1.5, vs)

        # Curvature feedforward gated by proximity to reference line + crisp closed-loop PD
        ff_w = float(np.clip(1.0 - abs(y_now_ref - y) / 0.55, 0.0, 1.0))
        ay_ref = ff_w * float(np.clip(d2yds2 * (vs * vs), -6.5, 6.5))
        ay_cmd = float(np.clip(ay_ref + 5.2 * (vy_ref - vy) + 10.5 * y_err, -7.2, 7.2))

        # Invert sidecut carving physics: a_c = 2.4 * v^2 * sin(phi) / 3.8
        v2 = max(3.6, vs * vs + vy * vy)
        phi_raw = float(np.clip(ay_cmd * (3.8 / (2.4 * v2)), -0.28, 0.28))
        self._phi_smooth = 0.45 * self._phi_smooth + 0.55 * phi_raw

        # Dynamic equilibrium pelvis lean matched to actual measured ski edge carving force
        phi_act = 0.5 * (float(obs["ski_edge_angles"][0]) + float(obs["ski_edge_angles"][1]))
        ac_act = 2.40 * (vs * vs + vy * vy) * math.sin(float(np.clip(phi_act, -0.34, 0.34))) / 3.8
        roll_eq = float(np.clip(-0.58 * math.atan2(ac_act, 9.81), -0.22, 0.22))

        roll_err = roll_eq - roll
        self._dz_smooth = 0.60 * self._dz_smooth + 0.40 * float(
            np.clip(0.38 * roll_err - 0.035 * wx, -0.095, 0.095)
        )
        hpl, knl = _ik_leg(0.015, float(np.clip(z_base + self._dz_smooth, 0.34, 0.625)))
        hpr, knr = _ik_leg(0.015, float(np.clip(z_base - self._dz_smooth, 0.34, 0.625)))
        u_pitch = float(np.clip(0.32 * (0.04 - pitch) - 0.04 * wy, -0.12, 0.12))

        hr_stance = 0.06 * ramp
        ar_base = float(np.clip(-self._phi_smooth - 0.68 * roll, -0.25, 0.25))

        return self.helper.set_joints(
            self.helper.stand_action,
            {
                "left_hip_pitch_joint": hpl,
                "left_knee_joint": knl,
                "left_ankle_pitch_joint": -(hpl + knl) - u_pitch,
                "right_hip_pitch_joint": hpr,
                "right_knee_joint": knr,
                "right_ankle_pitch_joint": -(hpr + knr) - u_pitch,
                "left_hip_roll_joint": hr_stance,
                "right_hip_roll_joint": -hr_stance,
                "left_hip_yaw_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "left_ankle_roll_joint": float(np.clip(ar_base - hr_stance, -0.25, 0.25)),
                "right_ankle_roll_joint": float(np.clip(ar_base + hr_stance, -0.25, 0.25)),
                "waist_pitch_joint": 0.52 * ramp,
                "waist_roll_joint": 0.0,
                "left_shoulder_pitch_joint": 0.88 * ramp,
                "right_shoulder_pitch_joint": 0.88 * ramp,
                "left_shoulder_roll_joint": 0.15,
                "right_shoulder_roll_joint": -0.15,
                "left_elbow_joint": 1.44 * ramp,
                "right_elbow_joint": 1.44 * ramp,
            },
        )


SubmittedPolicy = ReferencePolicy
