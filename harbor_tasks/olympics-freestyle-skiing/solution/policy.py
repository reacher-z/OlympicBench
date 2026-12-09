"""Reference baseline for Freestyle Skiing Big Air: big pop + 360-deg backflip + double ski grab + stomp (GOLD)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw


class ReferencePolicy(AthletePolicy):
    """Olympic Gold Big Air controller: deep kicker crouch, explosive pop, closed-loop 360-deg backflip + grab, and compliant stomp."""

    name = "freestyle_skiing_reference"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self._dt = float(meta.get("control_dt", 0.02))
        self._pop_started: bool = False
        self._takeoff_t: float | None = None
        self._landing_t: float | None = None
        self._pitch_unwrap: float = 0.0
        self._prev_pitch_full: float | None = None
        self._opened: bool = False
        self._knee_peak: float = 0.65

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        px = float(obs["pelvis_pos"][0])
        vx = float(obs["root_linvel"][0])
        vz = float(obs["root_linvel"][2])
        R_p = _quat_to_mat(obs["root_quat"])
        roll, pitch, _yaw = _mat_to_rpy(R_p)
        pitch_full = math.atan2(float(-R_p[2, 0]), float(R_p[2, 2]))
        wx, wy, _wz = (float(v) for v in obs["root_angvel"])
        airborne = float(obs["airborne"][0]) > 0.5
        landed = float(obs["landed"][0]) > 0.5
        sa = float(obs["surface_slope_ahead"][0])
        theta_land = float(obs["landing_slope"][0])

        if airborne and self._takeoff_t is None:
            self._takeoff_t = t
            self._pitch_unwrap = pitch_full
            self._prev_pitch_full = pitch_full
        elif airborne and self._prev_pitch_full is not None:
            dth = math.atan2(
                math.sin(pitch_full - self._prev_pitch_full),
                math.cos(pitch_full - self._prev_pitch_full),
            )
            self._pitch_unwrap += dth
            self._prev_pitch_full = pitch_full
        if landed and self._landing_t is None:
            self._landing_t = t

        act = self.h.stand_action.copy()
        updates: dict[str, float] = {
            "left_hand_thumb_1_joint": 0.0,
            "right_hand_thumb_1_joint": 0.0,
            "left_shoulder_pitch_joint": 0.20,
            "right_shoulder_pitch_joint": 0.20,
        }

        if not airborne and not landed:
            a = min(1.0, t / 0.25)
            lip_cue = float(np.clip((px + 1.6) / 1.6, 0.0, 1.0)) * 0.16
            tp = -sa - (0.02 if px > -12.1 else 0.0) + lip_cue
            u_p = -0.75 * (tp - pitch) + 0.12 * wy
            u_r = 0.22 * roll + 0.03 * wx
            pop_x = -0.124 * max(vx, 5.5)
            if px >= pop_x:
                self._pop_started = True

            if px < -1.8:
                updates.update(
                    {
                        "left_hip_pitch_joint": a * (-0.35 + 0.45 * u_p),
                        "right_hip_pitch_joint": a * (-0.35 + 0.45 * u_p),
                        "left_knee_joint": a * 0.60,
                        "right_knee_joint": a * 0.60,
                        "left_ankle_pitch_joint": a * (-0.25 + 0.85 * u_p),
                        "right_ankle_pitch_joint": a * (-0.25 + 0.85 * u_p),
                        "left_hip_roll_joint": a * u_r,
                        "right_hip_roll_joint": a * u_r,
                        "left_ankle_roll_joint": -a * u_r,
                        "right_ankle_roll_joint": -a * u_r,
                        "waist_pitch_joint": a * (0.06 - 0.35 * u_p),
                    }
                )
            elif not self._pop_started:
                wp = float(np.clip((px + 1.8) / max(0.15, 1.8 + pop_x), 0.0, 1.0))
                updates.update(
                    {
                        "left_hip_pitch_joint": -0.35 - 0.40 * wp + 0.45 * u_p,
                        "right_hip_pitch_joint": -0.35 - 0.40 * wp + 0.45 * u_p,
                        "left_knee_joint": 0.60 + 0.68 * wp,
                        "right_knee_joint": 0.60 + 0.68 * wp,
                        "left_ankle_pitch_joint": -0.25 - 0.28 * wp + 0.85 * u_p,
                        "right_ankle_pitch_joint": -0.25 - 0.28 * wp + 0.85 * u_p,
                        "left_hip_roll_joint": u_r,
                        "right_hip_roll_joint": u_r,
                        "left_ankle_roll_joint": -u_r,
                        "right_ankle_roll_joint": -u_r,
                        "waist_pitch_joint": 0.10 - 0.25 * u_p,
                        "left_shoulder_pitch_joint": 0.55 * wp,
                        "right_shoulder_pitch_joint": 0.55 * wp,
                        "left_shoulder_roll_joint": 0.30,
                        "right_shoulder_roll_joint": -0.30,
                    }
                )
            else:
                # Explosive upward pop + symmetric backflip launch off kicker lip
                updates.update(
                    {
                        "left_hip_pitch_joint": 0.00,
                        "right_hip_pitch_joint": 0.00,
                        "left_knee_joint": 0.08,
                        "right_knee_joint": 0.08,
                        "left_ankle_pitch_joint": 0.26,
                        "right_ankle_pitch_joint": 0.26,
                        "left_hip_roll_joint": 0.5 * u_r,
                        "right_hip_roll_joint": 0.5 * u_r,
                        "left_ankle_roll_joint": -0.5 * u_r,
                        "right_ankle_roll_joint": -0.5 * u_r,
                        "waist_pitch_joint": -0.22,
                        "left_shoulder_pitch_joint": -1.25,
                        "right_shoulder_pitch_joint": -1.25,
                        "left_shoulder_roll_joint": 0.45,
                        "right_shoulder_roll_joint": -0.45,
                    }
                )
        elif airborne:
            t_air = t - (self._takeoff_t or t)

            n_w = np.array([-math.sin(theta_land), 0.0, math.cos(theta_land)], dtype=np.float64)
            n_b = R_p.T @ n_w
            rp = math.atan2(float(n_b[0]), float(n_b[2]))
            rr = math.atan2(float(n_b[1]), float(n_b[2]))

            # Analytical remaining flight time to the -26 deg landing deck plane
            pz = float(obs["pelvis_pos"][2])
            z_plane = 7.50 + (px - 2.50) * math.tan(theta_land)
            h_rel = max(0.0, pz - z_plane - 0.82)
            v_rel_z = vz - vx * math.tan(theta_land)
            disc = max(0.0, v_rel_z * v_rel_z + 2.0 * 9.81 * h_rel)
            t_rem = max(0.05, (v_rel_z + math.sqrt(disc)) / 9.81)

            rem_deg = math.degrees(self._pitch_unwrap) - (-336.0)
            omega_bf = max(0.0, -math.degrees(wy))

            if not self._opened and t_air > 0.72 and (
                omega_bf * 0.54 * t_rem >= rem_deg or rem_deg < 48.0 or t_rem < 0.14
            ):
                self._opened = True

            if not self._opened:
                # Tight compact aerial tuck + double ski grab
                updates.update(
                    {
                        "left_hip_pitch_joint": -1.95,
                        "right_hip_pitch_joint": -1.95,
                        "left_knee_joint": 2.50,
                        "right_knee_joint": 2.50,
                        "left_ankle_pitch_joint": -0.45,
                        "right_ankle_pitch_joint": -0.45,
                        "waist_pitch_joint": 0.35,
                        "left_shoulder_pitch_joint": -0.65,
                        "right_shoulder_pitch_joint": -0.65,
                        "left_shoulder_roll_joint": 0.02,
                        "right_shoulder_roll_joint": -0.02,
                        "left_elbow_joint": 0.70,
                        "right_elbow_joint": 0.70,
                    }
                )
            else:
                # Closed-loop moment-of-inertia landing alignment
                trim = float(np.clip((rem_deg - omega_bf * t_rem) / 40.0, -0.75, 0.85)) if t_rem > 0.14 else 0.0
                k_cmd = float(np.clip(0.66 + 0.90 * trim, 0.30, 1.65))
                h_cmd = -0.62 * k_cmd
                ank_l = float(np.clip(rp - h_cmd - k_cmd, -0.78, 0.45)) if t_rem < 0.50 else -0.28
                sh_r = float(np.clip(1.15 - 0.85 * trim, 0.25, 1.48))
                sh_p_air = float(np.clip(-0.35 + 1.1 * min(0.0, trim), -1.55, -0.20))
                updates.update(
                    {
                        "left_hip_pitch_joint": h_cmd,
                        "right_hip_pitch_joint": h_cmd,
                        "left_knee_joint": k_cmd,
                        "right_knee_joint": k_cmd,
                        "left_ankle_pitch_joint": ank_l,
                        "right_ankle_pitch_joint": ank_l,
                        "left_ankle_roll_joint": float(np.clip(-rr, -0.25, 0.25)),
                        "right_ankle_roll_joint": float(np.clip(-rr, -0.25, 0.25)),
                        "waist_pitch_joint": 0.08,
                        "left_shoulder_pitch_joint": sh_p_air,
                        "right_shoulder_pitch_joint": sh_p_air,
                        "left_shoulder_roll_joint": sh_r,
                        "right_shoulder_roll_joint": -sh_r,
                        "left_elbow_joint": 0.75,
                        "right_elbow_joint": 0.75,
                    }
                )
        else:
            # Compliant hydraulic knee absorption + whole-body arm counterbalance stomp
            t_land = t - (self._landing_t or t)
            q_j = obs["joint_pos"]
            lk = self.h.idx("left_knee_joint")
            rk = self.h.idx("right_knee_joint")
            q_k = 0.5 * (float(q_j[lk]) + float(q_j[rk]))
            if t_land < 0.24:
                self._knee_peak = max(self._knee_peak, min(1.30, q_k + 0.05))
                knee_t = self._knee_peak
            else:
                rec = min(1.0, (t_land - 0.24) / 0.35)
                knee_t = (1.0 - rec) * self._knee_peak + rec * 0.60
            hip_t = -0.58 * knee_t
            ank_b = -0.42 * knee_t

            n_w = np.array([-math.sin(sa), 0.0, math.cos(sa)], dtype=np.float64)
            n_b = R_p.T @ n_w
            pe = math.atan2(float(n_b[0]), float(n_b[2]))
            re = math.atan2(float(n_b[1]), float(n_b[2]))
            u_p = -1.05 * pe + 0.20 * wy
            u_r = 0.24 * re + 0.04 * wx
            dk = float(np.clip(0.65 * re + 0.10 * wx, -0.30, 0.30))
            sh_p = float(np.clip(0.10 - 2.2 * pe + 0.22 * wy, -1.1, 0.35))

            updates.update(
                {
                    "left_hip_pitch_joint": hip_t + 0.45 * u_p - 0.5 * dk,
                    "right_hip_pitch_joint": hip_t + 0.45 * u_p + 0.5 * dk,
                    "left_knee_joint": knee_t + dk,
                    "right_knee_joint": knee_t - dk,
                    "left_ankle_pitch_joint": ank_b + 0.85 * u_p - 0.5 * dk,
                    "right_ankle_pitch_joint": ank_b + 0.85 * u_p + 0.5 * dk,
                    "left_hip_roll_joint": u_r,
                    "right_hip_roll_joint": u_r,
                    "left_ankle_roll_joint": -u_r,
                    "right_ankle_roll_joint": -u_r,
                    "waist_pitch_joint": 0.05 - 0.42 * u_p,
                    "left_shoulder_pitch_joint": sh_p,
                    "right_shoulder_pitch_joint": sh_p,
                    "left_shoulder_roll_joint": 0.65,
                    "right_shoulder_roll_joint": -0.65,
                    "left_elbow_joint": 1.10,
                    "right_elbow_joint": 1.10,
                }
            )

        return self.h.set_joints(act, updates)


SubmittedPolicy = ReferencePolicy
