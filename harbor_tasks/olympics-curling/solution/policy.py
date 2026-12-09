"""Strong Reference baseline for Curling: Coulomb-ice physics + closed-loop speed & drift/curl control."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.events.curling.event import NOMINAL_CURL_COEFF, STONE_MASS
from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "curling_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.release_idx: int = 43
        self._base: np.ndarray | None = None
        self._init_yaw: float | None = None
        self._init_xy: np.ndarray | None = None
        self._released: bool = False

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])
        self._base = self.helper.set_joints(
            self.helper.stand_action,
            {
                "left_shoulder_pitch_joint": 0.2,
                "right_shoulder_pitch_joint": 0.2,
            },
        )
        self._init_yaw = None
        self._init_xy = None
        self._released = False

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None and self._base is not None
        if self._init_yaw is None:
            qw, qx, qy, qz = obs["root_quat"]
            self._init_yaw = float(
                np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            )
            self._init_xy = obs["stone_pos"][:2].copy()

        assert self._init_xy is not None
        t = float(obs["time"][0])
        mu_ice = float(obs["ice_conditions"][0])
        curl_coeff = float(obs["ice_conditions"][1])
        ice_drift = float(obs["ice_conditions"][2])
        target_x = float(obs["target_button"][0])
        target_y = float(obs["target_button"][1])
        sx = float(obs["stone_pos"][0])
        vx = float(obs["stone_vel"][0])

        # Analytical Coulomb-ice glide kinematics to compute target draw velocity
        g = 9.81
        d_glide = max(1.0, target_x - (float(self._init_xy[0]) + 0.05))
        v_req = math.sqrt(2.0 * mu_ice * g * d_glide)
        t_glide = v_req / max(mu_ice * g, 1e-4)

        # Predict lateral pebble drift + spin-curl sensitivity over the glide duration
        dy_drift = 0.45 * ice_drift * (t_glide * t_glide)
        dy_curl_delta = -0.22 * ((curl_coeff - NOMINAL_CURL_COEFF) / STONE_MASS) * (
            t_glide * t_glide
        )
        y_err_pred = float(self._init_xy[1]) + dy_drift + dy_curl_delta

        # Decoupled waist-yaw aim compensation & feedforward push weight scaling
        wy_off = float(np.clip((target_y - y_err_pred) / 20.5 + 0.005, -0.08, 0.08))
        yc = -self._init_yaw + wy_off
        a_ff = float(np.clip((v_req - 1.415 + 0.65 * wy_off) / 0.19, -0.35, 1.05))

        back = self.helper.set_joints(
            self._base,
            {
                "waist_yaw_joint": -0.35 - 0.04 * a_ff + yc,
                "waist_pitch_joint": -0.09 - 0.04 * a_ff,
                "right_shoulder_pitch_joint": 0.42 + 0.06 * a_ff,
                "right_elbow_joint": 0.98 - 0.06 * a_ff,
                "left_shoulder_pitch_joint": -0.32 - 0.10 * a_ff,
            },
        )

        if t < 0.45:
            act = self.helper.blend(self._base, back, t / 0.45)
            act[self.release_idx] = 0.0
            return act

        if not self._released:
            dt_push = t - 0.45
            # Live predicted stopping X from current stone position and speed
            x_pred = sx + (vx * vx) / max(2.0 * mu_ice * g, 1e-4)
            if (dt_push >= 0.09 and x_pred >= target_x - 0.08) or dt_push >= 0.13:
                self._released = True
                act = self._base.copy()
                act[self.release_idx] = 1.0
                return act

            # Closed-loop speed tracking during forward drive compensates stance perturbations
            frac = float(np.clip((dt_push - 0.05) / 0.065, 0.0, 1.0))
            v_ref = v_req * frac
            a_fb = float(np.clip(3.6 * (v_ref - vx), -0.65, 0.95)) if dt_push >= 0.06 else 0.0
            a = float(np.clip(a_ff + a_fb, -0.55, 1.35))

            fwd = self.helper.set_joints(
                self._base,
                {
                    "waist_yaw_joint": 0.23 + 0.06 * a + yc,
                    "waist_pitch_joint": 0.36 + 0.06 * a,
                    "right_shoulder_pitch_joint": -1.03 - 0.16 * a,
                    "right_shoulder_roll_joint": -0.22,
                    "right_elbow_joint": 1.68 + 0.05 * a,
                    "right_wrist_roll_joint": 0.0,
                    "left_shoulder_pitch_joint": 0.82 + 0.10 * a,
                },
            )
            act = fwd.copy()
            act[self.release_idx] = 0.0
            return act

        act = self._base.copy()
        act[self.release_idx] = 1.0
        return act


SubmittedPolicy = ReferencePolicy
