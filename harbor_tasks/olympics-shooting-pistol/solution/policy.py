"""Reference baseline for 10m Air Pistol Shooting: closed-loop 3D Jacobian aiming + recoil recovery."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_MUZZLE_SPEED = 160.0
_GRAVITY = 9.81


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert MuJoCo quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class ReferencePolicy(AthletePolicy):
    """Closed-loop 3D muzzle-to-target Jacobian/IK controller with ballistic drop & recoil gating."""

    name = "shooting_pistol_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.trigger_idx: int = 43
        self.dt: float = 0.02
        self._init_yaw: float | None = None

        # Closed-loop aiming offsets (integrated Jacobian IK state)
        self._yaw_int: float = 0.0
        self._pitch_int: float = 0.0
        self._roll_int: float = -0.22
        self._last_shots_fired: int = 0
        self._last_fire_time: float = -10.0
        self._stable_steps: int = 0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.trigger_idx = int(meta["nu"])
        self.dt = float(meta.get("control_dt", 0.02))
        self._init_yaw = None
        self._yaw_int = 0.0
        self._pitch_int = 0.0
        self._roll_int = -0.22
        self._last_shots_fired = 0
        self._last_fire_time = -10.0
        self._stable_steps = 0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        t = float(obs["time"][0])

        if self._init_yaw is None:
            qw, qx, qy, qz = obs["root_quat"]
            self._init_yaw = float(
                math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            )

        shots_fired = round(float(obs["shots_fired"][0]))
        if shots_fired > self._last_shots_fired:
            self._last_shots_fired = shots_fired
            self._last_fire_time = t
            self._stable_steps = 0

        # 1. Active ankle balance stabilization using torso pitch & root angular velocity
        # Positive ankle_pitch leans torso backward (-pitch), so positive torso_pitch needs +ankle_pitch.
        torso_mat = obs["torso_xmat"].reshape(3, 3)
        torso_pitch = float(math.asin(np.clip(-torso_mat[2, 0], -0.95, 0.95)))
        pitch_rate = float(obs["root_angvel"][1])
        ankle_pitch = float(np.clip(0.020 + 0.28 * torso_pitch + 0.06 * pitch_rate, -0.12, 0.12))

        # 2. Compute exact 3D ballistic aim direction with gravity drop compensation
        muzzle_pos = obs["muzzle_pos"]
        muzzle_dir = obs["muzzle_dir"]
        target = obs["target_center"]
        dist_x = max(1.0, float(target[0] - muzzle_pos[0]))
        t_flight = dist_x / _MUZZLE_SPEED
        aim_point = target.copy()
        aim_point[2] += 0.5 * _GRAVITY * t_flight * t_flight

        vec_to_aim = aim_point - muzzle_pos
        d_des = vec_to_aim / (float(np.linalg.norm(vec_to_aim)) + 1e-12)

        # 3. 3D geometric orientation error in pistol/wrist frame (exact local Jacobian)
        # e_rot_world = muzzle_dir x d_des rotates muzzle_dir onto d_des
        e_rot_world = np.cross(muzzle_dir, d_des)
        r_pistol = _quat_to_rotmat(obs["pistol_quat"])
        e_local = r_pistol.T @ e_rot_world
        w_local = r_pistol.T @ obs["pistol_angvel"]

        # e_local[1] = pitch error around local +Y (positive -> need nose down, i.e., +pitch joint)
        # e_local[2] = yaw error around local +Z (positive -> need nose left, i.e., +yaw joint)
        pitch_err = float(e_local[1])
        yaw_err = float(e_local[2])
        # Keep sights upright (pistol local Y horizontal -> r_pistol[2, 1] == 0)
        roll_err = float(-r_pistol[2, 1])

        # Engage closed-loop Jacobian IK once arm is mostly raised
        if t >= 0.45:
            ki = 2.6
            self._yaw_int = float(np.clip(self._yaw_int + ki * yaw_err * self.dt, -0.55, 0.55))
            self._pitch_int = float(np.clip(self._pitch_int + ki * pitch_err * self.dt, -0.45, 0.45))
            self._roll_int = float(np.clip(self._roll_int + 1.8 * roll_err * self.dt, -0.80, 0.40))

        kp_yaw, kd_yaw = 0.72, 0.045
        kp_pitch, kd_pitch = 0.72, 0.045
        yaw_cmd = self._yaw_int + kp_yaw * yaw_err - kd_yaw * float(w_local[2])
        pitch_cmd = self._pitch_int + kp_pitch * pitch_err - kd_pitch * float(w_local[1])

        # Split IK commands smoothly across macro (waist/shoulder) and micro (wrist) joints
        aim_pose = self.helper.set_joints(
            self.helper.stand_action,
            {
                "left_ankle_pitch_joint": ankle_pitch,
                "right_ankle_pitch_joint": ankle_pitch,
                "waist_yaw_joint": -0.215 - self._init_yaw + 0.55 * yaw_cmd,
                "waist_pitch_joint": -0.06,
                "right_shoulder_pitch_joint": -1.55 + 0.55 * pitch_cmd,
                "right_shoulder_roll_joint": -0.08,
                "right_shoulder_yaw_joint": 0.0,
                "right_elbow_joint": 1.48,
                "right_wrist_roll_joint": self._roll_int,
                "right_wrist_pitch_joint": 0.45 * pitch_cmd,
                "right_wrist_yaw_joint": 0.45 * yaw_cmd,
                "left_shoulder_pitch_joint": 0.55,
                "left_shoulder_roll_joint": 0.25,
                "left_elbow_joint": 1.25,
            },
        )

        alpha = min(1.0, t / 0.55)
        act = self.helper.blend(self.helper.stand_action, aim_pose, alpha)

        # 4. Recoil recovery & ballistic aim stabilization trigger gate
        shots_rem = round(float(obs["shots_remaining"][0]))
        cooldown = float(obs["cooldown_remaining"][0])
        ang_err = float(math.asin(np.clip(float(np.linalg.norm(e_rot_world)), 0.0, 1.0)))
        omega_norm = float(np.linalg.norm(obs["pistol_angvel"]))
        time_since_shot = t - self._last_fire_time

        trigger = 0.0
        if shots_rem > 0 and t >= 0.95 and cooldown <= 1e-6 and time_since_shot >= 0.60:
            # Strict precision gate (progressively relaxes only if running low on episode time)
            shot_wait = t - max(0.95, self._last_fire_time + 0.60)
            err_tol = 0.0022 if shot_wait < 0.70 else 0.0045
            omega_tol = 0.09 if shot_wait < 0.70 else 0.22
            if ang_err < err_tol and omega_norm < omega_tol:
                self._stable_steps += 1
            else:
                self._stable_steps = 0

            if self._stable_steps >= 2 or shot_wait >= 1.35:
                trigger = 1.0
                self._stable_steps = 0

        act[self.trigger_idx] = trigger
        return act


SubmittedPolicy = ReferencePolicy
