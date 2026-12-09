"""Reference (GOLD) baseline for Pole Vault: vigorous elastic catapult + push-off + elite arm-tuck clearance."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    """Elite multi-phase vault storing ~15 J in the 7-segment elastic pole and clearing >1.05 m."""

    name = "pole_vault_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.release_idx: int = 43
        self._trig_t: float | None = None
        self._ready: np.ndarray | None = None
        self._crouch: np.ndarray | None = None
        self._launch: np.ndarray | None = None
        self._tuck: np.ndarray | None = None
        self._push_off: np.ndarray | None = None
        self._clear_pose: np.ndarray | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])
        self._trig_t = None

        base = self.helper.set_joints(
            self.helper.stand_action,
            {"right_hand_thumb_1_joint": -1.0472},
        )
        self._ready = self.helper.set_joints(
            base,
            {
                "right_shoulder_pitch_joint": -1.00,
                "right_shoulder_roll_joint": 0.06,
                "right_elbow_joint": -0.10,
                "left_shoulder_pitch_joint": -1.00,
                "left_shoulder_roll_joint": -0.06,
                "left_elbow_joint": -0.10,
            },
        )

        # Phase 1: Deep forward-leaning crouch to preload legs and align pole tip into the plant box
        kc = 1.8565
        hip_c = -0.55 * kc - 0.15 - 0.018
        self._crouch = self.helper.set_joints(
            self._ready,
            {
                "left_hip_pitch_joint": hip_c,
                "right_hip_pitch_joint": hip_c,
                "left_knee_joint": kc,
                "right_knee_joint": kc,
                "left_ankle_pitch_joint": -0.87,
                "right_ankle_pitch_joint": -0.87,
                "waist_pitch_joint": 0.3755,
            },
        )

        # Phase 2: Vigorous full-body drive planting the tip into the stopper to bend the elastic pole
        self._launch = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": 0.5434,
                "right_hip_pitch_joint": 0.5434,
                "left_knee_joint": -0.05,
                "right_knee_joint": -0.05,
                "left_ankle_pitch_joint": 0.3552,
                "right_ankle_pitch_joint": 0.3552,
                "waist_pitch_joint": -0.2493,
                "right_shoulder_pitch_joint": 0.4755,
                "right_shoulder_roll_joint": 0.05,
                "right_elbow_joint": 1.055,
                "left_shoulder_pitch_joint": 0.4755,
                "left_shoulder_roll_joint": -0.05,
                "left_elbow_joint": 1.055,
            },
        )

        # Phase 3: Swing-up tight jackknife tuck riding the elastic recoil catapult upward
        self._tuck = self.helper.set_joints(
            base,
            {
                "left_hip_pitch_joint": -2.2791,
                "right_hip_pitch_joint": -2.2791,
                "left_knee_joint": 2.88,
                "right_knee_joint": 2.88,
                "left_ankle_pitch_joint": -0.4858,
                "right_ankle_pitch_joint": -0.4858,
                "waist_pitch_joint": 0.3661,
                "right_shoulder_pitch_joint": 1.1476,
                "right_shoulder_roll_joint": 0.05,
                "right_elbow_joint": 1.3454,
                "left_shoulder_pitch_joint": 1.1476,
                "left_shoulder_roll_joint": -0.05,
                "left_elbow_joint": 1.3454,
            },
        )

        # Phase 4: Top-end arm push-off sending the pole safely back toward the runway before release
        self._push_off = self.helper.set_joints(
            self._tuck,
            {
                "right_shoulder_pitch_joint": 2.60,
                "right_elbow_joint": 0.3481,
                "left_shoulder_pitch_joint": 2.60,
                "left_elbow_joint": 0.3481,
            },
        )

        # Phase 5: Clean pole release + elite upward arm-yaw & elbow rotation clearing >1.05 m
        self._clear_pose = self.helper.set_joints(
            self._tuck,
            {
                "left_hip_pitch_joint": -2.5163,
                "right_hip_pitch_joint": -2.5163,
                "left_knee_joint": 2.88,
                "right_knee_joint": 2.88,
                "left_ankle_pitch_joint": -0.833,
                "right_ankle_pitch_joint": -0.833,
                "waist_pitch_joint": 0.6459,
                "right_shoulder_pitch_joint": -2.4856,
                "right_shoulder_roll_joint": -0.35,
                "right_shoulder_yaw_joint": 2.20,
                "right_elbow_joint": -1.00,
                "left_shoulder_pitch_joint": -2.4856,
                "left_shoulder_roll_joint": 0.35,
                "left_shoulder_yaw_joint": -2.20,
                "left_elbow_joint": -1.00,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        assert self._ready is not None and self._crouch is not None
        assert self._launch is not None and self._tuck is not None
        assert self._push_off is not None and self._clear_pose is not None

        t = float(obs["time"][0])
        t_launch = 0.60
        push_dur = 0.2376
        tuck_ramp = 0.065
        ride_dur = 0.1344
        push_off_dur = 0.08

        if self._trig_t is None:
            alpha = min(1.0, t / 0.25)
            act = self.helper.blend(self._ready, self._crouch, alpha)
            act[self.release_idx] = 0.0
            if t >= t_launch:
                self._trig_t = t
        elif t < self._trig_t + push_dur:
            act = self._launch.copy()
            act[self.release_idx] = 0.0
        else:
            dt = t - (self._trig_t + push_dur)
            if dt < ride_dur:
                alpha = min(1.0, dt / tuck_ramp)
                act = self.helper.blend(self._launch, self._tuck, alpha)
                act[self.release_idx] = 0.0
            elif dt < ride_dur + push_off_dur:
                act = self._push_off.copy()
                act[self.release_idx] = 0.0
            else:
                act = self._clear_pose.copy()
                act[self.release_idx] = 1.0
        return act


SubmittedPolicy = ReferencePolicy
