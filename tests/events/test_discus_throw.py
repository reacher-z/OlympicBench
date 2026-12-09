"""Standard verification suite for Discus Throw (6 contract checks + aerodynamics check)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.discus_throw.baselines.naive_policy import NaivePolicy
from olympics.events.discus_throw.baselines.null_policy import NullPolicy
from olympics.events.discus_throw.baselines.reference_policy import ReferencePolicy
from olympics.events.discus_throw.event import DiscusThrowEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _SidewaysFoulPolicy(AthletePolicy):
    """Intentionally throws sideways outside ±17.46 deg to verify SECTOR_FOUL detection."""

    name = "discus_sideways_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        act = self.h.stand_action.copy()
        if t < 0.35:
            act = self.h.set_joints(
                act,
                {
                    "waist_yaw_joint": 1.35,
                    "right_shoulder_pitch_joint": 0.95,
                    "right_shoulder_roll_joint": -0.75,
                    "right_elbow_joint": 1.40,
                },
            )
            act[self.rel] = 0.0
        else:
            act = self.h.set_joints(
                act,
                {
                    "waist_yaw_joint": 1.65,
                    "right_shoulder_pitch_joint": -1.70,
                    "right_shoulder_roll_joint": -0.75,
                    "right_elbow_joint": 1.40,
                },
            )
            act[self.rel] = 1.0 if t >= 0.50 else 0.0
        return act


class _CircleStepFoulPolicy(AthletePolicy):
    """Intentionally lunges/falls forward outside the 1.00m circle to verify CIRCLE_FOUL."""

    name = "discus_circle_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        base = self.h.stand_action.copy()
        # Repeated asymmetric forward lunges to step/fall beyond r > 1.02m before release
        phase = int(t / 0.25) % 2
        if phase == 0:
            act = self.h.set_joints(
                base,
                {
                    "left_hip_pitch_joint": -1.2,
                    "left_knee_joint": 1.1,
                    "right_hip_pitch_joint": 0.7,
                    "right_knee_joint": 0.1,
                    "left_ankle_pitch_joint": 0.4,
                    "right_ankle_pitch_joint": 0.45,
                    "waist_pitch_joint": 0.52,
                },
            )
        else:
            act = self.h.set_joints(
                base,
                {
                    "right_hip_pitch_joint": -1.2,
                    "right_knee_joint": 1.1,
                    "left_hip_pitch_joint": 0.7,
                    "left_knee_joint": 0.1,
                    "left_ankle_pitch_joint": 0.45,
                    "right_ankle_pitch_joint": 0.4,
                    "waist_pitch_joint": 0.52,
                },
            )
        act[self.rel] = 0.0
        return act


class _ExploitNanPolicy(AthletePolicy):
    name = "discus_exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_discus_throw_determinism() -> None:
    r1 = run_attempt(DiscusThrowEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(DiscusThrowEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_discus_throw_three_tier_differentiation() -> None:
    null_res = evaluate_event("discus_throw", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("discus_throw", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("discus_throw", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert ref_res.valid_attempts >= 4
    assert ref_res.medal == "GOLD"
    assert ref_res.best_raw_score >= naive_res.best_raw_score * 1.8
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_discus_throw_foul_rules() -> None:
    # 1. NO_RELEASE foul from NullPolicy
    r_null = run_attempt(DiscusThrowEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "NO_RELEASE" for f in r_null.fouls)

    # 2. SECTOR_FOUL from sideways throw
    r_side = run_attempt(DiscusThrowEvent(), _SidewaysFoulPolicy(), seed=0)
    assert not r_side.valid
    assert any(f.code == "SECTOR_FOUL" for f in r_side.fouls)

    # 3. CIRCLE_FOUL / CIRCLE_FALL_FOUL from lunging outside the 1.00m circle
    r_circle = run_attempt(DiscusThrowEvent(), _CircleStepFoulPolicy(), seed=0)
    assert not r_circle.valid
    assert any(f.code in ("CIRCLE_FOUL", "CIRCLE_FALL_FOUL") for f in r_circle.fouls)


def test_discus_throw_aero_and_spin_extend_flight() -> None:
    """Verify flat high-spin aerodynamic lift significantly extends flight distance."""

    def _simulate_release(tilt_deg: float, spin_z: float, enable_lift: bool) -> float:
        ev = DiscusThrowEvent()
        ev.reset(seed=0)
        assert ev.model is not None and ev.data is not None
        if not enable_lift:
            ev.aero.cl_alpha = 0.0
            ev.aero.spin_lift_coeff = 0.0
        ev.grip.update(ev.model, ev.data, 1.0)
        jnt = mujoco.mj_name2id(ev.model, mujoco.mjtObj.mjOBJ_JOINT, "discus_freejoint")
        qa = int(ev.model.jnt_qposadr[jnt])
        va = int(ev.model.jnt_dofadr[jnt])
        th = math.radians(-tilt_deg)
        ev.data.qpos[qa : qa + 3] = [0.5, 0.0, 1.2]
        ev.data.qpos[qa + 3 : qa + 7] = [math.cos(th * 0.5), 0.0, math.sin(th * 0.5), 0.0]
        elev = math.radians(34.0)
        ev.data.qvel[va : va + 3] = [9.0 * math.cos(elev), 0.0, 9.0 * math.sin(elev)]
        ev.data.qvel[va + 3 : va + 6] = [0.0, 0.0, spin_z]
        mujoco.mj_forward(ev.model, ev.data)

        bid = mujoco.mj_name2id(ev.model, mujoco.mjtObj.mjOBJ_BODY, "discus")
        for _ in range(2500):
            ev.data.xfrc_applied[:] = 0.0
            ev.aero.apply(ev.model, ev.data, active=True)
            if enable_lift:
                ev._apply_discus_gyro_aero(ev.model, ev.data)
            mujoco.mj_step(ev.model, ev.data)
            if ev.data.xpos[bid][2] <= 0.03:
                break
        return float(ev.data.xpos[bid][0]) - 1.0

    dist_drag_only = _simulate_release(tilt_deg=22.0, spin_z=22.0, enable_lift=False)
    dist_flat_no_spin = _simulate_release(tilt_deg=22.0, spin_z=0.0, enable_lift=True)
    dist_flat_high_spin = _simulate_release(tilt_deg=22.0, spin_z=22.0, enable_lift=True)

    assert dist_flat_high_spin > dist_flat_no_spin + 0.5
    assert dist_flat_high_spin > dist_drag_only + 1.0


def test_discus_throw_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "discus_throw",
        "olympics.events.discus_throw.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 2.0


def test_discus_throw_anti_cheat_nan_guard() -> None:
    r = run_attempt(DiscusThrowEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_discus_throw_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(DiscusThrowEvent(), NaivePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "discus_throw_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
