"""Olympic Shot Put event (golden template for OlympicBench)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import (
    GripWeldHook,
    ProjectileAeroHook,
    WindField,
    add_weld_equality,
)
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

CIRCLE_RADIUS = 0.85  # G1-scaled throwing circle radius (m)
SECTOR_HALF_ANGLE_RAD = math.radians(17.46)  # Official 34.92 deg sector
SHOT_RADIUS = 0.050
SHOT_MASS = 1.00  # Torque-scaled shot mass for Unitree G1 (25 Nm shoulder motors)
POST_RELEASE_STABILITY_S = 0.65


class ShotPutEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="shot_put",
        name="Shot Put",
        category="throwing",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=6.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=1.5,
        silver_threshold=3.0,
        gold_threshold=4.8,
        world_record_anchor=16.5,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) shot put inside a throwing circle "
            "with stopboard foul detection, 34.92-degree sector rules, and post-release balance."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.grip = GripWeldHook("shot_grip", one_shot_release=True)
        self.wind = WindField()
        self.aero = ProjectileAeroHook(
            body_name="shot_ball",
            ref_area=math.pi * SHOT_RADIUS * SHOT_RADIUS,
            cd0=0.47,
            cd_alpha2=0.0,
            cl_alpha=0.0,
            cm_alpha=0.0,
            wind=self.wind,
        )
        self.impact_pos: np.ndarray | None = None
        self.impact_time: float | None = None
        self.release_speed: float = 0.0
        self.max_ball_height: float = 0.0
        self._release_cmd: float = 0.0

    def configure_extra_actions(self) -> tuple[np.ndarray, np.ndarray]:
        # Extra channel [43]: grip release command (>0.5 releases shot_ball)
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Stadium turf ground
        floor = spec.worldbody.add_geom()
        floor.name = "stadium_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [40.0, 40.0, 0.1]
        floor.rgba = [0.22, 0.48, 0.25, 1.0]
        floor.friction = [0.95, 0.01, 0.001]

        # Throwing circle pad (visual + subtle raised concrete texture, flush at z=0.002)
        circle = spec.worldbody.add_geom()
        circle.name = "throwing_circle"
        circle.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        circle.size = [CIRCLE_RADIUS, 0.002, 0.0]
        circle.pos = [0.0, 0.0, 0.002]
        circle.rgba = [0.68, 0.70, 0.72, 1.0]
        circle.contype = 0
        circle.conaffinity = 0

        # White stopboard at front rim of circle (x = CIRCLE_RADIUS)
        stopboard = spec.worldbody.add_geom()
        stopboard.name = "stopboard"
        stopboard.type = mujoco.mjtGeom.mjGEOM_BOX
        stopboard.size = [0.03, 0.35, 0.04]
        stopboard.pos = [CIRCLE_RADIUS + 0.03, 0.0, 0.04]
        stopboard.rgba = [0.95, 0.95, 0.95, 1.0]

        # 34.92-degree sector boundary lines + distance arc markers
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ang = sign * SECTOR_HALF_ANGLE_RAD
            length = 20.0
            line = spec.worldbody.add_geom()
            line.name = f"sector_line_{side}"
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [length * 0.5, 0.025, 0.002]
            line.pos = [
                (length * 0.5) * math.cos(ang),
                (length * 0.5) * math.sin(ang),
                0.003,
            ]
            line.quat = [math.cos(ang * 0.5), 0.0, 0.0, math.sin(ang * 0.5)]
            line.rgba = [0.96, 0.96, 0.96, 1.0]
            line.contype = 0
            line.conaffinity = 0

        for dist in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0):
            r = CIRCLE_RADIUS + dist
            half_w = r * math.tan(SECTOR_HALF_ANGLE_RAD)
            bar = spec.worldbody.add_geom()
            bar.name = f"dist_mark_{int(dist)}m"
            bar.type = mujoco.mjtGeom.mjGEOM_BOX
            bar.size = [0.02, half_w, 0.002]
            bar.pos = [r, 0.0, 0.0025]
            bar.rgba = [0.95, 0.85, 0.25, 0.75]
            bar.contype = 0
            bar.conaffinity = 0

        # Shot ball body with freejoint
        shot_body = spec.worldbody.add_body()
        shot_body.name = "shot_ball"
        shot_body.pos = [0.06, -0.22, 0.74]
        fj = shot_body.add_freejoint()
        fj.name = "shot_freejoint"

        shot_geom = shot_body.add_geom()
        shot_geom.name = "shot_geom"
        shot_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        shot_geom.size = [SHOT_RADIUS, 0.0, 0.0]
        shot_geom.mass = SHOT_MASS
        shot_geom.rgba = [0.18, 0.20, 0.24, 1.0]
        shot_geom.friction = [0.6, 0.02, 0.005]
        # Avoid self-collision explosion with fingers while gripped; collides with floor/stopboard
        shot_geom.contype = 2
        shot_geom.conaffinity = 1

        # Equality weld linking right wrist to shot ball (disabled cleanly upon release)
        add_weld_equality(
            spec,
            name="shot_grip",
            body1="right_wrist_yaw_link",
            body2="shot_ball",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=(0.095, 0.0, 0.02),
            relpose_quat=(1.0, 0.0, 0.0, 0.0),
            torquescale=1.0,
        )

        # Broadcast & analysis cameras
        add_lookat_camera(spec, "broadcast", pos=(3.2, -5.8, 2.5), target=(2.4, 0.0, 0.9))
        add_lookat_camera(spec, "side", pos=(2.5, -5.5, 1.4), target=(2.5, 0.0, 1.0))
        add_lookat_camera(spec, "top", pos=(3.5, 0.0, 10.5), target=(3.5, 0.0, 0.0))

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 1001)
        self.wind = WindField.from_seed(seed, nominal_seed=self.META.nominal_seed, max_head_tail=1.5, max_cross=1.0, max_gust=0.4)
        self.aero.wind = self.wind

        # Slight realistic initial pose jitter on non-nominal seeds
        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.05, 0.05))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.01

        reset_g1_pose(model, data, xy=(0.25 + dx, dy), z=0.793, yaw=dyaw, joint_noise_std=j_noise, rng=rng)
        self.grip.reset(model, data, initially_active=True)
        mujoco.mj_forward(model, data)

        # Snap shot ball to exact right palm world position before stepping
        rpalm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        shot_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shot_freejoint")
        qadr = int(model.jnt_qposadr[shot_jnt])
        if rpalm_id >= 0:
            data.qpos[qadr : qadr + 3] = data.site_xpos[rpalm_id] + np.array([0.02, 0.0, 0.02])
            data.qpos[qadr + 3 : qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        self.impact_pos = None
        self.impact_time = None
        self.release_speed = 0.0
        self.max_ball_height = 0.0
        self._release_cmd = 0.0

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]
        self._release_cmd = float(action[G1_NU])

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        was_released = self.grip.released
        is_released = self.grip.update(model, data, self._release_cmd)
        if is_released and not was_released:
            shot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shot_ball")
            self.release_speed = float(np.linalg.norm(data.cvel[shot_bid, 3:6]))

        self.aero.apply(model, data, active=self.grip.released and self.impact_pos is None)

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        shot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shot_ball")
        shot_pos = data.xpos[shot_bid]
        self.max_ball_height = max(self.max_ball_height, float(shot_pos[2]))

        # Check circle boundary foul during throw and post-release stability window
        check_foul = (not self.grip.released) or (
            self.grip.release_time is not None
            and (data.time - self.grip.release_time) <= POST_RELEASE_STABILITY_S
        )
        if check_foul:
            for site_name in ("left_foot", "right_foot"):
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
                if sid >= 0:
                    fpos = data.site_xpos[sid]
                    r = float(math.hypot(fpos[0], fpos[1]))
                    if fpos[2] < 0.08 and (r > CIRCLE_RADIUS + 0.02 or fpos[0] > CIRCLE_RADIUS + 0.01):
                        self.record_foul(
                            "CIRCLE_FOUL",
                            f"{site_name} stepped outside throwing circle at ({fpos[0]:.2f}, {fpos[1]:.2f})",
                        )
            # Stepping on top of or beyond stopboard / falling forward out of circle
            torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
            tpos = data.xpos[torso_id]
            if tpos[2] < 0.35 and float(math.hypot(tpos[0], tpos[1])) > CIRCLE_RADIUS:
                self.record_foul("CIRCLE_FALL_FOUL", "Body fell outside throwing circle")

        # Detect first ground impact after release
        if self.grip.released and self.impact_pos is None and shot_pos[2] <= SHOT_RADIUS + 0.015:
            self.impact_pos = shot_pos.copy()
            self.impact_time = float(data.time)
            ang = abs(math.atan2(float(shot_pos[1]), max(float(shot_pos[0]), 1e-6)))
            if shot_pos[0] <= CIRCLE_RADIUS or ang > SECTOR_HALF_ANGLE_RAD:
                self.record_foul(
                    "SECTOR_FOUL",
                    f"Shot landed outside 34.92-deg sector at ({shot_pos[0]:.2f}, {shot_pos[1]:.2f})",
                )

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        shot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shot_ball")
        obs["shot_pos"] = data.xpos[shot_bid].copy()
        obs["shot_vel"] = data.cvel[shot_bid, 3:6].copy()
        obs["released"] = np.array([1.0 if self.grip.released else 0.0], dtype=np.float64)
        obs["circle_radius"] = np.array([CIRCLE_RADIUS], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.impact_time is not None and (data.time - self.impact_time) >= 0.45:
            return True
        return bool(self.has_foul() and self.grip.released and self.impact_time is not None)

    def get_hud_lines(self) -> list[str]:
        status = "RELEASED" if self.grip.released else "HOLDING"
        if self.impact_pos is not None:
            dist = max(0.0, float(math.hypot(self.impact_pos[0], self.impact_pos[1])) - CIRCLE_RADIUS)
            return [f"state={status} | mark={dist:.2f} m | v_rel={self.release_speed:.2f} m/s"]
        return [f"state={status} | v_rel={self.release_speed:.2f} m/s"]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if not self.grip.released:
            self.record_foul("NO_RELEASE", "Shot was never released before time limit")
        elif self.impact_pos is None:
            self.record_foul("NO_IMPACT", "Shot did not land before time limit")

        if self.impact_pos is not None:
            raw_dist = max(
                0.0,
                float(math.hypot(self.impact_pos[0], self.impact_pos[1])) - CIRCLE_RADIUS,
            )
        else:
            raw_dist = 0.0

        valid = (not self.has_foul()) and (self.impact_pos is not None) and raw_dist > 0.0
        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=round(raw_dist, 4) if valid else 0.0,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics={
                "release_time": self.grip.release_time,
                "release_speed_mps": round(self.release_speed, 3),
                "max_ball_height_m": round(self.max_ball_height, 3),
                "impact_xy": self.impact_pos[:2].tolist() if self.impact_pos is not None else None,
            },
        )


EVENT_CLS = ShotPutEvent
