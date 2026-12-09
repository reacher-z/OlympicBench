"""Olympic Race Walk event (20 m track lane with World Athletics red-card judge)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import detect_non_foot_floor_contact
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

LANE_WIDTH = 1.40
LANE_HALF_WIDTH = 0.5 * LANE_WIDTH  # 0.70 m
LANE_FOUL_Y = 0.72
FINISH_X = 20.0

CONTACT_Z_THRESH = 0.06  # Foot site z <= 0.06 m counts as ground contact
FLIGHT_STRIKE_DURATION = 0.08  # Continuous loss of contact >= 0.08 s -> red card
KNEE_STRAIGHT_LIMIT = 0.35  # Ideal straight leading support knee angle (rad)
KNEE_BENT_THRESH = 0.65  # Sustained excessive knee bend > 0.65 rad -> red card
KNEE_BENT_STRIKE_DURATION = 0.12  # Continuous bent-knee mid-stance >= 0.12 s -> red card
MID_STANCE_X_MARGIN = 0.15  # Planted foot ahead of (pelvis_x - 0.15 m) is leading/mid-stance
MAX_RED_CARDS = 3

FALL_TORSO_Z = 0.38
NOMINAL_GUN_TIME = 0.20
FALSE_START_X = 0.20


class RaceWalkEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="race_walk",
        name="Race Walk",
        category="track",
        unit="s",
        higher_is_better=False,
        max_episode_seconds=40.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        # Calibrated to verified Unitree G1 straight-knee continuous-contact race walking
        bronze_threshold=26.0,
        silver_threshold=21.0,
        gold_threshold=18.0,
        world_record_anchor=14.5,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) 20 m Olympic Race Walk inside a 1.40 m track lane "
            "with World Athletics red-card judging for continuous ground contact and straight-knee "
            "leading support."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.gun_time: float = NOMINAL_GUN_TIME
        self.finish_time: float | None = None

        # Red-card judge state
        self.red_cards: int = 0
        self.loss_of_contact_cards: int = 0
        self.bent_knee_cards: int = 0
        self._flight_timer: float = 0.0
        self._max_flight_s: float = 0.0
        self._bent_knee_timers: dict[str, float] = {"left": 0.0, "right": 0.0}
        self._max_planted_knee_rad: float = 0.0
        self._max_abs_y: float = 0.0
        self._max_x_reached: float = 0.0

        # Cached MuJoCo IDs populated in on_reset
        self._pelvis_id: int = -1
        self._torso_id: int = -1
        self._lfoot_id: int = -1
        self._rfoot_id: int = -1
        self._lknee_qadr: int = -1
        self._rknee_qadr: int = -1

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        rng = np.random.default_rng(seed + 4103)
        mu_slide = 1.0 if seed == self.META.nominal_seed else float(rng.uniform(0.92, 1.08))

        # Smooth stadium ground plane (all foot contact physics occurs on this seamless plane)
        floor = spec.worldbody.add_geom()
        floor.name = "stadium_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [45.0, 30.0, 0.1]
        floor.rgba = [0.18, 0.44, 0.22, 1.0]
        floor.friction = [mu_slide, 0.01, 0.001]

        # Synthetic terracotta Olympic track surface (visual-only flush overlay)
        track_len = 29.0  # spans x in [-3.5, 25.5]
        track_cx = 11.0
        track = spec.worldbody.add_geom()
        track.name = "track_surface"
        track.type = mujoco.mjtGeom.mjGEOM_BOX
        track.size = [0.5 * track_len, 2.4, 0.001]
        track.pos = [track_cx, 0.0, 0.001]
        track.rgba = [0.72, 0.26, 0.18, 1.0]
        track.contype = 0
        track.conaffinity = 0

        # Subtle highlight for the active 1.40 m competition lane
        active_lane = spec.worldbody.add_geom()
        active_lane.name = "active_lane"
        active_lane.type = mujoco.mjtGeom.mjGEOM_BOX
        active_lane.size = [0.5 * track_len, LANE_HALF_WIDTH, 0.0015]
        active_lane.pos = [track_cx, 0.0, 0.0015]
        active_lane.rgba = [0.78, 0.30, 0.20, 1.0]
        active_lane.contype = 0
        active_lane.conaffinity = 0

        # White lane boundary stripes at y = +/- 0.70 m and outer track edges at +/- 2.10 m
        for name, y_pos, width in (
            ("lane_line_left", LANE_HALF_WIDTH, 0.025),
            ("lane_line_right", -LANE_HALF_WIDTH, 0.025),
            ("outer_line_left", 2.10, 0.025),
            ("outer_line_right", -2.10, 0.025),
        ):
            line = spec.worldbody.add_geom()
            line.name = name
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [0.5 * track_len, width, 0.002]
            line.pos = [track_cx, y_pos, 0.002]
            line.rgba = [0.96, 0.96, 0.96, 1.0]
            line.contype = 0
            line.conaffinity = 0

        # Start line at x = 0.0 m
        start_line = spec.worldbody.add_geom()
        start_line.name = "start_line"
        start_line.type = mujoco.mjtGeom.mjGEOM_BOX
        start_line.size = [0.04, LANE_HALF_WIDTH, 0.0025]
        start_line.pos = [0.0, 0.0, 0.0025]
        start_line.rgba = [0.98, 0.98, 0.98, 1.0]
        start_line.contype = 0
        start_line.conaffinity = 0

        # Clear distance markers every 5 m (5m, 10m, 15m, 20m)
        for dist in (5.0, 10.0, 15.0, 20.0):
            is_finish = dist >= FINISH_X
            stripe = spec.worldbody.add_geom()
            stripe.name = f"dist_mark_{int(dist)}m"
            stripe.type = mujoco.mjtGeom.mjGEOM_BOX
            stripe.size = [0.06 if is_finish else 0.035, LANE_HALF_WIDTH, 0.0025]
            stripe.pos = [dist, 0.0, 0.0025]
            stripe.rgba = [0.98, 0.98, 0.98, 1.0] if is_finish else [0.98, 0.86, 0.22, 0.95]
            stripe.contype = 0
            stripe.conaffinity = 0

            # Trackside marker pylons on both sides of the lane
            for side, sign in (("left", 1.0), ("right", -1.0)):
                pylon = spec.worldbody.add_geom()
                pylon.name = f"pylon_{int(dist)}m_{side}"
                pylon.type = mujoco.mjtGeom.mjGEOM_BOX
                pylon.size = [0.04, 0.04, 0.28 if not is_finish else 1.05]
                pylon.pos = [dist, sign * 1.05, 0.28 if not is_finish else 1.05]
                pylon.rgba = [0.92, 0.15, 0.15, 1.0] if is_finish else [0.96, 0.82, 0.16, 1.0]
                pylon.contype = 0
                pylon.conaffinity = 0

        # Overhead finish gantry crossbar & finish tape at x = 20.0 m (visual-only)
        gantry = spec.worldbody.add_geom()
        gantry.name = "finish_gantry_bar"
        gantry.type = mujoco.mjtGeom.mjGEOM_BOX
        gantry.size = [0.06, 1.12, 0.08]
        gantry.pos = [FINISH_X, 0.0, 2.10]
        gantry.rgba = [0.12, 0.18, 0.32, 1.0]
        gantry.contype = 0
        gantry.conaffinity = 0

        tape = spec.worldbody.add_geom()
        tape.name = "finish_tape"
        tape.type = mujoco.mjtGeom.mjGEOM_BOX
        tape.size = [0.008, LANE_HALF_WIDTH + 0.25, 0.025]
        tape.pos = [FINISH_X, 0.0, 0.88]
        tape.rgba = [0.95, 0.95, 0.98, 0.85]
        tape.contype = 0
        tape.conaffinity = 0

        # Broadcast, side-profile, and top-down cameras
        add_lookat_camera(
            spec,
            "broadcast",
            pos=(10.0, -7.2, 2.8),
            target=(10.0, 0.0, 0.9),
            fovy=46.0,
            targetbody="torso_link",
        )
        add_lookat_camera(
            spec,
            "side",
            pos=(10.0, -4.8, 1.1),
            target=(10.0, 0.0, 0.75),
            fovy=42.0,
            targetbody="pelvis",
        )
        add_lookat_camera(
            spec,
            "top",
            pos=(10.0, 0.0, 17.5),
            target=(10.0, 0.0, 0.0),
            fovy=54.0,
        )

        return spec

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 4201)

        if seed == self.META.nominal_seed:
            dx, dy, dyaw, j_noise = 0.0, 0.0, 0.0, 0.0
            self.gun_time = NOMINAL_GUN_TIME
        else:
            dx = float(rng.uniform(-0.03, 0.03))
            dy = float(rng.uniform(-0.05, 0.05))
            dyaw = float(rng.uniform(-0.035, 0.035))
            j_noise = 0.008
            self.gun_time = float(rng.uniform(0.16, 0.28))

        reset_g1_pose(
            model,
            data,
            xy=(dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )

        self.finish_time = None
        self.red_cards = 0
        self.loss_of_contact_cards = 0
        self.bent_knee_cards = 0
        self._flight_timer = 0.0
        self._max_flight_s = 0.0
        self._bent_knee_timers = {"left": 0.0, "right": 0.0}
        self._max_planted_knee_rad = 0.0
        self._max_abs_y = abs(dy)
        self._max_x_reached = dx

        self._pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

        lk_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_knee_joint")
        rk_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_knee_joint")
        self._lknee_qadr = int(model.jnt_qposadr[lk_jnt])
        self._rknee_qadr = int(model.jnt_qposadr[rk_jnt])

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        dt = float(model.opt.timestep)
        pelvis_pos = data.xpos[self._pelvis_id]
        torso_pos = data.xpos[self._torso_id]
        lfoot_pos = data.site_xpos[self._lfoot_id]
        rfoot_pos = data.site_xpos[self._rfoot_id]

        pelvis_x = float(pelvis_pos[0])
        torso_x = float(torso_pos[0])
        torso_z = float(torso_pos[2])
        self._max_x_reached = max(self._max_x_reached, torso_x)
        self._max_abs_y = max(
            self._max_abs_y,
            abs(float(lfoot_pos[1])),
            abs(float(rfoot_pos[1])),
            abs(float(pelvis_pos[1])),
        )

        # Check false start before starting gun
        if data.time < self.gun_time and pelvis_x > FALSE_START_X:
            self.record_foul(
                "FALSE_START",
                f"Moved past start line (x={pelvis_x:.2f} m) before gun at t={self.gun_time:.2f}s",
            )

        # Rule 4: Fall detection (torso height below 0.38 m or non-foot G1 body touches floor)
        if torso_z < FALL_TORSO_Z:
            self.record_foul(
                "FALL_DNF",
                f"Torso fell below {FALL_TORSO_Z:.2f} m (z={torso_z:.2f} m)",
            )
        else:
            bad_body = detect_non_foot_floor_contact(model, data, "stadium_floor")
            if bad_body is not None:
                self.record_foul(
                    "FALL_DNF",
                    f"Non-foot body '{bad_body}' contacted track surface",
                )

        # Rule 3: Lane boundary foul (stepping outside |y| > 0.72 m)
        for side_name, fpos in (("left_foot", lfoot_pos), ("right_foot", rfoot_pos)):
            if float(fpos[2]) <= 0.08 and abs(float(fpos[1])) > LANE_FOUL_Y:
                self.record_foul(
                    "LANE_FOUL",
                    f"{side_name} stepped outside lane at y={float(fpos[1]):.2f} m (|y| > {LANE_FOUL_Y:.2f} m)",
                )

        # Rule 1: Loss of contact red-card judge (both feet airborne > 0.06 m continuously >= 0.08 s)
        left_airborne = float(lfoot_pos[2]) > CONTACT_Z_THRESH
        right_airborne = float(rfoot_pos[2]) > CONTACT_Z_THRESH
        if left_airborne and right_airborne:
            self._flight_timer += dt
            self._max_flight_s = max(self._max_flight_s, self._flight_timer)
            if self._flight_timer >= FLIGHT_STRIKE_DURATION:
                self.loss_of_contact_cards += 1
                self.red_cards += 1
                self._flight_timer = 0.0
                if self.red_cards >= MAX_RED_CARDS:
                    self.record_foul(
                        "LOSS_OF_CONTACT_DQ",
                        (
                            f"Disqualified with {self.red_cards} red cards "
                            f"(loss_of_contact={self.loss_of_contact_cards}, "
                            f"bent_knee={self.bent_knee_cards})"
                        ),
                    )
        else:
            self._flight_timer = 0.0

        # Rule 2: Straight-knee leading support leg red-card judge
        for side, fpos, knee_qadr in (
            ("left", lfoot_pos, self._lknee_qadr),
            ("right", rfoot_pos, self._rknee_qadr),
        ):
            is_planted = float(fpos[2]) <= CONTACT_Z_THRESH
            in_mid_stance = is_planted and (float(fpos[0]) >= pelvis_x - MID_STANCE_X_MARGIN)
            if in_mid_stance:
                knee_ang = float(data.qpos[knee_qadr])
                self._max_planted_knee_rad = max(self._max_planted_knee_rad, knee_ang)
                if knee_ang > KNEE_BENT_THRESH:
                    self._bent_knee_timers[side] += dt
                    if self._bent_knee_timers[side] >= KNEE_BENT_STRIKE_DURATION:
                        self.bent_knee_cards += 1
                        self.red_cards += 1
                        self._bent_knee_timers[side] = 0.0
                        if self.red_cards >= MAX_RED_CARDS:
                            self.record_foul(
                                "BENT_KNEE_DQ",
                                (
                                    f"Disqualified with {self.red_cards} red cards "
                                    f"(bent_knee={self.bent_knee_cards}, "
                                    f"loss_of_contact={self.loss_of_contact_cards})"
                                ),
                            )
                else:
                    self._bent_knee_timers[side] = 0.0
            else:
                self._bent_knee_timers[side] = 0.0

        # Finish line crossing (torso crosses x >= 20.0 m)
        if self.finish_time is None and not self.has_foul() and torso_x >= FINISH_X:
            self.finish_time = float(data.time)

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        torso_x = float(data.xpos[self._torso_id][0])
        lfoot_z = float(data.site_xpos[self._lfoot_id][2])
        rfoot_z = float(data.site_xpos[self._rfoot_id][2])

        obs["finish_dist"] = np.array([max(0.0, FINISH_X - torso_x)], dtype=np.float64)
        obs["left_contact"] = np.array([1.0 if lfoot_z <= CONTACT_Z_THRESH else 0.0], dtype=np.float64)
        obs["right_contact"] = np.array([1.0 if rfoot_z <= CONTACT_Z_THRESH else 0.0], dtype=np.float64)
        obs["red_cards"] = np.array([float(self.red_cards)], dtype=np.float64)
        obs["gun_fired"] = np.array([1.0 if data.time >= self.gun_time else 0.0], dtype=np.float64)
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        return bool(self.finish_time is not None or self.has_foul())

    def get_hud_lines(self) -> list[str]:
        x = float(self.data.xpos[self._torso_id][0]) if self.data is not None else 0.0
        rem = max(0.0, FINISH_X - x)
        race_t = max(0.0, (float(self.data.time) if self.data is not None else 0.0) - self.gun_time)
        return [
            f"x={x:5.2f}m (rem={rem:5.2f}m) | race_t={race_t:5.2f}s",
            f"red_cards={self.red_cards}/3 (air={self.loss_of_contact_cards}, knee={self.bent_knee_cards})",
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if self.finish_time is None and not self.has_foul():
            self.record_foul(
                "FALL_DNF",
                f"Did not cross {FINISH_X:.1f} m finish line within {self.META.max_episode_seconds:.1f} s",
            )

        valid = (not self.has_foul()) and (self.finish_time is not None)
        race_time = (
            max(0.01, float(self.finish_time - self.gun_time))
            if valid and self.finish_time is not None
            else float("inf")
        )
        avg_speed = FINISH_X / race_time if valid and math.isfinite(race_time) else 0.0
        disqualifying_fouls = {"FALSE_START", "LANE_FOUL", "LOSS_OF_CONTACT_DQ", "BENT_KNEE_DQ"}
        has_dq_foul = any(f.code in disqualifying_fouls for f in self.fouls)
        if valid:
            partial_progress = 1.0
        elif not has_dq_foul and self._max_x_reached >= 0.5:
            partial_progress = min(0.99, float(self._max_x_reached) / FINISH_X)
        else:
            partial_progress = 0.0

        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=round(race_time, 4) if valid else float("inf"),
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            partial_progress=round(partial_progress, 4),
            metrics={
                "gun_time_s": round(self.gun_time, 4),
                "finish_time_s": round(self.finish_time, 4) if self.finish_time is not None else None,
                "avg_speed_mps": round(avg_speed, 3),
                "max_x_m": round(self._max_x_reached, 3),
                "max_abs_y_m": round(self._max_abs_y, 3),
                "red_cards": self.red_cards,
                "loss_of_contact_cards": self.loss_of_contact_cards,
                "bent_knee_cards": self.bent_knee_cards,
                "max_flight_s": round(self._max_flight_s, 4),
                "max_planted_knee_rad": round(self._max_planted_knee_rad, 4),
            },
        )


EVENT_CLS = RaceWalkEvent
