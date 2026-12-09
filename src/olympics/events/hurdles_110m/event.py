"""Olympic 110m Hurdles event (G1-scaled 5-hurdle sprint course)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import detect_non_foot_floor_contact
from olympics.core.robot_loader import (
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

LANE_WIDTH = 1.22
LANE_HALF_WIDTH = 0.61
LANE_FOUL_LIMIT = 0.65
FINISH_X = 22.0
HURDLE_XS: tuple[float, ...] = (4.0, 7.5, 11.0, 14.5, 18.0)
HURDLE_HEIGHT = 0.26
HURDLE_HALF_WIDTH = 0.52
HURDLE_BYPASS_PELVIS_Y = 0.45
HURDLE_BYPASS_FOOT_Y = 0.54
FALSE_START_DIST = 0.08
FALL_TORSO_Z = 0.36
POST_FINISH_FOLLOW_S = 0.25


class Hurdles110mEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="hurdles_110m",
        name="110m Hurdles",
        category="track",
        unit="s",
        higher_is_better=False,
        max_episode_seconds=40.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=24.0,
        silver_threshold=16.0,
        gold_threshold=11.5,
        world_record_anchor=8.5,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) 110m Hurdles (G1-scaled 22m, 5 toppleable "
            "L-shaped weighted hurdles) with starting gun false-start detection, lane bounds, "
            "and hurdle-plane centering rules."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.gun_time: float = 0.50
        self.gun_fired: bool = False
        self.finished: bool = False
        self.finish_sim_time: float | None = None
        self.race_time: float | None = None
        self.hurdle_passed: list[bool] = [False] * len(HURDLE_XS)
        self.hurdle_knocked: list[bool] = [False] * len(HURDLE_XS)
        self._hurdle_body_ids: list[int] = []
        self._init_x: float = 0.0
        self._init_lfoot_x: float = 0.0
        self._init_rfoot_x: float = 0.0
        self._prev_pelvis_x: float = 0.0
        self._prev_lfoot_x: float = 0.0
        self._prev_rfoot_x: float = 0.0
        self._max_speed: float = 0.0
        self._max_x_reached: float = 0.0
        self._pelvis_id: int = -1
        self._torso_id: int = -1
        self._lfoot_id: int = -1
        self._rfoot_id: int = -1

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Stadium turf ground plane
        floor = spec.worldbody.add_geom()
        floor.name = "stadium_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [50.0, 50.0, 0.1]
        floor.rgba = [0.18, 0.45, 0.22, 1.0]
        floor.friction = [1.0, 0.01, 0.001]

        # Synthetic Mondo terracotta running track surface (visual flush strip, 3 lanes wide)
        track = spec.worldbody.add_geom()
        track.name = "track_surface"
        track.type = mujoco.mjtGeom.mjGEOM_BOX
        track.size = [15.5, LANE_WIDTH * 1.65, 0.0015]
        track.pos = [11.5, 0.0, 0.0015]
        track.rgba = [0.72, 0.24, 0.17, 1.0]
        track.contype = 0
        track.conaffinity = 0

        # Active lane slightly brighter highlight
        active_lane = spec.worldbody.add_geom()
        active_lane.name = "active_lane_surface"
        active_lane.type = mujoco.mjtGeom.mjGEOM_BOX
        active_lane.size = [15.5, LANE_HALF_WIDTH, 0.0018]
        active_lane.pos = [11.5, 0.0, 0.0018]
        active_lane.rgba = [0.78, 0.27, 0.19, 1.0]
        active_lane.contype = 0
        active_lane.conaffinity = 0

        # White lane boundary lines (active lane ±0.61m and adjacent lane edges ±1.83m)
        for idx, y_line in enumerate((-1.83, -LANE_HALF_WIDTH, LANE_HALF_WIDTH, 1.83)):
            line = spec.worldbody.add_geom()
            line.name = f"lane_line_{idx}"
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [15.5, 0.025, 0.0022]
            line.pos = [11.5, y_line, 0.0022]
            line.rgba = [0.96, 0.96, 0.96, 1.0]
            line.contype = 0
            line.conaffinity = 0

        # Start line (x = 0.0m) and Finish line (x = 22.0m)
        for name, x_pos, half_w, rgba in (
            ("start_line", 0.0, 0.03, [0.98, 0.98, 0.98, 1.0]),
            ("finish_line", FINISH_X, 0.05, [0.98, 0.98, 0.98, 1.0]),
        ):
            bar = spec.worldbody.add_geom()
            bar.name = name
            bar.type = mujoco.mjtGeom.mjGEOM_BOX
            bar.size = [half_w, LANE_WIDTH * 1.6, 0.0025]
            bar.pos = [x_pos, 0.0, 0.0025]
            bar.rgba = rgba
            bar.contype = 0
            bar.conaffinity = 0

        # Checkered finish accent blocks & timing posts outside active lane
        for i in range(6):
            y_sq = -LANE_HALF_WIDTH + (i + 0.5) * (LANE_WIDTH / 6.0)
            sq = spec.worldbody.add_geom()
            sq.name = f"finish_check_{i}"
            sq.type = mujoco.mjtGeom.mjGEOM_BOX
            sq.size = [0.04, 0.08, 0.0028]
            sq.pos = [FINISH_X, y_sq, 0.0028]
            sq.rgba = [0.08, 0.08, 0.10, 1.0] if i % 2 == 0 else [0.98, 0.98, 0.98, 1.0]
            sq.contype = 0
            sq.conaffinity = 0

        for side, y_post in (("left", 0.95), ("right", -0.95)):
            post = spec.worldbody.add_geom()
            post.name = f"finish_post_{side}"
            post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            post.size = [0.035, 0.65, 0.0]
            post.pos = [FINISH_X, y_post, 0.65]
            post.rgba = [0.95, 0.80, 0.15, 1.0]
            post.contype = 0
            post.conaffinity = 0

        # Distance tick marks along track edges
        for dist in (5.0, 10.0, 15.0, 20.0):
            tick = spec.worldbody.add_geom()
            tick.name = f"dist_tick_{int(dist)}m"
            tick.type = mujoco.mjtGeom.mjGEOM_BOX
            tick.size = [0.02, LANE_HALF_WIDTH * 0.95, 0.002]
            tick.pos = [dist, 0.0, 0.002]
            tick.rgba = [0.95, 0.85, 0.25, 0.55]
            tick.contype = 0
            tick.conaffinity = 0

        # 5 realistic, toppleable L-shaped weighted hurdles (freejoint bodies)
        for i, hx in enumerate(HURDLE_XS):
            self._add_hurdle(spec, idx=i, x_pos=hx)

        # Broadcast, side, and top cameras
        add_lookat_camera(
            spec,
            "broadcast",
            pos=(10.5, -6.5, 2.8),
            target=(10.5, 0.0, 0.8),
            fovy=46.0,
            targetbody="pelvis",
        )
        add_lookat_camera(
            spec,
            "side",
            pos=(11.0, -8.5, 1.1),
            target=(11.0, 0.0, 0.6),
            fovy=42.0,
            targetbody="pelvis",
        )
        add_lookat_camera(
            spec,
            "top",
            pos=(11.0, 0.0, 17.5),
            target=(11.0, 0.0, 0.0),
            fovy=52.0,
        )

        return spec

    @staticmethod
    def _add_hurdle(spec: mujoco.MjSpec, idx: int, x_pos: float) -> None:
        """Create one toppleable L-shaped weighted Olympic hurdle at `x_pos`."""
        body = spec.worldbody.add_body()
        body.name = f"hurdle_{idx}"
        body.pos = [x_pos, 0.0, 0.0]
        fj = body.add_freejoint()
        fj.name = f"hurdle_{idx}_freejoint"

        upright_y = 0.50
        topbar_half_h = 0.015
        topbar_z = HURDLE_HEIGHT - topbar_half_h  # Top surface at exact HURDLE_HEIGHT (0.26m)

        # Left & right L-shaped base rails extending backward (-x) toward oncoming runner
        for side, sign in (("left", 1.0), ("right", -1.0)):
            rail = body.add_geom()
            rail.name = f"hurdle_{idx}_base_{side}"
            rail.type = mujoco.mjtGeom.mjGEOM_BOX
            rail.size = [0.13, 0.014, 0.009]
            rail.pos = [-0.11, sign * upright_y, 0.009]
            rail.mass = 0.06
            rail.rgba = [0.16, 0.18, 0.22, 1.0]
            rail.friction = [0.90, 0.01, 0.001]

            # Rear counterweight block on the L-base tail
            cw = body.add_geom()
            cw.name = f"hurdle_{idx}_weight_{side}"
            cw.type = mujoco.mjtGeom.mjGEOM_BOX
            cw.size = [0.036, 0.018, 0.011]
            cw.pos = [-0.20, sign * upright_y, 0.020]
            cw.mass = 0.15
            cw.rgba = [0.28, 0.30, 0.35, 1.0]
            cw.friction = [0.90, 0.01, 0.001]

            # Vertical upright post at x = 0 (front of L-base)
            up_h = topbar_z - topbar_half_h - 0.018
            upright = body.add_geom()
            upright.name = f"hurdle_{idx}_upright_{side}"
            upright.type = mujoco.mjtGeom.mjGEOM_BOX
            upright.size = [0.010, 0.010, up_h * 0.5]
            upright.pos = [0.0, sign * upright_y, 0.018 + up_h * 0.5]
            upright.mass = 0.04
            upright.rgba = [0.88, 0.90, 0.92, 1.0]
            upright.friction = [0.75, 0.01, 0.001]

        # Authentic white top crossbar spanning [-0.54, +0.54]
        bar = body.add_geom()
        bar.name = f"hurdle_{idx}_topbar"
        bar.type = mujoco.mjtGeom.mjGEOM_BOX
        bar.size = [0.007, 0.54, topbar_half_h]
        bar.pos = [0.0, 0.0, topbar_z]
        bar.mass = 0.07
        bar.rgba = [0.98, 0.98, 0.98, 1.0]
        bar.friction = [0.85, 0.01, 0.001]

        # Visual Olympic black stripes on crossbar (massless, non-colliding)
        for s_idx, y_off in enumerate((-0.32, 0.32)):
            stripe = body.add_geom()
            stripe.name = f"hurdle_{idx}_stripe_{s_idx}"
            stripe.type = mujoco.mjtGeom.mjGEOM_BOX
            stripe.size = [0.0078, 0.075, topbar_half_h + 0.0005]
            stripe.pos = [0.0, y_off, topbar_z]
            stripe.mass = 0.0
            stripe.rgba = [0.07, 0.08, 0.10, 1.0]
            stripe.contype = 0
            stripe.conaffinity = 0

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 4110)

        # Realistic starting gun delay & subtle pose perturbation on non-nominal seeds
        if seed == self.META.nominal_seed:
            self.gun_time = 0.50
            dx, dy, dyaw, j_noise = 0.0, 0.0, 0.0, 0.0
        else:
            self.gun_time = float(rng.uniform(0.45, 0.85))
            dx = float(rng.uniform(-0.02, 0.02))
            dy = float(rng.uniform(-0.03, 0.03))
            dyaw = float(rng.uniform(-0.03, 0.03))
            j_noise = 0.006

        reset_g1_pose(
            model,
            data,
            xy=(dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )
        mujoco.mj_forward(model, data)

        self._pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self._hurdle_body_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"hurdle_{i}")
            for i in range(len(HURDLE_XS))
        ]

        self.gun_fired = False
        self.finished = False
        self.finish_sim_time = None
        self.race_time = None
        self.hurdle_passed = [False] * len(HURDLE_XS)
        self.hurdle_knocked = [False] * len(HURDLE_XS)
        self._max_speed = 0.0
        self._max_x_reached = float(data.xpos[self._torso_id][0])

        self._init_x = float(data.qpos[0])
        self._init_lfoot_x = float(data.site_xpos[self._lfoot_id][0])
        self._init_rfoot_x = float(data.site_xpos[self._rfoot_id][0])
        self._prev_pelvis_x = float(data.xpos[self._pelvis_id][0])
        self._prev_lfoot_x = self._init_lfoot_x
        self._prev_rfoot_x = self._init_rfoot_x

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        t = float(data.time)
        if not self.gun_fired and t >= self.gun_time:
            self.gun_fired = True

        pelvis_pos = data.xpos[self._pelvis_id]
        torso_pos = data.xpos[self._torso_id]
        lfoot_pos = data.site_xpos[self._lfoot_id]
        rfoot_pos = data.site_xpos[self._rfoot_id]
        vx = float(data.qvel[0])
        self._max_speed = max(self._max_speed, vx)
        self._max_x_reached = max(self._max_x_reached, float(torso_pos[0]))

        # 1. FALSE_START check before starting gun fires
        if not self.gun_fired and (
            (float(data.qpos[0]) - self._init_x) > FALSE_START_DIST
            or (float(lfoot_pos[0]) - self._init_lfoot_x) > FALSE_START_DIST
            or (float(rfoot_pos[0]) - self._init_rfoot_x) > FALSE_START_DIST
        ):
            self.record_foul(
                "FALSE_START",
                f"Moved > {FALSE_START_DIST:.2f}m before gun at t={t:.3f}s (gun={self.gun_time:.3f}s)",
            )

        # Track knocked hurdles (tilted > ~37 deg or pushed far out of place)
        for i, bid in enumerate(self._hurdle_body_ids):
            if not self.hurdle_knocked[i] and bid >= 0:
                rot = data.xmat[bid].reshape(3, 3)
                up_z = float(rot[2, 2])
                hx_curr = float(data.xpos[bid][0])
                if up_z < 0.80 or abs(hx_curr - HURDLE_XS[i]) > 0.35:
                    self.hurdle_knocked[i] = True

        if not self.finished:
            # 2. LANE_FOUL check: feet or pelvis outside lane |y| > 0.65m
            if abs(float(pelvis_pos[1])) > LANE_FOUL_LIMIT:
                self.record_foul(
                    "LANE_FOUL",
                    f"Pelvis exited lane at x={pelvis_pos[0]:.2f}m, y={pelvis_pos[1]:.2f}m",
                )
            for fname, fpos in (("left_foot", lfoot_pos), ("right_foot", rfoot_pos)):
                if fpos[2] < 0.14 and abs(float(fpos[1])) > LANE_FOUL_LIMIT:
                    self.record_foul(
                        "LANE_FOUL",
                        f"{fname} stepped outside lane at ({fpos[0]:.2f}, {fpos[1]:.2f})",
                    )

            # 3. HURDLE_BYPASS_FOUL check: must stay centered over each hurdle plane
            curr_px = float(pelvis_pos[0])
            curr_lx = float(lfoot_pos[0])
            curr_rx = float(rfoot_pos[0])
            for i, hx in enumerate(HURDLE_XS):
                # Pelvis crossing hurdle plane
                if self._prev_pelvis_x < hx <= curr_px:
                    if abs(float(pelvis_pos[1])) > HURDLE_BYPASS_PELVIS_Y:
                        self.record_foul(
                            "HURDLE_BYPASS_FOUL",
                            f"Pelvis bypassed hurdle {i + 1} at y={pelvis_pos[1]:.2f}m",
                        )
                    self.hurdle_passed[i] = True

                # Feet crossing hurdle plane (catches trailing leg around upright)
                if self._prev_lfoot_x < hx <= curr_lx and abs(float(lfoot_pos[1])) > HURDLE_BYPASS_FOOT_Y:
                    self.record_foul(
                        "HURDLE_BYPASS_FOUL",
                        f"Left foot bypassed outside hurdle {i + 1} at y={lfoot_pos[1]:.2f}m",
                    )
                if self._prev_rfoot_x < hx <= curr_rx and abs(float(rfoot_pos[1])) > HURDLE_BYPASS_FOOT_Y:
                    self.record_foul(
                        "HURDLE_BYPASS_FOUL",
                        f"Right foot bypassed outside hurdle {i + 1} at y={rfoot_pos[1]:.2f}m",
                    )

            # 4. FALL_DNF check: torso falls below 0.36m or non-foot G1 body contacts floor
            if float(torso_pos[2]) < FALL_TORSO_Z:
                self.record_foul(
                    "FALL_DNF",
                    f"Torso fell below {FALL_TORSO_Z:.2f}m (z={torso_pos[2]:.3f}m) at x={torso_pos[0]:.2f}m",
                )
            else:
                bad_body = detect_non_foot_floor_contact(model, data, "stadium_floor")
                if bad_body is not None:
                    self.record_foul(
                        "FALL_DNF",
                        f"Non-foot body '{bad_body}' contacted track surface at x={torso_pos[0]:.2f}m",
                    )

            # 5. Finish line crossing (official torso-dip rule at x >= 22.0m)
            if self.gun_fired and float(torso_pos[0]) >= FINISH_X:
                self.finished = True
                self.finish_sim_time = t
                self.race_time = max(0.01, t - self.gun_time)

        self._prev_pelvis_x = float(pelvis_pos[0])
        self._prev_lfoot_x = float(lfoot_pos[0])
        self._prev_rfoot_x = float(rfoot_pos[0])

    def _next_hurdle_info(self, root_x: float) -> tuple[float, float]:
        """Return (signed_dist, height) to the upcoming/active hurdle.

        Keeps referencing the current hurdle until `root_x > hx + 0.35` so policies
        have smooth continuous feedback while clearing both lead and trail legs.
        """
        for hx in HURDLE_XS:
            if root_x <= hx + 0.35:
                return float(hx - root_x), HURDLE_HEIGHT
        return 99.0, 0.0

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        root_x = float(data.qpos[0])
        next_dist, next_h = self._next_hurdle_info(root_x)
        n_knocked = sum(self.hurdle_knocked)
        n_cleared = sum(p and not k for p, k in zip(self.hurdle_passed, self.hurdle_knocked, strict=True))

        obs["next_hurdle_dist"] = np.array([next_dist], dtype=np.float64)
        obs["next_hurdle_height"] = np.array([next_h], dtype=np.float64)
        obs["hurdles_cleared"] = np.array([float(n_cleared)], dtype=np.float64)
        obs["hurdles_knocked"] = np.array([float(n_knocked)], dtype=np.float64)
        obs["finish_dist"] = np.array([max(0.0, FINISH_X - root_x)], dtype=np.float64)
        obs["gun_fired"] = np.array([1.0 if self.gun_fired else 0.0], dtype=np.float64)
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.has_foul():
            return True
        if self.finished and self.finish_sim_time is not None:
            return (float(data.time) - self.finish_sim_time) >= POST_FINISH_FOLLOW_S
        return False

    def get_hud_lines(self) -> list[str]:
        assert self.data is not None
        x = float(self.data.qpos[0])
        vx = float(self.data.qvel[0])
        n_knocked = sum(self.hurdle_knocked)
        n_passed = sum(self.hurdle_passed)
        state = "FINISHED" if self.finished else ("RACING" if self.gun_fired else "SET")
        clock = (
            self.race_time
            if self.race_time is not None
            else max(0.0, float(self.data.time) - self.gun_time)
        )
        return [
            f"state={state} | clock={clock:5.2f}s | x={x:5.2f}/{FINISH_X:.0f}m | vx={vx:4.2f}m/s",
            f"hurdles={n_passed}/{len(HURDLE_XS)} | knocked={n_knocked}",
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if not self.finished and not self.has_foul():
            self.record_foul(
                "FALL_DNF",
                f"Did not cross finish line ({FINISH_X:.1f}m) within {self.META.max_episode_seconds:.1f}s",
            )

        n_passed = sum(self.hurdle_passed)
        n_knocked = sum(self.hurdle_knocked)
        n_cleared = sum(p and not k for p, k in zip(self.hurdle_passed, self.hurdle_knocked, strict=True))

        valid = (not self.has_foul()) and self.finished and (self.race_time is not None)
        raw_score = round(float(self.race_time), 4) if valid and self.race_time is not None else math.inf
        disqualifying_fouls = {"FALSE_START", "LANE_FOUL", "HURDLE_BYPASS_FOUL"}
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
            raw_score=raw_score,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            partial_progress=round(partial_progress, 4),
            metrics={
                "gun_time_s": round(self.gun_time, 3),
                "race_time_s": round(float(self.race_time), 4) if self.race_time is not None else None,
                "final_x_m": round(float(data.qpos[0]), 3),
                "max_speed_mps": round(self._max_speed, 3),
                "hurdles_passed": int(n_passed),
                "hurdles_cleared": int(n_cleared),
                "hurdles_knocked": int(n_knocked),
            },
        )


EVENT_CLS = Hurdles110mEvent
