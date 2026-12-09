"""Olympic 100m Sprint event (G1-scaled 25m sprint on a 40m athletics track)."""

from __future__ import annotations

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

LANE_WIDTH = 1.22  # Official World Athletics lane width (m)
LANE_HALF_WIDTH = 0.5 * LANE_WIDTH  # 0.61 m
LANE_FOUL_LIMIT = 0.65  # Foot outside |y| > 0.65 m triggers LANE_FOUL
FALSE_START_DISP = 0.08  # Pelvis forward motion > 0.08 m before gun triggers FALSE_START
FALL_TORSO_Z = 0.38  # Torso height below 0.38 m triggers FALL_DNF
FINISH_X = 25.0  # G1-scaled sprint finish laser plane (m)
TRACK_X_MIN = -4.0
TRACK_X_MAX = 36.0  # 40 m synthetic running track including start & runoff zones
POST_FINISH_ROLLOUT_S = 0.35

NOMINAL_GO_TIME = 0.35
GO_TIME_MIN = 0.25
GO_TIME_MAX = 0.55
NOMINAL_FRICTION = 1.05


class Sprint100mEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="sprint_100m",
        name="100m Sprint",
        category="track",
        unit="s",
        higher_is_better=False,
        max_episode_seconds=35.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=22.0,
        silver_threshold=15.0,
        gold_threshold=11.0,
        world_record_anchor=7.5,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Olympic sprint on a 40m synthetic athletics track "
            "(25m G1-scaled race distance) with deterministic start gun, false-start detection, "
            "1.22m lane discipline, and finish laser timing."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.go_time: float = NOMINAL_GO_TIME
        self.track_friction: float = NOMINAL_FRICTION
        self._start_pelvis_x: float = 0.0
        self._prev_torso_x: float = 0.0
        self._prev_time: float = 0.0
        self.finish_time: float | None = None
        self.sprint_time: float | None = None
        self.max_forward_speed: float = 0.0
        self.max_abs_lane_y: float = 0.0
        self.max_x_reached: float = 0.0

    def _seed_params(self, seed: int) -> tuple[float, float, float, float, float, float]:
        """Deterministic per-seed track friction, gun delay, and start-pose perturbations."""
        if seed == self.META.nominal_seed:
            return NOMINAL_FRICTION, NOMINAL_GO_TIME, 0.0, 0.0, 0.0, 0.0
        rng = np.random.default_rng(seed + 4100)
        friction = float(rng.uniform(0.92, 1.18))
        go_time = float(rng.uniform(GO_TIME_MIN, GO_TIME_MAX))
        dx = float(rng.uniform(-0.02, 0.02))
        dy = float(rng.uniform(-0.04, 0.04))
        dyaw = float(rng.uniform(-0.04, 0.04))
        joint_noise = 0.008
        return friction, go_time, dx, dy, dyaw, joint_noise

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        friction, _, _, _, _, _ = self._seed_params(seed)
        self.track_friction = friction

        # Smooth uniform ground plane for physics contact (stadium turf visual outside track)
        floor = spec.worldbody.add_geom()
        floor.name = "track_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [60.0, 40.0, 0.1]
        floor.rgba = [0.19, 0.44, 0.23, 1.0]
        floor.friction = [friction, 0.01, 0.001]

        track_len = TRACK_X_MAX - TRACK_X_MIN  # 40.0 m
        track_cx = 0.5 * (TRACK_X_MIN + TRACK_X_MAX)  # 16.0 m
        n_lanes = 5
        track_half_w = 0.5 * n_lanes * LANE_WIDTH  # 3.05 m

        # Red synthetic polyurethane athletics track surface (visual, flush at z=0.001)
        track = spec.worldbody.add_geom()
        track.name = "synthetic_track"
        track.type = mujoco.mjtGeom.mjGEOM_BOX
        track.size = [0.5 * track_len, track_half_w, 0.001]
        track.pos = [track_cx, 0.0, 0.001]
        track.rgba = [0.74, 0.23, 0.18, 1.0]
        track.contype = 0
        track.conaffinity = 0

        # Subtle highlight on active center lane (y in [-0.61, +0.61])
        center_lane = spec.worldbody.add_geom()
        center_lane.name = "active_lane_surface"
        center_lane.type = mujoco.mjtGeom.mjGEOM_BOX
        center_lane.size = [0.5 * track_len, LANE_HALF_WIDTH - 0.025, 0.0006]
        center_lane.pos = [track_cx, 0.0, 0.0018]
        center_lane.rgba = [0.79, 0.25, 0.19, 1.0]
        center_lane.contype = 0
        center_lane.conaffinity = 0

        # White longitudinal lane markings (6 boundary lines for 5 lanes)
        for idx in range(n_lanes + 1):
            y_line = -track_half_w + idx * LANE_WIDTH
            line = spec.worldbody.add_geom()
            line.name = f"lane_line_{idx}"
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [0.5 * track_len, 0.025, 0.001]
            line.pos = [track_cx, y_line, 0.0025]
            line.rgba = [0.96, 0.96, 0.96, 1.0]
            line.contype = 0
            line.conaffinity = 0

        # White start line at x = 0.0
        start_line = spec.worldbody.add_geom()
        start_line.name = "start_line"
        start_line.type = mujoco.mjtGeom.mjGEOM_BOX
        start_line.size = [0.035, track_half_w, 0.001]
        start_line.pos = [0.0, 0.0, 0.003]
        start_line.rgba = [0.98, 0.98, 0.98, 1.0]
        start_line.contype = 0
        start_line.conaffinity = 0

        # Starting blocks visual behind start line (non-colliding so feet stand cleanly at x=0)
        spine = spec.worldbody.add_geom()
        spine.name = "starting_block_spine"
        spine.type = mujoco.mjtGeom.mjGEOM_BOX
        spine.size = [0.22, 0.025, 0.015]
        spine.pos = [-0.34, 0.0, 0.016]
        spine.rgba = [0.22, 0.25, 0.30, 1.0]
        spine.contype = 0
        spine.conaffinity = 0

        for side, bx, by in (("left", -0.24, 0.12), ("right", -0.38, -0.12)):
            pad = spec.worldbody.add_geom()
            pad.name = f"starting_block_{side}"
            pad.type = mujoco.mjtGeom.mjGEOM_BOX
            pad.size = [0.045, 0.055, 0.045]
            pad.pos = [bx, by, 0.045]
            pad.quat = [0.9239, 0.0, -0.3827, 0.0]  # 45 deg angled pedal
            pad.rgba = [0.15, 0.38, 0.72, 1.0]
            pad.contype = 0
            pad.conaffinity = 0

        # 5m / 10m distance markers along the track
        for dist_m in (5, 10, 15, 20, 30):
            is_major = dist_m % 10 == 0
            tick = spec.worldbody.add_geom()
            tick.name = f"dist_tick_{dist_m}m"
            tick.type = mujoco.mjtGeom.mjGEOM_BOX
            tick.size = [0.025 if is_major else 0.015, track_half_w if is_major else LANE_HALF_WIDTH, 0.001]
            tick.pos = [float(dist_m), 0.0, 0.0028]
            tick.rgba = [0.96, 0.86, 0.28, 0.90] if is_major else [0.95, 0.95, 0.95, 0.55]
            tick.contype = 0
            tick.conaffinity = 0

            if is_major:
                for side, sign in (("left", 1.0), ("right", -1.0)):
                    post = spec.worldbody.add_geom()
                    post.name = f"dist_marker_{dist_m}m_{side}"
                    post.type = mujoco.mjtGeom.mjGEOM_BOX
                    post.size = [0.04, 0.08, 0.22]
                    post.pos = [float(dist_m), sign * (track_half_w + 0.28), 0.22]
                    post.rgba = [0.96, 0.86, 0.25, 1.0]
                    post.contype = 0
                    post.conaffinity = 0

        # Finish line stripe & translucent laser plane at x = FINISH_X (25.0 m)
        finish_line = spec.worldbody.add_geom()
        finish_line.name = "finish_line"
        finish_line.type = mujoco.mjtGeom.mjGEOM_BOX
        finish_line.size = [0.045, track_half_w, 0.0012]
        finish_line.pos = [FINISH_X, 0.0, 0.0032]
        finish_line.rgba = [0.99, 0.99, 0.99, 1.0]
        finish_line.contype = 0
        finish_line.conaffinity = 0

        laser_plane = spec.worldbody.add_geom()
        laser_plane.name = "finish_laser_plane"
        laser_plane.type = mujoco.mjtGeom.mjGEOM_BOX
        laser_plane.size = [0.006, LANE_HALF_WIDTH + 0.10, 0.65]
        laser_plane.pos = [FINISH_X, 0.0, 0.68]
        laser_plane.rgba = [0.10, 0.92, 0.88, 0.22]
        laser_plane.contype = 0
        laser_plane.conaffinity = 0

        finish_tape = spec.worldbody.add_geom()
        finish_tape.name = "finish_tape"
        finish_tape.type = mujoco.mjtGeom.mjGEOM_BOX
        finish_tape.size = [0.008, LANE_HALF_WIDTH + 0.12, 0.025]
        finish_tape.pos = [FINISH_X, 0.0, 0.92]
        finish_tape.rgba = [0.98, 0.98, 0.98, 0.92]
        finish_tape.contype = 0
        finish_tape.conaffinity = 0

        for side, sign in (("left", 1.0), ("right", -1.0)):
            pillar = spec.worldbody.add_geom()
            pillar.name = f"finish_laser_post_{side}"
            pillar.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            pillar.size = [0.045, 0.72, 0.0]
            pillar.pos = [FINISH_X, sign * (LANE_HALF_WIDTH + 0.16), 0.72]
            pillar.rgba = [0.16, 0.18, 0.22, 1.0]
            pillar.contype = 0
            pillar.conaffinity = 0

            beacon = spec.worldbody.add_geom()
            beacon.name = f"finish_beacon_{side}"
            beacon.type = mujoco.mjtGeom.mjGEOM_SPHERE
            beacon.size = [0.06, 0.0, 0.0]
            beacon.pos = [FINISH_X, sign * (LANE_HALF_WIDTH + 0.16), 1.48]
            beacon.rgba = [0.95, 0.18, 0.18, 1.0]
            beacon.contype = 0
            beacon.conaffinity = 0

        # Broadcast, side, and top cameras
        add_lookat_camera(spec, "broadcast", pos=(10.5, -8.5, 3.6), fovy=44.0, targetbody="pelvis")
        add_lookat_camera(spec, "side", pos=(12.5, -11.5, 1.8), fovy=42.0, targetbody="pelvis")
        add_lookat_camera(spec, "top", pos=(12.5, 0.0, 22.0), target=(12.5, 0.0, 0.0), fovy=52.0)

        return spec

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        friction, go_time, dx, dy, dyaw, j_noise = self._seed_params(seed)
        self.track_friction = friction
        self.go_time = go_time
        rng = np.random.default_rng(seed + 4200)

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

        pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._start_pelvis_x = float(data.xpos[pelvis_id, 0])
        self._prev_torso_x = float(data.xpos[torso_id, 0])
        self._prev_time = float(data.time)
        self.finish_time = None
        self.sprint_time = None
        self.max_forward_speed = 0.0
        self.max_abs_lane_y = 0.0
        self.max_x_reached = float(data.xpos[torso_id, 0])

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        pelvis_pos = data.xpos[pelvis_id]
        torso_pos = data.xpos[torso_id]
        t = float(data.time)

        self.max_forward_speed = max(self.max_forward_speed, float(data.qvel[0]))
        self.max_x_reached = max(self.max_x_reached, float(torso_pos[0]))

        # 1. FALSE_START: pelvis moves forward > 0.08m before gun_fired
        if t < self.go_time and float(pelvis_pos[0]) - self._start_pelvis_x > FALSE_START_DISP:
            self.record_foul(
                "FALSE_START",
                (
                    f"Pelvis moved forward {float(pelvis_pos[0]) - self._start_pelvis_x:.3f}m "
                    f"(> {FALSE_START_DISP:.2f}m) at t={t:.3f}s before gun at {self.go_time:.3f}s"
                ),
            )

        # Rules checked while racing (before crossing finish plane)
        if self.finish_time is None:
            # 2. LANE_FOUL: either foot steps outside |y| > 0.65m
            for site_name in ("left_foot", "right_foot"):
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
                if sid >= 0:
                    fpos = data.site_xpos[sid]
                    self.max_abs_lane_y = max(self.max_abs_lane_y, abs(float(fpos[1])))
                    if fpos[2] < 0.10 and abs(float(fpos[1])) > LANE_FOUL_LIMIT:
                        self.record_foul(
                            "LANE_FOUL",
                            (
                                f"{site_name} stepped outside lane at y={float(fpos[1]):.3f}m "
                                f"(|y| > {LANE_FOUL_LIMIT:.2f}m)"
                            ),
                        )

            # 3. FALL_DNF: torso falls to ground (torso_z < 0.38m) or non-foot G1 body contacts track
            if float(torso_pos[2]) < FALL_TORSO_Z:
                self.record_foul(
                    "FALL_DNF",
                    f"Torso fell to ground (z={float(torso_pos[2]):.3f}m < {FALL_TORSO_Z:.2f}m)",
                )
            else:
                bad_body = detect_non_foot_floor_contact(model, data, "track_floor")
                if bad_body is not None:
                    self.record_foul(
                        "FALL_DNF",
                        f"Non-foot body '{bad_body}' contacted track surface",
                    )

            # Finish line laser crossing (torso_pos[0] >= 25.0m after gun)
            if t >= self.go_time and float(torso_pos[0]) >= FINISH_X:
                curr_x = float(torso_pos[0])
                if curr_x > self._prev_torso_x + 1e-9 and self._prev_torso_x < FINISH_X:
                    frac = (FINISH_X - self._prev_torso_x) / (curr_x - self._prev_torso_x)
                    exact_t = self._prev_time + frac * (t - self._prev_time)
                else:
                    exact_t = t
                self.finish_time = float(exact_t)
                self.sprint_time = max(1e-4, float(exact_t - self.go_time))

        self._prev_torso_x = float(torso_pos[0])
        self._prev_time = t

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        t = float(data.time)
        gun_fired = t >= self.go_time
        torso_x = float(obs["torso_pos"][0])

        if self.sprint_time is not None:
            elapsed = self.sprint_time
        elif gun_fired:
            elapsed = max(0.0, t - self.go_time)
        else:
            elapsed = 0.0

        obs["gun_fired"] = np.array([1.0 if gun_fired else 0.0], dtype=np.float64)
        obs["finish_x"] = np.array([FINISH_X], dtype=np.float64)
        obs["dist_to_finish"] = np.array([max(0.0, FINISH_X - torso_x)], dtype=np.float64)
        obs["lane_half_width"] = np.array([LANE_HALF_WIDTH], dtype=np.float64)
        obs["lane_foul_limit"] = np.array([LANE_FOUL_LIMIT], dtype=np.float64)
        obs["elapsed_sprint_time"] = np.array([elapsed], dtype=np.float64)
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.has_foul():
            return True
        return bool(
            self.finish_time is not None
            and (float(data.time) - self.finish_time) >= POST_FINISH_ROLLOUT_S
        )

    def get_hud_lines(self) -> list[str]:
        assert self.data is not None
        t = float(self.data.time)
        gun = "GO!" if t >= self.go_time else "SET..."
        if self.sprint_time is not None:
            return [
                f"gun={gun} | FINISH={self.sprint_time:.3f}s | v_max={self.max_forward_speed:.2f} m/s",
            ]
        elapsed = max(0.0, t - self.go_time) if t >= self.go_time else 0.0
        return [
            f"gun={gun} | sprint={elapsed:5.2f}s | x={self.max_x_reached:5.2f}/{FINISH_X:.0f}m",
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if self.finish_time is None and not self.has_foul():
            self.record_foul(
                "FALL_DNF",
                (
                    f"Did not cross {FINISH_X:.1f}m finish line within "
                    f"{self.META.max_episode_seconds:.1f}s (reached x={self.max_x_reached:.2f}m)"
                ),
            )

        valid = (not self.has_foul()) and (self.sprint_time is not None)
        raw_score = round(float(self.sprint_time), 4) if valid and self.sprint_time is not None else float("inf")
        avg_speed = FINISH_X / float(self.sprint_time) if valid and self.sprint_time else 0.0
        disqualifying_fouls = {"FALSE_START", "LANE_FOUL"}
        has_dq_foul = any(f.code in disqualifying_fouls for f in self.fouls)
        if valid:
            partial_progress = 1.0
        elif not has_dq_foul and self.max_x_reached >= 0.5:
            partial_progress = min(0.99, float(self.max_x_reached) / FINISH_X)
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
                "go_time_s": round(self.go_time, 4),
                "finish_time_s": round(self.finish_time, 4) if self.finish_time is not None else None,
                "sprint_time_s": round(self.sprint_time, 4) if self.sprint_time is not None else None,
                "avg_speed_mps": round(avg_speed, 3),
                "max_speed_mps": round(self.max_forward_speed, 3),
                "max_x_reached_m": round(self.max_x_reached, 3),
                "max_abs_lane_y_m": round(self.max_abs_lane_y, 3),
                "track_friction": round(self.track_friction, 3),
            },
        )


EVENT_CLS = Sprint100mEvent
