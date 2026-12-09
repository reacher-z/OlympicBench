"""Olympic Triathlon Sprint event (Swim -> T1 -> Bike -> T2 -> Run) for OlympicBench."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import (
    HydrodynamicsHook,
    ProjectileAeroHook,
    WindField,
    add_weld_equality,
    set_joint_damping,
)
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    get_g1_stand_ctrl,
    load_g1_spec,
    reset_g1_pose,
    yaw_to_quat,
)
from olympics.events.triathlon.kinematics import (
    BB_X_M,
    BB_Z_M,
    BIKE_CRASH_ROLL_LIMIT_RAD,
    BIKE_CRASH_TORSO_Z_MIN_M,
    BIKE_DIST_M,
    BIKE_END_X_M,
    BIKE_START_X_M,
    BOTTOM_FOUL_Z_M,
    CORRIDOR_HALF_WIDTH_M,
    CRANK_LENGTH_M,
    FINISH_X_M,
    FORK_PIVOT_X_M,
    FORK_PIVOT_Z_M,
    FRONT_AXLE_X_M,
    GEAR_RATIO,
    GRIP_X_M,
    GRIP_Y_M,
    GRIP_Z_M,
    PEDAL_Y_OFFSET_M,
    PELVIS_PITCH_RAD,
    REAR_AXLE_X_M,
    RUN_DIST_M,
    RUN_FALL_TORSO_Z_M,
    RUN_START_X_M,
    SEAT_X_M,
    SEAT_Z_M,
    STAGE_BIKE,
    STAGE_RUN,
    STAGE_SWIM,
    STEER_AXIS_LOCAL,
    SWIM_DIST_M,
    SWIM_END_X_M,
    SWIM_START_WALL_X_M,
    SWIM_START_X_M,
    SWIM_START_Z_M,
    T2_RACK_Y_M,
    TIRE_HALF_WIDTH_M,
    TOTAL_COURSE_DIST_M,
    WATER_Z_M,
    WHEEL_RADIUS_M,
    arm_ik_for_grip,
    leg_ik_for_pedal,
    pitch_quat,
    prone_quat_with_yaw,
)

POST_FINISH_GLIDE_S = 0.25
FOUL_TERMINATE_DELAY_S = 0.25
NOMINAL_FRICTION = 1.12

_NON_G1_BODIES = frozenset(
    {
        "t1_bike_rack",
        "t2_bike_rack",
        "bike_frame",
        "rear_wheel",
        "bike_crank",
        "bike_fork",
        "front_wheel",
    }
)
_STAGE_NAMES = {
    STAGE_SWIM: "SWIM",
    STAGE_BIKE: "BIKE",
    STAGE_RUN: "RUN",
}
_RIDER_BIKE_EQ_NAMES = (
    "saddle_mount",
    "left_pedal_clip",
    "right_pedal_clip",
    "left_hand_grip",
    "right_hand_grip",
)


def _add_tube(
    body: mujoco.MjsBody,
    name: str,
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    radius: float,
    rgba: list[float],
    mass: float = 0.15,
) -> mujoco.MjsGeom:
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    g.fromto = [p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]]
    g.size = [radius, 0.0, 0.0]
    g.rgba = rgba
    g.mass = mass
    g.contype = 0
    g.conaffinity = 0
    return g


def _add_track_camera(
    body: mujoco.MjsBody,
    name: str,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    fovy: float = 46.0,
) -> mujoco.MjsCamera:
    """Attach a world-oriented tracking camera (`mjCAMLIGHT_TRACK`) to `body`."""
    cam = body.add_camera()
    cam.name = name
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TRACK
    cam.pos = list(pos)
    cam.fovy = float(fovy)

    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    forward = t - p
    fnorm = float(np.linalg.norm(forward))
    forward = np.array([1.0, 0.0, 0.0]) if fnorm < 1e-6 else forward / fnorm
    z_axis = -forward
    up_ref = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(up_ref, z_axis)
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    mat = np.column_stack([x_axis, y_axis, z_axis]).reshape(9)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, mat)
    cam.quat = quat
    return cam


def _extract_bike_rpy(mat: np.ndarray) -> tuple[float, float, float]:
    """Compute heading-frame (roll, pitch, yaw) from 3x3 bike_frame rotation matrix."""
    yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    cy, sy = math.cos(yaw), math.sin(yaw)
    up_y = -sy * float(mat[0, 2]) + cy * float(mat[1, 2])
    roll = math.atan2(-up_y, float(mat[2, 2]))
    fwd_x = cy * float(mat[0, 0]) + sy * float(mat[1, 0])
    pitch = math.atan2(-float(mat[2, 0]), max(fwd_x, 1e-9))
    return roll, pitch, yaw


class TriathlonEvent(BaseOlympicEvent):
    """3D full-body Unitree G1 Olympic Triathlon Sprint (Swim -> T1 -> Bike -> T2 -> Run)."""

    META = EventMeta(
        event_id="triathlon",
        name="Olympic Triathlon Sprint",
        category="multisport",
        unit="s",
        higher_is_better=False,
        max_episode_seconds=65.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=35.0,
        silver_threshold=26.0,
        gold_threshold=20.0,
        world_record_anchor=15.0,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Olympic Triathlon Sprint combining "
            "Leg 1 Swim (12m pool with hydrodynamics), T1 transition onto an articulated "
            "3D bicycle, Leg 2 Cycling (30m road sprint with aero drag), T2 dismount, "
            "and Leg 3 Run (12m synthetic track sprint to the Olympic finish arch)."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.wind = WindField()
        self.current_vec: np.ndarray = np.zeros(3, dtype=np.float64)
        self.track_friction: float = NOMINAL_FRICTION

        self.hydro = HydrodynamicsHook(
            water_z=WATER_Z_M,
            water_x_range=(-0.5, 12.2),
            water_y_range=(-2.5, 2.5),
            water_density=10.0,
            buoyancy_ratio=1.04,
            linear_damping=0.06,
            angular_damping=0.80,
            current_vec=(0.0, 0.0, 0.0),
        )
        self.aero_bike = ProjectileAeroHook(
            body_name="bike_frame",
            body_axis_local=(1.0, 0.0, 0.0),
            ref_area=0.24,
            cd0=0.65,
            cd_alpha2=1.10,
            cl_alpha=0.0,
            cm_alpha=0.0,
            wind=self.wind,
        )
        self.aero_torso = ProjectileAeroHook(
            body_name="torso_link",
            body_axis_local=(0.0, 0.0, 1.0),
            ref_area=0.56,
            cd0=0.18,
            cd_alpha2=1.15,
            cl_alpha=0.0,
            cm_alpha=0.0,
            wind=self.wind,
        )

        # Stage & split telemetry
        self.stage: int = STAGE_SWIM
        self.t1_time: float | None = None
        self.t2_time: float | None = None
        self.finish_time: float | None = None
        self.swim_split_s: float | None = None
        self.bike_split_s: float | None = None
        self.run_split_s: float | None = None
        self.first_foul_time: float | None = None

        self.max_x_m: float = SWIM_START_X_M
        self.max_abs_y_m: float = 0.0
        self.min_swim_z_m: float = SWIM_START_Z_M
        self.max_bike_speed_mps: float = 0.0
        self.max_bike_roll_deg: float = 0.0
        self.max_run_speed_mps: float = 0.0

        self._prev_x: float = SWIM_START_X_M
        self._prev_t: float = 0.0

        # Deterministic per-seed perturbations for T1/T2 transitions
        self._bike_init_y: float = 0.0
        self._bike_init_yaw: float = 0.0
        self._bike_init_roll: float = 0.0
        self._bike_init_crank: float = 0.0
        self._run_init_y: float = 0.0
        self._run_init_yaw: float = 0.0
        self._run_joint_noise: float = 0.0

        # Cached MuJoCo IDs
        self._g1_body_ids: np.ndarray = np.zeros(0, dtype=np.int32)
        self._torso_id: int = -1
        self._pelvis_id: int = -1
        self._lelbow_id: int = -1
        self._relbow_id: int = -1
        self._lwrist_id: int = -1
        self._rwrist_id: int = -1
        self._lankle_id: int = -1
        self._rankle_id: int = -1
        self._lpalm_sid: int = -1
        self._rpalm_sid: int = -1
        self._head_sid: int = -1
        self._lfoot_sid: int = -1
        self._rfoot_sid: int = -1
        self._frame_bid: int = -1
        self._bike_free_jnt: int = -1
        self._crank_jnt: int = -1
        self._steer_jnt: int = -1
        self._rwheel_jnt: int = -1
        self._fwheel_jnt: int = -1
        self._eq_ids: dict[str, int] = {}

    def _seed_friction(self, seed: int) -> float:
        if seed == self.META.nominal_seed:
            return NOMINAL_FRICTION
        rng = np.random.default_rng(seed + 5101)
        return float(rng.uniform(1.00, 1.20))

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        friction = self._seed_friction(seed)
        self.track_friction = friction

        # ------------------------------------------------------------------
        # 1. Unified Olympic Triathlon Ground Plane (Pool floor + Road + Track)
        # ------------------------------------------------------------------
        floor = spec.worldbody.add_geom()
        floor.name = "triathlon_ground"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [100.0, 40.0, 0.1]
        floor.rgba = [0.19, 0.43, 0.23, 1.0]  # Stadium infield grass outside course
        floor.friction = [friction, 0.008, 0.001]
        floor.contype = 3
        floor.conaffinity = 3

        # ------------------------------------------------------------------
        # 2. Leg 1 — Swim Basin (x in [-0.3, 12.0 m], water_z = 1.40 m)
        # ------------------------------------------------------------------
        pool_len = SWIM_END_X_M - SWIM_START_WALL_X_M
        pool_cx = 0.5 * (SWIM_START_WALL_X_M + SWIM_END_X_M)

        # Aquatic tiled pool floor visual
        pool_tile = spec.worldbody.add_geom()
        pool_tile.name = "pool_floor_tile"
        pool_tile.type = mujoco.mjtGeom.mjGEOM_BOX
        pool_tile.size = [pool_len * 0.5, 2.30, 0.002]
        pool_tile.pos = [pool_cx, 0.0, 0.002]
        pool_tile.rgba = [0.60, 0.84, 0.95, 1.0]
        pool_tile.contype = 0
        pool_tile.conaffinity = 0

        # Dark-blue bottom lane T-line
        t_line = spec.worldbody.add_geom()
        t_line.name = "swim_bottom_line"
        t_line.type = mujoco.mjtGeom.mjGEOM_BOX
        t_line.size = [5.0, 0.11, 0.004]
        t_line.pos = [6.0, 0.0, 0.004]
        t_line.rgba = [0.06, 0.16, 0.38, 1.0]
        t_line.contype = 0
        t_line.conaffinity = 0

        for end_name, end_x in (("start", 1.0), ("exit", 11.0)):
            t_bar = spec.worldbody.add_geom()
            t_bar.name = f"swim_tbar_{end_name}"
            t_bar.type = mujoco.mjtGeom.mjGEOM_BOX
            t_bar.size = [0.11, 0.46, 0.004]
            t_bar.pos = [end_x, 0.0, 0.004]
            t_bar.rgba = [0.06, 0.16, 0.38, 1.0]
            t_bar.contype = 0
            t_bar.conaffinity = 0

        # Start wall & starting pontoon behind x = -0.30
        start_wall = spec.worldbody.add_geom()
        start_wall.name = "swim_start_wall"
        start_wall.type = mujoco.mjtGeom.mjGEOM_BOX
        start_wall.size = [0.45, 2.55, 0.78]
        start_wall.pos = [SWIM_START_WALL_X_M - 0.45, 0.0, 0.78]
        start_wall.rgba = [0.86, 0.89, 0.92, 1.0]

        # Translucent viewing side panels & coping along pool flanks (outside corridor |y|=2.0)
        for sname, sign in (("left", 1.0), ("right", -1.0)):
            glass = spec.worldbody.add_geom()
            glass.name = f"pool_wall_glass_{sname}"
            glass.type = mujoco.mjtGeom.mjGEOM_BOX
            glass.size = [pool_len * 0.5, 0.04, 0.75]
            glass.pos = [pool_cx, sign * 2.34, 0.75]
            glass.rgba = [0.55, 0.80, 0.95, 0.25]
            glass.contype = 0
            glass.conaffinity = 0

            coping = spec.worldbody.add_geom()
            coping.name = f"pool_coping_{sname}"
            coping.type = mujoco.mjtGeom.mjGEOM_BOX
            coping.size = [pool_len * 0.5, 0.12, 0.04]
            coping.pos = [pool_cx, sign * 2.38, 1.52]
            coping.rgba = [0.16, 0.42, 0.74, 1.0]
            coping.contype = 0
            coping.conaffinity = 0

        # Translucent blue water surface at z = 1.40 m
        water = spec.worldbody.add_geom()
        water.name = "water_surface"
        water.type = mujoco.mjtGeom.mjGEOM_BOX
        water.size = [pool_len * 0.5, 2.28, 0.008]
        water.pos = [pool_cx, 0.0, WATER_Z_M]
        water.rgba = [0.08, 0.58, 0.90, 0.40]
        water.contype = 0
        water.conaffinity = 0

        # Floating red/white corridor lane ropes at y = +/-2.0 m
        rot_x_quat = [math.cos(math.pi * 0.25), 0.0, math.sin(math.pi * 0.25), 0.0]
        for r_idx, y_rope in enumerate((-CORRIDOR_HALF_WIDTH_M, CORRIDOR_HALF_WIDTH_M)):
            cable = spec.worldbody.add_geom()
            cable.name = f"swim_corridor_cable_{r_idx}"
            cable.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            cable.size = [0.015, pool_len * 0.5, 0.0]
            cable.pos = [pool_cx, y_rope, WATER_Z_M]
            cable.quat = rot_x_quat
            cable.rgba = [0.94, 0.94, 0.96, 1.0]
            cable.contype = 0
            cable.conaffinity = 0

            for k in range(24):
                bx = (k + 0.5) * 0.5
                is_red = bx >= 9.0 or (k % 2 == 0)
                buoy = spec.worldbody.add_geom()
                buoy.name = f"swim_buoy_{r_idx}_{k}"
                buoy.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                buoy.size = [0.052, 0.17, 0.0]
                buoy.pos = [bx, y_rope, WATER_Z_M]
                buoy.quat = rot_x_quat
                buoy.rgba = [0.92, 0.16, 0.16, 1.0] if is_red else [0.96, 0.97, 0.99, 1.0]
                buoy.contype = 0
                buoy.conaffinity = 0

        # T1 Swim-Exit Ramp & Blue Transition Carpet (x in [12.0, 13.0])
        ramp_lip = spec.worldbody.add_geom()
        ramp_lip.name = "t1_swim_exit_ramp"
        ramp_lip.type = mujoco.mjtGeom.mjGEOM_BOX
        ramp_lip.size = [0.52, 2.20, 0.04]
        ramp_lip.pos = [12.25, 0.0, 0.72]
        ramp_lip.quat = [math.cos(0.45), 0.0, math.sin(0.45), 0.0]
        ramp_lip.rgba = [0.12, 0.62, 0.88, 0.65]
        ramp_lip.contype = 0
        ramp_lip.conaffinity = 0

        t1_carpet = spec.worldbody.add_geom()
        t1_carpet.name = "t1_transition_carpet"
        t1_carpet.type = mujoco.mjtGeom.mjGEOM_BOX
        t1_carpet.size = [0.60, CORRIDOR_HALF_WIDTH_M + 0.10, 0.003]
        t1_carpet.pos = [12.60, 0.0, 0.003]
        t1_carpet.rgba = [0.12, 0.56, 0.86, 1.0]
        t1_carpet.contype = 0
        t1_carpet.conaffinity = 0

        # T1 Overhead Arch at x = 12.5 m (cyan/blue Olympic T1 banner)
        for sname, sign in (("l", 1.0), ("r", -1.0)):
            p = spec.worldbody.add_geom()
            p.name = f"t1_arch_post_{sname}"
            p.type = mujoco.mjtGeom.mjGEOM_BOX
            p.size = [0.08, 0.08, 1.50]
            p.pos = [12.5, sign * 2.32, 1.50]
            p.rgba = [0.10, 0.44, 0.78, 1.0]
            p.contype = 0
            p.conaffinity = 0
        t1_beam = spec.worldbody.add_geom()
        t1_beam.name = "t1_arch_beam"
        t1_beam.type = mujoco.mjtGeom.mjGEOM_BOX
        t1_beam.size = [0.12, 2.40, 0.20]
        t1_beam.pos = [12.5, 0.0, 2.90]
        t1_beam.rgba = [0.10, 0.72, 0.92, 1.0]
        t1_beam.contype = 0
        t1_beam.conaffinity = 0

        # ------------------------------------------------------------------
        # 3. Leg 2 — Cycling Sprint Road (x in [13.0, 43.0 m], 30 m road)
        # ------------------------------------------------------------------
        road_x0 = 13.0
        road_x1 = 43.2
        road_len = road_x1 - road_x0
        road_cx = 0.5 * (road_x0 + road_x1)

        road = spec.worldbody.add_geom()
        road.name = "cycling_road_asphalt"
        road.type = mujoco.mjtGeom.mjGEOM_BOX
        road.size = [road_len * 0.5, CORRIDOR_HALF_WIDTH_M + 0.15, 0.0018]
        road.pos = [road_cx, 0.0, 0.0018]
        road.rgba = [0.22, 0.24, 0.28, 1.0]
        road.contype = 0
        road.conaffinity = 0

        for sname, sign in (("left", 1.0), ("right", -1.0)):
            edge = spec.worldbody.add_geom()
            edge.name = f"road_corridor_line_{sname}"
            edge.type = mujoco.mjtGeom.mjGEOM_BOX
            edge.size = [road_len * 0.5, 0.04, 0.0022]
            edge.pos = [road_cx, sign * CORRIDOR_HALF_WIDTH_M, 0.0026]
            edge.rgba = [0.96, 0.96, 0.98, 1.0]
            edge.contype = 0
            edge.conaffinity = 0

        # Center dashed yellow road lines
        for idx, dx in enumerate(range(14, 43, 2)):
            dash = spec.worldbody.add_geom()
            dash.name = f"road_center_dash_{idx}"
            dash.type = mujoco.mjtGeom.mjGEOM_BOX
            dash.size = [0.55, 0.028, 0.0022]
            dash.pos = [float(dx) + 0.5, 0.0, 0.0026]
            dash.rgba = [0.96, 0.80, 0.16, 0.92]
            dash.contype = 0
            dash.conaffinity = 0

        # Distance markers & roadside pylons every 5 m along cycling leg
        for xm in (13, 18, 23, 28, 33, 38, 43):
            is_end = xm in (13, 43)
            line = spec.worldbody.add_geom()
            line.name = f"bike_mark_{xm}m"
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [0.06 if is_end else 0.03, CORRIDOR_HALF_WIDTH_M, 0.0025]
            line.pos = [float(xm), 0.0, 0.0030]
            line.rgba = (
                [0.10, 0.85, 0.95, 1.0]
                if xm == 13
                else ([0.98, 0.55, 0.12, 1.0] if xm == 43 else [0.92, 0.92, 0.95, 0.70])
            )
            line.contype = 0
            line.conaffinity = 0

            if not is_end:
                for sname, sign in (("l", 1.0), ("r", -1.0)):
                    pylon = spec.worldbody.add_geom()
                    pylon.name = f"bike_pylon_{xm}m_{sname}"
                    pylon.type = mujoco.mjtGeom.mjGEOM_BOX
                    pylon.size = [0.04, 0.04, 0.24]
                    pylon.pos = [float(xm), sign * 2.28, 0.24]
                    pylon.rgba = [0.96, 0.78, 0.16, 1.0]
                    pylon.contype = 0
                    pylon.conaffinity = 0

        # T2 Dismount Arch & Orange Transition Carpet (x in [43.0, 44.0])
        t2_carpet = spec.worldbody.add_geom()
        t2_carpet.name = "t2_transition_carpet"
        t2_carpet.type = mujoco.mjtGeom.mjGEOM_BOX
        t2_carpet.size = [0.55, CORRIDOR_HALF_WIDTH_M + 0.10, 0.003]
        t2_carpet.pos = [43.50, 0.0, 0.003]
        t2_carpet.rgba = [0.94, 0.52, 0.12, 1.0]
        t2_carpet.contype = 0
        t2_carpet.conaffinity = 0

        for sname, sign in (("l", 1.0), ("r", -1.0)):
            p = spec.worldbody.add_geom()
            p.name = f"t2_arch_post_{sname}"
            p.type = mujoco.mjtGeom.mjGEOM_BOX
            p.size = [0.08, 0.08, 1.50]
            p.pos = [BIKE_END_X_M, sign * 2.32, 1.50]
            p.rgba = [0.86, 0.40, 0.10, 1.0]
            p.contype = 0
            p.conaffinity = 0
        t2_beam = spec.worldbody.add_geom()
        t2_beam.name = "t2_arch_beam"
        t2_beam.type = mujoco.mjtGeom.mjGEOM_BOX
        t2_beam.size = [0.12, 2.40, 0.20]
        t2_beam.pos = [BIKE_END_X_M, 0.0, 2.90]
        t2_beam.rgba = [0.98, 0.62, 0.14, 1.0]
        t2_beam.contype = 0
        t2_beam.conaffinity = 0

        # ------------------------------------------------------------------
        # 4. Leg 3 — Synthetic Running Track (x in [44.0, 62.0 m], finish 56.0 m)
        # ------------------------------------------------------------------
        run_x0 = 43.9
        run_x1 = 62.0
        run_len = run_x1 - run_x0
        run_cx = 0.5 * (run_x0 + run_x1)

        track = spec.worldbody.add_geom()
        track.name = "running_track_surface"
        track.type = mujoco.mjtGeom.mjGEOM_BOX
        track.size = [run_len * 0.5, CORRIDOR_HALF_WIDTH_M + 0.15, 0.002]
        track.pos = [run_cx, 0.0, 0.002]
        track.rgba = [0.76, 0.24, 0.18, 1.0]
        track.contype = 0
        track.conaffinity = 0

        for idx, y_line in enumerate((-CORRIDOR_HALF_WIDTH_M, -0.65, 0.65, CORRIDOR_HALF_WIDTH_M)):
            ln = spec.worldbody.add_geom()
            ln.name = f"run_lane_line_{idx}"
            ln.type = mujoco.mjtGeom.mjGEOM_BOX
            ln.size = [run_len * 0.5, 0.032 if abs(y_line) > 1.0 else 0.020, 0.0024]
            ln.pos = [run_cx, y_line, 0.0028]
            ln.rgba = [0.97, 0.97, 0.98, 1.0]
            ln.contype = 0
            ln.conaffinity = 0

        for xm, rgba in ((44.0, [0.98, 0.98, 0.98, 1.0]), (50.0, [0.96, 0.86, 0.26, 0.9]), (FINISH_X_M, [0.99, 0.99, 0.99, 1.0])):
            mk = spec.worldbody.add_geom()
            mk.name = f"run_mark_{int(xm)}m"
            mk.type = mujoco.mjtGeom.mjGEOM_BOX
            mk.size = [0.05 if xm == FINISH_X_M else 0.03, CORRIDOR_HALF_WIDTH_M, 0.0025]
            mk.pos = [xm, 0.0, 0.0032]
            mk.rgba = rgba
            mk.contype = 0
            mk.conaffinity = 0

        # Grand Olympic Finish Arch at x = 56.0 m
        for sname, sign in (("l", 1.0), ("r", -1.0)):
            fp = spec.worldbody.add_geom()
            fp.name = f"finish_arch_post_{sname}"
            fp.type = mujoco.mjtGeom.mjGEOM_BOX
            fp.size = [0.10, 0.10, 1.55]
            fp.pos = [FINISH_X_M, sign * 2.30, 1.55]
            fp.rgba = [0.12, 0.14, 0.18, 1.0]
            fp.contype = 0
            fp.conaffinity = 0

            beacon = spec.worldbody.add_geom()
            beacon.name = f"finish_beacon_{sname}"
            beacon.type = mujoco.mjtGeom.mjGEOM_SPHERE
            beacon.size = [0.08, 0.0, 0.0]
            beacon.pos = [FINISH_X_M, sign * 2.30, 3.20]
            beacon.rgba = [0.96, 0.18, 0.18, 1.0]
            beacon.contype = 0
            beacon.conaffinity = 0

        gantry = spec.worldbody.add_geom()
        gantry.name = "finish_gantry_beam"
        gantry.type = mujoco.mjtGeom.mjGEOM_BOX
        gantry.size = [0.14, 2.42, 0.24]
        gantry.pos = [FINISH_X_M, 0.0, 2.98]
        gantry.rgba = [0.96, 0.78, 0.14, 1.0]
        gantry.contype = 0
        gantry.conaffinity = 0

        for idx in range(12):
            sq = spec.worldbody.add_geom()
            sq.name = f"finish_checker_{idx}"
            sq.type = mujoco.mjtGeom.mjGEOM_BOX
            sq.size = [0.15, 0.16, 0.08]
            sq.pos = [FINISH_X_M, -1.76 + idx * 0.32, 2.98]
            sq.rgba = [0.08, 0.08, 0.10, 1.0] if idx % 2 == 0 else [0.98, 0.98, 0.98, 1.0]
            sq.contype = 0
            sq.conaffinity = 0

        finish_tape = spec.worldbody.add_geom()
        finish_tape.name = "finish_tape"
        finish_tape.type = mujoco.mjtGeom.mjGEOM_BOX
        finish_tape.size = [0.008, 1.00, 0.025]
        finish_tape.pos = [FINISH_X_M, 0.0, 0.92]
        finish_tape.rgba = [0.98, 0.98, 0.98, 0.92]
        finish_tape.contype = 0
        finish_tape.conaffinity = 0

        laser_plane = spec.worldbody.add_geom()
        laser_plane.name = "finish_laser_plane"
        laser_plane.type = mujoco.mjtGeom.mjGEOM_BOX
        laser_plane.size = [0.006, CORRIDOR_HALF_WIDTH_M, 0.70]
        laser_plane.pos = [FINISH_X_M, 0.0, 0.72]
        laser_plane.rgba = [0.10, 0.92, 0.88, 0.18]
        laser_plane.contype = 0
        laser_plane.conaffinity = 0

        # ------------------------------------------------------------------
        # 5. Static T1 & T2 Bike Rack Bodies + Articulated 3D Bicycle
        # ------------------------------------------------------------------
        t1_rack = spec.worldbody.add_body()
        t1_rack.name = "t1_bike_rack"
        t1_rack.pos = [BIKE_START_X_M, 0.0, 0.0]
        r1_base = t1_rack.add_geom()
        r1_base.name = "t1_rack_marker"
        r1_base.type = mujoco.mjtGeom.mjGEOM_BOX
        r1_base.size = [0.22, 0.18, 0.01]
        r1_base.pos = [0.0, 0.0, 0.01]
        r1_base.rgba = [0.12, 0.72, 0.92, 0.85]
        r1_base.contype = 0
        r1_base.conaffinity = 0

        t2_rack = spec.worldbody.add_body()
        t2_rack.name = "t2_bike_rack"
        t2_rack.pos = [BIKE_END_X_M, T2_RACK_Y_M, 0.0]
        r2_base = t2_rack.add_geom()
        r2_base.name = "t2_rack_marker"
        r2_base.type = mujoco.mjtGeom.mjGEOM_BOX
        r2_base.size = [0.22, 0.18, 0.01]
        r2_base.pos = [0.0, 0.0, 0.01]
        r2_base.rgba = [0.96, 0.56, 0.14, 0.85]
        r2_base.contype = 0
        r2_base.conaffinity = 0

        # Articulated 3D G1-scaled Olympic Triathlon Bicycle (parked at T1 initially)
        frame = spec.worldbody.add_body()
        frame.name = "bike_frame"
        frame.pos = [BIKE_START_X_M, 0.0, 0.0]
        fj = frame.add_freejoint()
        fj.name = "bike_freejoint"

        frame_blue = [0.08, 0.44, 0.88, 1.0]
        carbon_dark = [0.14, 0.15, 0.18, 1.0]
        alloy_silver = [0.78, 0.80, 0.84, 1.0]
        accent_gold = [0.96, 0.78, 0.16, 1.0]

        seat_top = (SEAT_X_M, 0.0, SEAT_Z_M - 0.10)
        head_top = (FORK_PIVOT_X_M, 0.0, FORK_PIVOT_Z_M)
        head_bot = (FORK_PIVOT_X_M + 0.05, 0.0, FORK_PIVOT_Z_M - 0.15)
        bb = (BB_X_M, 0.0, BB_Z_M)
        rear_l = (REAR_AXLE_X_M, 0.05, WHEEL_RADIUS_M)
        rear_r = (REAR_AXLE_X_M, -0.05, WHEEL_RADIUS_M)

        _add_tube(frame, "top_tube", seat_top, head_top, 0.018, frame_blue, mass=1.05)
        _add_tube(frame, "down_tube", bb, head_bot, 0.022, frame_blue, mass=1.25)
        _add_tube(frame, "seat_tube", bb, seat_top, 0.019, frame_blue, mass=1.05)
        _add_tube(frame, "head_tube", head_bot, head_top, 0.023, carbon_dark, mass=0.60)
        _add_tube(frame, "chainstay_l", (BB_X_M, 0.03, BB_Z_M), rear_l, 0.012, frame_blue, mass=0.42)
        _add_tube(frame, "chainstay_r", (BB_X_M, -0.03, BB_Z_M), rear_r, 0.012, frame_blue, mass=0.42)
        _add_tube(frame, "seatstay_l", (SEAT_X_M, 0.02, SEAT_Z_M - 0.14), rear_l, 0.010, frame_blue, mass=0.30)
        _add_tube(frame, "seatstay_r", (SEAT_X_M, -0.02, SEAT_Z_M - 0.14), rear_r, 0.010, frame_blue, mass=0.30)
        _add_tube(frame, "seatpost", seat_top, (SEAT_X_M, 0.0, SEAT_Z_M - 0.06), 0.013, carbon_dark, mass=0.15)

        saddle = frame.add_geom()
        saddle.name = "bike_saddle"
        saddle.type = mujoco.mjtGeom.mjGEOM_BOX
        saddle.pos = [SEAT_X_M, 0.0, SEAT_Z_M - 0.06]
        saddle.size = [0.11, 0.055, 0.02]
        saddle.rgba = carbon_dark
        saddle.mass = 0.46
        saddle.contype = 0
        saddle.conaffinity = 0

        # Rear wheel (collides on bit 2)
        rwheel = frame.add_body()
        rwheel.name = "rear_wheel"
        rwheel.pos = [REAR_AXLE_X_M, 0.0, WHEEL_RADIUS_M]
        rj = rwheel.add_joint()
        rj.name = "rear_wheel_joint"
        rj.type = mujoco.mjtJoint.mjJNT_HINGE
        rj.axis = [0.0, 1.0, 0.0]
        set_joint_damping(rj, 0.02)

        rtire = rwheel.add_geom()
        rtire.name = "rear_wheel_tire"
        rtire.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
        rtire.size = [WHEEL_RADIUS_M, TIRE_HALF_WIDTH_M, WHEEL_RADIUS_M]
        rtire.rgba = [0.11, 0.11, 0.13, 1.0]
        rtire.mass = 1.20
        rtire.friction = [1.2, 0.008, 0.002]
        rtire.contype = 2
        rtire.conaffinity = 2

        rdisc = rwheel.add_geom()
        rdisc.name = "rear_wheel_disc"
        rdisc.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        rdisc.size = [WHEEL_RADIUS_M * 0.86, 0.011, 0.0]
        rdisc.quat = [0.7071068, 0.7071068, 0.0, 0.0]
        rdisc.rgba = [0.18, 0.20, 0.24, 1.0]
        rdisc.mass = 0.01
        rdisc.contype = 0
        rdisc.conaffinity = 0

        for sname, sy in (("rear_wheel_stripe_l", 0.023), ("rear_wheel_stripe_r", -0.023)):
            _add_tube(
                rwheel,
                sname,
                (-WHEEL_RADIUS_M * 0.72, sy, 0.0),
                (WHEEL_RADIUS_M * 0.72, sy, 0.0),
                0.009,
                accent_gold,
                mass=0.002,
            )

        # Crankset + pedals
        crank = frame.add_body()
        crank.name = "bike_crank"
        crank.pos = [BB_X_M, 0.0, BB_Z_M]
        cj = crank.add_joint()
        cj.name = "crank_joint"
        cj.type = mujoco.mjtJoint.mjJNT_HINGE
        cj.axis = [0.0, 1.0, 0.0]
        set_joint_damping(cj, 0.03)

        chainring = crank.add_geom()
        chainring.name = "chainring"
        chainring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        chainring.size = [0.075, 0.005, 0.0]
        chainring.pos = [0.0, -0.055, 0.0]
        chainring.quat = [0.7071068, 0.7071068, 0.0, 0.0]
        chainring.rgba = alloy_silver
        chainring.mass = 0.10
        chainring.contype = 0
        chainring.conaffinity = 0

        _add_tube(
            crank,
            "crank_spindle",
            (0.0, -PEDAL_Y_OFFSET_M, 0.0),
            (0.0, PEDAL_Y_OFFSET_M, 0.0),
            0.012,
            alloy_silver,
            mass=0.18,
        )
        _add_tube(
            crank,
            "crank_arm_l",
            (0.0, PEDAL_Y_OFFSET_M - 0.02, 0.0),
            (CRANK_LENGTH_M, PEDAL_Y_OFFSET_M - 0.02, 0.0),
            0.010,
            alloy_silver,
            mass=0.16,
        )
        _add_tube(
            crank,
            "crank_arm_r",
            (0.0, -(PEDAL_Y_OFFSET_M - 0.02), 0.0),
            (-CRANK_LENGTH_M, -(PEDAL_Y_OFFSET_M - 0.02), 0.0),
            0.010,
            alloy_silver,
            mass=0.16,
        )

        for pname, px, py in (
            ("left_pedal_pad", CRANK_LENGTH_M, PEDAL_Y_OFFSET_M),
            ("right_pedal_pad", -CRANK_LENGTH_M, -PEDAL_Y_OFFSET_M),
        ):
            pad = crank.add_geom()
            pad.name = pname
            pad.type = mujoco.mjtGeom.mjGEOM_BOX
            pad.pos = [px, py, 0.0]
            pad.size = [0.04, 0.025, 0.008]
            pad.rgba = carbon_dark
            pad.mass = 0.05
            pad.contype = 0
            pad.conaffinity = 0

        lp_site = crank.add_site()
        lp_site.name = "left_pedal_site"
        lp_site.pos = [CRANK_LENGTH_M, PEDAL_Y_OFFSET_M, 0.0]
        lp_site.size = [0.012, 0.012, 0.012]
        lp_site.rgba = [0.95, 0.80, 0.15, 0.0]

        rp_site = crank.add_site()
        rp_site.name = "right_pedal_site"
        rp_site.pos = [-CRANK_LENGTH_M, -PEDAL_Y_OFFSET_M, 0.0]
        rp_site.size = [0.012, 0.012, 0.012]
        rp_site.rgba = [0.95, 0.80, 0.15, 0.0]

        # Front fork + pursuit handlebars
        fork = frame.add_body()
        fork.name = "bike_fork"
        fork.pos = [FORK_PIVOT_X_M, 0.0, FORK_PIVOT_Z_M]
        fjnt = fork.add_joint()
        fjnt.name = "steer_joint"
        fjnt.type = mujoco.mjtJoint.mjJNT_HINGE
        fjnt.axis = list(STEER_AXIS_LOCAL)
        fjnt.limited = True
        fjnt.range = [-0.70, 0.70]
        set_joint_damping(fjnt, 0.8)

        fx = FRONT_AXLE_X_M - FORK_PIVOT_X_M
        fz = WHEEL_RADIUS_M - FORK_PIVOT_Z_M
        _add_tube(fork, "fork_blade_l", (0.0, 0.04, 0.0), (fx, 0.05, fz), 0.013, frame_blue, mass=0.35)
        _add_tube(fork, "fork_blade_r", (0.0, -0.04, 0.0), (fx, -0.05, fz), 0.013, frame_blue, mass=0.35)

        gx = GRIP_X_M - FORK_PIVOT_X_M
        gz = GRIP_Z_M - FORK_PIVOT_Z_M
        _add_tube(fork, "stem", (0.0, 0.0, 0.0), (gx, 0.0, gz), 0.015, carbon_dark, mass=0.25)
        _add_tube(fork, "handlebar", (gx, -GRIP_Y_M, gz), (gx, GRIP_Y_M, gz), 0.014, carbon_dark, mass=0.30)

        lg_site = fork.add_site()
        lg_site.name = "left_grip_site"
        lg_site.pos = [gx, GRIP_Y_M, gz]
        lg_site.size = [0.012, 0.012, 0.012]
        lg_site.rgba = [0.15, 0.85, 0.95, 0.0]

        rg_site = fork.add_site()
        rg_site.name = "right_grip_site"
        rg_site.pos = [gx, -GRIP_Y_M, gz]
        rg_site.size = [0.012, 0.012, 0.012]
        rg_site.rgba = [0.15, 0.85, 0.95, 0.0]

        # Front wheel (collides on bit 2)
        fwheel = fork.add_body()
        fwheel.name = "front_wheel"
        fwheel.pos = [fx, 0.0, fz]
        fwj = fwheel.add_joint()
        fwj.name = "front_wheel_joint"
        fwj.type = mujoco.mjtJoint.mjJNT_HINGE
        fwj.axis = [0.0, 1.0, 0.0]
        set_joint_damping(fwj, 0.015)

        ftire = fwheel.add_geom()
        ftire.name = "front_wheel_tire"
        ftire.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
        ftire.size = [WHEEL_RADIUS_M, TIRE_HALF_WIDTH_M, WHEEL_RADIUS_M]
        ftire.rgba = [0.11, 0.11, 0.13, 1.0]
        ftire.mass = 1.00
        ftire.friction = [1.2, 0.008, 0.002]
        ftire.contype = 2
        ftire.conaffinity = 2

        for sname, sy in (("l", 0.023), ("r", -0.023)):
            _add_tube(
                fwheel,
                f"front_spoke_a_{sname}",
                (-WHEEL_RADIUS_M * 0.72, sy, 0.0),
                (WHEEL_RADIUS_M * 0.72, sy, 0.0),
                0.007,
                alloy_silver,
                mass=0.002,
            )
            _add_tube(
                fwheel,
                f"front_spoke_b_{sname}",
                (0.0, sy, -WHEEL_RADIUS_M * 0.72),
                (0.0, sy, WHEEL_RADIUS_M * 0.72),
                0.007,
                alloy_silver,
                mass=0.002,
            )

        # ------------------------------------------------------------------
        # 6. Drivetrain, Transition Parking Welds & Lawful Rider Couplings
        # ------------------------------------------------------------------
        eq_chain = spec.add_equality()
        eq_chain.name = "chain_drive"
        eq_chain.type = mujoco.mjtEq.mjEQ_JOINT
        eq_chain.objtype = mujoco.mjtObj.mjOBJ_JOINT
        eq_chain.name1 = "rear_wheel_joint"
        eq_chain.name2 = "crank_joint"
        chain_data = np.zeros(len(eq_chain.data), dtype=np.float64)
        chain_data[1] = GEAR_RATIO
        eq_chain.data = chain_data
        eq_chain.solref = [0.005, 1.0]
        eq_chain.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

        add_weld_equality(
            spec,
            name="bike_t1_park",
            body1="t1_bike_rack",
            body2="bike_frame",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=(0.0, 0.0, 0.0),
            relpose_quat=(1.0, 0.0, 0.0, 0.0),
            torquescale=1.0,
        )
        add_weld_equality(
            spec,
            name="bike_t2_park",
            body1="t2_bike_rack",
            body2="bike_frame",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=(0.0, 0.0, 0.0),
            relpose_quat=(1.0, 0.0, 0.0, 0.0),
            torquescale=1.0,
        )

        add_weld_equality(
            spec,
            name="saddle_mount",
            body1="bike_frame",
            body2="pelvis",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=(SEAT_X_M, 0.0, SEAT_Z_M),
            relpose_quat=pitch_quat(PELVIS_PITCH_RAD),
            torquescale=1.0,
        )

        for eq_name, s1, s2 in (
            ("left_pedal_clip", "left_foot", "left_pedal_site"),
            ("right_pedal_clip", "right_foot", "right_pedal_site"),
            ("left_hand_grip", "left_palm", "left_grip_site"),
            ("right_hand_grip", "right_palm", "right_grip_site"),
        ):
            eq = spec.add_equality()
            eq.name = eq_name
            eq.type = mujoco.mjtEq.mjEQ_CONNECT
            eq.objtype = mujoco.mjtObj.mjOBJ_SITE
            eq.name1 = s1
            eq.name2 = s2
            eq.solref = [0.012, 1.0]
            eq.solimp = [0.9, 0.98, 0.002, 0.5, 2.0]

        # ------------------------------------------------------------------
        # 7. Tracking Cameras Following G1 Across All 3 Triathlon Legs
        # ------------------------------------------------------------------
        pelvis = spec.body("pelvis")
        assert pelvis is not None
        _add_track_camera(
            pelvis,
            "broadcast",
            pos=(2.8, -4.6, 1.65),
            target=(0.25, 0.0, 0.0),
            fovy=46.0,
        )
        _add_track_camera(
            pelvis,
            "side",
            pos=(0.35, -5.0, 0.70),
            target=(0.25, 0.0, -0.05),
            fovy=45.0,
        )
        _add_track_camera(
            pelvis,
            "top",
            pos=(-0.5, 0.0, 10.5),
            target=(0.6, 0.0, 0.0),
            fovy=52.0,
        )
        add_lookat_camera(
            spec,
            "overview",
            pos=(28.0, -32.0, 14.0),
            target=(28.0, 0.0, 1.0),
            fovy=50.0,
        )

        return spec

    def _set_eq(self, data: mujoco.MjData, name: str, active: bool) -> None:
        eid = self._eq_ids.get(name, -1)
        if eid >= 0:
            data.eq_active[eid] = 1 if active else 0

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        mujoco.mj_resetData(model, data)

        # Cache MuJoCo IDs
        self._torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._lelbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_elbow_link")
        self._relbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_link")
        self._lwrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self._rwrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self._lankle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self._rankle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self._lpalm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self._rpalm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self._head_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "head_top")
        self._lfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self._frame_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bike_frame")
        self._bike_free_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bike_freejoint")
        self._crank_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "crank_joint")
        self._steer_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "steer_joint")
        self._rwheel_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rear_wheel_joint")
        self._fwheel_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "front_wheel_joint")

        g1_ids = []
        for bid in range(1, model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname not in _NON_G1_BODIES:
                g1_ids.append(bid)
        self._g1_body_ids = np.asarray(g1_ids, dtype=np.int32)

        self._eq_ids = {}
        for eq_name in ("chain_drive", "bike_t1_park", "bike_t2_park", *_RIDER_BIKE_EQ_NAMES):
            self._eq_ids[eq_name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)

        # Deterministic per-seed environmental disturbances (wind, pool current, transitions)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=1.8,
            max_cross=1.0,
            max_gust=0.4,
        )
        self.aero_bike.wind = self.wind
        self.aero_torso.wind = self.wind

        rng = np.random.default_rng(seed + 5309)
        if seed == self.META.nominal_seed:
            self.current_vec = np.zeros(3, dtype=np.float64)
            swim_dy = 0.0
            swim_dyaw = 0.0
            swim_jnoise = 0.0
            self._bike_init_y = 0.0
            self._bike_init_yaw = 0.0
            self._bike_init_roll = 0.0
            self._bike_init_crank = 0.0
            self._run_init_y = 0.0
            self._run_init_yaw = 0.0
            self._run_joint_noise = 0.0
        else:
            wx = float(rng.uniform(-0.08, 0.08))
            wy = float(rng.uniform(-0.025, 0.025))
            self.current_vec = np.array([wx, wy, 0.0], dtype=np.float64)
            swim_dy = float(rng.uniform(-0.06, 0.06))
            swim_dyaw = float(rng.uniform(-0.025, 0.025))
            swim_jnoise = 0.008
            self._bike_init_y = float(rng.uniform(-0.06, 0.06))
            self._bike_init_yaw = float(rng.uniform(-0.022, 0.022))
            self._bike_init_roll = float(rng.uniform(-0.025, 0.025))
            self._bike_init_crank = float(rng.uniform(-0.30, 0.30))
            self._run_init_y = float(rng.uniform(-0.04, 0.04))
            self._run_init_yaw = float(rng.uniform(-0.03, 0.03))
            self._run_joint_noise = 0.006

        self.hydro = HydrodynamicsHook(
            water_z=WATER_Z_M,
            water_x_range=(-0.5, 12.2),
            water_y_range=(-2.5, 2.5),
            water_density=10.0,
            buoyancy_ratio=1.04,
            linear_damping=0.06,
            angular_damping=0.80,
            current_vec=(
                float(self.current_vec[0]),
                float(self.current_vec[1]),
                float(self.current_vec[2]),
            ),
        )

        # Initialize G1 prone in water at x = 0.8 m, z = 1.35 m
        reset_g1_pose(model, data, xy=(SWIM_START_X_M, swim_dy), z=SWIM_START_Z_M, yaw=0.0)
        data.qpos[3:7] = prone_quat_with_yaw(swim_dyaw)

        q_init = np.zeros(G1_NU, dtype=np.float64)
        for jname, val in (
            ("left_shoulder_roll_joint", 0.55),
            ("right_shoulder_roll_joint", -0.55),
            ("left_elbow_joint", 1.40),
            ("right_elbow_joint", 1.40),
        ):
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
            if aid >= 0:
                q_init[aid] = val
        if swim_jnoise > 0.0:
            q_init = q_init + rng.normal(0.0, swim_jnoise, size=G1_NU)
        low = model.actuator_ctrlrange[:G1_NU, 0]
        high = model.actuator_ctrlrange[:G1_NU, 1]
        q_init = np.clip(q_init, low, high)

        data.qpos[7 : 7 + G1_NU] = q_init
        data.ctrl[:G1_NU] = q_init

        # Park the articulated 3D bicycle upright on the T1 rack at x = 13.0 m
        badr = int(model.jnt_qposadr[self._bike_free_jnt])
        data.qpos[badr : badr + 3] = [BIKE_START_X_M, 0.0, 0.0]
        data.qpos[badr + 3 : badr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[int(model.jnt_qposadr[self._crank_jnt])] = 0.0
        data.qpos[int(model.jnt_qposadr[self._rwheel_jnt])] = 0.0
        data.qpos[int(model.jnt_qposadr[self._steer_jnt])] = 0.0
        data.qpos[int(model.jnt_qposadr[self._fwheel_jnt])] = 0.0
        data.qvel[:] = 0.0

        # Active equalities during Leg 1 (SWIM)
        self._set_eq(data, "chain_drive", True)
        self._set_eq(data, "bike_t1_park", True)
        self._set_eq(data, "bike_t2_park", False)
        for eq_name in _RIDER_BIKE_EQ_NAMES:
            self._set_eq(data, eq_name, False)

        # Reset telemetry
        mujoco.mj_forward(model, data)
        self._start_reach_x = self._swim_reach_x(data)
        self.stage = STAGE_SWIM
        self.t1_time = None
        self.t2_time = None
        self.finish_time = None
        self.swim_split_s = None
        self.bike_split_s = None
        self.run_split_s = None
        self.first_foul_time = None

        self.max_x_m = SWIM_START_X_M
        self.max_abs_y_m = abs(swim_dy)
        self.min_swim_z_m = SWIM_START_Z_M
        self.max_bike_speed_mps = 0.0
        self.max_bike_roll_deg = 0.0
        self.max_run_speed_mps = 0.0

        self._prev_x = SWIM_START_X_M
        self._prev_t = 0.0

    def _submersion(self, pos_z: float) -> float:
        depth = WATER_Z_M - pos_z
        if depth <= -0.06:
            return 0.0
        return float(np.clip((depth + 0.06) / 0.12, 0.0, 1.0))

    def _swim_reach_x(self, data: mujoco.MjData) -> float:
        xs = [float(data.xpos[self._torso_id][0])]
        for sid in (self._lpalm_sid, self._rpalm_sid, self._head_sid):
            if sid >= 0:
                xs.append(float(data.site_xpos[sid][0]))
        return max(xs)

    def _transition_to_bike(self, model: mujoco.MjModel, data: mujoco.MjData, t1_time: float) -> None:
        """Lawful T1 transition: mount waiting articulated 3D bicycle at x = 13.0 m."""
        self.t1_time = float(t1_time)
        self.swim_split_s = float(t1_time)
        self.stage = STAGE_BIKE

        # Release T1 parking weld
        self._set_eq(data, "bike_t1_park", False)
        self._set_eq(data, "bike_t2_park", False)

        # Compose bike_frame orientation: yaw then roll
        q_yaw = yaw_to_quat(self._bike_init_yaw)
        q_roll = np.array(
            [math.cos(0.5 * self._bike_init_roll), math.sin(0.5 * self._bike_init_roll), 0.0, 0.0],
            dtype=np.float64,
        )
        q_frame = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_frame, q_yaw, q_roll)

        badr = int(model.jnt_qposadr[self._bike_free_jnt])
        data.qpos[badr : badr + 3] = [BIKE_START_X_M, self._bike_init_y, 0.0]
        data.qpos[badr + 3 : badr + 7] = q_frame

        init_crank = self._bike_init_crank
        data.qpos[int(model.jnt_qposadr[self._crank_jnt])] = init_crank
        data.qpos[int(model.jnt_qposadr[self._rwheel_jnt])] = GEAR_RATIO * init_crank
        data.qpos[int(model.jnt_qposadr[self._steer_jnt])] = 0.0
        data.qpos[int(model.jnt_qposadr[self._fwheel_jnt])] = 0.0

        # Place G1 pelvis cleanly onto saddle matching saddle_mount weld
        rot_frame = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot_frame, q_frame)
        rot_m = rot_frame.reshape(3, 3)
        seat_world = np.array([BIKE_START_X_M, self._bike_init_y, 0.0]) + rot_m @ np.array(
            [SEAT_X_M, 0.0, SEAT_Z_M]
        )
        q_pitch = np.array(pitch_quat(PELVIS_PITCH_RAD), dtype=np.float64)
        q_pelvis = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_pelvis, q_frame, q_pitch)
        data.qpos[0:3] = seat_world
        data.qpos[3:7] = q_pelvis

        # Set G1 joints cleanly onto pedals and handlebars via analytical IK
        q = get_g1_stand_ctrl(model)
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(G1_NU)]
        n2i = {n: i for i, n in enumerate(names)}
        wp0 = 0.10
        lh, lk, la = leg_ik_for_pedal(init_crank, True)
        rh, rk, ra = leg_ik_for_pedal(init_crank, False)
        lsh, lsr, lel = arm_ik_for_grip(0.0, wp0, True)
        rsh, rsr, rel = arm_ik_for_grip(0.0, wp0, False)
        for jname, jval in (
            ("left_hip_pitch_joint", lh),
            ("left_knee_joint", lk),
            ("left_ankle_pitch_joint", la),
            ("right_hip_pitch_joint", rh),
            ("right_knee_joint", rk),
            ("right_ankle_pitch_joint", ra),
            ("waist_pitch_joint", wp0),
            ("left_shoulder_pitch_joint", lsh),
            ("left_shoulder_roll_joint", lsr),
            ("left_elbow_joint", lel),
            ("right_shoulder_pitch_joint", rsh),
            ("right_shoulder_roll_joint", rsr),
            ("right_elbow_joint", rel),
        ):
            q[n2i[jname]] = jval
        q = np.clip(q, model.actuator_ctrlrange[:G1_NU, 0], model.actuator_ctrlrange[:G1_NU, 1])
        data.qpos[7 : 7 + G1_NU] = q
        data.qvel[:] = 0.0
        data.ctrl[:G1_NU] = q

        # Activate lawful rider-to-bike couplings
        for eq_name in _RIDER_BIKE_EQ_NAMES:
            self._set_eq(data, eq_name, True)

        self.max_x_m = max(self.max_x_m, BIKE_START_X_M)
        self._prev_x = BIKE_START_X_M
        self._prev_t = float(data.time)
        mujoco.mj_forward(model, data)

    def _transition_to_run(self, model: mujoco.MjModel, data: mujoco.MjData, t2_time: float) -> None:
        """Lawful T2 transition: rack bicycle at T2 corral and dismount upright at x = 44.0 m."""
        self.t2_time = float(t2_time)
        assert self.t1_time is not None
        self.bike_split_s = max(1e-4, float(t2_time - self.t1_time))
        self.stage = STAGE_RUN

        # Release rider-to-bike couplings
        for eq_name in _RIDER_BIKE_EQ_NAMES:
            self._set_eq(data, eq_name, False)

        # Rack bicycle neatly in the T2 corral off the center running lane
        badr = int(model.jnt_qposadr[self._bike_free_jnt])
        data.qpos[badr : badr + 3] = [BIKE_END_X_M, T2_RACK_Y_M, 0.0]
        data.qpos[badr + 3 : badr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[int(model.jnt_qposadr[self._crank_jnt])] = 0.0
        data.qpos[int(model.jnt_qposadr[self._rwheel_jnt])] = 0.0
        data.qpos[int(model.jnt_qposadr[self._steer_jnt])] = 0.0
        data.qpos[int(model.jnt_qposadr[self._fwheel_jnt])] = 0.0
        self._set_eq(data, "bike_t2_park", True)

        # Place G1 cleanly upright on the synthetic running track at x = 44.0 m
        data.qpos[0:3] = [RUN_START_X_M, self._run_init_y, 0.793]
        data.qpos[3:7] = yaw_to_quat(self._run_init_yaw)
        q_stand = get_g1_stand_ctrl(model)
        if self._run_joint_noise > 0.0:
            rng = np.random.default_rng(self.seed + 5407)
            q_stand = q_stand + rng.normal(0.0, self._run_joint_noise, size=G1_NU)
        q_stand = np.clip(q_stand, model.actuator_ctrlrange[:G1_NU, 0], model.actuator_ctrlrange[:G1_NU, 1])
        data.qpos[7 : 7 + G1_NU] = q_stand
        data.qvel[:] = 0.0
        data.ctrl[:G1_NU] = q_stand

        self.max_x_m = max(self.max_x_m, RUN_START_X_M)
        self._prev_x = RUN_START_X_M
        self._prev_t = float(data.time)
        mujoco.mj_forward(model, data)

    def _apply_swim_hydrodynamics(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.hydro.apply(model, data)

        # Blade-element paddle drag, oscillating-fin kick thrust & hydrostatic righting
        r_torso = data.xmat[self._torso_id].reshape(3, 3)
        heading = r_torso[:, 2].copy()
        chest = r_torso[:, 0].copy()
        subm_torso = self._submersion(float(data.xipos[self._torso_id][2]))

        if subm_torso > 0.0:
            down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            desired_chest = down - float(np.dot(down, heading)) * heading
            dn = float(np.linalg.norm(desired_chest))
            if dn > 0.2:
                desired_chest /= dn
                data.xfrc_applied[self._torso_id, 3:6] += (
                    8.0 * subm_torso * np.cross(chest, desired_chest)
                )
            h_horiz = np.array([heading[0], heading[1], 0.0], dtype=np.float64)
            hh = float(np.linalg.norm(h_horiz))
            if hh > 0.45:
                h_horiz /= hh
                data.xfrc_applied[self._torso_id, 3:6] += (
                    1.5 * subm_torso * np.cross(heading, h_horiz)
                )
            for bid, k_ang in ((self._torso_id, 4.5), (self._pelvis_id, 3.0)):
                subm = self._submersion(float(data.xipos[bid][2]))
                data.xfrc_applied[bid, 3:6] += -k_ang * subm * data.cvel[bid, 0:3]

        for sample_bid, apply_bid in (
            (self._lwrist_id, self._lelbow_id),
            (self._rwrist_id, self._relbow_id),
        ):
            subm = self._submersion(float(data.xipos[sample_bid][2]))
            if subm <= 0.0:
                continue
            v_rel = data.cvel[sample_bid, 3:6] - self.current_vec
            spd = float(np.linalg.norm(v_rel))
            if spd > 1e-4:
                f_pad = -75.0 * subm * spd * v_rel
                fn = float(np.linalg.norm(f_pad))
                if fn > 120.0:
                    f_pad = f_pad * (120.0 / fn)
                data.xfrc_applied[apply_bid, 0:3] += f_pad

        v_pel = data.cvel[self._pelvis_id, 3:6]
        w_pel = data.cvel[self._pelvis_id, 0:3]
        p_pel = data.xipos[self._pelvis_id]
        for sample_bid in (self._lankle_id, self._rankle_id):
            pos = data.xipos[sample_bid]
            subm = self._submersion(float(pos[2]))
            if subm <= 0.0:
                continue
            v_rigid = v_pel + np.cross(w_pel, pos - p_pel)
            v_kick = data.cvel[sample_bid, 3:6] - v_rigid
            v_perp = v_kick - float(np.dot(v_kick, heading)) * heading
            v_perp_sq = float(np.dot(v_perp, v_perp))
            thrust = min(110.0, 115.0 * subm * v_perp_sq)
            data.xfrc_applied[self._pelvis_id, 0:3] += thrust * heading

    def pre_substep(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        action: np.ndarray,
    ) -> None:
        if self.stage == STAGE_SWIM:
            self._apply_swim_hydrodynamics(model, data)
        elif self.stage == STAGE_BIKE:
            self.aero_bike.apply(model, data, active=True)
            self.aero_torso.apply(model, data, active=True)

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        cur_t = float(data.time)

        if self.stage == STAGE_SWIM:
            pelvis_y = float(data.xpos[self._pelvis_id][1])
            torso_y = float(data.xpos[self._torso_id][1])
            abs_y = max(abs(pelvis_y), abs(torso_y))
            self.max_abs_y_m = max(self.max_abs_y_m, abs_y)

            reach_x = self._swim_reach_x(data)
            self.max_x_m = max(self.max_x_m, reach_x)

            cur_min_z = float(np.min(data.xpos[self._g1_body_ids, 2]))
            self.min_swim_z_m = min(self.min_swim_z_m, cur_min_z)

            if self.finish_time is None and not self.has_foul():
                if abs_y > CORRIDOR_HALF_WIDTH_M:
                    self.record_foul(
                        "CORRIDOR_FOUL",
                        f"Exited swim corridor (|y|={abs_y:.2f}m > {CORRIDOR_HALF_WIDTH_M:.2f}m)",
                    )
                if cur_min_z < BOTTOM_FOUL_Z_M:
                    self.record_foul(
                        "BOTTOM_WALK_FOUL",
                        f"Touched pool floor during swim (min_z={cur_min_z:.2f}m < {BOTTOM_FOUL_Z_M:.2f}m)",
                    )
                if self.has_foul() and self.first_foul_time is None:
                    self.first_foul_time = cur_t
                elif reach_x >= SWIM_END_X_M:
                    dx = reach_x - self._prev_x
                    frac = float(np.clip((SWIM_END_X_M - self._prev_x) / max(dx, 1e-9), 0.0, 1.0))
                    exact_t = self._prev_t + frac * (cur_t - self._prev_t)
                    self._transition_to_bike(model, data, exact_t)
                    return

            self._prev_x = reach_x
            self._prev_t = cur_t

        elif self.stage == STAGE_BIKE:
            pos = data.xpos[self._frame_bid]
            mat = data.xmat[self._frame_bid].reshape(3, 3)
            roll, _pitch, _yaw = _extract_bike_rpy(mat)
            torso_z = float(data.xpos[self._torso_id][2])

            vx = float(data.cvel[self._frame_bid, 3])
            vy = float(data.cvel[self._frame_bid, 4])
            speed = math.hypot(vx, vy)
            self.max_bike_speed_mps = max(self.max_bike_speed_mps, speed)
            self.max_bike_roll_deg = max(self.max_bike_roll_deg, abs(math.degrees(roll)))

            abs_y = abs(float(pos[1]))
            self.max_abs_y_m = max(self.max_abs_y_m, abs_y)
            cur_x = float(pos[0])
            self.max_x_m = max(self.max_x_m, cur_x)

            if self.finish_time is None and not self.has_foul():
                if abs_y > CORRIDOR_HALF_WIDTH_M:
                    self.record_foul(
                        "CORRIDOR_FOUL",
                        f"Exited bike corridor (|y|={abs_y:.2f}m > {CORRIDOR_HALF_WIDTH_M:.2f}m)",
                    )
                if abs(roll) > BIKE_CRASH_ROLL_LIMIT_RAD or torso_z < BIKE_CRASH_TORSO_Z_MIN_M:
                    self.record_foul(
                        "BIKE_CRASH_FOUL",
                        f"Bike crashed (roll={math.degrees(roll):.1f} deg, torso_z={torso_z:.2f}m)",
                    )
                if self.has_foul() and self.first_foul_time is None:
                    self.first_foul_time = cur_t
                elif cur_x >= BIKE_END_X_M:
                    dx = cur_x - self._prev_x
                    frac = float(np.clip((BIKE_END_X_M - self._prev_x) / max(dx, 1e-9), 0.0, 1.0))
                    exact_t = self._prev_t + frac * (cur_t - self._prev_t)
                    self._transition_to_run(model, data, exact_t)
                    return

            self._prev_x = cur_x
            self._prev_t = cur_t

        else:  # STAGE_RUN
            pelvis_pos = data.xpos[self._pelvis_id]
            torso_pos = data.xpos[self._torso_id]
            abs_y = max(abs(float(pelvis_pos[1])), abs(float(torso_pos[1])))
            for sid in (self._lfoot_sid, self._rfoot_sid):
                if sid >= 0:
                    abs_y = max(abs_y, abs(float(data.site_xpos[sid][1])))
            self.max_abs_y_m = max(self.max_abs_y_m, abs_y)

            cur_x = float(torso_pos[0])
            self.max_x_m = max(self.max_x_m, cur_x)
            self.max_run_speed_mps = max(self.max_run_speed_mps, float(data.qvel[0]))

            if self.finish_time is None and not self.has_foul():
                if abs_y > CORRIDOR_HALF_WIDTH_M:
                    self.record_foul(
                        "CORRIDOR_FOUL",
                        f"Exited run corridor (|y|={abs_y:.2f}m > {CORRIDOR_HALF_WIDTH_M:.2f}m)",
                    )
                if float(torso_pos[2]) < RUN_FALL_TORSO_Z_M:
                    self.record_foul(
                        "RUN_FALL_DNF",
                        f"Fell during run leg (torso_z={float(torso_pos[2]):.3f}m < {RUN_FALL_TORSO_Z_M:.2f}m)",
                    )
                if self.has_foul() and self.first_foul_time is None:
                    self.first_foul_time = cur_t
                elif cur_x >= FINISH_X_M:
                    dx = cur_x - self._prev_x
                    frac = float(np.clip((FINISH_X_M - self._prev_x) / max(dx, 1e-9), 0.0, 1.0))
                    exact_t = self._prev_t + frac * (cur_t - self._prev_t)
                    self.finish_time = float(exact_t)
                    assert self.t2_time is not None
                    self.run_split_s = max(1e-4, float(exact_t - self.t2_time))

            self._prev_x = cur_x
            self._prev_t = cur_t

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        t = float(data.time)

        stage_onehot = np.zeros(3, dtype=np.float64)
        stage_onehot[self.stage] = 1.0

        # Bike kinematic state
        bike_pos = data.xpos[self._frame_bid].copy()
        bike_mat = data.xmat[self._frame_bid].reshape(3, 3)
        roll, pitch, yaw = _extract_bike_rpy(bike_mat)
        bike_linvel = data.cvel[self._frame_bid, 3:6].copy()
        bike_angvel = data.cvel[self._frame_bid, 0:3].copy()
        bike_speed = math.hypot(float(bike_linvel[0]), float(bike_linvel[1]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        roll_rate = cy * float(bike_angvel[0]) + sy * float(bike_angvel[1])

        crank_q = float(data.qpos[int(model.jnt_qposadr[self._crank_jnt])])
        crank_qd = float(data.qvel[int(model.jnt_dofadr[self._crank_jnt])])
        steer_q = float(data.qpos[int(model.jnt_qposadr[self._steer_jnt])])
        steer_qd = float(data.qvel[int(model.jnt_dofadr[self._steer_jnt])])

        if self.stage == STAGE_SWIM:
            reach_x = self._swim_reach_x(data)
            dist_next = max(0.0, SWIM_END_X_M - reach_x)
            stage_prog = float(np.clip((reach_x - SWIM_START_X_M) / SWIM_DIST_M, 0.0, 1.0))
            total_prog = float(np.clip((reach_x - SWIM_START_X_M) / TOTAL_COURSE_DIST_M, 0.0, 1.0))
            stage_elapsed = t
        elif self.stage == STAGE_BIKE:
            bx = float(bike_pos[0])
            dist_next = max(0.0, BIKE_END_X_M - bx)
            stage_prog = float(np.clip((bx - BIKE_START_X_M) / BIKE_DIST_M, 0.0, 1.0))
            total_prog = float(
                np.clip((SWIM_DIST_M + max(0.0, bx - BIKE_START_X_M)) / TOTAL_COURSE_DIST_M, 0.0, 1.0)
            )
            stage_elapsed = max(0.0, t - (self.t1_time or 0.0))
        else:
            rx = float(data.xpos[self._torso_id][0])
            dist_next = max(0.0, FINISH_X_M - rx)
            stage_prog = float(np.clip((rx - RUN_START_X_M) / RUN_DIST_M, 0.0, 1.0))
            total_prog = float(
                np.clip(
                    (SWIM_DIST_M + BIKE_DIST_M + max(0.0, rx - RUN_START_X_M)) / TOTAL_COURSE_DIST_M,
                    0.0,
                    1.0,
                )
            )
            stage_elapsed = max(0.0, t - (self.t2_time or 0.0))

        obs["stage"] = stage_onehot
        obs["stage_progress"] = np.array([stage_prog], dtype=np.float64)
        obs["total_progress"] = np.array([total_prog], dtype=np.float64)
        obs["bike_state"] = np.array([roll, yaw, bike_speed], dtype=np.float64)
        obs["wind"] = self.wind.sample(t)
        obs["dist_to_next_transition"] = np.array([dist_next], dtype=np.float64)

        # Additional legal stage/vehicle sensors
        obs["stage_time"] = np.array([stage_elapsed], dtype=np.float64)
        obs["corridor_half_width"] = np.array([CORRIDOR_HALF_WIDTH_M], dtype=np.float64)
        obs["water_surface_z"] = np.array([WATER_Z_M], dtype=np.float64)
        obs["pool_current"] = self.current_vec.copy()
        obs["bike_pos"] = bike_pos
        obs["bike_linvel"] = bike_linvel
        obs["bike_rpy"] = np.array([roll, pitch, yaw], dtype=np.float64)
        obs["bike_roll_rate"] = np.array([roll_rate], dtype=np.float64)
        obs["crank_angle"] = np.array([crank_q], dtype=np.float64)
        obs["crank_vel"] = np.array([crank_qd], dtype=np.float64)
        obs["steer_angle"] = np.array([steer_q], dtype=np.float64)
        obs["steer_vel"] = np.array([steer_qd], dtype=np.float64)
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.finish_time is not None and (float(data.time) - self.finish_time) >= POST_FINISH_GLIDE_S:
            return True
        return (
            self.first_foul_time is not None
            and (float(data.time) - self.first_foul_time) >= FOUL_TERMINATE_DELAY_S
        )

    def get_hud_lines(self) -> list[str]:
        sname = _STAGE_NAMES.get(self.stage, "UNKNOWN")
        s_str = f"{self.swim_split_s:.2f}s" if self.swim_split_s is not None else "--"
        b_str = f"{self.bike_split_s:.2f}s" if self.bike_split_s is not None else "--"
        r_str = f"{self.run_split_s:.2f}s" if self.run_split_s is not None else "--"
        if self.finish_time is not None:
            return [
                f"FINISH: {self.finish_time:.2f}s | S={s_str} B={b_str} R={r_str}",
            ]
        return [
            f"Stage: {sname:4s} | x={self.max_x_m:5.2f}/{FINISH_X_M:.0f}m | S={s_str} B={b_str}",
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        stage_name = _STAGE_NAMES.get(self.stage, "UNKNOWN")
        if self.finish_time is None and not self.has_foul():
            self.record_foul(
                "RUN_FALL_DNF",
                (
                    f"Did not complete triathlon within {self.META.max_episode_seconds:.1f}s "
                    f"(stage={stage_name}, max_x={self.max_x_m:.2f}m)"
                ),
            )

        valid = (not self.has_foul()) and (self.finish_time is not None)
        raw_score = (
            round(float(self.finish_time), 4)
            if (valid and self.finish_time is not None)
            else float("inf")
        )
        disqualifying_fouls = {"CORRIDOR_FOUL", "BOTTOM_WALK_FOUL"}
        has_dq_foul = any(f.code in disqualifying_fouls for f in self.fouls)
        start_rx = getattr(self, "_start_reach_x", SWIM_START_X_M + 0.6)
        passive_drift = (
            max(0.0, float(self.current_vec[0])) * float(data.time)
            if self.stage == STAGE_SWIM
            else 0.0
        )
        prog_dist = float(self.max_x_m - start_rx) - passive_drift
        if valid:
            partial_progress = 1.0
        elif not has_dq_foul and prog_dist >= 0.8:
            partial_progress = min(0.99, prog_dist / max(FINISH_X_M - start_rx, 1e-6))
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
                "finish_time_s": round(self.finish_time, 4) if self.finish_time is not None else None,
                "t1_time_s": round(self.t1_time, 4) if self.t1_time is not None else None,
                "t2_time_s": round(self.t2_time, 4) if self.t2_time is not None else None,
                "swim_split_s": round(self.swim_split_s, 4) if self.swim_split_s is not None else None,
                "bike_split_s": round(self.bike_split_s, 4) if self.bike_split_s is not None else None,
                "run_split_s": round(self.run_split_s, 4) if self.run_split_s is not None else None,
                "stage_reached": stage_name,
                "max_x_m": round(self.max_x_m, 3),
                "max_abs_y_m": round(self.max_abs_y_m, 3),
                "min_swim_z_m": round(self.min_swim_z_m, 3),
                "max_bike_speed_mps": round(self.max_bike_speed_mps, 3),
                "max_bike_roll_deg": round(self.max_bike_roll_deg, 2),
                "max_run_speed_mps": round(self.max_run_speed_mps, 3),
                "pool_current": [round(float(v), 4) for v in self.current_vec],
                "wind_base": [round(float(v), 3) for v in self.wind.base_vec],
            },
        )


EVENT_CLS = TriathlonEvent
