"""Olympic Track Cycling Time Trial event (60 m standing-start velodrome sprint)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import (
    ProjectileAeroHook,
    WindField,
    add_weld_equality,
    set_joint_damping,
)
from olympics.core.robot_loader import (
    G1_NU,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    get_g1_stand_ctrl,
    load_g1_spec,
    yaw_to_quat,
)
from olympics.events.cycling.kinematics import (
    BB_X_M,
    BB_Z_M,
    CRANK_LENGTH_M,
    CRASH_ROLL_LIMIT_RAD,
    CRASH_TORSO_Z_MIN_M,
    FORK_PIVOT_X_M,
    FORK_PIVOT_Z_M,
    FRONT_AXLE_X_M,
    GEAR_RATIO,
    GRIP_X_M,
    GRIP_Y_M,
    GRIP_Z_M,
    LANE_HALF_WIDTH_M,
    PEDAL_Y_OFFSET_M,
    PELVIS_PITCH_RAD,
    REAR_AXLE_X_M,
    SEAT_X_M,
    SEAT_Z_M,
    STEER_AXIS_LOCAL,
    TIRE_HALF_WIDTH_M,
    TRACK_BOUNDS_FOUL_Y_M,
    TRACK_LENGTH_M,
    WHEEL_RADIUS_M,
    arm_ik_for_grip,
    leg_ik_for_pedal,
    pitch_quat,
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
    fovy: float = 48.0,
) -> mujoco.MjsCamera:
    """Attach a world-oriented tracking camera to `body` looking from `pos` to `target`."""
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
    """Compute heading-frame (roll, pitch, yaw) from 3x3 bike_frame rotation matrix.

    Conventions:
      - yaw > 0: bike heading left (+Y)
      - roll > 0: bike leaning right (-Y)
      - pitch > 0: bike nose pitching down
    """
    yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    cy, sy = math.cos(yaw), math.sin(yaw)
    # Transform bike Z-axis (up) and X-axis (forward) into yaw-aligned horizontal frame
    up_y = -sy * float(mat[0, 2]) + cy * float(mat[1, 2])
    roll = math.atan2(-up_y, float(mat[2, 2]))
    fwd_x = cy * float(mat[0, 0]) + sy * float(mat[1, 0])
    pitch = math.atan2(-float(mat[2, 0]), max(fwd_x, 1e-9))
    return roll, pitch, yaw


class CyclingEvent(BaseOlympicEvent):
    """3D full-body Unitree G1 Olympic Track Cycling Time Trial (60 m)."""

    META = EventMeta(
        event_id="cycling",
        name="Track Cycling Time Trial",
        category="cycling",
        unit="s",
        higher_is_better=False,
        max_episode_seconds=35.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=13.0,
        silver_threshold=9.2,
        gold_threshold=7.2,
        world_record_anchor=5.2,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Olympic track cycling 60 m time trial "
            "on an articulated bicycle with fixed-gear crank-to-wheel drivetrain, "
            "tilted head-tube counter-steering, aerodynamic tuck drag, and lane/crash rules."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.wind = WindField()
        # Bike frame aerodynamic drag + crosswind side force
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
        # Rider torso aerodynamic drag: local +Z spine axis -> sin^2(alpha) drops
        # sharply as G1 pitches forward into an aerodynamic time-trial tuck!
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

        # Cached MuJoCo IDs (resolved on reset)
        self._frame_bid: int = -1
        self._torso_bid: int = -1
        self._crank_jnt: int = -1
        self._steer_jnt: int = -1
        self._rwheel_jnt: int = -1
        self._fwheel_jnt: int = -1

        # Episode telemetry
        self.finish_time: float | None = None
        self.max_speed_mps: float = 0.0
        self.max_abs_roll_deg: float = 0.0
        self.max_abs_y_m: float = 0.0
        self._torso_pitch_sum: float = 0.0
        self._torso_pitch_count: int = 0
        self._prev_x: float = 0.0
        self._prev_t: float = 0.0

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # ------------------------------------------------------------------
        # 1. Velodrome Straightway Arena (60 m track, 3.0 m lane width)
        # ------------------------------------------------------------------
        # Ground plane collides with both G1 (bit 1) and bike tires (bit 2) -> bitmask 3
        floor = spec.worldbody.add_geom()
        floor.name = "velodrome_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [100.0, 30.0, 0.1]
        floor.rgba = [0.22, 0.30, 0.42, 1.0]  # Velodrome blue infield apron
        floor.friction = [1.2, 0.005, 0.001]
        floor.contype = 3
        floor.conaffinity = 3

        # Siberian pine wooden cycling lane (x in [-4, 72], y in [-1.5, +1.5])
        deck_len = 76.0
        deck = spec.worldbody.add_geom()
        deck.name = "velodrome_wood_deck"
        deck.type = mujoco.mjtGeom.mjGEOM_BOX
        deck.size = [deck_len * 0.5, LANE_HALF_WIDTH_M, 0.002]
        deck.pos = [34.0, 0.0, 0.0015]
        deck.rgba = [0.80, 0.62, 0.38, 1.0]
        deck.contype = 0
        deck.conaffinity = 0

        # Official red/white lane boundary lines at y = ±1.50 m
        for side, sign in (("left", 1.0), ("right", -1.0)):
            line = spec.worldbody.add_geom()
            line.name = f"lane_boundary_{side}"
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [deck_len * 0.5, 0.035, 0.002]
            line.pos = [34.0, sign * LANE_HALF_WIDTH_M, 0.003]
            line.rgba = [0.92, 0.18, 0.16, 1.0]
            line.contype = 0
            line.conaffinity = 0

            # Outer low safety curb (visual only beyond foul boundary)
            rail = spec.worldbody.add_geom()
            rail.name = f"outer_curb_{side}"
            rail.type = mujoco.mjtGeom.mjGEOM_BOX
            rail.size = [deck_len * 0.5, 0.04, 0.08]
            rail.pos = [34.0, sign * 2.15, 0.08]
            rail.rgba = [0.92, 0.94, 0.96, 1.0]
            rail.contype = 0
            rail.conaffinity = 0

            # Stayer's blue line at y = ±0.75 m
            stayer = spec.worldbody.add_geom()
            stayer.name = f"stayers_line_{side}"
            stayer.type = mujoco.mjtGeom.mjGEOM_BOX
            stayer.size = [deck_len * 0.5, 0.015, 0.002]
            stayer.pos = [34.0, sign * 0.75, 0.0025]
            stayer.rgba = [0.15, 0.38, 0.78, 0.85]
            stayer.contype = 0
            stayer.conaffinity = 0

        # Center datum / pursuit line at y = 0
        center = spec.worldbody.add_geom()
        center.name = "center_pursuit_line"
        center.type = mujoco.mjtGeom.mjGEOM_BOX
        center.size = [deck_len * 0.5, 0.018, 0.002]
        center.pos = [34.0, 0.0, 0.0025]
        center.rgba = [0.12, 0.12, 0.14, 0.9]
        center.contype = 0
        center.conaffinity = 0

        # Transverse distance markings every 10 m (0m start through 60m finish)
        for xm in range(0, int(TRACK_LENGTH_M) + 1, 10):
            is_start_or_finish = xm in (0, int(TRACK_LENGTH_M))
            mark = spec.worldbody.add_geom()
            mark.name = f"track_mark_{xm}m"
            mark.type = mujoco.mjtGeom.mjGEOM_BOX
            mark.size = [0.06 if is_start_or_finish else 0.035, LANE_HALF_WIDTH_M, 0.002]
            mark.pos = [float(xm), 0.0, 0.0035]
            mark.rgba = (
                [0.98, 0.98, 0.98, 1.0]
                if xm == 0
                else ([0.98, 0.82, 0.12, 1.0] if xm == int(TRACK_LENGTH_M) else [0.95, 0.95, 0.95, 0.85])
            )
            mark.contype = 0
            mark.conaffinity = 0

            # Distance marker pylons along both sides for visual motion cues
            if 0 < xm < int(TRACK_LENGTH_M):
                for side, sign in (("l", 1.0), ("r", -1.0)):
                    post = spec.worldbody.add_geom()
                    post.name = f"marker_post_{xm}m_{side}"
                    post.type = mujoco.mjtGeom.mjGEOM_BOX
                    post.size = [0.04, 0.04, 0.25]
                    post.pos = [float(xm), sign * 1.85, 0.25]
                    post.rgba = [0.95, 0.78, 0.15, 1.0]
                    post.contype = 0
                    post.conaffinity = 0

        # Starting gate frame (visual only at x = 0)
        for side, sign in (("l", 1.0), ("r", -1.0)):
            sp = spec.worldbody.add_geom()
            sp.name = f"start_post_{side}"
            sp.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            sp.size = [0.04, 0.55, 0.0]
            sp.pos = [0.0, sign * 1.75, 0.55]
            sp.rgba = [0.85, 0.88, 0.92, 1.0]
            sp.contype = 0
            sp.conaffinity = 0

        # Olympic Finish Gate at x = 60.0 m (visual gantry + checkered banner)
        for side, sign in (("l", 1.0), ("r", -1.0)):
            fp = spec.worldbody.add_geom()
            fp.name = f"finish_post_{side}"
            fp.type = mujoco.mjtGeom.mjGEOM_BOX
            fp.size = [0.09, 0.09, 1.45]
            fp.pos = [TRACK_LENGTH_M, sign * 1.85, 1.45]
            fp.rgba = [0.12, 0.14, 0.18, 1.0]
            fp.contype = 0
            fp.conaffinity = 0

        gantry = spec.worldbody.add_geom()
        gantry.name = "finish_gantry_beam"
        gantry.type = mujoco.mjtGeom.mjGEOM_BOX
        gantry.size = [0.12, 1.98, 0.22]
        gantry.pos = [TRACK_LENGTH_M, 0.0, 2.75]
        gantry.rgba = [0.95, 0.78, 0.14, 1.0]
        gantry.contype = 0
        gantry.conaffinity = 0

        for idx in range(10):
            sq = spec.worldbody.add_geom()
            sq.name = f"finish_checker_{idx}"
            sq.type = mujoco.mjtGeom.mjGEOM_BOX
            sq.size = [0.13, 0.15, 0.08]
            sq.pos = [TRACK_LENGTH_M, -1.35 + idx * 0.30, 2.75]
            sq.rgba = [0.08, 0.08, 0.10, 1.0] if idx % 2 == 0 else [0.98, 0.98, 0.98, 1.0]
            sq.contype = 0
            sq.conaffinity = 0

        # ------------------------------------------------------------------
        # 2. Real Articulated 3D Track Bicycle (scaled to Unitree G1)
        # ------------------------------------------------------------------
        frame = spec.worldbody.add_body()
        frame.name = "bike_frame"
        frame.pos = [0.0, 0.0, 0.0]
        fj = frame.add_freejoint()
        fj.name = "bike_freejoint"

        frame_red = [0.86, 0.12, 0.15, 1.0]
        carbon_dark = [0.14, 0.15, 0.18, 1.0]
        alloy_silver = [0.78, 0.80, 0.84, 1.0]
        accent_gold = [0.96, 0.78, 0.16, 1.0]

        seat_top = (SEAT_X_M, 0.0, SEAT_Z_M - 0.10)
        head_top = (FORK_PIVOT_X_M, 0.0, FORK_PIVOT_Z_M)
        head_bot = (FORK_PIVOT_X_M + 0.05, 0.0, FORK_PIVOT_Z_M - 0.15)
        bb = (BB_X_M, 0.0, BB_Z_M)
        rear_l = (REAR_AXLE_X_M, 0.05, WHEEL_RADIUS_M)
        rear_r = (REAR_AXLE_X_M, -0.05, WHEEL_RADIUS_M)

        # Frame tubes (~5.8 kg frame mass)
        _add_tube(frame, "top_tube", seat_top, head_top, 0.018, frame_red, mass=1.05)
        _add_tube(frame, "down_tube", bb, head_bot, 0.022, frame_red, mass=1.25)
        _add_tube(frame, "seat_tube", bb, seat_top, 0.019, frame_red, mass=1.05)
        _add_tube(frame, "head_tube", head_bot, head_top, 0.023, carbon_dark, mass=0.60)
        _add_tube(frame, "chainstay_l", (BB_X_M, 0.03, BB_Z_M), rear_l, 0.012, frame_red, mass=0.42)
        _add_tube(frame, "chainstay_r", (BB_X_M, -0.03, BB_Z_M), rear_r, 0.012, frame_red, mass=0.42)
        _add_tube(frame, "seatstay_l", (SEAT_X_M, 0.02, SEAT_Z_M - 0.14), rear_l, 0.010, frame_red, mass=0.30)
        _add_tube(frame, "seatstay_r", (SEAT_X_M, -0.02, SEAT_Z_M - 0.14), rear_r, 0.010, frame_red, mass=0.30)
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

        # Rear wheel (hinge around +Y, smooth ellipsoid tire colliding on bit 2)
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

        # Rear Olympic carbon disc wheel visual + high-contrast spin stripe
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

        # Crankset + left/right pedals (hinge around +Y)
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

        # Visual pedal platforms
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

        # Front fork + pursuit handlebars (hinge around tilted 72-deg head-tube axis)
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
        _add_tube(fork, "fork_blade_l", (0.0, 0.04, 0.0), (fx, 0.05, fz), 0.013, frame_red, mass=0.35)
        _add_tube(fork, "fork_blade_r", (0.0, -0.04, 0.0), (fx, -0.05, fz), 0.013, frame_red, mass=0.35)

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

        # Front wheel (hinge around +Y, smooth ellipsoid tire + visual spokes)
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

        for side, sy in (("l", 0.023), ("r", -0.023)):
            _add_tube(
                fwheel,
                f"front_spoke_a_{side}",
                (-WHEEL_RADIUS_M * 0.72, sy, 0.0),
                (WHEEL_RADIUS_M * 0.72, sy, 0.0),
                0.007,
                alloy_silver,
                mass=0.002,
            )
            _add_tube(
                fwheel,
                f"front_spoke_b_{side}",
                (0.0, sy, -WHEEL_RADIUS_M * 0.72),
                (0.0, sy, WHEEL_RADIUS_M * 0.72),
                0.007,
                alloy_silver,
                mass=0.002,
            )

        # ------------------------------------------------------------------
        # 3. Mechanical Fixed-Gear Drivetrain & Lawful Rider Couplings
        # ------------------------------------------------------------------
        # Energy-conserving fixed-gear chain coupling: rear_wheel_joint = GEAR_RATIO * crank_joint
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

        # Pelvis seated on saddle (G1 waist_pitch/roll/yaw remain free for tuck & weight shift)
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

        # Clipless pedal spindles & handlebar hand grips (3-DoF ball-joint site connects)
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
        # 4. Tracking Broadcast, Side, and Top Cameras
        # ------------------------------------------------------------------
        _add_track_camera(
            frame,
            "broadcast",
            pos=(2.8, -3.5, 1.60),
            target=(0.15, 0.0, 0.72),
            fovy=46.0,
        )
        _add_track_camera(
            frame,
            "side",
            pos=(0.25, -3.8, 1.05),
            target=(0.10, 0.0, 0.70),
            fovy=44.0,
        )
        _add_track_camera(
            frame,
            "top",
            pos=(-0.5, 0.0, 7.2),
            target=(0.5, 0.0, 0.5),
            fovy=50.0,
        )

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        mujoco.mj_resetData(model, data)

        # Resolve IDs
        self._frame_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bike_frame")
        self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._crank_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "crank_joint")
        self._steer_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "steer_joint")
        self._rwheel_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rear_wheel_joint")
        self._fwheel_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "front_wheel_joint")

        # Deterministic seed-dependent wind & subtle starting perturbations
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=2.2,
            max_cross=1.2,
            max_gust=0.5,
        )
        self.aero_bike.wind = self.wind
        self.aero_torso.wind = self.wind

        rng = np.random.default_rng(seed + 4217)
        if seed == self.META.nominal_seed:
            init_y = 0.0
            init_yaw = 0.0
            init_roll = 0.0
            init_crank = 0.0
        else:
            init_y = float(rng.uniform(-0.08, 0.08))
            init_yaw = float(rng.uniform(-0.025, 0.025))
            init_roll = float(rng.uniform(-0.032, 0.032))
            init_crank = float(rng.uniform(-0.35, 0.35))

        # Compose bike_frame orientation: yaw then roll
        q_yaw = yaw_to_quat(init_yaw)
        q_roll = np.array([math.cos(0.5 * init_roll), math.sin(0.5 * init_roll), 0.0, 0.0])
        q_frame = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_frame, q_yaw, q_roll)

        bike_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bike_freejoint")
        badr = int(model.jnt_qposadr[bike_jnt])
        data.qpos[badr : badr + 3] = [0.0, init_y, 0.0]
        data.qpos[badr + 3 : badr + 7] = q_frame

        # Crank & synchronized rear wheel
        data.qpos[int(model.jnt_qposadr[self._crank_jnt])] = init_crank
        data.qpos[int(model.jnt_qposadr[self._rwheel_jnt])] = GEAR_RATIO * init_crank
        data.qpos[int(model.jnt_qposadr[self._steer_jnt])] = 0.0
        data.qpos[int(model.jnt_qposadr[self._fwheel_jnt])] = 0.0

        # Exact pelvis world pose matching saddle_mount weld
        rot_frame = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot_frame, q_frame)
        rot_m = rot_frame.reshape(3, 3)
        seat_world = np.array([0.0, init_y, 0.0]) + rot_m @ np.array([SEAT_X_M, 0.0, SEAT_Z_M])
        q_pitch = np.array(pitch_quat(PELVIS_PITCH_RAD), dtype=np.float64)
        q_pelvis = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_pelvis, q_frame, q_pitch)
        data.qpos[0:3] = seat_world
        data.qpos[3:7] = q_pelvis

        # Initialize G1 joints cleanly onto pedals and handlebars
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

        self.finish_time = None
        self.max_speed_mps = 0.0
        self.max_abs_roll_deg = 0.0
        self.max_abs_y_m = abs(init_y)
        self._torso_pitch_sum = 0.0
        self._torso_pitch_count = 0
        self._prev_x = 0.0
        self._prev_t = 0.0

    def pre_substep(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        action: np.ndarray,
    ) -> None:
        self.aero_bike.apply(model, data, active=True)
        self.aero_torso.apply(model, data, active=True)

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        pos = data.xpos[self._frame_bid]
        mat = data.xmat[self._frame_bid].reshape(3, 3)
        roll, _pitch, _yaw = _extract_bike_rpy(mat)
        torso_z = float(data.xpos[self._torso_bid][2])

        vx = float(data.cvel[self._frame_bid, 3])
        vy = float(data.cvel[self._frame_bid, 4])
        speed = math.hypot(vx, vy)
        self.max_speed_mps = max(self.max_speed_mps, speed)
        self.max_abs_roll_deg = max(self.max_abs_roll_deg, abs(math.degrees(roll)))
        self.max_abs_y_m = max(self.max_abs_y_m, abs(float(pos[1])))

        # Track rider torso forward pitch angle (degrees from vertical) for telemetry
        torso_mat = data.xmat[self._torso_bid].reshape(3, 3)
        torso_fwd_tilt = math.degrees(math.acos(float(np.clip(torso_mat[2, 2], -1.0, 1.0))))
        self._torso_pitch_sum += torso_fwd_tilt
        self._torso_pitch_count += 1

        # Official Rule 1: CRASH_FOUL (bike roll > ±55 deg or torso touches ground z < 0.35 m)
        if abs(roll) > CRASH_ROLL_LIMIT_RAD or torso_z < CRASH_TORSO_Z_MIN_M:
            self.record_foul(
                "CRASH_FOUL",
                f"Bike crashed (roll={math.degrees(roll):.1f} deg, torso_z={torso_z:.2f} m)",
            )

        # Official Rule 2: TRACK_BOUNDS_FOUL (|y| > 1.55 m)
        if abs(float(pos[1])) > TRACK_BOUNDS_FOUL_Y_M:
            self.record_foul(
                "TRACK_BOUNDS_FOUL",
                f"Exited track corridor at y={pos[1]:+.2f} m (limit ±{TRACK_BOUNDS_FOUL_Y_M:.2f} m)",
            )

        # Detect exact finish-line crossing (x >= 60.0 m)
        cur_x = float(pos[0])
        cur_t = float(data.time)
        if self.finish_time is None and (not self.has_foul()) and cur_x >= TRACK_LENGTH_M:
            dx = cur_x - self._prev_x
            frac = float(np.clip((TRACK_LENGTH_M - self._prev_x) / max(dx, 1e-9), 0.0, 1.0))
            self.finish_time = self._prev_t + frac * (cur_t - self._prev_t)

        self._prev_x = cur_x
        self._prev_t = cur_t

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        pos = data.xpos[self._frame_bid].copy()
        mat = data.xmat[self._frame_bid].reshape(3, 3)
        roll, pitch, yaw = _extract_bike_rpy(mat)

        bike_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bike_freejoint")
        badr = int(model.jnt_qposadr[bike_jnt])
        angvel = data.cvel[self._frame_bid, 0:3].copy()
        linvel = data.cvel[self._frame_bid, 3:6].copy()
        roll_rate = math.cos(yaw) * float(angvel[0]) + math.sin(yaw) * float(angvel[1])

        obs["bike_pos"] = pos
        obs["bike_quat"] = data.qpos[badr + 3 : badr + 7].copy()
        obs["bike_linvel"] = linvel
        obs["bike_angvel"] = angvel
        obs["bike_rpy"] = np.array([roll, pitch, yaw], dtype=np.float64)
        obs["bike_roll_rate"] = np.array([roll_rate], dtype=np.float64)
        obs["crank_angle"] = np.array(
            [data.qpos[int(model.jnt_qposadr[self._crank_jnt])]], dtype=np.float64
        )
        obs["crank_vel"] = np.array(
            [data.qvel[int(model.jnt_dofadr[self._crank_jnt])]], dtype=np.float64
        )
        obs["steer_angle"] = np.array(
            [data.qpos[int(model.jnt_qposadr[self._steer_jnt])]], dtype=np.float64
        )
        obs["steer_vel"] = np.array(
            [data.qvel[int(model.jnt_dofadr[self._steer_jnt])]], dtype=np.float64
        )
        obs["rear_wheel_vel"] = np.array(
            [data.qvel[int(model.jnt_dofadr[self._rwheel_jnt])]], dtype=np.float64
        )
        obs["front_wheel_vel"] = np.array(
            [data.qvel[int(model.jnt_dofadr[self._fwheel_jnt])]], dtype=np.float64
        )
        obs["distance_to_finish"] = np.array(
            [max(0.0, TRACK_LENGTH_M - float(pos[0]))], dtype=np.float64
        )
        obs["lane_half_width"] = np.array([LANE_HALF_WIDTH_M], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.has_foul():
            return True
        return self.finish_time is not None

    def get_hud_lines(self) -> list[str]:
        assert self.data is not None
        pos = self.data.xpos[self._frame_bid]
        vx = float(self.data.cvel[self._frame_bid, 3])
        vy = float(self.data.cvel[self._frame_bid, 4])
        spd = math.hypot(vx, vy)
        mat = self.data.xmat[self._frame_bid].reshape(3, 3)
        roll, _, _ = _extract_bike_rpy(mat)
        return [
            f"x={pos[0]:5.2f}/{TRACK_LENGTH_M:.0f}m | y={pos[1]:+4.2f}m | v={spd:5.2f} m/s",
            f"roll={math.degrees(roll):+5.1f} deg | top_v={self.max_speed_mps:5.2f} m/s",
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        # Official Rule 3: DNF if failed to finish without earlier crash/bounds foul
        if self.finish_time is None and not self.has_foul():
            self.record_foul(
                "DNF",
                f"Did not cross x={TRACK_LENGTH_M:.1f} m within {self.META.max_episode_seconds:.1f} s "
                f"(reached x={data.xpos[self._frame_bid][0]:.2f} m)",
            )

        valid = (not self.has_foul()) and (self.finish_time is not None)
        raw_score = round(float(self.finish_time), 4) if valid and self.finish_time is not None else float("inf")
        avg_tilt = (
            self._torso_pitch_sum / self._torso_pitch_count if self._torso_pitch_count > 0 else 0.0
        )
        final_x = float(data.xpos[self._frame_bid][0])
        has_bounds_foul = any(f.code == "OUT_OF_BOUNDS_FOUL" for f in self.fouls)
        if valid:
            partial_progress = 1.0
        elif not has_bounds_foul and final_x >= 1.0:
            partial_progress = min(0.99, final_x / TRACK_LENGTH_M)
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
                "finish_time_s": round(float(self.finish_time), 4) if self.finish_time is not None else None,
                "final_x_m": round(float(data.xpos[self._frame_bid][0]), 3),
                "max_speed_mps": round(self.max_speed_mps, 3),
                "max_abs_roll_deg": round(self.max_abs_roll_deg, 2),
                "max_abs_y_m": round(self.max_abs_y_m, 3),
                "avg_torso_tilt_deg": round(avg_tilt, 2),
            },
        )


EVENT_CLS = CyclingEvent
