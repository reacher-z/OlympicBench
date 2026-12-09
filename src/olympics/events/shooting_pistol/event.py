"""Olympic 10m Air Pistol Shooting event (ISSF one-handed precision shooting)."""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import add_weld_equality
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

# Arena & ISSF 10m Air Pistol physical constants
TARGET_X = 10.0  # Official 10m shooting distance (m)
TARGET_Z_NOMINAL = 1.10  # Eye/shoulder-level bullseye height for Unitree G1 (m)
FIRING_LINE_X = 0.35  # Foot-over-line foul threshold (m)
FALL_TORSO_Z = 0.38  # Torso fall foul threshold (m)
TWO_HAND_MIN_DIST = 0.145  # Minimum one-handed separation from left palm to right wrist/pistol (m)

# ISSF-proportioned scoring rings (G1-adapted angular scale at 10 m)
# Inward-gauged decimal rings: 10.9 at dead center down to 1.0 at 10 * RING_WIDTH_M, 0.0 outside.
RING_WIDTH_M = 0.025  # 25 mm per ring -> outer ring radius 0.25 m, bullseye (7-10) radius 0.10 m
TARGET_BOARD_HALF = 0.32  # 0.64 m x 0.64 m target card

# Multi-shot ballistics & micro-recoil parameters
MAX_SHOTS = 5
MAX_POSSIBLE_SCORE = 54.5  # 5 x 10.9 pts
SHOT_COOLDOWN_S = 0.40  # Minimum inter-shot interval (s)
MUZZLE_VELOCITY_MPS = 160.0  # Realistic .177 cal 10m match air pistol muzzle speed (m/s)
RECOIL_DURATION_S = 0.020  # Recoil force/torque pulse width (s)
RECOIL_FORCE_N = 16.0  # Backward recoil force during pulse (N)
RECOIL_FLIP_TORQUE_NM = 2.2  # Upward muzzle-flip torque during pulse (N*m)
POST_FINAL_SHOT_SETTLE_S = 0.50  # Follow-through window after 5th shot (s)
TRACER_VISIBLE_S = 0.16  # Visual pellet tracer display duration (s)

# Pistol rigid-body properties & grip weld relative to right_wrist_yaw_link
PISTOL_MASS_KG = 0.72
PISTOL_WELD_POS = (0.082, 0.0, 0.0)
PISTOL_WELD_QUAT = (1.0, 0.0, 0.0, 0.0)
MUZZLE_LOCAL_POS = (0.355, 0.0, 0.052)

_HIDDEN_MOCAP_POS = np.array([10.5, 0.0, -2.0], dtype=np.float64)


def compute_issf_decimal_score(radial_error_m: float, ring_width_m: float = RING_WIDTH_M) -> float:
    """Compute ISSF 0.1-point decimal score from radial distance to bullseye center.

    - 10.9 at dead center (`r = 0`)
    - 10.0 at outer edge of 10-ring (`r < ring_width_m`)
    - Decrements by 0.1 per `0.1 * ring_width_m` down to `1.0` at `10 * ring_width_m`
    - `0.0` outside the 1-ring (`r >= 10 * ring_width_m`)
    """
    if not math.isfinite(radial_error_m) or radial_error_m < 0.0:
        return 0.0
    max_radius = 10.0 * ring_width_m
    if radial_error_m >= max_radius:
        return 0.0
    tenths_lost = min(99, math.floor(10.0 * radial_error_m / ring_width_m))
    return round(10.9 - 0.1 * tenths_lost, 1)


def _quat_from_z_to_dir(direction: np.ndarray) -> np.ndarray:
    """Return unit MuJoCo quaternion [w, x, y, z] rotating +Z onto `direction`."""
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = direction / norm
    dot = float(u[2])
    if dot < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    q = np.array([1.0 + dot, -u[1], u[0], 0.0], dtype=np.float64)
    return q / float(np.linalg.norm(q))


def _target_center_for_seed(seed: int, nominal_seed: int) -> np.ndarray:
    """Deterministic per-seed target center `(TARGET_X, y_target, z_target)`."""
    if seed == nominal_seed:
        return np.array([TARGET_X, 0.0, TARGET_Z_NOMINAL], dtype=np.float64)
    rng = np.random.default_rng(seed + 4242)
    y_off = float(rng.uniform(-0.18, 0.18))
    z_off = float(rng.uniform(-0.12, 0.12))
    return np.array([TARGET_X, y_off, TARGET_Z_NOMINAL + z_off], dtype=np.float64)


class ShootingPistolEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="shooting_pistol",
        name="10m Air Pistol Shooting",
        category="precision",
        unit="pts",
        higher_is_better=True,
        max_episode_seconds=10.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=5,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=22.0,
        silver_threshold=36.0,
        gold_threshold=46.0,
        world_record_anchor=53.8,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Olympic 10m Air Pistol Shooting in strict "
            "ISSF one-handed stance: 5-shot series with true 3D muzzle ballistics, gravity drop, "
            "micro-recoil impulse, decimal ring scoring (max 54.5 pts), and range foul rules."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.target_center = np.array([TARGET_X, 0.0, TARGET_Z_NOMINAL], dtype=np.float64)
        self._trigger_cmd: float = 0.0
        self.shots_fired: int = 0
        self.last_shot_time: float = -1e9
        self.shot_scores: list[float] = []
        self.shot_impacts_yz: list[tuple[float, float] | None] = []
        self.shot_radial_errors_m: list[float | None] = []
        self.shot_times: list[float] = []
        self._last_shot_offset_yz = np.zeros(2, dtype=np.float64)
        self._recoil_end_time: float = -1.0
        self._recoil_force_world = np.zeros(3, dtype=np.float64)
        self._recoil_torque_world = np.zeros(3, dtype=np.float64)
        self._tracer_end_time: float = -1.0

        # Cached MuJoCo IDs populated in on_reset
        self._pistol_bid: int = -1
        self._muzzle_sid: int = -1
        self._torso_bid: int = -1
        self._rwrist_bid: int = -1
        self._lwrist_bid: int = -1
        self._lpalm_sid: int = -1
        self._rpalm_sid: int = -1
        self._lfoot_sid: int = -1
        self._rfoot_sid: int = -1
        self._marker_mocap_ids: list[int] = []
        self._tracer_mocap_id: int = -1

    def configure_extra_actions(self) -> tuple[np.ndarray, np.ndarray]:
        # Extra channel [43]: trigger command (>0.5 fires a shot when cooldown ready)
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        target_center = _target_center_for_seed(seed, self.META.nominal_seed)
        ty, tz = float(target_center[1]), float(target_center[2])

        # Indoor Olympic shooting hall floor
        floor = spec.worldbody.add_geom()
        floor.name = "range_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [20.0, 10.0, 0.1]
        floor.rgba = [0.22, 0.25, 0.30, 1.0]
        floor.friction = [0.95, 0.01, 0.001]

        # Shooting station mat behind the firing line
        mat = spec.worldbody.add_geom()
        mat.name = "shooting_mat"
        mat.type = mujoco.mjtGeom.mjGEOM_BOX
        mat.size = [0.55, 0.65, 0.002]
        mat.pos = [-0.20, 0.0, 0.002]
        mat.rgba = [0.36, 0.42, 0.50, 1.0]
        mat.contype = 0
        mat.conaffinity = 0

        # Crimson firing line at x = FIRING_LINE_X (0.35 m)
        fline = spec.worldbody.add_geom()
        fline.name = "firing_line"
        fline.type = mujoco.mjtGeom.mjGEOM_BOX
        fline.size = [0.020, 1.15, 0.003]
        fline.pos = [FIRING_LINE_X, 0.0, 0.003]
        fline.rgba = [0.92, 0.18, 0.16, 1.0]
        fline.contype = 0
        fline.conaffinity = 0

        # Range lane floor carpet & distance ticks (2m .. 10m)
        lane = spec.worldbody.add_geom()
        lane.name = "range_lane"
        lane.type = mujoco.mjtGeom.mjGEOM_BOX
        lane.size = [5.1, 0.90, 0.0015]
        lane.pos = [5.45, 0.0, 0.0015]
        lane.rgba = [0.16, 0.20, 0.27, 1.0]
        lane.contype = 0
        lane.conaffinity = 0

        for dist in (2.0, 4.0, 6.0, 8.0, 10.0):
            tick = spec.worldbody.add_geom()
            tick.name = f"range_mark_{int(dist)}m"
            tick.type = mujoco.mjtGeom.mjGEOM_BOX
            tick.size = [0.015, 0.85, 0.0025]
            tick.pos = [dist, 0.0, 0.0025]
            tick.rgba = [0.85, 0.88, 0.94, 0.65]
            tick.contype = 0
            tick.conaffinity = 0

        # Olympic blue back-wall lane partition on +Y side (keeps -Y open for cameras)
        back_wall = spec.worldbody.add_geom()
        back_wall.name = "range_back_wall"
        back_wall.type = mujoco.mjtGeom.mjGEOM_BOX
        back_wall.size = [6.2, 0.04, 1.15]
        back_wall.pos = [4.8, 1.45, 1.15]
        back_wall.rgba = [0.14, 0.30, 0.56, 1.0]
        back_wall.contype = 0
        back_wall.conaffinity = 0

        # Ballistic pellet trap backstop wall behind the target
        trap = spec.worldbody.add_geom()
        trap.name = "pellet_trap_wall"
        trap.type = mujoco.mjtGeom.mjGEOM_BOX
        trap.size = [0.06, 1.35, 1.15]
        trap.pos = [TARGET_X + 0.35, 0.0, 1.15]
        trap.rgba = [0.12, 0.14, 0.18, 1.0]
        trap.contype = 0
        trap.conaffinity = 0

        # Target stand pedestal
        stand_post = spec.worldbody.add_geom()
        stand_post.name = "target_stand_post"
        stand_post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        stand_post.size = [0.032, tz * 0.5, 0.0]
        stand_post.pos = [TARGET_X + 0.04, ty, tz * 0.5]
        stand_post.rgba = [0.28, 0.30, 0.34, 1.0]
        stand_post.contype = 0
        stand_post.conaffinity = 0

        stand_base = spec.worldbody.add_geom()
        stand_base.name = "target_stand_base"
        stand_base.type = mujoco.mjtGeom.mjGEOM_BOX
        stand_base.size = [0.18, 0.24, 0.025]
        stand_base.pos = [TARGET_X + 0.04, ty, 0.025]
        stand_base.rgba = [0.22, 0.24, 0.28, 1.0]
        stand_base.contype = 0
        stand_base.conaffinity = 0

        # ISSF cream square target card (front face at x = TARGET_X)
        card = spec.worldbody.add_geom()
        card.name = "target_card"
        card.type = mujoco.mjtGeom.mjGEOM_BOX
        card.size = [0.012, TARGET_BOARD_HALF, TARGET_BOARD_HALF]
        card.pos = [TARGET_X + 0.012, ty, tz]
        card.rgba = [0.95, 0.93, 0.85, 1.0]
        card.contype = 0
        card.conaffinity = 0

        # Concentric ISSF scoring rings (alternating cream/hairline outer rings 1-6,
        # iconic black aiming bullseye covering rings 7-10, crisp white inner dividers)
        ring_quat = [math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0]  # Cylinder +Z -> -X
        ring_specs: list[tuple[str, float, list[float]]] = [
            ("target_ring_1_border", 10.0 * RING_WIDTH_M, [0.22, 0.22, 0.24, 1.0]),
            ("target_ring_1_fill", 9.85 * RING_WIDTH_M, [0.95, 0.93, 0.85, 1.0]),
            ("target_ring_3_border", 8.0 * RING_WIDTH_M, [0.28, 0.28, 0.30, 1.0]),
            ("target_ring_3_fill", 7.86 * RING_WIDTH_M, [0.95, 0.93, 0.85, 1.0]),
            ("target_ring_5_border", 6.0 * RING_WIDTH_M, [0.28, 0.28, 0.30, 1.0]),
            ("target_ring_5_fill", 5.86 * RING_WIDTH_M, [0.95, 0.93, 0.85, 1.0]),
            # Black bullseye: rings 7, 8, 9, 10
            ("target_bullseye_7", 4.0 * RING_WIDTH_M, [0.09, 0.09, 0.11, 1.0]),
            ("target_ring_8_line", 3.05 * RING_WIDTH_M, [0.85, 0.85, 0.85, 1.0]),
            ("target_ring_8_fill", 2.94 * RING_WIDTH_M, [0.09, 0.09, 0.11, 1.0]),
            ("target_ring_9_line", 2.05 * RING_WIDTH_M, [0.88, 0.88, 0.88, 1.0]),
            ("target_ring_9_fill", 1.94 * RING_WIDTH_M, [0.09, 0.09, 0.11, 1.0]),
            ("target_ring_10_line", 1.05 * RING_WIDTH_M, [0.95, 0.85, 0.30, 1.0]),
            ("target_ring_10_fill", 0.93 * RING_WIDTH_M, [0.09, 0.09, 0.11, 1.0]),
            ("target_inner_ten", 0.35 * RING_WIDTH_M, [0.98, 0.86, 0.25, 1.0]),
        ]
        for idx, (rname, radius, rgba) in enumerate(ring_specs):
            disc = spec.worldbody.add_geom()
            disc.name = rname
            disc.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            disc.size = [radius, 0.0005, 0.0]
            disc.pos = [TARGET_X - 0.0008 * (idx + 1), ty, tz]
            disc.quat = ring_quat
            disc.rgba = rgba
            disc.contype = 0
            disc.conaffinity = 0

        # 3D Olympic 10m Air Pistol body (freejoint + rigid weld to right_wrist_yaw_link)
        pistol = spec.worldbody.add_body()
        pistol.name = "air_pistol"
        pistol.pos = [0.10, -0.22, 0.72]
        fj = pistol.add_freejoint()
        fj.name = "pistol_freejoint"

        # Grip (walnut ergonomic handle)
        grip_geom = pistol.add_geom()
        grip_geom.name = "pistol_grip"
        grip_geom.type = mujoco.mjtGeom.mjGEOM_BOX
        grip_geom.size = [0.024, 0.019, 0.056]
        grip_geom.pos = [-0.010, 0.0, -0.022]
        grip_geom.quat = [math.cos(0.14), 0.0, math.sin(0.14), 0.0]
        grip_geom.mass = PISTOL_MASS_KG * 0.35
        grip_geom.rgba = [0.48, 0.28, 0.14, 1.0]
        grip_geom.contype = 0
        grip_geom.conaffinity = 0

        # Receiver frame (matte black alloy)
        frame_geom = pistol.add_geom()
        frame_geom.name = "pistol_frame"
        frame_geom.type = mujoco.mjtGeom.mjGEOM_BOX
        frame_geom.size = [0.088, 0.015, 0.020]
        frame_geom.pos = [0.062, 0.0, 0.042]
        frame_geom.mass = PISTOL_MASS_KG * 0.30
        frame_geom.rgba = [0.14, 0.16, 0.20, 1.0]
        frame_geom.contype = 0
        frame_geom.conaffinity = 0

        # Compressed-air cylinder under barrel (anodized Olympic blue)
        cyl_quat = [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]  # Cylinder +Z -> +X
        air_cyl = pistol.add_geom()
        air_cyl.name = "pistol_air_cylinder"
        air_cyl.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        air_cyl.size = [0.013, 0.095, 0.0]
        air_cyl.pos = [0.175, 0.0, 0.020]
        air_cyl.quat = cyl_quat
        air_cyl.mass = PISTOL_MASS_KG * 0.18
        air_cyl.rgba = [0.12, 0.48, 0.88, 1.0]
        air_cyl.contype = 0
        air_cyl.conaffinity = 0

        # Competition barrel along +X
        barrel = pistol.add_geom()
        barrel.name = "pistol_barrel"
        barrel.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        barrel.size = [0.0085, 0.135, 0.0]
        barrel.pos = [0.205, 0.0, 0.052]
        barrel.quat = cyl_quat
        barrel.mass = PISTOL_MASS_KG * 0.15
        barrel.rgba = [0.10, 0.11, 0.13, 1.0]
        barrel.contype = 0
        barrel.conaffinity = 0

        # Silver muzzle compensator & match front sight
        comp = pistol.add_geom()
        comp.name = "pistol_compensator"
        comp.type = mujoco.mjtGeom.mjGEOM_BOX
        comp.size = [0.016, 0.011, 0.013]
        comp.pos = [0.340, 0.0, 0.052]
        comp.mass = PISTOL_MASS_KG * 0.02
        comp.rgba = [0.80, 0.82, 0.86, 1.0]
        comp.contype = 0
        comp.conaffinity = 0

        fsight = pistol.add_geom()
        fsight.name = "pistol_front_sight"
        fsight.type = mujoco.mjtGeom.mjGEOM_BOX
        fsight.size = [0.006, 0.003, 0.010]
        fsight.pos = [0.332, 0.0, 0.070]
        fsight.mass = 0.002
        fsight.rgba = [0.96, 0.32, 0.10, 1.0]
        fsight.contype = 0
        fsight.conaffinity = 0

        rsight = pistol.add_geom()
        rsight.name = "pistol_rear_sight"
        rsight.type = mujoco.mjtGeom.mjGEOM_BOX
        rsight.size = [0.008, 0.014, 0.008]
        rsight.pos = [-0.015, 0.0, 0.068]
        rsight.mass = 0.002
        rsight.rgba = [0.10, 0.10, 0.12, 1.0]
        rsight.contype = 0
        rsight.conaffinity = 0

        # Muzzle site: world position and +X barrel axis for exact 3D ballistics
        muzzle = pistol.add_site()
        muzzle.name = "pistol_muzzle"
        muzzle.pos = list(MUZZLE_LOCAL_POS)
        muzzle.size = [0.007, 0.007, 0.007]
        muzzle.rgba = [1.0, 0.85, 0.15, 0.75]

        # Permanent one-handed grip weld linking right wrist to air pistol
        add_weld_equality(
            spec,
            name="pistol_grip_weld",
            body1="right_wrist_yaw_link",
            body2="air_pistol",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=PISTOL_WELD_POS,
            relpose_quat=PISTOL_WELD_QUAT,
            torquescale=1.0,
        )

        # Visual-only mocap impact markers on the target face (5 shots)
        for i in range(MAX_SHOTS):
            mbody = spec.worldbody.add_body()
            mbody.name = f"shot_marker_{i}"
            mbody.mocap = True
            mbody.pos = _HIDDEN_MOCAP_POS.tolist()
            mgeom = mbody.add_geom()
            mgeom.name = f"shot_marker_geom_{i}"
            mgeom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            mgeom.size = [0.012, 0.004, 0.0]
            mgeom.quat = ring_quat
            mgeom.rgba = [1.0, 0.22, 0.12, 0.95]
            mgeom.contype = 0
            mgeom.conaffinity = 0

        # Visual-only mocap ballistic pellet tracer beam (shown briefly after each shot)
        tracer = spec.worldbody.add_body()
        tracer.name = "pellet_tracer"
        tracer.mocap = True
        tracer.pos = _HIDDEN_MOCAP_POS.tolist()
        tgeom = tracer.add_geom()
        tgeom.name = "pellet_tracer_geom"
        tgeom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        tgeom.size = [0.0045, 4.6, 0.0]
        tgeom.rgba = [1.0, 0.86, 0.20, 0.75]
        tgeom.contype = 0
        tgeom.conaffinity = 0

        # 3 broadcast/analysis cameras
        add_lookat_camera(
            spec,
            "broadcast",
            pos=(-1.35, -1.65, 1.48),
            target=(3.8, ty * 0.5, 1.05),
            fovy=42.0,
        )
        add_lookat_camera(
            spec,
            "side",
            pos=(4.9, -9.4, 1.45),
            target=(4.9, 0.0, 0.95),
            fovy=44.0,
        )
        add_lookat_camera(
            spec,
            "top",
            pos=(4.8, 0.0, 9.6),
            target=(4.8, 0.0, 0.5),
            fovy=48.0,
        )

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        self.target_center = _target_center_for_seed(seed, self.META.nominal_seed)
        rng = np.random.default_rng(seed + 1337)

        # Deterministic stance/posture jitter on non-nominal seeds so open-loop memorization fails
        if seed == self.META.nominal_seed:
            dx, dy, dyaw, j_noise = 0.0, 0.0, 0.0, 0.0
        else:
            dx = float(rng.uniform(-0.04, 0.04))
            dy = float(rng.uniform(-0.05, 0.05))
            dyaw = float(rng.uniform(-0.07, 0.07))
            j_noise = 0.015

        reset_g1_pose(
            model,
            data,
            xy=(0.0 + dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )

        # Cache MuJoCo IDs
        self._pistol_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "air_pistol")
        self._muzzle_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pistol_muzzle")
        self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._rwrist_bid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link"
        )
        self._lwrist_bid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link"
        )
        self._lpalm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self._rpalm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self._lfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

        self._marker_mocap_ids = []
        for i in range(MAX_SHOTS):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"shot_marker_{i}")
            mid = int(model.body_mocapid[bid]) if bid >= 0 else -1
            self._marker_mocap_ids.append(mid)
            if mid >= 0:
                data.mocap_pos[mid] = _HIDDEN_MOCAP_POS

        tbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pellet_tracer")
        self._tracer_mocap_id = int(model.body_mocapid[tbid]) if tbid >= 0 else -1
        if self._tracer_mocap_id >= 0:
            data.mocap_pos[self._tracer_mocap_id] = _HIDDEN_MOCAP_POS

        # Activate grip weld and snap pistol freejoint to exact weld pose (zero initial pop)
        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "pistol_grip_weld")
        if eq_id >= 0:
            data.eq_active[eq_id] = 1
        mujoco.mj_forward(model, data)

        pistol_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pistol_freejoint")
        if pistol_jnt >= 0 and self._rwrist_bid >= 0:
            qadr = int(model.jnt_qposadr[pistol_jnt])
            rw_pos = data.xpos[self._rwrist_bid]
            rw_mat = data.xmat[self._rwrist_bid].reshape(3, 3)
            data.qpos[qadr : qadr + 3] = rw_pos + rw_mat @ np.array(
                PISTOL_WELD_POS, dtype=np.float64
            )
            data.qpos[qadr + 3 : qadr + 7] = data.xquat[self._rwrist_bid].copy()

        # Reset episode shot state
        self._trigger_cmd = 0.0
        self.shots_fired = 0
        self.last_shot_time = -1e9
        self.shot_scores = []
        self.shot_impacts_yz = []
        self.shot_radial_errors_m = []
        self.shot_times = []
        self._last_shot_offset_yz = np.zeros(2, dtype=np.float64)
        self._recoil_end_time = -1.0
        self._recoil_force_world = np.zeros(3, dtype=np.float64)
        self._recoil_torque_world = np.zeros(3, dtype=np.float64)
        self._tracer_end_time = -1.0

    def apply_action(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        action: np.ndarray,
    ) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]
        self._trigger_cmd = float(action[G1_NU])

    def _fire_shot(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Compute exact 3D ballistic impact at x=10m, place visual markers, and queue recoil."""
        shot_idx = self.shots_fired
        t_now = float(data.time)
        self.shots_fired += 1
        self.last_shot_time = t_now
        self.shot_times.append(round(t_now, 4))

        p0 = data.site_xpos[self._muzzle_sid].copy()
        smat = data.site_xmat[self._muzzle_sid].reshape(3, 3)
        d_hat = smat[:, 0].copy()
        d_norm = float(np.linalg.norm(d_hat))
        if d_norm > 1e-9:
            d_hat /= d_norm
        y_axis = smat[:, 1].copy()

        # Include pistol linear velocity for realistic dynamic muzzle velocity
        v_pistol = (
            data.cvel[self._pistol_bid, 3:6].copy()
            if self._pistol_bid >= 0
            else np.zeros(3, dtype=np.float64)
        )
        v0 = MUZZLE_VELOCITY_MPS * d_hat + v_pistol
        g = abs(float(model.opt.gravity[2])) if model.opt.gravity[2] != 0.0 else 9.81

        # Ballistic flight to target plane x = TARGET_X
        score = 0.0
        impact_yz: tuple[float, float] | None = None
        radial_err: float | None = None
        tracer_end = p0 + 9.2 * d_hat

        if v0[0] > 1.0 and p0[0] < TARGET_X:
            t_flight = (TARGET_X - float(p0[0])) / float(v0[0])
            if 0.0 < t_flight < 1.5:
                y_hit = float(p0[1] + v0[1] * t_flight)
                z_hit = float(p0[2] + v0[2] * t_flight - 0.5 * g * t_flight * t_flight)
                # Ensure pellet didn't strike the floor before reaching 10m
                if z_hit > 0.0:
                    dy = y_hit - float(self.target_center[1])
                    dz = z_hit - float(self.target_center[2])
                    radial_err = float(math.hypot(dy, dz))
                    score = compute_issf_decimal_score(radial_err)
                    impact_yz = (round(y_hit, 4), round(z_hit, 4))
                    self._last_shot_offset_yz = np.array([dy, dz], dtype=np.float64)
                    tracer_end = np.array([TARGET_X, y_hit, z_hit], dtype=np.float64)

                    # Place visible shot hole marker if it struck the target card
                    if (
                        abs(dy) <= TARGET_BOARD_HALF
                        and abs(dz) <= TARGET_BOARD_HALF
                        and shot_idx < len(self._marker_mocap_ids)
                        and self._marker_mocap_ids[shot_idx] >= 0
                    ):
                        mid = self._marker_mocap_ids[shot_idx]
                        data.mocap_pos[mid] = np.array(
                            [TARGET_X - 0.015, y_hit, z_hit], dtype=np.float64
                        )
                else:
                    self._last_shot_offset_yz = np.array([0.0, -TARGET_Z_NOMINAL], dtype=np.float64)
            else:
                self._last_shot_offset_yz = np.zeros(2, dtype=np.float64)
        else:
            self._last_shot_offset_yz = np.zeros(2, dtype=np.float64)

        self.shot_scores.append(score)
        self.shot_impacts_yz.append(impact_yz)
        self.shot_radial_errors_m.append(round(radial_err, 4) if radial_err is not None else None)

        # Show brief visual ballistic tracer beam aligned from muzzle to target impact
        if self._tracer_mocap_id >= 0:
            ray = tracer_end - p0
            ray_norm = float(np.linalg.norm(ray))
            if ray_norm > 0.2:
                ray_hat = ray / ray_norm
                # Center the 9.2m tracer beam halfway along muzzle -> impact
                data.mocap_pos[self._tracer_mocap_id] = 0.5 * (p0 + tracer_end)
                data.mocap_quat[self._tracer_mocap_id] = _quat_from_z_to_dir(ray_hat)
                self._tracer_end_time = t_now + TRACER_VISIBLE_S

        # Queue micro-recoil impulse (backward kick + upward muzzle flip torque around -Y)
        self._recoil_end_time = t_now + RECOIL_DURATION_S
        self._recoil_force_world = -RECOIL_FORCE_N * d_hat
        self._recoil_torque_world = -RECOIL_FLIP_TORQUE_NM * y_axis

    def pre_substep(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        action: np.ndarray,
    ) -> None:
        t_now = float(data.time)
        # Fire if trigger pulled, shots remain, and cooldown has elapsed
        if (
            self._trigger_cmd > 0.5
            and self.shots_fired < MAX_SHOTS
            and (t_now - self.last_shot_time) >= SHOT_COOLDOWN_S
        ):
            self._fire_shot(model, data)

        # Apply active recoil impulse to air pistol (transferred through weld to right wrist)
        if t_now <= self._recoil_end_time and self._pistol_bid >= 0:
            data.xfrc_applied[self._pistol_bid, 0:3] += self._recoil_force_world
            data.xfrc_applied[self._pistol_bid, 3:6] += self._recoil_torque_world

        # Hide tracer after visibility window expires
        if (
            self._tracer_mocap_id >= 0
            and self._tracer_end_time > 0.0
            and t_now > self._tracer_end_time
        ):
            data.mocap_pos[self._tracer_mocap_id] = _HIDDEN_MOCAP_POS
            self._tracer_end_time = -1.0

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        # 1. LINE_FOUL: either foot crosses firing line x > 0.35 m
        for sname, sid in (("left_foot", self._lfoot_sid), ("right_foot", self._rfoot_sid)):
            if sid >= 0:
                fpos = data.site_xpos[sid]
                if float(fpos[0]) > FIRING_LINE_X:
                    self.record_foul(
                        "LINE_FOUL",
                        f"{sname} crossed firing line at x={float(fpos[0]):.3f} m > {FIRING_LINE_X:.2f} m",
                    )

        # 2. FALL_FOUL: torso falls below 0.38 m
        if self._torso_bid >= 0:
            tz = float(data.xpos[self._torso_bid][2])
            if tz < FALL_TORSO_Z:
                self.record_foul(
                    "FALL_FOUL",
                    f"Torso fell below minimum height ({tz:.3f} m < {FALL_TORSO_Z:.2f} m)",
                )

        # 3. TWO_HAND_FOUL: left palm contacts/supports pistol or right wrist (ISSF strictly 1-hand)
        if self._lpalm_sid >= 0:
            lpalm = data.site_xpos[self._lpalm_sid]
            support_dist = float("inf")
            if self._rpalm_sid >= 0:
                support_dist = min(
                    support_dist, float(np.linalg.norm(lpalm - data.site_xpos[self._rpalm_sid]))
                )
            if self._rwrist_bid >= 0:
                support_dist = min(
                    support_dist, float(np.linalg.norm(lpalm - data.xpos[self._rwrist_bid]))
                )
            if self._pistol_bid >= 0:
                support_dist = min(
                    support_dist, float(np.linalg.norm(lpalm - data.xpos[self._pistol_bid]))
                )
            if support_dist < TWO_HAND_MIN_DIST:
                self.record_foul(
                    "TWO_HAND_FOUL",
                    f"Left hand supported pistol/right wrist (separation {support_dist:.3f} m < {TWO_HAND_MIN_DIST:.3f} m)",
                )

        # Also catch direct geometric contacts between left hand/wrist and right hand/wrist
        for i in range(data.ncon):
            con = data.contact[i]
            b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[con.geom1])) or ""
            b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[con.geom2])) or ""
            left_arm = ("left_hand" in b1 or "left_wrist" in b1)
            right_arm = ("right_hand" in b2 or "right_wrist" in b2 or b2 == "air_pistol")
            left_arm_rev = ("left_hand" in b2 or "left_wrist" in b2)
            right_arm_rev = ("right_hand" in b1 or "right_wrist" in b1 or b1 == "air_pistol")
            if (left_arm and right_arm) or (left_arm_rev and right_arm_rev):
                self.record_foul(
                    "TWO_HAND_FOUL",
                    f"Two-handed contact detected between {b1} and {b2}",
                )

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        pistol_pos = data.xpos[self._pistol_bid].copy() if self._pistol_bid >= 0 else np.zeros(3)
        pistol_quat = (
            data.xquat[self._pistol_bid].copy()
            if self._pistol_bid >= 0
            else np.array([1.0, 0.0, 0.0, 0.0])
        )
        pistol_angvel = (
            data.cvel[self._pistol_bid, 0:3].copy() if self._pistol_bid >= 0 else np.zeros(3)
        )
        pistol_linvel = (
            data.cvel[self._pistol_bid, 3:6].copy() if self._pistol_bid >= 0 else np.zeros(3)
        )
        muzzle_pos = (
            data.site_xpos[self._muzzle_sid].copy() if self._muzzle_sid >= 0 else np.zeros(3)
        )
        if self._muzzle_sid >= 0:
            muzzle_dir = data.site_xmat[self._muzzle_sid].reshape(3, 3)[:, 0].copy()
            nrm = float(np.linalg.norm(muzzle_dir))
            if nrm > 1e-9:
                muzzle_dir /= nrm
        else:
            muzzle_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        cooldown_rem = max(0.0, SHOT_COOLDOWN_S - (float(data.time) - self.last_shot_time))
        total_score = float(sum(self.shot_scores))
        last_score = float(self.shot_scores[-1]) if self.shot_scores else 0.0

        obs["pistol_pos"] = pistol_pos
        obs["pistol_quat"] = pistol_quat
        obs["pistol_linvel"] = pistol_linvel
        obs["pistol_angvel"] = pistol_angvel
        obs["muzzle_pos"] = muzzle_pos
        obs["muzzle_dir"] = muzzle_dir
        obs["target_center"] = self.target_center.copy()
        obs["target_ring_width"] = np.array([RING_WIDTH_M], dtype=np.float64)
        obs["firing_line_x"] = np.array([FIRING_LINE_X], dtype=np.float64)
        obs["shots_fired"] = np.array([float(self.shots_fired)], dtype=np.float64)
        obs["shots_remaining"] = np.array([float(MAX_SHOTS - self.shots_fired)], dtype=np.float64)
        obs["cooldown_remaining"] = np.array([cooldown_rem], dtype=np.float64)
        obs["total_score"] = np.array([total_score], dtype=np.float64)
        obs["last_shot_score"] = np.array([last_score], dtype=np.float64)
        obs["last_shot_offset_yz"] = self._last_shot_offset_yz.copy()
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.shots_fired >= MAX_SHOTS and (
            float(data.time) - self.last_shot_time
        ) >= POST_FINAL_SHOT_SETTLE_S:
            return True
        return any(f.code == "FALL_FOUL" for f in self.fouls)

    def get_hud_lines(self) -> list[str]:
        total = sum(self.shot_scores)
        last = f"{self.shot_scores[-1]:.1f}" if self.shot_scores else "--"
        return [
            f"shots={self.shots_fired}/{MAX_SHOTS} | total={total:.1f}/{MAX_POSSIBLE_SCORE:.1f} pts | last={last}",
            f"target=({self.target_center[1]:+.2f}, {self.target_center[2]:.2f}) m",
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if self.shots_fired == 0:
            self.record_foul("NO_SHOTS_FOUL", "Zero shots were fired before episode ended")

        total_score = round(float(sum(self.shot_scores)), 2)
        valid = (not self.has_foul()) and (self.shots_fired > 0)

        valid_errs = [e for e in self.shot_radial_errors_m if e is not None]
        mean_err_mm = round(1000.0 * float(np.mean(valid_errs)), 2) if valid_errs else None
        metrics: dict[str, Any] = {
            "shots_fired": self.shots_fired,
            "shot_scores": list(self.shot_scores),
            "shot_times_s": list(self.shot_times),
            "shot_radial_errors_m": list(self.shot_radial_errors_m),
            "mean_radial_error_mm": mean_err_mm,
            "target_center": [round(float(x), 4) for x in self.target_center],
        }
        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=total_score if valid else 0.0,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics=metrics,
            partial_progress=0.0,
        )


EVENT_CLS = ShootingPistolEvent
