"""Winter Olympic Alpine Skiing Slalom event (Unitree G1 on carving skis, 5 red/blue gates)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import WindField, detect_non_foot_floor_contact
from olympics.core.robot_loader import (
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
    yaw_to_quat,
)

# Sloped snow piste geometry (12.5 deg downhill pitch, 44 m along-slope race course)
SLOPE_DEG = 12.5
SLOPE_RAD = math.radians(SLOPE_DEG)
COS_SLOPE = math.cos(SLOPE_RAD)
SIN_SLOPE = math.sin(SLOPE_RAD)
Z_START = 14.0
COURSE_LENGTH = 44.0  # Along-slope distance s from start (0m) to finish arch (44m)
COURSE_OUT_LIMIT = 4.0  # Lateral piste boundary |y| > 4.0 m -> COURSE_OUT_FOUL

# 5 alternating red / blue slalom gates: (along_slope_s, center_y, color_name)
SLALOM_GATES: tuple[tuple[float, float, str], ...] = (
    (8.0, 1.0, "red"),
    (16.0, -1.0, "blue"),
    (24.0, 1.0, "red"),
    (32.0, -1.0, "blue"),
    (39.5, 0.8, "red"),
)
GATE_HALF_WIDTH = 0.75  # 1.50 m corridor between inside turning pole and outside pole
FINISH_HALF_WIDTH = 3.2  # Wide finish arch inside piste boundary

# Fall detection & post-finish follow-through
FALL_TORSO_H = 0.40  # Perpendicular height above snow piste below which torso collapsed
POST_FINISH_FOLLOW_S = 0.25

# Ski & snow physics constants
SKI_BASE_Z_LOCAL = -0.056  # Bottom of ski sole capsule in ankle_roll_link frame
INITIAL_PELVIS_H_NORMAL = 0.813  # Pelvis height perpendicular to piste so skis rest flush
AIR_DENSITY_ALPINE = 1.10  # kg/m^3 (~1200 m mountain altitude)
SIDECUT_RADIUS = 3.8  # G1-scaled slalom carving ski sidecut radius (m)
GRAVITY_MAG = 9.81


def _slope_quat() -> np.ndarray:
    """Quaternion rotating +Z to piste normal (sin(theta), 0, cos(theta)) around +Y."""
    half = 0.5 * SLOPE_RAD
    return np.array([math.cos(half), 0.0, math.sin(half), 0.0], dtype=np.float64)


def slope_to_world(s: float, y: float, h_perp: float = 0.0) -> np.ndarray:
    """Convert piste coordinates (along-slope s, lateral y, normal height h_perp) to world XYZ."""
    return np.array(
        [
            s * COS_SLOPE + h_perp * SIN_SLOPE,
            y,
            Z_START - s * SIN_SLOPE + h_perp * COS_SLOPE,
        ],
        dtype=np.float64,
    )


def world_to_slope(pos: np.ndarray) -> tuple[float, float, float]:
    """Convert world XYZ position to piste coordinates (s, y, h_perp)."""
    x = float(pos[0])
    y = float(pos[1])
    dz = float(pos[2]) - Z_START
    s = x * COS_SLOPE - dz * SIN_SLOPE
    h_perp = x * SIN_SLOPE + dz * COS_SLOPE
    return s, y, h_perp


def world_vel_to_slope(vel: np.ndarray) -> tuple[float, float, float]:
    """Convert world XYZ velocity to piste components (v_s, v_y, v_n)."""
    vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
    v_s = vx * COS_SLOPE - vz * SIN_SLOPE
    v_n = vx * SIN_SLOPE + vz * COS_SLOPE
    return v_s, vy, v_n


class AlpineSkiingEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="alpine_skiing",
        name="Alpine Skiing Slalom",
        category="winter",
        unit="s",
        higher_is_better=False,
        max_episode_seconds=25.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=16.5,
        silver_threshold=12.0,
        gold_threshold=9.2,
        world_record_anchor=7.8,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Winter Olympic Alpine Skiing Slalom: descend a "
            "44 m, 12.5 deg snow piste on carving alpine skis with anisotropic ski-snow edging "
            "physics, weaving through 5 alternating red/blue slalom gates to the finish arch."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.wind: WindField = WindField()
        self._glide_scale: float = 1.0
        self._edge_scale: float = 1.0
        self._piste_normal: np.ndarray = np.array([SIN_SLOPE, 0.0, COS_SLOPE], dtype=np.float64)
        self._piste_downhill: np.ndarray = np.array([COS_SLOPE, 0.0, -SIN_SLOPE], dtype=np.float64)

        self.finished: bool = False
        self.finish_sim_time: float | None = None
        self.race_time: float | None = None
        self.gate_passed: list[bool] = [False] * len(SLALOM_GATES)
        self.gate_missed: list[bool] = [False] * len(SLALOM_GATES)

        self._pelvis_id: int = -1
        self._torso_id: int = -1
        self._lski_bid: int = -1
        self._rski_bid: int = -1
        self._lfoot_sid: int = -1
        self._rfoot_sid: int = -1
        self._lsole_sid: int = -1
        self._rsole_sid: int = -1
        self._head_sid: int = -1
        self._piste_gid: int = -1

        self._prev_pelvis_s: float = 0.0
        self._prev_pelvis_y: float = 0.0
        self._prev_lfoot_y: float = 0.0
        self._prev_rfoot_y: float = 0.0
        self._prev_torso_s: float = 0.0
        self._prev_time: float = 0.0
        self._max_s_reached: float = 0.0
        self._max_speed: float = 0.0
        self._ski_normal_force: np.ndarray = np.zeros(2, dtype=np.float64)
        self._ski_edge_angles: np.ndarray = np.zeros(2, dtype=np.float64)
        self._f6_buf: np.ndarray = np.zeros(6, dtype=np.float64)
        self._v6_buf: np.ndarray = np.zeros(6, dtype=np.float64)

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Mount carving alpine skis onto G1's left & right ankle_roll_link bodies
        self._attach_alpine_skis(spec)
        self._attach_visual_ski_poles(spec)

        sq = _slope_quat().tolist()

        # 1. Tilted snow piste plane (14 deg downhill along +x)
        piste = spec.worldbody.add_geom()
        piste.name = "snow_piste"
        piste.type = mujoco.mjtGeom.mjGEOM_PLANE
        piste.pos = [0.0, 0.0, Z_START]
        piste.quat = sq
        piste.size = [60.0, 30.0, 0.1]
        piste.rgba = [0.92, 0.95, 0.99, 1.0]
        piste.contype = 1
        piste.conaffinity = 3  # Collides with G1 bodies (bit 0) and ski blades (bit 1)
        piste.priority = 1
        piste.friction = [0.030, 0.002, 0.0001]
        piste.solref = [0.004, 1.2]
        piste.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

        # 2. Groomed snow racing corridor highlight (visual flush strip)
        corridor = spec.worldbody.add_geom()
        corridor.name = "piste_racing_corridor"
        corridor.type = mujoco.mjtGeom.mjGEOM_BOX
        corridor.pos = slope_to_world(23.0, 0.0, 0.001).tolist()
        corridor.quat = sq
        corridor.size = [27.0, COURSE_OUT_LIMIT, 0.001]
        corridor.rgba = [0.96, 0.98, 1.0, 1.0]
        corridor.contype = 0
        corridor.conaffinity = 0

        # 3. FIS blue-dyed piste boundary lines at y = ±4.0 m and orange B-net safety fencing
        for side, sign in (("left", 1.0), ("right", -1.0)):
            bline = spec.worldbody.add_geom()
            bline.name = f"piste_boundary_{side}"
            bline.type = mujoco.mjtGeom.mjGEOM_BOX
            bline.pos = slope_to_world(23.0, sign * COURSE_OUT_LIMIT, 0.0025).tolist()
            bline.quat = sq
            bline.size = [27.0, 0.06, 0.002]
            bline.rgba = [0.10, 0.42, 0.88, 0.90]
            bline.contype = 0
            bline.conaffinity = 0

            # B-net banner strip outside boundary
            net = spec.worldbody.add_geom()
            net.name = f"safety_bnet_{side}"
            net.type = mujoco.mjtGeom.mjGEOM_BOX
            net.pos = slope_to_world(23.0, sign * (COURSE_OUT_LIMIT + 0.55), 0.55).tolist()
            net.quat = sq
            net.size = [26.0, 0.02, 0.42]
            net.rgba = [0.95, 0.36, 0.08, 0.72]
            net.contype = 0
            net.conaffinity = 0

            for k in range(0, 50, 5):
                post = spec.worldbody.add_geom()
                post.name = f"fence_post_{side}_{k}"
                post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                post.pos = slope_to_world(float(k), sign * (COURSE_OUT_LIMIT + 0.55), 0.60).tolist()
                post.quat = sq
                post.size = [0.028, 0.60, 0.0]
                post.rgba = [0.18, 0.22, 0.28, 1.0]
                post.contype = 0
                post.conaffinity = 0

        # 4. Start gate line & start wand posts at s = 0.0 m
        start_bar = spec.worldbody.add_geom()
        start_bar.name = "start_line"
        start_bar.type = mujoco.mjtGeom.mjGEOM_BOX
        start_bar.pos = slope_to_world(0.0, 0.0, 0.003).tolist()
        start_bar.quat = sq
        start_bar.size = [0.05, 1.6, 0.0025]
        start_bar.rgba = [0.12, 0.35, 0.85, 1.0]
        start_bar.contype = 0
        start_bar.conaffinity = 0

        for side, sign in (("left", 1.0), ("right", -1.0)):
            spost = spec.worldbody.add_geom()
            spost.name = f"start_post_{side}"
            spost.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            spost.pos = slope_to_world(0.0, sign * 0.95, 0.65).tolist()
            spost.quat = sq
            spost.size = [0.035, 0.65, 0.0]
            spost.rgba = [0.14, 0.22, 0.36, 1.0]
            spost.contype = 0
            spost.conaffinity = 0

        # 5. Five alternating red / blue Olympic slalom gates
        for idx, (gs, gy, color) in enumerate(SLALOM_GATES):
            self._add_slalom_gate(spec, idx=idx, s_pos=gs, y_center=gy, color=color, slope_q=sq)

        # 6. Finish line & Olympic Finish Arch at s = 40.0 m
        finish_stripe = spec.worldbody.add_geom()
        finish_stripe.name = "finish_line"
        finish_stripe.type = mujoco.mjtGeom.mjGEOM_BOX
        finish_stripe.pos = slope_to_world(COURSE_LENGTH, 0.0, 0.003).tolist()
        finish_stripe.quat = sq
        finish_stripe.size = [0.12, COURSE_OUT_LIMIT, 0.0025]
        finish_stripe.rgba = [0.88, 0.12, 0.14, 1.0]
        finish_stripe.contype = 0
        finish_stripe.conaffinity = 0

        for i in range(12):
            y_sq = -3.3 + (i + 0.5) * (6.6 / 12.0)
            sq_geom = spec.worldbody.add_geom()
            sq_geom.name = f"finish_check_{i}"
            sq_geom.type = mujoco.mjtGeom.mjGEOM_BOX
            sq_geom.pos = slope_to_world(COURSE_LENGTH + 0.18, y_sq, 0.0035).tolist()
            sq_geom.quat = sq
            sq_geom.size = [0.08, 0.24, 0.0025]
            sq_geom.rgba = [0.08, 0.09, 0.12, 1.0] if i % 2 == 0 else [0.98, 0.98, 0.99, 1.0]
            sq_geom.contype = 0
            sq_geom.conaffinity = 0

        for side, sign in (("left", 1.0), ("right", -1.0)):
            pillar = spec.worldbody.add_geom()
            pillar.name = f"finish_arch_pillar_{side}"
            pillar.type = mujoco.mjtGeom.mjGEOM_BOX
            pillar.pos = slope_to_world(COURSE_LENGTH, sign * 3.65, 1.65).tolist()
            pillar.quat = sq
            pillar.size = [0.18, 0.18, 1.65]
            pillar.rgba = [0.10, 0.24, 0.58, 1.0]
            pillar.contype = 0
            pillar.conaffinity = 0

        crossbar = spec.worldbody.add_geom()
        crossbar.name = "finish_arch_banner"
        crossbar.type = mujoco.mjtGeom.mjGEOM_BOX
        crossbar.pos = slope_to_world(COURSE_LENGTH, 0.0, 3.15).tolist()
        crossbar.quat = sq
        crossbar.size = [0.20, 3.85, 0.35]
        crossbar.rgba = [0.12, 0.28, 0.68, 1.0]
        crossbar.contype = 0
        crossbar.conaffinity = 0

        # 7. Cameras: broadcast (tracking), side (tracking), top (overview of full S-curve)
        add_lookat_camera(
            spec,
            "broadcast",
            pos=(27.0, -14.5, 13.5),
            target=(20.0, 0.0, 9.0),
            fovy=46.0,
            targetbody="pelvis",
        )
        add_lookat_camera(
            spec,
            "side",
            pos=(20.0, -18.5, 11.5),
            target=(20.0, 0.0, 9.0),
            fovy=42.0,
            targetbody="pelvis",
        )
        add_lookat_camera(
            spec,
            "top",
            pos=(22.0, 0.0, 42.0),
            target=(19.5, 0.0, 9.2),
            fovy=52.0,
        )

        return spec

    @staticmethod
    def _attach_alpine_skis(spec: mujoco.MjSpec) -> None:
        """Attach carving alpine skis, upturned shovels, bindings, and sole sites to G1 boots."""
        for side, body_name, deck_rgba in (
            ("left", "left_ankle_roll_link", [0.86, 0.14, 0.16, 1.0]),
            ("right", "right_ankle_roll_link", [0.86, 0.14, 0.16, 1.0]),
        ):
            body = spec.body(body_name)
            if body is None:
                continue

            # Colliding ski sole runner (capsule along X so skis edge smoothly without box-corner digging)
            sole = body.add_geom()
            sole.name = f"{side}_ski_blade"
            sole.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            sole.size = [0.014, 0.42, 0.0]  # radius 14 mm, half-length 0.42 m (total 0.868 m)
            sole.pos = [0.05, 0.0, -0.042]  # Bottom at z = -0.056 m
            sole.quat = [math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0]
            sole.mass = 0.90
            sole.rgba = [0.14, 0.16, 0.20, 1.0]
            sole.contype = 2
            sole.conaffinity = 1  # Collides with snow_piste only, not opposite ski
            sole.friction = [0.030, 0.002, 0.0001]
            sole.solref = [0.004, 1.2]
            sole.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

            # Visual carving ski deck (sleek racing red/white profile)
            deck = body.add_geom()
            deck.name = f"{side}_ski_deck"
            deck.type = mujoco.mjtGeom.mjGEOM_BOX
            deck.size = [0.46, 0.036, 0.006]
            deck.pos = [0.05, 0.0, -0.044]
            deck.mass = 0.10
            deck.rgba = deck_rgba
            deck.contype = 0
            deck.conaffinity = 0

            # White racing accent stripe along top deck (visual)
            stripe = body.add_geom()
            stripe.name = f"{side}_ski_stripe"
            stripe.type = mujoco.mjtGeom.mjGEOM_BOX
            stripe.size = [0.38, 0.014, 0.002]
            stripe.pos = [0.05, 0.0, -0.037]
            stripe.mass = 0.0
            stripe.rgba = [0.96, 0.97, 0.99, 1.0]
            stripe.contype = 0
            stripe.conaffinity = 0

            # Upturned front shovel tip (visual)
            tip = body.add_geom()
            tip.name = f"{side}_ski_tip"
            tip.type = mujoco.mjtGeom.mjGEOM_BOX
            tip.size = [0.085, 0.034, 0.005]
            tip.pos = [0.565, 0.0, -0.029]
            # Tilt nose upward by -22 deg around +Y
            tip_ang = math.radians(-22.0)
            tip.quat = [math.cos(0.5 * tip_ang), 0.0, math.sin(0.5 * tip_ang), 0.0]
            tip.mass = 0.08
            tip.rgba = [0.12, 0.14, 0.18, 1.0]
            tip.contype = 0
            tip.conaffinity = 0

            # Binding plate connecting boot to ski (visual)
            binding = body.add_geom()
            binding.name = f"{side}_ski_binding"
            binding.type = mujoco.mjtGeom.mjGEOM_BOX
            binding.size = [0.125, 0.030, 0.008]
            binding.pos = [0.03, 0.0, -0.032]
            binding.mass = 0.12
            binding.rgba = [0.16, 0.18, 0.22, 1.0]
            binding.contype = 0
            binding.conaffinity = 0

            # Sole center site for ski height & edge telemetry
            site = body.add_site()
            site.name = f"{side}_ski_sole"
            site.pos = [0.04, 0.0, SKI_BASE_Z_LOCAL]
            site.size = [0.012, 0.012, 0.012]
            site.rgba = [0.95, 0.85, 0.15, 0.0]

    @staticmethod
    def _attach_visual_ski_poles(spec: mujoco.MjSpec) -> None:
        """Attach lightweight visual alpine racing ski poles to G1 hands."""
        for side, body_name in (
            ("left", "left_wrist_yaw_link"),
            ("right", "right_wrist_yaw_link"),
        ):
            body = spec.body(body_name)
            if body is None:
                continue
            # Pole shaft extending downward/slightly back from hand grip
            pole = body.add_geom()
            pole.name = f"{side}_hand_ski_pole"
            pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            pole.size = [0.007, 0.42, 0.0]
            pole.pos = [0.05, 0.0, -0.36]
            tilt = math.radians(-20.0)
            pole.quat = [math.cos(0.5 * tilt), 0.0, math.sin(0.5 * tilt), 0.0]
            pole.mass = 0.02
            pole.rgba = [0.15, 0.17, 0.22, 1.0]
            pole.contype = 0
            pole.conaffinity = 0

            basket = body.add_geom()
            basket.name = f"{side}_hand_pole_basket"
            basket.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            basket.size = [0.028, 0.005, 0.0]
            basket.pos = [-0.07, 0.0, -0.70]
            basket.quat = [math.cos(0.5 * tilt), 0.0, math.sin(0.5 * tilt), 0.0]
            basket.mass = 0.0
            basket.rgba = [0.95, 0.82, 0.10, 1.0]
            basket.contype = 0
            basket.conaffinity = 0

    @staticmethod
    def _add_slalom_gate(
        spec: mujoco.MjSpec,
        idx: int,
        s_pos: float,
        y_center: float,
        color: str,
        slope_q: list[float],
    ) -> None:
        """Add one pair of red or blue FIS slalom gate poles with snow dye line and flag."""
        rgba_main = (
            [0.88, 0.12, 0.14, 1.0] if color == "red" else [0.10, 0.34, 0.90, 1.0]
        )
        rgba_dye = (
            [0.88, 0.18, 0.20, 0.55] if color == "red" else [0.12, 0.38, 0.92, 0.55]
        )

        # Snow-dye line across gate corridor
        dye = spec.worldbody.add_geom()
        dye.name = f"gate_{idx}_snow_dye"
        dye.type = mujoco.mjtGeom.mjGEOM_BOX
        dye.pos = slope_to_world(s_pos, y_center, 0.0025).tolist()
        dye.quat = slope_q
        dye.size = [0.045, GATE_HALF_WIDTH, 0.002]
        dye.rgba = rgba_dye
        dye.contype = 0
        dye.conaffinity = 0

        # Inside & outside slalom poles
        y_in = y_center - math.copysign(GATE_HALF_WIDTH, y_center)
        y_out = y_center + math.copysign(GATE_HALF_WIDTH, y_center)
        for role, y_pole in (("inside", y_in), ("outside", y_out)):
            pole = spec.worldbody.add_geom()
            pole.name = f"gate_{idx}_pole_{role}"
            pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            pole.pos = slope_to_world(s_pos, y_pole, 0.90).tolist()
            pole.quat = slope_q
            pole.size = [0.022, 0.90, 0.0]
            pole.rgba = rgba_main
            pole.contype = 0
            pole.conaffinity = 0

            # White flex-collar ring at snow base
            collar = spec.worldbody.add_geom()
            collar.name = f"gate_{idx}_collar_{role}"
            collar.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            collar.pos = slope_to_world(s_pos, y_pole, 0.05).tolist()
            collar.quat = slope_q
            collar.size = [0.036, 0.05, 0.0]
            collar.rgba = [0.96, 0.96, 0.98, 1.0]
            collar.contype = 0
            collar.conaffinity = 0

        # Slalom gate flag panel on the outside pole
        flag_y = y_out + math.copysign(0.24, y_center)
        flag = spec.worldbody.add_geom()
        flag.name = f"gate_{idx}_flag"
        flag.type = mujoco.mjtGeom.mjGEOM_BOX
        flag.pos = slope_to_world(s_pos, flag_y, 1.48).tolist()
        flag.quat = slope_q
        flag.size = [0.012, 0.22, 0.20]
        flag.rgba = rgba_main
        flag.contype = 0
        flag.conaffinity = 0

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 9140)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=2.2,
            max_cross=1.6,
            max_gust=0.8,
        )

        if seed == self.META.nominal_seed:
            self._glide_scale = 1.0
            self._edge_scale = 1.0
            dy, dyaw, j_noise = 0.0, 0.0, 0.0
        else:
            self._glide_scale = float(rng.uniform(0.92, 1.10))
            self._edge_scale = float(rng.uniform(0.94, 1.06))
            dy = float(rng.uniform(-0.04, 0.04))
            dyaw = float(rng.uniform(-0.035, 0.035))
            j_noise = 0.005

        # Reset G1 joints cleanly, then place flush on the 14 deg snow piste
        reset_g1_pose(
            model,
            data,
            xy=(0.0, 0.0),
            z=0.793,
            yaw=0.0,
            joint_noise_std=j_noise,
            rng=rng,
        )

        start_world = slope_to_world(0.0, dy, INITIAL_PELVIS_H_NORMAL)
        data.qpos[0:3] = start_world
        q_pelvis = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_pelvis, _slope_quat(), yaw_to_quat(dyaw))
        data.qpos[3:7] = q_pelvis
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        self._pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._lski_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self._rski_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self._lfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self._lsole_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_ski_sole")
        self._rsole_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_ski_sole")
        self._head_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "head_top")
        self._piste_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "snow_piste")

        self.finished = False
        self.finish_sim_time = None
        self.race_time = None
        self.gate_passed = [False] * len(SLALOM_GATES)
        self.gate_missed = [False] * len(SLALOM_GATES)

        pelvis_s, pelvis_y, _ = world_to_slope(data.xpos[self._pelvis_id])
        torso_s, _, _ = world_to_slope(data.xpos[self._torso_id])
        self._prev_pelvis_s = pelvis_s
        self._prev_pelvis_y = pelvis_y
        self._prev_lfoot_y = float(data.site_xpos[self._lfoot_sid][1])
        self._prev_rfoot_y = float(data.site_xpos[self._rfoot_sid][1])
        self._prev_torso_s = torso_s
        self._prev_time = float(data.time)
        self._max_s_reached = max(0.0, pelvis_s)
        self._max_speed = 0.0
        nom_load = 0.5 * self._robot_mass_kg * GRAVITY_MAG * COS_SLOPE
        self._ski_normal_force[:] = nom_load
        self._ski_edge_angles[:] = 0.0

    def _measure_ski_normal_loads(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        """Compute per-ski normal load (N) from snow_piste contacts with smooth filtering."""
        raw_loads = np.zeros(2, dtype=np.float64)
        for c_idx in range(data.ncon):
            con = data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self._piste_gid:
                other_bid = int(model.geom_bodyid[g2])
            elif g2 == self._piste_gid:
                other_bid = int(model.geom_bodyid[g1])
            else:
                continue
            if other_bid == self._lski_bid:
                slot = 0
            elif other_bid == self._rski_bid:
                slot = 1
            else:
                continue
            mujoco.mj_contactForce(model, data, c_idx, self._f6_buf)
            raw_loads[slot] += max(0.0, float(self._f6_buf[0]))

        # Fallback geometric contact weight at t=0 before first mj_step computes efc_force
        if float(data.time) < 1e-6 and float(np.sum(raw_loads)) < 1.0:
            nom_load = 0.5 * self._robot_mass_kg * GRAVITY_MAG * COS_SLOPE
            raw_loads[:] = nom_load

        max_load = 1.8 * self._robot_mass_kg * GRAVITY_MAG
        raw_loads = np.clip(raw_loads, 0.0, max_load)
        # Fast low-pass filter (~8 ms tau) removes substep solver impulse noise while staying crisp
        self._ski_normal_force = 0.75 * self._ski_normal_force + 0.25 * raw_loads
        return self._ski_normal_force

    def pre_substep(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        action: np.ndarray,
    ) -> None:
        """Apply anisotropic ski-snow carving physics and alpine aerodynamic drag."""
        n_hat = self._piste_normal
        loads = self._measure_ski_normal_loads(model, data)
        g_norm = GRAVITY_MAG * COS_SLOPE

        for slot, (bid, sole_sid) in enumerate(
            ((self._lski_bid, self._lsole_sid), (self._rski_bid, self._rsole_sid))
        ):
            if bid < 0:
                continue

            rot = data.xmat[bid].reshape(3, 3)
            ex = rot[:, 0]  # Ski tail-to-tip axis
            ez = rot[:, 2]  # Ski top normal

            # Project ski longitudinal axis onto snow plane
            u_par = ex - float(np.dot(ex, n_hat)) * n_hat
            u_norm = float(np.linalg.norm(u_par))
            if u_norm < 1e-5:
                u_par = self._piste_downhill.copy()
            else:
                u_par = u_par / u_norm
            u_lat = np.cross(n_hat, u_par)  # 90 deg left of ski heading in snow plane

            # Ski edging roll angle phi (>0 leaning left, <0 leaning right)
            sin_phi = float(np.clip(np.dot(ez, u_lat), -0.95, 0.95))
            cos_phi = float(max(0.20, np.dot(ez, n_hat)))
            phi = math.atan2(sin_phi, cos_phi)
            self._ski_edge_angles[slot] = phi

            # Check ski sole proximity to snow surface
            _, _, h_sole = world_to_slope(data.site_xpos[sole_sid])
            contact_w = float(np.clip((0.045 - h_sole) / 0.035, 0.0, 1.0))
            normal_n = float(loads[slot]) * contact_w
            if normal_n < 1.0:
                continue

            # Exact collocated world velocity of ski body CoM (xipos[bid], application point of xfrc_applied)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, self._v6_buf, 0)
            omega = self._v6_buf[0:3]
            vel = self._v6_buf[3:6]
            v_plane = vel - float(np.dot(vel, n_hat)) * n_hat
            v_par = float(np.dot(v_plane, u_par))
            v_lat = float(np.dot(v_plane, u_lat))

            # 1. Anisotropic lateral edge resistance (opposes sideways skidding with snow shear)
            mu_lat = (0.35 + 0.65 * abs(sin_phi)) * self._edge_scale
            f_skid_mag = -normal_n * mu_lat * math.tanh(v_lat / 0.90)

            # 2. Parabolic sidecut carving centripetal force along +u_lat
            #    Scales with effective loaded mass (N / g_norm), v_par^2 / R_sc, and sin(phi)
            m_eff = normal_n / g_norm
            f_carve_raw = 2.40 * self._edge_scale * m_eff * (v_par * abs(v_par) / SIDECUT_RADIUS) * sin_phi
            # Realistic Coulomb snow-edge shear cap on combined lateral force (prevents concrete-curb tripping)
            f_lat_cap = (0.45 + 0.65 * abs(sin_phi)) * self._edge_scale * normal_n
            f_lat_mag = float(np.clip(f_skid_mag + f_carve_raw, -f_lat_cap, f_lat_cap))

            # 3. Longitudinal snow glide + edge/skid carving drag
            skid_frac = (v_lat * v_lat) / (v_lat * v_lat + 1.0)
            mu_long = (0.042 + 0.16 * (sin_phi * sin_phi) + 0.45 * skid_frac) * self._glide_scale
            f_long_mag = -normal_n * mu_long * math.tanh(v_par / 0.20)

            f_total = f_long_mag * u_par + f_lat_mag * u_lat

            # 4. Self-stabilizing carving yaw alignment (weathercock tangency + arc-rate tracking):
            #    Keeps ski heading closely tangent to its carved velocity vector (eliminating
            #    spin-out while ensuring crisp rail-like slalom carving).
            omega_n = float(np.dot(omega, n_hat))
            slip_angle = math.atan2(v_lat, max(1.0, abs(v_par)))
            omega_carve = (v_par * sin_phi / SIDECUT_RADIUS) * 1.10 * self._edge_scale
            tau_n = float(
                np.clip(
                    1.10 * normal_n * slip_angle + 0.16 * normal_n * (omega_carve - omega_n),
                    -60.0,
                    60.0,
                )
            )

            data.xfrc_applied[bid, 0:3] += f_total
            data.xfrc_applied[bid, 3:6] += tau_n * n_hat

        # 5. Aerodynamic drag on torso (depends dynamically on alpine tuck head height + WindField)
        if self._torso_id >= 0:
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_BODY, self._torso_id, self._v6_buf, 0
            )
            v_torso = self._v6_buf[3:6]
            v_rel = v_torso - self.wind.sample(float(data.time))
            speed_rel = float(np.linalg.norm(v_rel))
            if speed_rel > 1e-3:
                _, _, h_head = world_to_slope(data.site_xpos[self._head_sid])
                # Upright (~1.33 m) -> CdA = 0.95 m^2; Deep tuck (~0.88 m) -> CdA = 0.34 m^2
                upright_frac = float(np.clip((h_head - 0.86) / 0.46, 0.0, 1.0))
                cda = 0.34 + 0.61 * upright_frac
                f_aero = -0.5 * AIR_DENSITY_ALPINE * cda * speed_rel * v_rel
                data.xfrc_applied[self._torso_id, 0:3] += f_aero

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        t = float(data.time)
        pelvis_s, pelvis_y, _ = world_to_slope(data.xpos[self._pelvis_id])
        torso_s, _, torso_h = world_to_slope(data.xpos[self._torso_id])
        lfoot_y = float(data.site_xpos[self._lfoot_sid][1])
        rfoot_y = float(data.site_xpos[self._rfoot_sid][1])

        v_s, v_y, _ = world_vel_to_slope(data.qvel[0:3])
        self._max_speed = max(self._max_speed, math.hypot(v_s, v_y))
        self._max_s_reached = max(self._max_s_reached, pelvis_s)

        if not self.finished:
            # 1. COURSE_OUT_FOUL check: lateral exit outside piste boundary |y| > 4.0 m
            if (
                abs(pelvis_y) > COURSE_OUT_LIMIT
                or abs(lfoot_y) > COURSE_OUT_LIMIT
                or abs(rfoot_y) > COURSE_OUT_LIMIT
            ):
                self.record_foul(
                    "COURSE_OUT_FOUL",
                    f"Exited piste boundary (|y| > {COURSE_OUT_LIMIT:.1f}m) at s={pelvis_s:.2f}m, y={pelvis_y:.2f}m",
                )

            # 2. GATE_MISS_FOUL check: interpolate lateral y at each gate plane s = gate_s
            if pelvis_s > self._prev_pelvis_s:
                ds = pelvis_s - self._prev_pelvis_s
                for idx, (gs, gy, color) in enumerate(SLALOM_GATES):
                    if (
                        not self.gate_passed[idx]
                        and not self.gate_missed[idx]
                        and self._prev_pelvis_s < gs <= pelvis_s
                    ):
                        alpha = float(np.clip((gs - self._prev_pelvis_s) / ds, 0.0, 1.0))
                        py_cross = self._prev_pelvis_y + alpha * (pelvis_y - self._prev_pelvis_y)
                        ly_cross = self._prev_lfoot_y + alpha * (lfoot_y - self._prev_lfoot_y)
                        ry_cross = self._prev_rfoot_y + alpha * (rfoot_y - self._prev_rfoot_y)
                        y_min = gy - GATE_HALF_WIDTH
                        y_max = gy + GATE_HALF_WIDTH
                        if (
                            y_min <= py_cross <= y_max
                            and y_min <= ly_cross <= y_max
                            and y_min <= ry_cross <= y_max
                        ):
                            self.gate_passed[idx] = True
                        else:
                            self.gate_missed[idx] = True
                            self.record_foul(
                                "GATE_MISS_FOUL",
                                f"Missed/straddled {color} gate {idx + 1} (s={gs:.1f}m, "
                                f"corridor=[{y_min:.2f}, {y_max:.2f}]) with pelvis_y={py_cross:.2f}m, "
                                f"feet=({ly_cross:.2f}, {ry_cross:.2f})",
                            )

            # 3. FALL_DNF check: torso collapsed onto slope or non-foot body contacts snow
            if torso_h < FALL_TORSO_H:
                self.record_foul(
                    "FALL_DNF",
                    f"Torso collapsed onto slope (h={torso_h:.3f}m < {FALL_TORSO_H:.2f}m) at s={pelvis_s:.2f}m",
                )
            else:
                bad_body = detect_non_foot_floor_contact(model, data, "snow_piste")
                if bad_body is not None:
                    self.record_foul(
                        "FALL_DNF",
                        f"Non-foot body '{bad_body}' contacted snow piste at s={pelvis_s:.2f}m",
                    )

            # 4. Finish line crossing at s >= COURSE_LENGTH (40.0 m)
            if torso_s >= COURSE_LENGTH and not self.has_foul():
                if not all(self.gate_passed):
                    self.record_foul(
                        "GATE_MISS_FOUL",
                        f"Crossed finish without clearing all {len(SLALOM_GATES)} gates "
                        f"({sum(self.gate_passed)}/{len(SLALOM_GATES)})",
                    )
                else:
                    # Interpolate exact finish crossing time
                    ds_t = max(1e-6, torso_s - self._prev_torso_s)
                    alpha_t = float(np.clip((COURSE_LENGTH - self._prev_torso_s) / ds_t, 0.0, 1.0))
                    t_cross = self._prev_time + alpha_t * (t - self._prev_time)
                    self.finished = True
                    self.finish_sim_time = t
                    self.race_time = max(0.01, t_cross)

        self._prev_pelvis_s = pelvis_s
        self._prev_pelvis_y = pelvis_y
        self._prev_lfoot_y = lfoot_y
        self._prev_rfoot_y = rfoot_y
        self._prev_torso_s = torso_s
        self._prev_time = t

    def _upcoming_gate_index(self, s: float) -> int:
        """Return index of next unpassed gate (0..4), or 5 once all gates are behind."""
        for idx, (gs, _, _) in enumerate(SLALOM_GATES):
            if not self.gate_passed[idx] and s <= gs + 0.05:
                return idx
        return len(SLALOM_GATES)

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        pelvis_s, pelvis_y, pelvis_h = world_to_slope(data.xpos[self._pelvis_id])
        v_s, v_y, v_n = world_vel_to_slope(data.qvel[0:3])

        g_idx = self._upcoming_gate_index(pelvis_s)
        if g_idx < len(SLALOM_GATES):
            gs, gy, _ = SLALOM_GATES[g_idx]
            next_rel = np.array([gs - pelvis_s, gy - pelvis_y], dtype=np.float64)
            next_bounds = np.array([gy - GATE_HALF_WIDTH, gy + GATE_HALF_WIDTH], dtype=np.float64)
        else:
            next_rel = np.array([COURSE_LENGTH - pelvis_s, -pelvis_y], dtype=np.float64)
            next_bounds = np.array([-FINISH_HALF_WIDTH, FINISH_HALF_WIDTH], dtype=np.float64)

        if g_idx + 1 < len(SLALOM_GATES):
            g2s, g2y, _ = SLALOM_GATES[g_idx + 1]
            after_rel = np.array([g2s - pelvis_s, g2y - pelvis_y], dtype=np.float64)
        else:
            after_rel = np.array([COURSE_LENGTH - pelvis_s, -pelvis_y], dtype=np.float64)

        obs["slope_pos"] = np.array([pelvis_s, pelvis_y, pelvis_h], dtype=np.float64)
        obs["slope_vel"] = np.array([v_s, v_y, v_n], dtype=np.float64)
        obs["slope_angle"] = np.array([SLOPE_RAD], dtype=np.float64)
        obs["next_gate_idx"] = np.array([float(g_idx)], dtype=np.float64)
        obs["next_gate_rel"] = next_rel
        obs["next_gate_bounds"] = next_bounds
        obs["after_next_gate_rel"] = after_rel
        obs["gates_passed"] = np.array([float(sum(self.gate_passed))], dtype=np.float64)
        obs["finish_dist"] = np.array([max(0.0, COURSE_LENGTH - pelvis_s)], dtype=np.float64)
        obs["ski_edge_angles"] = self._ski_edge_angles.copy()
        obs["wind_vec"] = self.wind.sample(float(data.time)).astype(np.float64)
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.has_foul():
            return True
        if self.finished and self.finish_sim_time is not None:
            return (float(data.time) - self.finish_sim_time) >= POST_FINISH_FOLLOW_S
        return False

    def get_hud_lines(self) -> list[str]:
        assert self.data is not None
        s, y, _ = world_to_slope(self.data.xpos[self._pelvis_id])
        v_s, v_y, _ = world_vel_to_slope(self.data.qvel[0:3])
        spd = math.hypot(v_s, v_y)
        clock = self.race_time if self.race_time is not None else float(self.data.time)
        state = "FINISHED" if self.finished else ("FOUL" if self.has_foul() else "SLALOM")
        return [
            f"state={state} | clock={clock:5.2f}s | s={s:5.2f}/{COURSE_LENGTH:.0f}m | v={spd:4.1f}m/s",
            f"gates={sum(self.gate_passed)}/{len(SLALOM_GATES)} | y={y:+5.2f}m | edge=({math.degrees(self._ski_edge_angles[0]):+4.1f},{math.degrees(self._ski_edge_angles[1]):+4.1f})deg",
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if not self.finished and not self.has_foul():
            self.record_foul(
                "FALL_DNF",
                f"Did not cross finish line ({COURSE_LENGTH:.1f}m) within {self.META.max_episode_seconds:.1f}s",
            )

        n_passed = sum(self.gate_passed)
        valid = (not self.has_foul()) and self.finished and (self.race_time is not None)
        raw_score = round(float(self.race_time), 4) if valid and self.race_time is not None else math.inf

        disqualifying_fouls = {"GATE_MISS_FOUL", "COURSE_OUT_FOUL"}
        has_dq_foul = any(f.code in disqualifying_fouls for f in self.fouls)

        if valid:
            partial_progress = 1.0
        elif not has_dq_foul and n_passed >= 1:
            gate_frac = n_passed / float(len(SLALOM_GATES))
            dist_frac = min(1.0, max(0.0, self._max_s_reached) / COURSE_LENGTH)
            partial_progress = min(0.99, 0.5 * gate_frac + 0.5 * dist_frac)
        else:
            partial_progress = 0.0

        pelvis_s, pelvis_y, _ = world_to_slope(data.xpos[self._pelvis_id])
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
                "race_time_s": round(float(self.race_time), 4) if self.race_time is not None else None,
                "gates_passed": int(n_passed),
                "final_s_m": round(pelvis_s, 3),
                "final_y_m": round(pelvis_y, 3),
                "max_s_m": round(self._max_s_reached, 3),
                "max_speed_mps": round(self._max_speed, 3),
                "wind_base_mps": [round(float(v), 3) for v in self.wind.base_vec],
                "glide_scale": round(self._glide_scale, 3),
                "edge_scale": round(self._edge_scale, 3),
            },
        )


EVENT_CLS = AlpineSkiingEvent
