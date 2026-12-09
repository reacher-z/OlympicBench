"""Winter Olympic Ski Jumping event for OlympicBench (Unitree G1 43-DoF full-body humanoid)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import WindField, is_g1_robot_body
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
    yaw_to_quat,
)

# ---------------------------------------------------------------------------
# Ski Jumping Hill Geometry Constants (Takeoff lip at x = 0.0, z = 0.0)
# ---------------------------------------------------------------------------
# Piecewise-smooth in-run segments: (x_start, x_end, downward_slope_deg)
INRUN_SEGMENTS: tuple[tuple[float, float, float], ...] = (
    (-20.0, -8.5, 28.0),
    (-8.5, -6.5, 23.0),
    (-6.5, -4.8, 18.0),
    (-4.8, -3.2, 14.0),
    (-3.2, 0.0, 10.0),  # Authentic FIS-style 10-deg downward takeoff table (3.2 m)
)

START_X = -18.2
INRUN_HALF_WIDTH = 2.6  # Wide collision deck so drifts remain observable; visual track is +/-0.95 m
LANDING_KNOLL_DROP_M = 0.45
LANDING_SLOPE_DEG = 28.0
LANDING_SLOPE_RAD = math.radians(LANDING_SLOPE_DEG)
LANDING_HILL_X_MAX = 42.0
OUTRUN_TRANS_X_MAX = 46.0
OUTRUN_TRANS_DEG = 12.0
OUTRUN_X_MAX = 75.0
LANDING_COLLISION_HALF_WIDTH = 4.0  # Wider than OOB limit so out-of-bounds skis stay on snow
OUT_OF_BOUNDS_Y = 2.5

# G1 + ski vertical geometry
SKI_LENGTH = 1.56
SKI_HALF_LENGTH = 0.5 * SKI_LENGTH
SKI_HALF_WIDTH = 0.048
SKI_HALF_THICK = 0.012
SKI_X_OFFSET = 0.16  # Binding mounted slightly behind center (tip +0.94 m, tail -0.62 m)
SKI_Z_LOCAL = -0.047  # Bottom of ski at -0.059 m in ankle_roll_link frame
SKI_MASS_KG = 0.85
PELVIS_ABOVE_SKI_BOTTOM = 0.818  # 0.793 stand height + 0.025 ski clearance

# Rule & judging constants
AIRBORNE_DEBOUNCE_S = 0.06
INRUN_TORSO_CLEARANCE_M = 0.34
LANDING_TORSO_CLEARANCE_M = 0.34
LANDING_STABILITY_WINDOW_S = 0.60

# Collision bitmasks:
# World terrain: contype=5 (bits 0 and 2), conaffinity=1
# G1 links:      contype=1 (bit 0),        conaffinity=1  -> collides with world & self
# Skis:          contype=2 (bit 1),        conaffinity=4  -> collides ONLY with world terrain
WORLD_CONTYPE = 5
WORLD_CONAFFINITY = 1
SKI_CONTYPE = 2
SKI_CONAFFINITY = 4

_SKI_BODY_NAMES: frozenset[str] = frozenset(
    {
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    }
)
_FOOT_OR_SKI_BODIES: frozenset[str] = frozenset(
    {
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_ankle_pitch_link",
        "right_ankle_pitch_link",
    }
)


def _build_inrun_knots() -> list[tuple[float, float, float, float, float]]:
    """Compute exact (x0, x1, z0, z1, slope_rad) for each in-run segment ending at (0, 0)."""
    knots_rev: list[tuple[float, float, float, float, float]] = []
    z_curr = 0.0
    for x0, x1, deg in reversed(INRUN_SEGMENTS):
        rad = math.radians(deg)
        dz = (x1 - x0) * math.tan(rad)
        z0 = z_curr + dz
        knots_rev.append((x0, x1, z0, z_curr, rad))
        z_curr = z0
    knots_rev.reverse()
    return knots_rev


INRUN_KNOTS = _build_inrun_knots()
LANDING_HILL_Z_END = -LANDING_KNOLL_DROP_M - LANDING_HILL_X_MAX * math.tan(LANDING_SLOPE_RAD)
OUTRUN_TRANS_Z_END = LANDING_HILL_Z_END - (OUTRUN_TRANS_X_MAX - LANDING_HILL_X_MAX) * math.tan(
    math.radians(OUTRUN_TRANS_DEG)
)


def inrun_surface_z(x: float) -> float:
    """Exact snow top-surface elevation z(x) on the in-run ramp for x <= 0."""
    if x >= 0.0:
        return 0.0
    for x0, x1, z0, z1, rad in INRUN_KNOTS:
        if x0 <= x <= x1:
            return z0 - (x - x0) * math.tan(rad)
    # Extrapolate upper ramp if x < -17.0
    x0, _, z0, _, rad = INRUN_KNOTS[0]
    return z0 - (x - x0) * math.tan(rad)


def inrun_slope_rad(x: float) -> float:
    """Downward slope angle (rad, positive) on the in-run ramp at x <= 0."""
    for x0, x1, _, _, rad in INRUN_KNOTS:
        if x0 <= x <= x1:
            return rad
    return INRUN_KNOTS[0][4] if x < INRUN_KNOTS[0][0] else INRUN_KNOTS[-1][4]


def landing_surface_z(x: float) -> float:
    """Exact snow top-surface elevation z(x) on the landing hill & outrun for x > 0."""
    if x <= 0.0:
        return -LANDING_KNOLL_DROP_M
    if x <= LANDING_HILL_X_MAX:
        return -LANDING_KNOLL_DROP_M - x * math.tan(LANDING_SLOPE_RAD)
    if x <= OUTRUN_TRANS_X_MAX:
        return LANDING_HILL_Z_END - (x - LANDING_HILL_X_MAX) * math.tan(math.radians(OUTRUN_TRANS_DEG))
    return OUTRUN_TRANS_Z_END


def landing_slope_rad(x: float) -> float:
    """Downward slope angle (rad, positive) on the landing hill & outrun for x > 0."""
    if x <= LANDING_HILL_X_MAX:
        return LANDING_SLOPE_RAD
    if x <= OUTRUN_TRANS_X_MAX:
        return math.radians(OUTRUN_TRANS_DEG)
    return 0.0


def surface_z(x: float) -> float:
    return inrun_surface_z(x) if x <= 0.0 else landing_surface_z(x)


def surface_slope_rad(x: float) -> float:
    return inrun_slope_rad(x) if x <= 0.0 else landing_slope_rad(x)


def distance_along_hill(x_td: float) -> float:
    """Distance (m) measured along the landing hill surface from takeoff lip (x=0) to x_td."""
    if x_td <= 0.0:
        return 0.0
    if x_td <= LANDING_HILL_X_MAX:
        return x_td / math.cos(LANDING_SLOPE_RAD)
    base = LANDING_HILL_X_MAX / math.cos(LANDING_SLOPE_RAD)
    if x_td <= OUTRUN_TRANS_X_MAX:
        return base + (x_td - LANDING_HILL_X_MAX) / math.cos(math.radians(OUTRUN_TRANS_DEG))
    trans_len = (OUTRUN_TRANS_X_MAX - LANDING_HILL_X_MAX) / math.cos(math.radians(OUTRUN_TRANS_DEG))
    return base + trans_len + (x_td - OUTRUN_TRANS_X_MAX)


def _pitch_to_quat(pitch_rad: float) -> np.ndarray:
    """Rotation around +Y axis (positive tilts +X downward, +Z forward)."""
    half = 0.5 * pitch_rad
    return np.array([math.cos(half), 0.0, math.sin(half), 0.0], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _add_sloped_box(
    spec: mujoco.MjSpec,
    name: str,
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    half_width: float,
    half_thick: float,
    rgba: list[float],
    friction: list[float] | None = None,
    solref: list[float] | None = None,
    solimp: list[float] | None = None,
    overlap: float = 0.0,
    visual_only: bool = False,
    y_center: float = 0.0,
    z_lift: float = 0.0,
) -> mujoco.MjsGeom:
    """Add a box geom whose top surface runs exactly from (x0, z0) to (x1, z1)."""
    dx = x1 - x0
    dz = z1 - z0
    length = math.hypot(dx, dz)
    slope = math.atan2(-dz, dx)
    nx, nz = math.sin(slope), math.cos(slope)
    top_x = 0.5 * (x0 + x1) + z_lift * nx
    top_z = 0.5 * (z0 + z1) + z_lift * nz
    cx = top_x - half_thick * nx
    cz = top_z - half_thick * nz

    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = [cx, y_center, cz]
    g.size = [0.5 * length + overlap, half_width, half_thick]
    g.quat = _pitch_to_quat(slope)
    g.rgba = rgba
    if visual_only:
        g.contype = 0
        g.conaffinity = 0
    else:
        g.contype = WORLD_CONTYPE
        g.conaffinity = WORLD_CONAFFINITY
        if friction is not None:
            g.friction = friction
        if solref is not None:
            g.solref = solref
        if solimp is not None:
            g.solimp = solimp
    return g


class SkiJumpingEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="ski_jumping",
        name="Ski Jumping",
        category="winter",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=8.5,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=8.5,
        silver_threshold=14.5,
        gold_threshold=20.5,
        world_record_anchor=26.5,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Winter Olympic Ski Jumping with 3D jumping skis, "
            "angled in-run ramp, 10-degree FIS-style takeoff table, V-style flight aerodynamics "
            "with wind, 28-degree sloped snow landing hill, and post-landing stability verification."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.wind = WindField()
        self._torso_bid: int = -1
        self._pelvis_bid: int = -1
        self._lski_bid: int = -1
        self._rski_bid: int = -1
        self._ski_body_ids: set[int] = set()
        self._foot_or_ski_ids: set[int] = set()
        self._inrun_gids: set[int] = set()
        self._landing_gids: set[int] = set()

        # Flight & judging telemetry
        self._lski_contact: bool = False
        self._rski_contact: bool = False
        self._airborne: bool = False
        self._airborne_duration: float = 0.0
        self.achieved_flight: bool = False
        self.takeoff_time: float | None = None
        self.takeoff_speed: float = 0.0
        self.takeoff_vz: float = 0.0

        self.landed: bool = False
        self.first_landing_time: float | None = None
        self.touchdown_x: float | None = None
        self.touchdown_contact_x: float | None = None
        self.jump_distance_m: float = 0.0
        self.max_height_above_slope: float = 0.0
        self.max_v_angle_deg: float = 0.0
        self.avg_flight_lift_n: float = 0.0
        self._flight_lift_sum: float = 0.0
        self._flight_aero_steps: int = 0
        self._current_v_angle_rad: float = 0.0
        self._inrun_crash_time: float | None = None

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Attach 3D Olympic jumping skis directly beneath left & right ankle_roll_links
        ski_friction = [0.020, 0.004, 0.001]
        for side in ("left", "right"):
            ankle = spec.body(f"{side}_ankle_roll_link")
            assert ankle is not None

            # Main ski collision + visual plank
            ski = ankle.add_geom()
            ski.name = f"{side}_ski_geom"
            ski.type = mujoco.mjtGeom.mjGEOM_BOX
            ski.pos = [SKI_X_OFFSET, 0.0, SKI_Z_LOCAL]
            ski.size = [SKI_HALF_LENGTH, SKI_HALF_WIDTH, SKI_HALF_THICK]
            ski.mass = SKI_MASS_KG
            ski.friction = ski_friction
            ski.solref = [0.0035, 1.2]
            ski.solimp = [0.97, 0.995, 0.0008, 0.5, 2.0]
            ski.contype = SKI_CONTYPE
            ski.conaffinity = SKI_CONAFFINITY
            ski.rgba = [0.90, 0.14, 0.16, 1.0]

            # Upturned ski tip (visual)
            tip = ankle.add_geom()
            tip.name = f"{side}_ski_tip"
            tip.type = mujoco.mjtGeom.mjGEOM_BOX
            tip.pos = [SKI_X_OFFSET + SKI_HALF_LENGTH + 0.07, 0.0, SKI_Z_LOCAL + 0.032]
            tip.size = [0.09, SKI_HALF_WIDTH * 0.92, SKI_HALF_THICK * 0.85]
            tip.quat = _pitch_to_quat(-math.radians(22.0))
            tip.mass = 0.0
            tip.contype = 0
            tip.conaffinity = 0
            tip.rgba = [0.98, 0.82, 0.15, 1.0]

            # White racing racing stripe on top of ski (visual)
            stripe = ankle.add_geom()
            stripe.name = f"{side}_ski_stripe"
            stripe.type = mujoco.mjtGeom.mjGEOM_BOX
            stripe.pos = [SKI_X_OFFSET + 0.06, 0.0, SKI_Z_LOCAL + SKI_HALF_THICK + 0.0015]
            stripe.size = [SKI_HALF_LENGTH * 0.88, SKI_HALF_WIDTH * 0.35, 0.0015]
            stripe.mass = 0.0
            stripe.contype = 0
            stripe.conaffinity = 0
            stripe.rgba = [0.97, 0.98, 1.0, 1.0]

            # Dark binding block beneath boot (visual)
            binding = ankle.add_geom()
            binding.name = f"{side}_ski_binding"
            binding.type = mujoco.mjtGeom.mjGEOM_BOX
            binding.pos = [0.03, 0.0, SKI_Z_LOCAL + SKI_HALF_THICK + 0.008]
            binding.size = [0.13, 0.036, 0.008]
            binding.mass = 0.0
            binding.contype = 0
            binding.conaffinity = 0
            binding.rgba = [0.12, 0.14, 0.18, 1.0]

        # -------------------------------------------------------------------
        # In-Run Ramp & Takeoff Table (x in [-17.0, 0.0], lip at (0, 0))
        # -------------------------------------------------------------------
        inrun_friction = [0.020, 0.004, 0.001]
        inrun_solref = [0.006, 1.25]
        inrun_solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        snow_ice_rgba = [0.89, 0.94, 0.99, 1.0]

        for idx, (x0, x1, z0, z1, _) in enumerate(INRUN_KNOTS):
            seg_name = "takeoff_table" if idx == len(INRUN_KNOTS) - 1 else f"inrun_ramp_{idx}"
            _add_sloped_box(
                spec,
                seg_name,
                x0,
                z0,
                x1,
                z1,
                half_width=INRUN_HALF_WIDTH,
                half_thick=0.18,
                rgba=[0.84, 0.91, 0.98, 1.0] if seg_name == "takeoff_table" else snow_ice_rgba,
                friction=inrun_friction,
                solref=inrun_solref,
                solimp=inrun_solimp,
                overlap=0.02 if idx < len(INRUN_KNOTS) - 1 else 0.0,
            )

            # Visual twin ice-track guide grooves at y = +/- 0.12 m
            for side_name, sy in (("left", 0.12), ("right", -0.12)):
                _add_sloped_box(
                    spec,
                    f"inrun_track_{idx}_{side_name}",
                    x0,
                    z0,
                    x1,
                    z1,
                    half_width=0.055,
                    half_thick=0.002,
                    rgba=[0.55, 0.78, 0.96, 0.90],
                    visual_only=True,
                    y_center=sy,
                    z_lift=0.0025,
                )

            # Visual Olympic blue side lane rails along in-run
            for side_name, sign in (("left", 1.0), ("right", -1.0)):
                _add_sloped_box(
                    spec,
                    f"inrun_rail_{idx}_{side_name}",
                    x0,
                    z0,
                    x1,
                    z1,
                    half_width=0.04,
                    half_thick=0.08,
                    rgba=[0.16, 0.34, 0.62, 1.0],
                    visual_only=True,
                    y_center=sign * 1.15,
                    z_lift=0.16,
                )

        # Bright red takeoff lip stripe at x = 0.0
        _add_sloped_box(
            spec,
            "takeoff_lip_line",
            -0.24,
            inrun_surface_z(-0.24),
            0.0,
            0.0,
            half_width=1.15,
            half_thick=0.003,
            rgba=[0.92, 0.12, 0.14, 1.0],
            visual_only=True,
            z_lift=0.004,
        )

        # Architectural steel support piers under the in-run tower (visual)
        for pier_x in (-19.0, -14.0, -9.0, -4.8, -0.4):
            z_top = inrun_surface_z(pier_x) - 0.36
            z_bot = -2.5 if pier_x < -1.0 else -LANDING_KNOLL_DROP_M - 0.5
            h = max(0.3, z_top - z_bot)
            for side_name, sign in (("left", 1.0), ("right", -1.0)):
                pier = spec.worldbody.add_geom()
                pier.name = f"inrun_pier_{int(abs(pier_x * 10))}_{side_name}"
                pier.type = mujoco.mjtGeom.mjGEOM_BOX
                pier.pos = [pier_x, sign * 1.05, z_bot + 0.5 * h]
                pier.size = [0.18, 0.16, 0.5 * h]
                pier.rgba = [0.32, 0.36, 0.42, 1.0]
                pier.contype = 0
                pier.conaffinity = 0

        # Starting gate arch behind the athlete at x = -19.2
        gate_z = inrun_surface_z(-19.2)
        for side_name, sign in (("left", 1.0), ("right", -1.0)):
            post = spec.worldbody.add_geom()
            post.name = f"start_gate_post_{side_name}"
            post.type = mujoco.mjtGeom.mjGEOM_BOX
            post.pos = [-19.2, sign * 1.15, gate_z + 0.75]
            post.size = [0.06, 0.06, 0.75]
            post.rgba = [0.85, 0.15, 0.15, 1.0]
            post.contype = 0
            post.conaffinity = 0
        bar = spec.worldbody.add_geom()
        bar.name = "start_gate_header"
        bar.type = mujoco.mjtGeom.mjGEOM_BOX
        bar.pos = [-19.2, 0.0, gate_z + 1.50]
        bar.size = [0.07, 1.25, 0.10]
        bar.rgba = [0.10, 0.25, 0.55, 1.0]
        bar.contype = 0
        bar.conaffinity = 0

        # -------------------------------------------------------------------
        # Sloped Snow Landing Hill (25 deg) & Outrun (x in [0.0, 75.0])
        # -------------------------------------------------------------------
        snow_friction = [0.045, 0.010, 0.002]
        snow_solref = [0.0035, 1.25]
        snow_solimp = [0.97, 0.995, 0.0008, 0.5, 2.0]
        snow_rgba = [0.95, 0.97, 1.0, 1.0]

        _add_sloped_box(
            spec,
            "landing_hill",
            0.0,
            -LANDING_KNOLL_DROP_M,
            LANDING_HILL_X_MAX,
            LANDING_HILL_Z_END,
            half_width=LANDING_COLLISION_HALF_WIDTH,
            half_thick=0.35,
            rgba=snow_rgba,
            friction=snow_friction,
            solref=snow_solref,
            solimp=snow_solimp,
            overlap=0.05,
        )

        _add_sloped_box(
            spec,
            "landing_outrun_trans",
            LANDING_HILL_X_MAX,
            LANDING_HILL_Z_END,
            OUTRUN_TRANS_X_MAX,
            OUTRUN_TRANS_Z_END,
            half_width=LANDING_COLLISION_HALF_WIDTH,
            half_thick=0.35,
            rgba=snow_rgba,
            friction=[0.08, 0.015, 0.003],
            solref=snow_solref,
            solimp=snow_solimp,
            overlap=0.05,
        )

        _add_sloped_box(
            spec,
            "landing_outrun_flat",
            OUTRUN_TRANS_X_MAX,
            OUTRUN_TRANS_Z_END,
            OUTRUN_X_MAX,
            OUTRUN_TRANS_Z_END,
            half_width=LANDING_COLLISION_HALF_WIDTH + 1.0,
            half_thick=0.35,
            rgba=[0.92, 0.95, 0.99, 1.0],
            friction=[0.14, 0.02, 0.005],
            solref=snow_solref,
            solimp=snow_solimp,
        )

        # Visual Olympic distance lines on the landing hill
        # Highlight P-point (14.5 m blue), K-point (20.5 m red), Hill Size HS (26.5 m gold)
        cos_l = math.cos(LANDING_SLOPE_RAD)
        for s_m in (5.0, 8.5, 11.5, 14.5, 17.5, 20.5, 23.5, 26.5, 30.0, 35.0):
            x_center = s_m * cos_l
            if x_center >= LANDING_HILL_X_MAX - 0.5:
                continue
            if abs(s_m - 20.5) < 1e-3:
                rgba = [0.88, 0.12, 0.14, 0.92]  # K-point red line (Gold threshold)
                half_l = 0.09
            elif abs(s_m - 26.5) < 1e-3:
                rgba = [0.95, 0.74, 0.12, 0.95]  # Hill Size gold line (WR anchor)
                half_l = 0.09
            elif abs(s_m - 14.5) < 1e-3:
                rgba = [0.12, 0.42, 0.88, 0.90]  # P-line blue (Silver threshold)
                half_l = 0.07
            else:
                rgba = [0.22, 0.52, 0.85, 0.42]
                half_l = 0.035

            x_a = max(0.05, x_center - half_l * cos_l)
            x_b = x_center + half_l * cos_l
            _add_sloped_box(
                spec,
                f"hill_marker_{int(s_m * 10)}",
                x_a,
                landing_surface_z(x_a),
                x_b,
                landing_surface_z(x_b),
                half_width=OUT_OF_BOUNDS_Y,
                half_thick=0.003,
                rgba=rgba,
                visual_only=True,
                z_lift=0.005,
            )

        # Out-of-bounds red boundary ribbons & spruce-green alpine edges at y = +/- 2.5 m
        for side_name, sign in (("left", 1.0), ("right", -1.0)):
            _add_sloped_box(
                spec,
                f"oob_line_{side_name}",
                0.0,
                -LANDING_KNOLL_DROP_M,
                LANDING_HILL_X_MAX,
                LANDING_HILL_Z_END,
                half_width=0.06,
                half_thick=0.004,
                rgba=[0.88, 0.15, 0.15, 0.90],
                visual_only=True,
                y_center=sign * OUT_OF_BOUNDS_Y,
                z_lift=0.006,
            )
            _add_sloped_box(
                spec,
                f"pine_border_{side_name}",
                0.0,
                -LANDING_KNOLL_DROP_M,
                LANDING_HILL_X_MAX,
                LANDING_HILL_Z_END,
                half_width=0.80,
                half_thick=0.05,
                rgba=[0.16, 0.36, 0.22, 1.0],
                visual_only=True,
                y_center=sign * (OUT_OF_BOUNDS_Y + 0.90),
                z_lift=0.04,
            )

        # Visual white alpine mountain backdrop plane far below hill
        valley = spec.worldbody.add_geom()
        valley.name = "alpine_valley_floor"
        valley.type = mujoco.mjtGeom.mjGEOM_PLANE
        valley.pos = [15.0, 0.0, OUTRUN_TRANS_Z_END - 1.5]
        valley.size = [90.0, 90.0, 0.1]
        valley.rgba = [0.85, 0.90, 0.96, 1.0]
        valley.contype = 0
        valley.conaffinity = 0

        # 3 Olympic Broadcast Cameras
        add_lookat_camera(
            spec,
            "broadcast",
            pos=(8.0, -16.5, 4.0),
            target=(4.0, 0.0, -1.5),
            fovy=42.0,
            targetbody="pelvis",
        )
        add_lookat_camera(
            spec,
            "side",
            pos=(4.0, -32.0, 1.5),
            target=(4.0, 0.0, -3.0),
            fovy=46.0,
        )
        add_lookat_camera(
            spec,
            "top",
            pos=(6.0, 0.0, 26.0),
            target=(6.0, 0.0, -3.5),
            fovy=54.0,
        )

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 4241)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=1.4,
            max_cross=0.45,
            max_gust=0.35,
        )

        self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._lski_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self._rski_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self._ski_body_ids = {b for b in (self._lski_bid, self._rski_bid) if b >= 0}
        self._foot_or_ski_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in _FOOT_OR_SKI_BODIES
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
        }

        self._inrun_gids = set()
        self._landing_gids = set()
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("inrun_ramp") or gname == "takeoff_table":
                self._inrun_gids.add(gid)
            elif gname.startswith("landing_"):
                self._landing_gids.add(gid)

        # Mild realistic starting-gate perturbations on non-nominal seeds
        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.15, 0.15))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.08, 0.08))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.025, 0.025))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.008

        spawn_x = START_X + dx
        slope = inrun_slope_rad(spawn_x)
        z_surf = inrun_surface_z(spawn_x)
        nx, nz = math.sin(slope), math.cos(slope)
        pelvis_x = spawn_x + PELVIS_ABOVE_SKI_BOTTOM * nx
        pelvis_z = z_surf + PELVIS_ABOVE_SKI_BOTTOM * nz

        reset_g1_pose(
            model,
            data,
            xy=(pelvis_x, dy),
            z=pelvis_z,
            yaw=0.0,
            joint_noise_std=j_noise,
            rng=rng,
        )
        # Align root pitch cleanly with the upper in-run slope + optional small yaw jitter
        data.qpos[3:7] = _quat_mul(yaw_to_quat(dyaw), _pitch_to_quat(slope))
        mujoco.mj_forward(model, data)

        self._lski_contact = True
        self._rski_contact = True
        self._airborne = False
        self._airborne_duration = 0.0
        self.achieved_flight = False
        self.takeoff_time = None
        self.takeoff_speed = 0.0
        self.takeoff_vz = 0.0

        self.landed = False
        self.first_landing_time = None
        self.touchdown_x = None
        self.touchdown_contact_x = None
        self.jump_distance_m = 0.0
        self.max_height_above_slope = 0.0
        self.max_v_angle_deg = 0.0
        self.avg_flight_lift_n = 0.0
        self._flight_lift_sum = 0.0
        self._flight_aero_steps = 0
        self._current_v_angle_rad = 0.0
        self._inrun_crash_time = None

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]

    def _compute_v_angle_rad(self, data: mujoco.MjData) -> tuple[float, np.ndarray, np.ndarray]:
        """Compute V-style opening angle (rad, >0 when tips flare outward) and ski forward axes."""
        l_fwd = data.xmat[self._lski_bid].reshape(3, 3)[:, 0]
        r_fwd = data.xmat[self._rski_bid].reshape(3, 3)[:, 0]
        l_yaw = math.atan2(float(l_fwd[1]), max(0.15, float(l_fwd[0])))
        r_yaw = math.atan2(float(r_fwd[1]), max(0.15, float(r_fwd[0])))
        return float(l_yaw - r_yaw), l_fwd, r_fwd

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        if self._torso_bid < 0 or self._lski_bid < 0 or self._rski_bid < 0:
            return

        rho = 1.225
        wind_vec = self.wind.sample(float(data.time))
        v_angle, l_fwd, r_fwd = self._compute_v_angle_rad(data)
        self._current_v_angle_rad = v_angle

        pelvis_x = float(data.qpos[0])
        in_flight = self._airborne and pelvis_x > 0.0 and not self.landed

        if not in_flight:
            # 1. Authentic anisotropic ski-edge resistance:
            #    In-run (x <= 0): milled ceramic/ice track grooves guide skis cleanly.
            #    Landing hill (x > 0): packed snow offers gentle edge bite without rail-tripping.
            k_edge = 28.0 if pelvis_x <= 0.0 else 6.0
            k_yaw = 10.0 if pelvis_x <= 0.0 else 6.0
            max_edge_f = 120.0 if pelvis_x <= 0.0 else 28.0
            for ski_bid, in_con in ((self._lski_bid, self._lski_contact), (self._rski_bid, self._rski_contact)):
                if not in_con:
                    continue
                rot_s = data.xmat[ski_bid].reshape(3, 3)
                ski_side = rot_s[:, 1]
                vel_s = data.cvel[ski_bid, 3:6]
                v_lat = float(np.dot(vel_s, ski_side))
                f_edge = -k_edge * v_lat * ski_side
                f_edge_norm = float(np.linalg.norm(f_edge))
                if f_edge_norm > max_edge_f:
                    f_edge *= max_edge_f / f_edge_norm
                omega_s = data.cvel[ski_bid, 0:3]
                ski_up = rot_s[:, 2]
                w_yaw = float(np.dot(omega_s, ski_up))
                tau_edge = np.clip(-k_yaw * w_yaw * ski_up, -25.0, 25.0)
                data.xfrc_applied[ski_bid, 0:3] += f_edge
                data.xfrc_applied[ski_bid, 3:6] += tau_edge

            # 2. In-run & post-landing aerodynamic drag: deep tuck dramatically reduces frontal drag
            vel = data.cvel[self._torso_bid, 3:6]
            v_rel = vel - wind_vec
            speed = float(np.linalg.norm(v_rel))
            if speed > 0.15:
                v_hat = v_rel / speed
                torso_up = data.xmat[self._torso_bid].reshape(3, 3)[:, 2]
                align = abs(float(np.clip(np.dot(torso_up, v_hat), -1.0, 1.0)))
                sin_pitch = math.sqrt(max(0.0, 1.0 - align * align))
                # Standing upright: cdA ~ 0.65 m^2; tucked forward: cdA ~ 0.12 m^2
                cd_a = 0.10 + 0.55 * sin_pitch
                f_drag = -0.5 * rho * cd_a * speed * v_rel
                f_norm = float(np.linalg.norm(f_drag))
                if f_norm > 160.0:
                    f_drag *= 160.0 / f_norm
                # Distribute whole-body drag across pelvis (65%) and torso (35%) near true CP
                data.xfrc_applied[self._pelvis_bid, 0:3] += 0.65 * f_drag
                data.xfrc_applied[self._torso_bid, 0:3] += 0.35 * f_drag
            return

        # -------------------------------------------------------------------
        # V-Style Ski-Jumping Flight Aerodynamics (x > 0, airborne)
        # -------------------------------------------------------------------
        # Lift strictly perpendicular to v_rel, drag strictly opposing v_rel
        # (physically conservative: never adds energy relative to the airflow).
        vel_t = data.cvel[self._torso_bid, 3:6]
        v_rel = vel_t - wind_vec
        speed = float(np.linalg.norm(v_rel))
        if speed < 1.0 or float(v_rel[0]) < 0.8:
            return

        v_hat = v_rel / speed
        right_axis = np.cross(v_hat, np.array([0.0, 0.0, 1.0]))
        r_norm = float(np.linalg.norm(right_axis))
        if r_norm < 1e-4:
            right_axis = np.array([0.0, -1.0, 0.0])
        else:
            right_axis = right_axis / r_norm
        lift_dir = np.cross(right_axis, v_hat)  # Upward-forward normal to airflow

        q_dyn = 0.5 * rho * speed * speed

        # 1. V-style spread factor: optimal opening angle ~ 28-38 deg (0.49-0.66 rad)
        if v_angle > 0.05:
            v_factor = math.exp(-(((v_angle - 0.56) / 0.34) ** 2))
        else:
            v_factor = 0.0
        self.max_v_angle_deg = max(self.max_v_angle_deg, math.degrees(v_angle))

        # 2. Torso lifting-body aerodynamics (chord = torso +Z axis)
        torso_up = data.xmat[self._torso_bid].reshape(3, 3)[:, 2]
        alpha_body = math.atan2(float(np.dot(torso_up, lift_dir)), float(np.dot(torso_up, v_hat)))
        # Positive lift for forward lean (alpha_body in [0.10, 1.05] rad, peak around 0.55 rad ~ 32 deg)
        if 0.0 < alpha_body < 1.35:
            cl_body = 0.95 * math.sin(2.0 * alpha_body) * math.exp(-(((alpha_body - 0.55) / 0.52) ** 2))
            cl_body *= 1.0 + 0.35 * v_factor
        elif -0.6 < alpha_body <= 0.0:
            cl_body = 0.70 * math.sin(2.0 * alpha_body)
        else:
            cl_body = 0.05 * math.sin(2.0 * alpha_body)

        # Effective torso + ski-suit area scaled to G1 dynamic pressure (Froude-matched L/W)
        area_body = 1.15
        sin_ab = math.sin(alpha_body)
        cd_body = 0.18 + 0.85 * (sin_ab * sin_ab) + 0.16 * (cl_body * cl_body)
        # Banked-wing body lift normal: banking the torso tilts lift laterally, curving flight path
        torso_side = data.xmat[self._torso_bid].reshape(3, 3)[:, 1]
        bank_lift = np.cross(v_hat, torso_side)
        bl_norm = float(np.linalg.norm(bank_lift))
        if bl_norm > 1e-4 and float(np.dot(bank_lift, lift_dir)) > 0.0:
            b_lift_dir = bank_lift / bl_norm
        else:
            b_lift_dir = lift_dir
        f_body_lift = q_dyn * area_body * cl_body * b_lift_dir
        f_body_drag = -q_dyn * area_body * cd_body * v_hat

        # Aerodynamic angular damping in high-speed airflow (purely dissipative)
        omega_p = data.cvel[self._pelvis_bid, 0:3]
        tau_damp_p = np.clip(-0.70 * speed * omega_p, -30.0, 30.0)

        f_body_total = f_body_lift + f_body_drag
        f_t_norm = float(np.linalg.norm(f_body_total))
        if f_t_norm > 220.0:
            f_body_total *= 220.0 / f_t_norm
        # Distribute whole-body lift & drag across pelvis (62%) and torso (38%) near physical CP
        data.xfrc_applied[self._pelvis_bid, 0:3] += 0.62 * f_body_total
        data.xfrc_applied[self._torso_bid, 0:3] += 0.38 * f_body_total
        data.xfrc_applied[self._pelvis_bid, 3:6] += tau_damp_p

        total_lift_z = float(f_body_lift[2])

        # 3. Left & Right Ski Wing Aerodynamics (V-style skis generate strong wing lift!)
        # Force applied slightly ahead of ankle CoM at aerodynamic center (+0.04 m)
        area_per_ski = 0.68
        for ski_bid, ski_fwd in ((self._lski_bid, l_fwd), (self._rski_bid, r_fwd)):
            vel_s = data.cvel[ski_bid, 3:6]
            v_rel_s = vel_s - wind_vec
            spd_s = float(np.linalg.norm(v_rel_s))
            if spd_s < 1.0:
                continue
            vh_s = v_rel_s / spd_s
            alpha_ski = math.atan2(float(np.dot(ski_fwd, lift_dir)), float(np.dot(ski_fwd, vh_s)))
            # Optimal ski angle of attack ~ 22-36 deg (0.38-0.63 rad)
            if 0.0 < alpha_ski < 1.25:
                cl_ski = 1.05 * math.sin(2.0 * alpha_ski) * math.exp(-(((alpha_ski - 0.50) / 0.48) ** 2))
                # V-style lifts skis clear of body wake (+50% ski lift efficiency)
                cl_ski *= 0.78 + 0.72 * v_factor
            elif -0.6 < alpha_ski <= 0.0:
                cl_ski = 0.60 * math.sin(2.0 * alpha_ski)
            else:
                cl_ski = 0.0

            sin_as = math.sin(alpha_ski)
            cd_ski = 0.08 + 0.70 * (sin_as * sin_as) + 0.14 * (cl_ski * cl_ski)
            q_s = 0.5 * rho * spd_s * spd_s
            # Real banked-wing lift normal: lift acts perpendicular to ski surface and airflow
            ski_up = data.xmat[ski_bid].reshape(3, 3)[:, 2]
            ski_up_perp = ski_up - float(np.dot(ski_up, vh_s)) * vh_s
            su_norm = float(np.linalg.norm(ski_up_perp))
            if su_norm > 1e-4 and float(np.dot(ski_up_perp, lift_dir)) > 0.0:
                s_lift_dir = ski_up_perp / su_norm
            else:
                s_lift_dir = lift_dir
            f_s_lift = q_s * area_per_ski * cl_ski * s_lift_dir
            f_s_drag = -q_s * area_per_ski * cd_ski * vh_s
            f_s_tot = f_s_lift + f_s_drag
            fn = float(np.linalg.norm(f_s_tot))
            if fn > 140.0:
                f_s_tot *= 140.0 / fn
            # Authentic thin-airfoil center-of-pressure shift with angle of attack
            # (CP shifts forward toward quarter-chord at lower AoA and aft at higher AoA)
            cp_offset = 0.02 + 0.09 * math.cos(2.0 * alpha_ski)
            r_cp = cp_offset * ski_fwd
            tau_cp = np.clip(np.cross(r_cp, f_s_tot), -18.0, 18.0)
            data.xfrc_applied[ski_bid, 0:3] += f_s_tot
            data.xfrc_applied[ski_bid, 3:6] += tau_cp
            total_lift_z += float(f_s_lift[2])

        self._flight_lift_sum += total_lift_z
        self._flight_aero_steps += 1
        self.avg_flight_lift_n = self._flight_lift_sum / self._flight_aero_steps

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        pelvis_x = float(data.qpos[0])
        pelvis_y = float(data.qpos[1])
        pelvis_z = float(data.qpos[2])
        torso_x = float(data.xpos[self._torso_bid, 0])
        torso_z = float(data.xpos[self._torso_bid, 2])
        t = float(data.time)

        # Track height above local slope
        h_slope = pelvis_z - surface_z(pelvis_x)
        if pelvis_x > 0.0:
            self.max_height_above_slope = max(self.max_height_above_slope, h_slope)

        # Rule: OUT_OF_BOUNDS_FOUL — lateral drift |y| > 2.5 m
        if abs(pelvis_y) > OUT_OF_BOUNDS_Y:
            self.record_foul(
                "OUT_OF_BOUNDS_FOUL",
                f"Lateral drift |y|={abs(pelvis_y):.2f} m exceeded {OUT_OF_BOUNDS_Y:.1f} m boundary",
            )

        any_ski_contact = False
        lski_con = False
        rski_con = False
        landing_ski_contacts_x: list[float] = []
        landing_ski_binding_x: list[float] = []
        non_ski_inrun_hit: str | None = None
        non_ski_landing_hit: str | None = None

        for i in range(data.ncon):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if (b1 == 0) == (b2 == 0):
                continue

            robot_bid = b2 if b1 == 0 else b1
            world_gid = g1 if b1 == 0 else g2
            cx = float(con.pos[0])

            if robot_bid in self._foot_or_ski_ids:
                any_ski_contact = True
                if robot_bid == self._lski_bid:
                    lski_con = True
                elif robot_bid == self._rski_bid:
                    rski_con = True
                if world_gid in self._landing_gids and cx > 0.0:
                    landing_ski_contacts_x.append(cx)
                    landing_ski_binding_x.append(float(data.xpos[robot_bid, 0]))
            else:
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, robot_bid) or f"body_{robot_bid}"
                if is_g1_robot_body(bname):
                    if world_gid in self._inrun_gids:
                        non_ski_inrun_hit = bname
                    elif world_gid in self._landing_gids:
                        non_ski_landing_hit = bname

        # Rule: INRUN_CRASH_FOUL — torso falls below ramp clearance or non-ski hits ramp before x = 0.0
        if pelvis_x < 0.0 and not self.achieved_flight:
            torso_clear = torso_z - inrun_surface_z(torso_x)
            if torso_clear < INRUN_TORSO_CLEARANCE_M:
                self.record_foul(
                    "INRUN_CRASH_FOUL",
                    f"Torso clearance dropped to {torso_clear:.2f} m (< {INRUN_TORSO_CLEARANCE_M:.2f} m) on in-run",
                )
                if self._inrun_crash_time is None:
                    self._inrun_crash_time = t
            elif non_ski_inrun_hit is not None:
                self.record_foul(
                    "INRUN_CRASH_FOUL",
                    f"Non-ski body '{non_ski_inrun_hit}' contacted in-run ramp before takeoff",
                )
                if self._inrun_crash_time is None:
                    self._inrun_crash_time = t

        self._lski_contact = lski_con
        self._rski_contact = rski_con
        # Update airborne state and latch verified flight past x = 0.0
        self._airborne = not any_ski_contact
        if self._airborne:
            self._airborne_duration += self.META.physics_dt
            if (
                not self.achieved_flight
                and self._airborne_duration >= AIRBORNE_DEBOUNCE_S
                and pelvis_x > 0.0
            ):
                self.achieved_flight = True
                self.takeoff_time = t
                self.takeoff_speed = float(np.linalg.norm(data.qvel[0:3]))
                self.takeoff_vz = float(data.qvel[2])
        else:
            self._airborne_duration = 0.0

        # Detect first touchdown on the landing hill after becoming airborne
        if self.achieved_flight and not self.landed:
            if landing_ski_contacts_x:
                self.landed = True
                self.first_landing_time = t
                self.touchdown_contact_x = float(np.mean(landing_ski_contacts_x))
                self.touchdown_x = max(0.0, float(np.mean(landing_ski_binding_x)))
                self.jump_distance_m = distance_along_hill(self.touchdown_x)
            elif non_ski_landing_hit is not None:
                self.landed = True
                self.first_landing_time = t
                self.touchdown_x = max(0.0, pelvis_x)
                self.jump_distance_m = 0.0
                self.record_foul(
                    "LANDING_CRASH_FOUL",
                    f"Non-ski body '{non_ski_landing_hit}' struck landing hill first on touchdown",
                )

        # Rule: LANDING_CRASH_FOUL during post-landing stability window (0.60 s after touchdown)
        if self.landed and self.first_landing_time is not None:
            elapsed_land = t - self.first_landing_time
            if elapsed_land <= LANDING_STABILITY_WINDOW_S:
                torso_clear_l = torso_z - landing_surface_z(torso_x)
                torso_up_z = float(data.xmat[self._torso_bid].reshape(3, 3)[2, 2])
                if non_ski_landing_hit is not None:
                    self.record_foul(
                        "LANDING_CRASH_FOUL",
                        f"Non-ski body '{non_ski_landing_hit}' contacted landing slope at +{elapsed_land:.2f} s",
                    )
                elif torso_clear_l < LANDING_TORSO_CLEARANCE_M:
                    self.record_foul(
                        "LANDING_CRASH_FOUL",
                        f"Torso collapsed to {torso_clear_l:.2f} m above landing slope at +{elapsed_land:.2f} s",
                    )
                elif elapsed_land >= 0.25 and torso_up_z < 0.55:
                    self.record_foul(
                        "LANDING_CRASH_FOUL",
                        f"Athlete tumbled (torso uprightness={torso_up_z:.2f} < 0.55) at +{elapsed_land:.2f} s",
                    )

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        pelvis_x = float(data.qpos[0])
        pelvis_y = float(data.qpos[1])
        pelvis_z = float(data.qpos[2])

        if self.landed:
            phase = 2.0
        elif self.achieved_flight:
            phase = 1.0
        else:
            phase = 0.0

        obs["table_dist"] = np.array([0.0 - pelvis_x], dtype=np.float64)
        obs["airborne"] = np.array([1.0 if self._airborne else 0.0], dtype=np.float64)
        obs["phase"] = np.array([phase], dtype=np.float64)
        obs["height_above_slope"] = np.array([pelvis_z - surface_z(pelvis_x)], dtype=np.float64)
        obs["slope_angle_rad"] = np.array([surface_slope_rad(pelvis_x)], dtype=np.float64)
        obs["v_style_angle"] = np.array([self._current_v_angle_rad], dtype=np.float64)
        obs["lateral_offset"] = np.array([pelvis_y], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        t = float(data.time)
        if self.first_landing_time is not None:
            return (t - self.first_landing_time) >= LANDING_STABILITY_WINDOW_S
        return self._inrun_crash_time is not None and (t - self._inrun_crash_time) >= 0.40

    def get_hud_lines(self) -> list[str]:
        if self.landed:
            state = "LANDED"
            info = f"dist={self.jump_distance_m:.2f} m | V={self.max_v_angle_deg:.1f} deg"
        elif self.achieved_flight:
            state = "FLIGHT"
            v_deg = math.degrees(self._current_v_angle_rad)
            info = f"v_to={self.takeoff_speed:.1f} m/s | V={v_deg:.1f} deg | L={self.avg_flight_lift_n:.0f} N"
        else:
            state = "IN-RUN"
            px = float(self.data.qpos[0]) if self.data is not None else START_X
            spd = float(np.linalg.norm(self.data.qvel[0:3])) if self.data is not None else 0.0
            info = f"lip={-px:.1f} m | v={spd:.1f} m/s"
        return [f"state={state} | {info}"]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if not self.achieved_flight:
            self.record_foul(
                "NO_FLIGHT_FOUL",
                "Athlete failed to become airborne past the takeoff table",
            )
        elif not self.landed:
            self.record_foul(
                "LANDING_CRASH_FOUL",
                "Athlete did not complete touchdown on the landing hill before episode end",
            )

        valid = (not self.has_foul()) and self.achieved_flight and self.landed and self.jump_distance_m > 0.0
        raw_dist = round(self.jump_distance_m, 4) if valid else 0.0

        flight_time = None
        if self.takeoff_time is not None and self.first_landing_time is not None:
            flight_time = round(max(0.0, self.first_landing_time - self.takeoff_time), 4)

        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=raw_dist,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics={
                "jump_distance_m": round(self.jump_distance_m, 4),
                "touchdown_x_m": round(self.touchdown_x, 4) if self.touchdown_x is not None else None,
                "touchdown_contact_x_m": (
                    round(self.touchdown_contact_x, 4) if self.touchdown_contact_x is not None else None
                ),
                "takeoff_time_s": round(self.takeoff_time, 4) if self.takeoff_time is not None else None,
                "first_landing_time_s": (
                    round(self.first_landing_time, 4) if self.first_landing_time is not None else None
                ),
                "flight_time_s": flight_time,
                "takeoff_speed_mps": round(self.takeoff_speed, 3),
                "takeoff_vz_mps": round(self.takeoff_vz, 3),
                "max_height_above_slope_m": round(self.max_height_above_slope, 3),
                "max_v_angle_deg": round(self.max_v_angle_deg, 2),
                "avg_flight_lift_n": round(self.avg_flight_lift_n, 2),
            },
        )


EVENT_CLS = SkiJumpingEvent
