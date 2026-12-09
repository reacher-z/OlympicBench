"""Winter Olympic Freestyle Skiing Big Air event for Unitree G1 (43 DoF)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import WindField
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    get_g1_stand_ctrl,
    load_g1_spec,
)

# ---------------------------------------------------------------------------
# Authentic Winter Olympic Big Air Jump Geometry (G1-scaled, kicker lip at x = 0.0 m)
# ---------------------------------------------------------------------------
Z_LIP = 7.80  # Kicker takeoff lip elevation (m)
LIP_ANGLE_DEG = 25.0  # Upward kicker takeoff angle (deg)
INRUN_ANGLE_DEG = -26.0  # Steep Big Air tower in-run slope (deg)
TRANS_R = 11.5  # Concave transition radius from in-run into kicker (m)
KICKER_STRAIGHT_DX = 2.20  # Straight upward kicker length before x = 0.0 (m)

LAND_START_X = 2.50  # Gap clearance knuckle -> landing deck start (m)
LAND_START_Z = 7.50  # Top of sloped landing deck (m)
LAND_ANGLE_DEG = -26.0  # Sloped landing deck angle matching descent trajectory (deg)
LAND_TRANS_R = 16.0  # Smooth concave bottom transition into flat runout (m)

COURSE_HALF_WIDTH = 2.50  # Official lateral boundary |y| <= 2.5 m
RAMP_HALF_WIDTH = 3.00  # Physical snow surface width (0.5 m snow apron beyond lines)

THETA_LIP = math.radians(LIP_ANGLE_DEG)
THETA_INRUN = math.radians(INRUN_ANGLE_DEG)
THETA_LAND = math.radians(LAND_ANGLE_DEG)

X_KICK_START = -KICKER_STRAIGHT_DX
Z_KICK_START = Z_LIP - KICKER_STRAIGHT_DX * math.tan(THETA_LIP)

XC_UP = X_KICK_START - TRANS_R * math.sin(THETA_LIP)
ZC_UP = Z_KICK_START + TRANS_R * math.cos(THETA_LIP)

X_INRUN_END = XC_UP + TRANS_R * math.sin(THETA_INRUN)
Z_INRUN_END = ZC_UP - TRANS_R * math.cos(THETA_INRUN)

X_START = -23.0  # Start gate drop-in coordinate on upper in-run (m)
Z_START = Z_INRUN_END + (X_START - X_INRUN_END) * math.tan(THETA_INRUN)

Z_LAND_TRANS_TOP = LAND_TRANS_R * (1.0 - math.cos(THETA_LAND))
LAND_STRAIGHT_DX = (LAND_START_Z - Z_LAND_TRANS_TOP) / math.tan(-THETA_LAND)
X_LAND_STRAIGHT_END = LAND_START_X + LAND_STRAIGHT_DX
XC_LOW = X_LAND_STRAIGHT_END + LAND_TRANS_R * math.sin(-THETA_LAND)
ZC_LOW = LAND_TRANS_R
X_RUNOUT_START = XC_LOW

POST_LANDING_SETTLE_S = 0.60  # Official upright ride-out settle window (s)
MIN_AIR_DURATION_S = 0.20  # Minimum airborne time to distinguish real jump from bump
PELVIS_STAND_OFFSET = 0.822  # Nominal normal clearance of pelvis above snow on twin-tip skis (m)

# Snow & aerodynamic physics constants
NOMINAL_SNOW_MU = 0.030
AERO_CD_AREA = 0.14  # Effective drag area (m^2) for G1 skier at pelvis
AIR_DENSITY = 1.225


def snow_surface(x: float) -> tuple[float, float]:
    """Return `(z_surface, slope_angle_rad)` of the Big Air snow profile at world `x`."""
    if x <= X_INRUN_END:
        z = Z_INRUN_END + (x - X_INRUN_END) * math.tan(THETA_INRUN)
        return z, THETA_INRUN
    if x <= X_KICK_START:
        sin_t = float(np.clip((x - XC_UP) / TRANS_R, -0.99, 0.99))
        t = math.asin(sin_t)
        z = ZC_UP - TRANS_R * math.cos(t)
        return z, t
    if x <= 0.0:
        z = Z_LIP + x * math.tan(THETA_LIP)
        return z, THETA_LIP
    if x < LAND_START_X:
        frac = x / LAND_START_X
        z = (Z_LIP - 1.25) * (1.0 - frac) + LAND_START_Z * frac
        return z, math.atan2(LAND_START_Z - (Z_LIP - 1.25), LAND_START_X)
    if x <= X_LAND_STRAIGHT_END:
        z = LAND_START_Z + (x - LAND_START_X) * math.tan(THETA_LAND)
        return z, THETA_LAND
    if x <= X_RUNOUT_START:
        sin_t = float(np.clip((x - XC_LOW) / LAND_TRANS_R, -0.99, 0.99))
        t = math.asin(sin_t)
        z = ZC_LOW - LAND_TRANS_R * math.cos(t)
        return z, t
    return 0.0, 0.0


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _add_ramp_segment(
    spec: mujoco.MjSpec,
    name: str,
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    *,
    half_y: float = RAMP_HALF_WIDTH,
    thickness: float = 0.50,
    mu: float = NOMINAL_SNOW_MU,
    rgba: tuple[float, float, float, float] = (0.94, 0.97, 1.0, 1.0),
    visual_only: bool = False,
) -> mujoco.MjsGeom:
    dx = x1 - x0
    dz = z1 - z0
    length = math.hypot(dx, dz)
    angle = math.atan2(dz, dx)
    pitch = -angle
    cx = 0.5 * (x0 + x1) + 0.5 * thickness * math.sin(angle)
    cz = 0.5 * (z0 + z1) - 0.5 * thickness * math.cos(angle)
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = [cx, 0.0, cz]
    g.quat = [math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0]
    g.size = [0.5 * length + 0.02, half_y, 0.5 * thickness]
    g.rgba = list(rgba)
    if visual_only:
        g.contype = 0
        g.conaffinity = 0
    else:
        g.friction = [mu, 0.002, 0.0005]
        g.solref = [0.007, 1.0]
        g.solimp = [0.94, 0.98, 0.001, 0.5, 2.0]
    return g


def _add_boundary_stripe(
    spec: mujoco.MjSpec,
    name: str,
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    y_pos: float,
    rgba: tuple[float, float, float, float],
) -> None:
    dx = x1 - x0
    dz = z1 - z0
    length = math.hypot(dx, dz)
    angle = math.atan2(dz, dx)
    pitch = -angle
    cx = 0.5 * (x0 + x1) - 0.004 * math.sin(angle)
    cz = 0.5 * (z0 + z1) + 0.004 * math.cos(angle)
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = [cx, y_pos, cz]
    g.quat = [math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0]
    g.size = [0.5 * length + 0.01, 0.06, 0.004]
    g.rgba = list(rgba)
    g.contype = 0
    g.conaffinity = 0


def compute_big_air_score(
    *,
    peak_air_height_m: float,
    air_rotation_deg: float,
    min_grab_dist_m: float,
    max_air_knee_rad: float,
    settle_mean_tilt_deg: float,
    max_abs_y_m: float,
) -> dict[str, float]:
    """Compute official Olympic Big Air [0, 100] judged score components."""
    base_pts = 26.0
    amplitude_pts = 24.0 * float(np.clip(max(0.0, peak_air_height_m) / 2.40, 0.0, 1.0))
    eff_rot_deg = max(0.0, air_rotation_deg - 30.0)
    rotation_pts = 26.0 * float(np.clip(eff_rot_deg / 360.0, 0.0, 1.0))

    grab_factor = float(np.clip((0.80 - min_grab_dist_m) / 0.50, 0.0, 1.0))
    tuck_factor = float(np.clip((max_air_knee_rad - 0.80) / 1.40, 0.0, 1.0))
    style_pts = 10.0 * (0.55 * grab_factor + 0.45 * tuck_factor)

    tilt_factor = float(np.clip(1.0 - max(0.0, settle_mean_tilt_deg - 10.0) / 60.0, 0.0, 1.0))
    center_factor = float(np.clip(1.0 - max(0.0, max_abs_y_m - 0.40) / 2.10, 0.5, 1.0))
    landing_pts = 14.0 * tilt_factor * center_factor

    total = float(np.clip(base_pts + amplitude_pts + rotation_pts + style_pts + landing_pts, 0.0, 100.0))
    return {
        "base_pts": round(base_pts, 2),
        "amplitude_pts": round(amplitude_pts, 2),
        "rotation_pts": round(rotation_pts, 2),
        "style_pts": round(style_pts, 2),
        "landing_pts": round(landing_pts, 2),
        "total_pts": round(total, 2),
    }


class FreestyleSkiingEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="freestyle_skiing",
        name="Freestyle Skiing Big Air",
        category="winter",
        unit="pts",
        higher_is_better=True,
        max_episode_seconds=7.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=42.0,
        silver_threshold=65.0,
        gold_threshold=84.0,
        world_record_anchor=98.0,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) on twin-tip freestyle skis launching "
            "off a Winter Olympic Big Air kicker ramp (x=0.0 m), executing high-amplitude "
            "aerial spin/flip and grab/tuck style, and stomping a balanced landing on the "
            "sloped landing deck over a 0.60 s ride-out settle window."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self._pelvis_bid: int = -1
        self._torso_bid: int = -1
        self._lfoot_bid: int = -1
        self._rfoot_bid: int = -1
        self._lfoot_sid: int = -1
        self._rfoot_sid: int = -1
        self._lpalm_sid: int = -1
        self._rpalm_sid: int = -1
        self._lknee_qpos_idx: int = -1
        self._rknee_qpos_idx: int = -1

        self._snow_mu: float = NOMINAL_SNOW_MU
        self._wind: WindField = WindField.from_seed(0, nominal_seed=0)
        self._l_ski_contact: bool = True
        self._r_ski_contact: bool = True

        self.taken_off: bool = False
        self.takeoff_time: float | None = None
        self.landed: bool = False
        self.landing_time: float | None = None
        self.crashed: bool = False
        self.crash_time: float | None = None
        self.crash_body: str = "none"
        self.out_of_bounds: bool = False
        self.oob_time: float | None = None

        self.peak_air_height_m: float = 0.0
        self.air_yaw_rad: float = 0.0
        self.air_pitch_rad: float = 0.0
        self.min_grab_dist_m: float = 9.9
        self.max_air_knee_rad: float = 0.0
        self.max_abs_y_m: float = 0.0
        self.landing_x_m: float | None = None
        self._settle_tilts_deg: list[float] = []

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def _seed_snow_mu(self, seed: int) -> float:
        if seed == self.META.nominal_seed:
            return NOMINAL_SNOW_MU
        rng = np.random.default_rng(seed + 4201)
        return float(rng.uniform(0.025, 0.036))

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        mu = self._seed_snow_mu(seed)
        self._snow_mu = mu

        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Twin-tip freestyle skis rigidly mounted via alpine bindings to G1 ankle_roll links
        tip_ang = math.radians(22.0)
        for side, blade_rgba in (
            ("left", [0.08, 0.55, 0.95, 1.0]),
            ("right", [0.95, 0.25, 0.20, 1.0]),
        ):
            foot = spec.body(f"{side}_ankle_roll_link")

            blade = foot.add_geom()
            blade.name = f"{side}_ski_blade"
            blade.type = mujoco.mjtGeom.mjGEOM_BOX
            blade.pos = [0.02, 0.0, -0.048]
            blade.size = [0.42, 0.046, 0.013]
            blade.mass = 0.70
            blade.rgba = blade_rgba
            blade.friction = [0.010, 0.001, 0.0002]

            tip = foot.add_geom()
            tip.name = f"{side}_ski_tip"
            tip.type = mujoco.mjtGeom.mjGEOM_BOX
            tip.pos = [0.51, 0.0, -0.048 + 0.08 * math.sin(tip_ang)]
            tip.quat = [math.cos(-0.5 * tip_ang), 0.0, math.sin(-0.5 * tip_ang), 0.0]
            tip.size = [0.10, 0.044, 0.011]
            tip.mass = 0.12
            tip.rgba = [0.98, 0.85, 0.15, 1.0]
            tip.friction = [0.010, 0.001, 0.0002]

            tail = foot.add_geom()
            tail.name = f"{side}_ski_tail"
            tail.type = mujoco.mjtGeom.mjGEOM_BOX
            tail.pos = [-0.47, 0.0, -0.048 + 0.08 * math.sin(tip_ang)]
            tail.quat = [math.cos(0.5 * tip_ang), 0.0, math.sin(0.5 * tip_ang), 0.0]
            tail.size = [0.10, 0.044, 0.011]
            tail.mass = 0.12
            tail.rgba = [0.98, 0.85, 0.15, 1.0]
            tail.friction = [0.010, 0.001, 0.0002]

            # Visual alpine ski binding housing (non-colliding)
            binding = foot.add_geom()
            binding.name = f"{side}_ski_binding"
            binding.type = mujoco.mjtGeom.mjGEOM_BOX
            binding.pos = [0.02, 0.0, -0.032]
            binding.size = [0.13, 0.038, 0.010]
            binding.rgba = [0.14, 0.16, 0.20, 1.0]
            binding.contype = 0
            binding.conaffinity = 0

        # Flat stadium snow runout floor at z = 0.0 m
        floor = spec.worldbody.add_geom()
        floor.name = "snow_runout_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [65.0, 25.0, 0.1]
        floor.rgba = [0.91, 0.95, 0.99, 1.0]
        floor.friction = [mu, 0.002, 0.0005]
        floor.solref = [0.007, 1.0]
        floor.solimp = [0.94, 0.98, 0.001, 0.5, 2.0]

        # 1. Steep in-run ramp
        x_top = -26.0
        z_top, _ = snow_surface(x_top)
        _add_ramp_segment(spec, "snow_inrun", x_top, z_top, X_INRUN_END, Z_INRUN_END, mu=mu)
        _add_boundary_stripe(
            spec, "line_inrun_l", x_top, z_top, X_INRUN_END, Z_INRUN_END, COURSE_HALF_WIDTH, (0.06, 0.34, 0.82, 1.0)
        )
        _add_boundary_stripe(
            spec, "line_inrun_r", x_top, z_top, X_INRUN_END, Z_INRUN_END, -COURSE_HALF_WIDTH, (0.06, 0.34, 0.82, 1.0)
        )

        # 2. Concave transition from in-run into upward kicker
        n_up = 18
        xs_up = np.linspace(X_INRUN_END, X_KICK_START, n_up + 1)
        for i in range(n_up):
            x0, x1 = float(xs_up[i]), float(xs_up[i + 1])
            z0, z1 = snow_surface(x0)[0], snow_surface(x1)[0]
            _add_ramp_segment(spec, f"snow_trans_up_{i}", x0, z0, x1, z1, mu=mu)
            if i % 2 == 0:
                _add_boundary_stripe(
                    spec, f"line_up_l_{i}", x0, z0, x1, z1, COURSE_HALF_WIDTH, (0.06, 0.34, 0.82, 1.0)
                )
                _add_boundary_stripe(
                    spec, f"line_up_r_{i}", x0, z0, x1, z1, -COURSE_HALF_WIDTH, (0.06, 0.34, 0.82, 1.0)
                )

        # 3. Straight +25 deg Big Air kicker ramp ending at x = 0.0 m, z = 7.80 m
        _add_ramp_segment(spec, "snow_kicker", X_KICK_START, Z_KICK_START, 0.0, Z_LIP, mu=mu)
        _add_boundary_stripe(
            spec, "line_kick_l", X_KICK_START, Z_KICK_START, 0.0, Z_LIP, COURSE_HALF_WIDTH, (0.86, 0.16, 0.18, 1.0)
        )
        _add_boundary_stripe(
            spec, "line_kick_r", X_KICK_START, Z_KICK_START, 0.0, Z_LIP, -COURSE_HALF_WIDTH, (0.86, 0.16, 0.18, 1.0)
        )

        # Bright crimson takeoff lip line & twin Olympic lip flags at x = 0.0 m
        lip_stripe = spec.worldbody.add_geom()
        lip_stripe.name = "kicker_lip_marker"
        lip_stripe.type = mujoco.mjtGeom.mjGEOM_BOX
        lip_stripe.pos = [-0.05, 0.0, Z_LIP - 0.015]
        lip_stripe.quat = [math.cos(-0.5 * THETA_LIP), 0.0, math.sin(-0.5 * THETA_LIP), 0.0]
        lip_stripe.size = [0.09, COURSE_HALF_WIDTH, 0.010]
        lip_stripe.rgba = [0.90, 0.15, 0.15, 1.0]
        lip_stripe.contype = 0
        lip_stripe.conaffinity = 0

        for side_lbl, y_s in (("l", COURSE_HALF_WIDTH + 0.22), ("r", -(COURSE_HALF_WIDTH + 0.22))):
            pole = spec.worldbody.add_geom()
            pole.name = f"lip_flag_pole_{side_lbl}"
            pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            pole.pos = [0.0, y_s, Z_LIP + 0.65]
            pole.size = [0.035, 0.65, 0.0]
            pole.rgba = [0.92, 0.18, 0.18, 1.0]
            pole.contype = 0
            pole.conaffinity = 0

        # 4. Cushioned packed-snow landing slope (`snow_landing_pad`)
        g_land = _add_ramp_segment(
            spec,
            "snow_landing_pad",
            LAND_START_X,
            LAND_START_Z,
            X_LAND_STRAIGHT_END,
            Z_LAND_TRANS_TOP,
            mu=mu,
        )
        g_land.solref = [0.014, 1.0]
        g_land.solimp = [0.88, 0.96, 0.003, 0.5, 2.0]
        _add_boundary_stripe(
            spec,
            "line_land_l",
            LAND_START_X,
            LAND_START_Z,
            X_LAND_STRAIGHT_END,
            Z_LAND_TRANS_TOP,
            COURSE_HALF_WIDTH,
            (0.06, 0.34, 0.82, 1.0),
        )
        _add_boundary_stripe(
            spec,
            "line_land_r",
            LAND_START_X,
            LAND_START_Z,
            X_LAND_STRAIGHT_END,
            Z_LAND_TRANS_TOP,
            -COURSE_HALF_WIDTH,
            (0.06, 0.34, 0.82, 1.0),
        )

        # Visual snow distance stripes across landing deck (x = 5, 8, 11, 14 m)
        for dist_x in (5.0, 8.0, 11.0, 14.0):
            if dist_x < X_LAND_STRAIGHT_END:
                zd, sd = snow_surface(dist_x)
                dm = spec.worldbody.add_geom()
                dm.name = f"land_marker_{int(dist_x)}m"
                dm.type = mujoco.mjtGeom.mjGEOM_BOX
                dm.pos = [dist_x - 0.004 * math.sin(sd), 0.0, zd + 0.004 * math.cos(sd)]
                dm.quat = [math.cos(-0.5 * sd), 0.0, math.sin(-0.5 * sd), 0.0]
                dm.size = [0.06, COURSE_HALF_WIDTH, 0.004]
                dm.rgba = [0.10, 0.45, 0.88, 0.85]
                dm.contype = 0
                dm.conaffinity = 0

        # 5. Smooth bottom transition to flat runout
        n_low = 12
        xs_low = np.linspace(X_LAND_STRAIGHT_END, X_RUNOUT_START, n_low + 1)
        for i in range(n_low):
            x0, x1 = float(xs_low[i]), float(xs_low[i + 1])
            z0, z1 = snow_surface(x0)[0], snow_surface(x1)[0]
            _add_ramp_segment(spec, f"snow_trans_low_{i}", x0, z0, x1, z1, mu=mu)

        # Architectural Big Air tower & landing scaffold visuals (purely non-colliding)
        for px_col in (-24.5, -18.0, -11.5, -5.0, -0.4, 3.2, 8.5, 13.5):
            zc, _ = snow_surface(px_col)
            h_col = max(0.4, zc - 0.55)
            for s_lbl, y_c in (("l", RAMP_HALF_WIDTH - 0.25), ("r", -(RAMP_HALF_WIDTH - 0.25))):
                col = spec.worldbody.add_geom()
                col.name = f"tower_pillar_{int(px_col * 10)}_{s_lbl}"
                col.type = mujoco.mjtGeom.mjGEOM_BOX
                col.pos = [px_col, y_c, 0.5 * h_col]
                col.size = [0.22, 0.22, 0.5 * h_col]
                col.rgba = [0.18, 0.24, 0.34, 1.0]
                col.contype = 0
                col.conaffinity = 0

        # Start gate arch at X_START
        z_sg, _ = snow_surface(X_START)
        for s_lbl, y_g in (("l", 1.35), ("r", -1.35)):
            post = spec.worldbody.add_geom()
            post.name = f"start_gate_post_{s_lbl}"
            post.type = mujoco.mjtGeom.mjGEOM_BOX
            post.pos = [X_START, y_g, z_sg + 1.15]
            post.size = [0.09, 0.09, 1.15]
            post.rgba = [0.06, 0.34, 0.82, 1.0]
            post.contype = 0
            post.conaffinity = 0
        banner = spec.worldbody.add_geom()
        banner.name = "start_gate_banner"
        banner.type = mujoco.mjtGeom.mjGEOM_BOX
        banner.pos = [X_START, 0.0, z_sg + 2.25]
        banner.size = [0.12, 1.48, 0.22]
        banner.rgba = [0.90, 0.16, 0.18, 1.0]
        banner.contype = 0
        banner.conaffinity = 0

        # 3 official cameras: broadcast (tracking), side (kicker+flight profile), top (overhead)
        add_lookat_camera(
            spec,
            "broadcast",
            pos=(2.0, -14.0, 10.5),
            fovy=48.0,
            targetbody="torso_link",
        )
        add_lookat_camera(
            spec,
            "side",
            pos=(1.5, -18.5, 9.2),
            target=(1.5, 0.0, 7.6),
            fovy=46.0,
        )
        add_lookat_camera(
            spec,
            "top",
            pos=(1.0, -0.5, 25.0),
            fovy=52.0,
            targetbody="torso_link",
        )
        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        mujoco.mj_resetData(model, data)

        # Deterministic per-seed wind and start-pose perturbations
        self._wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=1.0,
            max_cross=1.0,
            max_gust=0.4,
        )
        rng = np.random.default_rng(seed + 4201)
        if seed == self.META.nominal_seed:
            dx, dy, dyaw, j_noise = 0.0, 0.0, 0.0, 0.0
        else:
            # Consume the first draw so snow_mu and pose perturbations stay aligned & distinct
            _ = rng.uniform(0.025, 0.036)
            dx = float(rng.uniform(-0.15, 0.15))
            dy = float(rng.uniform(-0.12, 0.12))
            dyaw = float(rng.uniform(-0.04, 0.04))
            j_noise = 0.008

        stand = get_g1_stand_ctrl(model)
        low = model.actuator_ctrlrange[:G1_NU, 0]
        high = model.actuator_ctrlrange[:G1_NU, 1]

        x0 = X_START + dx
        z_surf, slope_ang = snow_surface(x0)
        nx, nz = -math.sin(slope_ang), math.cos(slope_ang)
        data.qpos[0] = x0 + PELVIS_STAND_OFFSET * nx
        data.qpos[1] = dy
        data.qpos[2] = z_surf + PELVIS_STAND_OFFSET * nz
        q_pitch = np.array([math.cos(-0.5 * slope_ang), 0.0, math.sin(-0.5 * slope_ang), 0.0])
        q_yaw = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)])
        data.qpos[3:7] = _quat_mul(q_yaw, q_pitch)

        q_j = stand.copy()
        if j_noise > 0.0:
            q_j = q_j + rng.normal(0.0, j_noise, size=G1_NU)
        q_j = np.clip(q_j, low, high)
        data.qpos[7 : 7 + G1_NU] = q_j
        data.qvel[:] = 0.0
        data.ctrl[:G1_NU] = q_j

        self._pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._lfoot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self._rfoot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self._lfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self._lpalm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self._rpalm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

        lk_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_knee_joint")
        rk_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_knee_joint")
        self._lknee_qpos_idx = int(model.jnt_qposadr[lk_jid]) if lk_jid >= 0 else -1
        self._rknee_qpos_idx = int(model.jnt_qposadr[rk_jid]) if rk_jid >= 0 else -1

        self._l_ski_contact = True
        self._r_ski_contact = True
        self.taken_off = False
        self.takeoff_time = None
        self.landed = False
        self.landing_time = None
        self.crashed = False
        self.crash_time = None
        self.crash_body = "none"
        self.out_of_bounds = False
        self.oob_time = None

        self.peak_air_height_m = 0.0
        self.air_yaw_rad = 0.0
        self.air_pitch_rad = 0.0
        self.min_grab_dist_m = 9.9
        self.max_air_knee_rad = 0.0
        self.max_abs_y_m = abs(dy)
        self.landing_x_m = None
        self._settle_tilts_deg = []

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        # 1. Anisotropic ski-edge snow-drift resistance & yaw damping for skis in contact
        for bid, in_contact in ((self._lfoot_bid, self._l_ski_contact), (self._rfoot_bid, self._r_ski_contact)):
            if not in_contact or bid < 0:
                continue
            rot = data.xmat[bid].reshape(3, 3)
            ski_lat = rot[:, 1]
            ski_norm = rot[:, 2]
            vel = data.cvel[bid, 3:6]
            omega = data.cvel[bid, 0:3]
            v_lat = float(np.dot(vel, ski_lat))
            f_lat = float(np.clip(-25.0 * math.tanh(v_lat / 1.5) - 5.0 * v_lat, -48.0, 48.0))
            data.xfrc_applied[bid, 0:3] += f_lat * ski_lat
            w_n = float(np.dot(omega, ski_norm))
            tau_yaw = float(np.clip(-4.5 * w_n, -12.0, 12.0))
            data.xfrc_applied[bid, 3:6] += tau_yaw * ski_norm

        # 2. Aerodynamic drag + deterministic per-seed wind field at pelvis
        w_vec = self._wind.sample(float(data.time))
        v_rel = data.cvel[self._pelvis_bid, 3:6] - w_vec
        spd = float(np.linalg.norm(v_rel))
        if spd > 1e-3:
            data.xfrc_applied[self._pelvis_bid, 0:3] += -0.5 * AIR_DENSITY * AERO_CD_AREA * spd * v_rel

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        dt = float(model.opt.timestep)
        t = float(data.time)
        px, py, _pz = data.xpos[self._pelvis_bid]

        self.max_abs_y_m = max(self.max_abs_y_m, abs(float(py)))
        if abs(float(py)) > COURSE_HALF_WIDTH:
            if not self.out_of_bounds:
                self.out_of_bounds = True
                self.oob_time = t
            self.record_foul(
                "OUT_OF_BOUNDS_FOUL",
                f"Lateral drift |y|={abs(float(py)):.2f}m exceeded {COURSE_HALF_WIDTH:.1f}m boundary",
            )

        # Inspect world-body contacts to distinguish clean ski glide vs non-ski crash
        l_con = False
        r_con = False
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1 = int(model.geom_bodyid[con.geom1])
            b2 = int(model.geom_bodyid[con.geom2])
            if (b1 == 0) == (b2 == 0):
                continue
            rb = b2 if b1 == 0 else b1
            if rb == self._lfoot_bid:
                l_con = True
            elif rb == self._rfoot_bid:
                r_con = True
            else:
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, rb) or f"body_{rb}"
                if not self.crashed:
                    self.crashed = True
                    self.crash_time = t
                    self.crash_body = bname
                if self.taken_off:
                    self.record_foul(
                        "LANDING_CRASH_FOUL",
                        f"Non-ski body '{bname}' contacted snow at t={t:.2f}s (x={float(px):.2f}m)",
                    )
                else:
                    self.record_foul(
                        "NO_TAKEOFF_FOUL",
                        f"Skier fell on approach before kicker lip ('{bname}' contacted snow at x={float(px):.2f}m)",
                    )

        self._l_ski_contact = l_con
        self._r_ski_contact = r_con
        ski_contact = l_con or r_con

        # 1. Detect launch past kicker lip (x >= 0.05 m with both skis airborne)
        if not self.taken_off and float(px) >= 0.05 and not ski_contact:
            self.taken_off = True
            self.takeoff_time = t

        # 2. Track mid-air amplitude, rotation (yaw + pitch), and grab/tuck style
        if self.taken_off and not self.landed:
            lf = data.site_xpos[self._lfoot_sid]
            rf = data.site_xpos[self._rfoot_sid]
            foot_height = min(float(lf[2]), float(rf[2])) - Z_LIP
            self.peak_air_height_m = max(self.peak_air_height_m, foot_height)

            om = data.cvel[self._torso_bid, 0:3]
            self.air_pitch_rad += abs(float(om[1])) * dt
            self.air_yaw_rad += abs(float(om[2])) * dt

            lp = data.site_xpos[self._lpalm_sid]
            rp = data.site_xpos[self._rpalm_sid]
            d_grab = min(float(np.linalg.norm(lp - lf)), float(np.linalg.norm(rp - rf)))
            self.min_grab_dist_m = min(self.min_grab_dist_m, d_grab)

            if self._lknee_qpos_idx >= 0 and self._rknee_qpos_idx >= 0:
                avg_knee = 0.5 * (float(data.qpos[self._lknee_qpos_idx]) + float(data.qpos[self._rknee_qpos_idx]))
                self.max_air_knee_rad = max(self.max_air_knee_rad, avg_knee)

            # Touchdown detection on landing deck after real flight duration
            if ski_contact and self.takeoff_time is not None and (t - self.takeoff_time) > MIN_AIR_DURATION_S:
                self.landed = True
                self.landing_time = t
                self.landing_x_m = float(px)

        # 3. Monitor upright ride-out stability during the 0.60 s post-landing settle window
        if self.landed:
            _, sa = snow_surface(float(px))
            n_w = np.array([-math.sin(sa), 0.0, math.cos(sa)], dtype=np.float64)
            up_t = data.xmat[self._torso_bid].reshape(3, 3)[:, 2]
            tilt_deg = math.degrees(math.acos(float(np.clip(float(np.dot(up_t, n_w)), -1.0, 1.0))))
            self._settle_tilts_deg.append(tilt_deg)
            if tilt_deg > 80.0:
                if not self.crashed:
                    self.crashed = True
                    self.crash_time = t
                    self.crash_body = "torso_collapse"
                self.record_foul(
                    "LANDING_CRASH_FOUL",
                    f"Torso collapsed on landing ride-out (tilt={tilt_deg:.1f}deg > 80deg)",
                )

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        px = float(data.xpos[self._pelvis_bid, 0])
        pz = float(data.xpos[self._pelvis_bid, 2])
        vx = float(data.qvel[0])
        surf_z, surf_slope = snow_surface(px)
        _, slope_ahead = snow_surface(min(px + max(0.0, 0.10 * vx), -0.05) if not self.taken_off else px + max(0.0, 0.09 * vx))
        wind_vec = self._wind.sample(float(data.time))

        obs["dist_to_lip"] = np.array([0.0 - px], dtype=np.float64)
        obs["lip_pos"] = np.array([0.0, 0.0, Z_LIP], dtype=np.float64)
        obs["surface_z"] = np.array([surf_z], dtype=np.float64)
        obs["surface_slope"] = np.array([surf_slope], dtype=np.float64)
        obs["surface_slope_ahead"] = np.array([slope_ahead], dtype=np.float64)
        obs["height_above_snow"] = np.array([pz - surf_z], dtype=np.float64)
        obs["landing_slope"] = np.array([THETA_LAND], dtype=np.float64)
        obs["wind_vec"] = wind_vec.astype(np.float64)
        obs["airborne"] = np.array([1.0 if (self.taken_off and not self.landed) else 0.0], dtype=np.float64)
        obs["landed"] = np.array([1.0 if self.landed else 0.0], dtype=np.float64)
        obs["course_half_width"] = np.array([COURSE_HALF_WIDTH], dtype=np.float64)
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        t = float(data.time)
        if self.landed and self.landing_time is not None and (t - self.landing_time) >= POST_LANDING_SETTLE_S:
            return True
        if self.crashed and self.crash_time is not None and (t - self.crash_time) >= 0.45:
            return True
        return bool(self.out_of_bounds and self.oob_time is not None and (t - self.oob_time) >= 0.35)

    def get_hud_lines(self) -> list[str]:
        if self.crashed:
            phase = f"CRASH ({self.crash_body})"
        elif self.landed:
            phase = "RIDE-OUT"
        elif self.taken_off:
            phase = "AIRBORNE"
        else:
            phase = "IN-RUN"
        rot_deg = math.degrees(self.air_pitch_rad + self.air_yaw_rad)
        return [
            f"phase={phase} | air_h=+{self.peak_air_height_m:.2f}m | rot={rot_deg:.0f}deg | mu={self._snow_mu:.3f}"
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        t = float(data.time)
        if not self.taken_off:
            self.record_foul(
                "NO_TAKEOFF_FOUL",
                "Athlete failed to launch airborne past the Big Air kicker lip (x=0.0 m)",
            )

        settled = (
            self.landed
            and self.landing_time is not None
            and (t - self.landing_time) >= POST_LANDING_SETTLE_S - 1e-3
        )
        if self.taken_off and not settled and not self.crashed:
            self.record_foul(
                "LANDING_CRASH_FOUL",
                "Athlete failed to land cleanly and complete the 0.60 s ride-out settle window",
            )

        air_yaw_deg = math.degrees(self.air_yaw_rad)
        air_pitch_deg = math.degrees(self.air_pitch_rad)
        air_rotation_deg = air_yaw_deg + air_pitch_deg
        settle_mean_tilt = float(np.mean(self._settle_tilts_deg)) if self._settle_tilts_deg else 90.0

        valid = (
            (not self.has_foul())
            and self.taken_off
            and settled
            and (not self.crashed)
            and (not self.out_of_bounds)
        )

        breakdown = compute_big_air_score(
            peak_air_height_m=self.peak_air_height_m,
            air_rotation_deg=air_rotation_deg,
            min_grab_dist_m=self.min_grab_dist_m,
            max_air_knee_rad=self.max_air_knee_rad,
            settle_mean_tilt_deg=settle_mean_tilt,
            max_abs_y_m=self.max_abs_y_m,
        )
        raw_score = breakdown["total_pts"] if valid else 0.0
        air_time_s = (
            round(self.landing_time - self.takeoff_time, 3)
            if (self.takeoff_time is not None and self.landing_time is not None)
            else 0.0
        )

        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=raw_score,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            partial_progress=0.0,
            metrics={
                "snow_mu": round(self._snow_mu, 4),
                "taken_off": self.taken_off,
                "landed": self.landed,
                "air_time_s": air_time_s,
                "peak_air_height_m": round(self.peak_air_height_m, 3),
                "air_yaw_deg": round(air_yaw_deg, 1),
                "air_pitch_deg": round(air_pitch_deg, 1),
                "air_rotation_deg": round(air_rotation_deg, 1),
                "min_grab_dist_m": round(self.min_grab_dist_m, 3) if self.min_grab_dist_m < 9.0 else None,
                "max_air_knee_rad": round(self.max_air_knee_rad, 3),
                "settle_mean_tilt_deg": round(settle_mean_tilt, 1),
                "max_abs_y_m": round(self.max_abs_y_m, 3),
                "landing_x_m": round(self.landing_x_m, 2) if self.landing_x_m is not None else None,
                "score_breakdown": breakdown if valid else None,
            },
        )


EVENT_CLS = FreestyleSkiingEvent
