"""Olympic Golf Long Drive event (Unitree G1 43-DoF + 3D driver + dimpled-ball aerodynamics)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import (
    ProjectileAeroHook,
    WindField,
    add_weld_equality,
)
from olympics.core.robot_loader import (
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

# Official golf ball physical parameters (USGA / R&A regulation)
BALL_RADIUS = 0.02135  # m (42.7 mm diameter)
BALL_MASS = 0.0459  # kg (45.9 g)
TEE_TOP_Z = 0.055  # m (55 mm driver tee height)

# Fairway & tee box geometry
FAIRWAY_HALF_WIDTH = 12.0  # m (24 m wide fairway: y in [-12, +12])
FAIRWAY_LENGTH = 200.0  # m
MIN_CARRY_X = 1.0  # m (minimum forward carry past tee line)
TEE_BOX_X_RANGE = (-0.80, 1.20)
TEE_BOX_Y_RANGE = (-0.60, 1.40)
TORSO_FALL_Z = 0.38  # m

# G1-scaled driver club geometry & stance alignment
GOLFER_XY = (0.359139, 0.473940)
GOLFER_YAW = -1.980949  # rad (-113.5 deg, natural right-handed driver alignment)
CLUB_SHAFT_LEN = 0.819926  # m (G1-scaled driver length)
CLUB_LOFT_RAD = math.radians(17.0)
CLUB_GRIP_RELPOSE_POS = (0.075, 0.0, -0.01)
CLUB_GRIP_RELPOSE_QUAT = (-0.280575, 0.605190, 0.669657, -0.326470)

# Dimpled golf ball aerodynamics (USGA dimpled sphere Cd0 ~ 0.24 + Magnus backspin lift)
BALL_CD0 = 0.24
BALL_SPIN_LIFT_COEFF = 0.060
BALL_SPIN_DECAY_TORQUE_COEFF = 5.0e-7  # realistic ~17 s aerodynamic spin decay time constant


class GolfDriveEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="golf_drive",
        name="Golf Long Drive",
        category="precision",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=8.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=30.0,
        silver_threshold=80.0,
        gold_threshold=120.0,
        world_record_anchor=175.0,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Olympic Golf Long Drive: swing a G1-scaled "
            "driver club from the tee box to strike a regulation 45.9 g freejoint golf ball "
            "down a 24 m wide fairway with dimpled-ball drag, Magnus backspin lift, and wind."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.wind = WindField()
        self.aero = ProjectileAeroHook(
            body_name="golf_ball",
            ref_area=math.pi * BALL_RADIUS * BALL_RADIUS,
            cd0=BALL_CD0,
            cd_alpha2=0.0,
            cl_alpha=0.0,
            cm_alpha=0.0,
            spin_lift_coeff=BALL_SPIN_LIFT_COEFF,
            wind=self.wind,
        )
        self.struck: bool = False
        self.strike_time: float | None = None
        self.launch_speed: float = 0.0
        self.launch_angle_deg: float = 0.0
        self.launch_backspin_rps: float = 0.0
        self.peak_clubhead_speed: float = 0.0
        self.max_ball_height: float = 0.0
        self.impact_pos: np.ndarray | None = None
        self.impact_time: float | None = None
        self._prev_clubhead_pos: np.ndarray | None = None
        self._clubhead_vel: np.ndarray = np.zeros(3, dtype=np.float64)

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Fairway & range ground plane (bit 0 = G1 feet + golf ball landing)
        floor = spec.worldbody.add_geom()
        floor.name = "fairway_turf_mat"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [240.0, 45.0, 0.1]
        floor.rgba = [0.16, 0.36, 0.17, 1.0]  # Deep rough green outside fairway
        floor.friction = [0.95, 0.01, 0.001]
        floor.contype = 1
        floor.conaffinity = 1

        # Mowed striped fairway turf (x in [1, 200], y in [-12, +12], purely visual)
        stripe_w = 10.0
        n_stripes = int(FAIRWAY_LENGTH / stripe_w)
        for i in range(n_stripes):
            x0 = MIN_CARRY_X + i * stripe_w
            stripe = spec.worldbody.add_geom()
            stripe.name = f"fairway_stripe_{i}"
            stripe.type = mujoco.mjtGeom.mjGEOM_BOX
            stripe.size = [stripe_w * 0.5, FAIRWAY_HALF_WIDTH, 0.0015]
            stripe.pos = [x0 + stripe_w * 0.5, 0.0, 0.0015]
            stripe.rgba = (
                [0.24, 0.56, 0.24, 1.0] if i % 2 == 0 else [0.20, 0.49, 0.21, 1.0]
            )
            stripe.contype = 0
            stripe.conaffinity = 0

        # Manicured tee box pad (x in [-0.80, 1.20], y in [-0.60, 1.40], purely visual)
        tee_cx = 0.5 * (TEE_BOX_X_RANGE[0] + TEE_BOX_X_RANGE[1])
        tee_cy = 0.5 * (TEE_BOX_Y_RANGE[0] + TEE_BOX_Y_RANGE[1])
        tee_hx = 0.5 * (TEE_BOX_X_RANGE[1] - TEE_BOX_X_RANGE[0])
        tee_hy = 0.5 * (TEE_BOX_Y_RANGE[1] - TEE_BOX_Y_RANGE[0])
        tee_pad = spec.worldbody.add_geom()
        tee_pad.name = "tee_box_pad"
        tee_pad.type = mujoco.mjtGeom.mjGEOM_BOX
        tee_pad.size = [tee_hx, tee_hy, 0.002]
        tee_pad.pos = [tee_cx, tee_cy, 0.002]
        tee_pad.rgba = [0.26, 0.58, 0.28, 1.0]
        tee_pad.contype = 0
        tee_pad.conaffinity = 0

        # Crisp white tee box perimeter border lines
        for bname, bpos, bsize in (
            ("tee_border_front", [TEE_BOX_X_RANGE[1], tee_cy, 0.003], [0.02, tee_hy, 0.0015]),
            ("tee_border_back", [TEE_BOX_X_RANGE[0], tee_cy, 0.003], [0.02, tee_hy, 0.0015]),
            ("tee_border_left", [tee_cx, TEE_BOX_Y_RANGE[1], 0.003], [tee_hx, 0.02, 0.0015]),
            ("tee_border_right", [tee_cx, TEE_BOX_Y_RANGE[0], 0.003], [tee_hx, 0.02, 0.0015]),
        ):
            border = spec.worldbody.add_geom()
            border.name = bname
            border.type = mujoco.mjtGeom.mjGEOM_BOX
            border.pos = bpos
            border.size = bsize
            border.rgba = [0.95, 0.95, 0.95, 0.9]
            border.contype = 0
            border.conaffinity = 0

        # Olympic gold teeing-ground markers flanking the tee line
        for side, my in (("left", 1.25), ("right", -0.45)):
            mk = spec.worldbody.add_geom()
            mk.name = f"tee_marker_{side}"
            mk.type = mujoco.mjtGeom.mjGEOM_SPHERE
            mk.size = [0.045, 0.0, 0.0]
            mk.pos = [0.0, my, 0.045]
            mk.rgba = [0.92, 0.72, 0.12, 1.0]
            mk.contype = 0
            mk.conaffinity = 0

        # Out-of-bounds white boundary lines & white OB stakes flanking the 24 m fairway
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ob_line = spec.worldbody.add_geom()
            ob_line.name = f"ob_line_{side}"
            ob_line.type = mujoco.mjtGeom.mjGEOM_BOX
            ob_line.size = [FAIRWAY_LENGTH * 0.5, 0.08, 0.003]
            ob_line.pos = [MIN_CARRY_X + FAIRWAY_LENGTH * 0.5, sign * FAIRWAY_HALF_WIDTH, 0.003]
            ob_line.rgba = [0.96, 0.96, 0.96, 1.0]
            ob_line.contype = 0
            ob_line.conaffinity = 0

            for stake_x in range(15, int(FAIRWAY_LENGTH) + 1, 15):
                stake = spec.worldbody.add_geom()
                stake.name = f"ob_stake_{side}_{stake_x}m"
                stake.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                stake.size = [0.04, 0.35, 0.0]
                stake.pos = [float(stake_x), sign * (FAIRWAY_HALF_WIDTH + 0.25), 0.35]
                stake.rgba = [0.97, 0.97, 0.97, 1.0]
                stake.contype = 0
                stake.conaffinity = 0

        # Distance grid lines across fairway (25 m .. 175 m) + medal threshold accents
        for dist, rgba in (
            (25.0, [0.95, 0.95, 0.95, 0.65]),
            (30.0, [0.80, 0.50, 0.20, 0.85]),  # Bronze 30 m
            (50.0, [0.95, 0.95, 0.95, 0.75]),
            (75.0, [0.95, 0.95, 0.95, 0.75]),
            (80.0, [0.78, 0.80, 0.84, 0.85]),  # Silver 80 m
            (100.0, [0.95, 0.95, 0.95, 0.85]),
            (120.0, [0.95, 0.78, 0.16, 0.90]),  # Gold 120 m
            (150.0, [0.95, 0.95, 0.95, 0.80]),
            (175.0, [0.95, 0.30, 0.22, 0.90]),  # WR anchor 175 m
        ):
            bar = spec.worldbody.add_geom()
            bar.name = f"dist_mark_{int(dist)}m"
            bar.type = mujoco.mjtGeom.mjGEOM_BOX
            bar.size = [0.06, FAIRWAY_HALF_WIDTH, 0.0025]
            bar.pos = [dist, 0.0, 0.003]
            bar.rgba = rgba
            bar.contype = 0
            bar.conaffinity = 0

        # Visual golf tee stem at (0, 0) + frictionless 4-point cradle supporting the ball
        tee_stem = spec.worldbody.add_geom()
        tee_stem.name = "golf_tee_stem"
        tee_stem.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        tee_stem.size = [0.004, TEE_TOP_Z * 0.5, 0.0]
        tee_stem.pos = [0.0, 0.0, TEE_TOP_Z * 0.5]
        tee_stem.rgba = [0.95, 0.92, 0.82, 1.0]
        tee_stem.contype = 0
        tee_stem.conaffinity = 0

        tee_head = spec.worldbody.add_geom()
        tee_head.name = "golf_tee_cup_visual"
        tee_head.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        tee_head.size = [0.0085, 0.003, 0.0]
        tee_head.pos = [0.0, 0.0, TEE_TOP_Z - 0.001]
        tee_head.rgba = [0.95, 0.92, 0.82, 1.0]
        tee_head.contype = 0
        tee_head.conaffinity = 0

        for i in range(4):
            ang = i * (0.5 * math.pi) + 0.25 * math.pi
            cup = spec.worldbody.add_geom()
            cup.name = f"tee_cup_{i}"
            cup.type = mujoco.mjtGeom.mjGEOM_SPHERE
            cup.size = [0.003, 0.0, 0.0]
            cup.pos = [0.007 * math.cos(ang), 0.007 * math.sin(ang), TEE_TOP_Z + 0.0005]
            cup.rgba = [0.95, 0.92, 0.82, 0.0]
            cup.contype = 16
            cup.conaffinity = 16

            tp = spec.add_pair()
            tp.geomname1 = f"tee_cup_{i}"
            tp.geomname2 = "golf_ball_geom"
            tp.condim = 1  # Frictionless perch so ball lifts cleanly with pure clubface spin

        # Regulation freejoint golf ball (45.9 g, radius 21.35 mm)
        ball_body = spec.worldbody.add_body()
        ball_body.name = "golf_ball"
        ball_body.pos = [0.0, 0.0, TEE_TOP_Z + BALL_RADIUS + 0.001]
        ball_fj = ball_body.add_freejoint()
        ball_fj.name = "ball_freejoint"

        ball_geom = ball_body.add_geom()
        ball_geom.name = "golf_ball_geom"
        ball_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        ball_geom.size = [BALL_RADIUS, 0.0, 0.0]
        ball_geom.mass = BALL_MASS
        ball_geom.rgba = [0.98, 0.98, 0.95, 1.0]
        ball_geom.friction = [0.45, 0.01, 0.005]
        ball_geom.solref = [0.010, 0.85]
        # Collides with fairway_turf_mat (bit 0), clubhead_geom (bit 3), and tee_cup (bit 4)
        ball_geom.contype = 25
        ball_geom.conaffinity = 25

        # Soft-turf contact pair for ball landing (prevents unphysical rolling spin blowup)
        fp = spec.add_pair()
        fp.geomname1 = "fairway_turf_mat"
        fp.geomname2 = "golf_ball_geom"
        fp.condim = 3
        fp.solref = [0.008, 0.88]
        fp.solimp = [0.92, 0.97, 0.002, 0.5, 2.0]
        fp.friction = [0.005, 0.005, 0.001, 0.0001, 0.0001]

        # G1-scaled 3D golf driver club (grip + graphite shaft + lofted titanium clubhead)
        club_body = spec.worldbody.add_body()
        club_body.name = "golf_club"
        club_body.pos = [0.0, 0.5, 0.65]
        club_fj = club_body.add_freejoint()
        club_fj.name = "club_freejoint"

        grip_geom = club_body.add_geom()
        grip_geom.name = "club_grip"
        grip_geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        grip_geom.fromto = [0.0, 0.0, 0.14, 0.0, 0.0, -0.06]
        grip_geom.size = [0.013, 0.0, 0.0]
        grip_geom.mass = 0.03
        grip_geom.rgba = [0.12, 0.12, 0.14, 1.0]
        grip_geom.contype = 0
        grip_geom.conaffinity = 0

        shaft_geom = club_body.add_geom()
        shaft_geom.name = "club_shaft"
        shaft_geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        shaft_geom.fromto = [0.0, 0.0, -0.06, 0.0, 0.0, -CLUB_SHAFT_LEN]
        shaft_geom.size = [0.006, 0.0, 0.0]
        shaft_geom.mass = 0.03
        shaft_geom.rgba = [0.22, 0.25, 0.30, 1.0]
        shaft_geom.contype = 0
        shaft_geom.conaffinity = 0

        loft_quat = [
            math.cos(-0.5 * CLUB_LOFT_RAD),
            0.0,
            math.sin(-0.5 * CLUB_LOFT_RAD),
            0.0,
        ]
        head_geom = club_body.add_geom()
        head_geom.name = "clubhead_geom"
        head_geom.type = mujoco.mjtGeom.mjGEOM_BOX
        head_geom.pos = [0.0, 0.0, -CLUB_SHAFT_LEN]
        head_geom.size = [0.055, 0.092, 0.054]  # Generous 11 cm collision thickness (zero tunneling)
        head_geom.quat = loft_quat
        head_geom.mass = 0.14
        head_geom.rgba = [0.14, 0.16, 0.22, 1.0]
        head_geom.contype = 8
        head_geom.conaffinity = 8

        # Brushed silver driver striking face visual insert
        face_vis = club_body.add_geom()
        face_vis.name = "clubhead_face_visual"
        face_vis.type = mujoco.mjtGeom.mjGEOM_BOX
        face_vis.pos = [0.052, 0.0, -CLUB_SHAFT_LEN + 0.015]
        face_vis.size = [0.004, 0.084, 0.046]
        face_vis.quat = loft_quat
        face_vis.mass = 0.001
        face_vis.rgba = [0.82, 0.85, 0.90, 1.0]
        face_vis.contype = 0
        face_vis.conaffinity = 0

        # Titanium driver face - golf ball contact pair (realistic elastic COR + clean backspin)
        impact_pair = spec.add_pair()
        impact_pair.geomname1 = "clubhead_geom"
        impact_pair.geomname2 = "golf_ball_geom"
        impact_pair.condim = 3
        impact_pair.solref = [0.006, 0.18]
        impact_pair.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        impact_pair.friction = [0.028, 0.028, 0.001, 0.0001, 0.0001]

        # Equality weld securing the golf driver grip cleanly to G1's right hand
        add_weld_equality(
            spec,
            name="club_grip_right",
            body1="right_wrist_yaw_link",
            body2="golf_club",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=CLUB_GRIP_RELPOSE_POS,
            relpose_quat=CLUB_GRIP_RELPOSE_QUAT,
            torquescale=1.0,
        )

        # Broadcast & analysis cameras
        add_lookat_camera(spec, "broadcast", pos=(-2.4, -2.2, 1.85), target=(6.0, 0.0, 1.1))
        add_lookat_camera(spec, "side", pos=(0.3, -2.9, 1.2), target=(0.2, 0.3, 0.75))
        add_lookat_camera(spec, "top", pos=(50.0, 0.0, 82.0), target=(50.0, 0.0, 0.0))

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 4242)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=1.5,
            max_cross=1.0,
            max_gust=0.3,
        )
        self.aero.wind = self.wind

        # Realistic slight initial stance perturbation on non-nominal seeds
        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.015, 0.015))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.015, 0.015))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.025, 0.025))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.005

        reset_g1_pose(
            model,
            data,
            xy=(GOLFER_XY[0] + dx, GOLFER_XY[1] + dy),
            z=0.793,
            yaw=GOLFER_YAW + dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )
        mujoco.mj_forward(model, data)

        # Snap golf club cleanly to exact right-wrist weld pose before stepping
        rwid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        club_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "club_freejoint")
        if rwid >= 0 and club_jnt >= 0:
            qadr = int(model.jnt_qposadr[club_jnt])
            wmat = data.xmat[rwid].reshape(3, 3)
            rel_mat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rel_mat, np.asarray(CLUB_GRIP_RELPOSE_QUAT, dtype=np.float64))
            club_mat = wmat @ rel_mat.reshape(3, 3)
            club_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(club_quat, club_mat.reshape(9))
            data.qpos[qadr : qadr + 3] = data.xpos[rwid] + wmat @ np.asarray(
                CLUB_GRIP_RELPOSE_POS, dtype=np.float64
            )
            data.qpos[qadr + 3 : qadr + 7] = club_quat
            mujoco.mj_forward(model, data)

        cgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "clubhead_geom")
        self._prev_clubhead_pos = (
            data.geom_xpos[cgid].copy() if cgid >= 0 else np.zeros(3, dtype=np.float64)
        )
        self._clubhead_vel = np.zeros(3, dtype=np.float64)

        self.struck = False
        self.strike_time = None
        self.launch_speed = 0.0
        self.launch_angle_deg = 0.0
        self.launch_backspin_rps = 0.0
        self.peak_clubhead_speed = 0.0
        self.max_ball_height = TEE_TOP_Z + BALL_RADIUS
        self.impact_pos = None
        self.impact_time = None

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        ball_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "golf_ball")
        if ball_bid < 0:
            return
        in_flight = self.struck and self.impact_pos is None
        if in_flight:
            self.aero.apply(model, data, active=True)
            # Replace ProjectileAeroHook's heavy-implement spin damping (-0.002*speed*omega)
            # with realistic dimpled golf ball aerodynamic spin decay (I = 8.37e-6 kg*m^2)
            omega = data.cvel[ball_bid, 0:3]
            data.xfrc_applied[ball_bid, 3:6] = -BALL_SPIN_DECAY_TORQUE_COEFF * omega
        elif self.impact_pos is not None:
            # Realistic turf grass friction & spin damping after first fairway landing
            vel = data.cvel[ball_bid, 3:6]
            omega = data.cvel[ball_bid, 0:3]
            data.xfrc_applied[ball_bid, 0:3] += -0.15 * vel
            data.xfrc_applied[ball_bid, 3:6] += -5.0e-5 * omega

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        ball_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "golf_ball")
        cgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "clubhead_geom")
        torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        ball_pos = data.xpos[ball_bid]
        ball_vel = data.cvel[ball_bid, 3:6]
        ball_omega = data.cvel[ball_bid, 0:3]
        self.max_ball_height = max(self.max_ball_height, float(ball_pos[2]))

        # Track clubhead velocity
        if cgid >= 0:
            hpos = data.geom_xpos[cgid].copy()
            if self._prev_clubhead_pos is not None:
                self._clubhead_vel = (hpos - self._prev_clubhead_pos) / float(model.opt.timestep)
                self.peak_clubhead_speed = max(
                    self.peak_clubhead_speed, float(np.linalg.norm(self._clubhead_vel))
                )
            self._prev_clubhead_pos = hpos

        # Detect ball strike (leaves tee perch cleanly)
        if not self.struck and float(math.hypot(ball_pos[0], ball_pos[1])) > 0.08:
            self.struck = True
            self.strike_time = float(data.time)
            self.launch_speed = float(np.linalg.norm(ball_vel))
            horiz = float(math.hypot(ball_vel[0], ball_vel[1]))
            self.launch_angle_deg = float(math.degrees(math.atan2(float(ball_vel[2]), max(horiz, 1e-6))))
            self.launch_backspin_rps = float(-ball_omega[1])

        # Check TEE_BOX_FALL_FOUL: athlete falls or leaves the tee box during swing/follow-through
        if torso_bid >= 0 and float(data.xpos[torso_bid, 2]) < TORSO_FALL_Z:
            self.record_foul(
                "TEE_BOX_FALL_FOUL",
                f"Athlete torso fell below {TORSO_FALL_Z:.2f} m (z={data.xpos[torso_bid, 2]:.2f} m)",
            )
        if pelvis_bid >= 0:
            px, py = float(data.xpos[pelvis_bid, 0]), float(data.xpos[pelvis_bid, 1])
            if not (
                TEE_BOX_X_RANGE[0] <= px <= TEE_BOX_X_RANGE[1]
                and TEE_BOX_Y_RANGE[0] <= py <= TEE_BOX_Y_RANGE[1]
            ):
                self.record_foul(
                    "TEE_BOX_FALL_FOUL",
                    f"Athlete left tee box at ({px:.2f}, {py:.2f})",
                )
        for site_name in ("left_foot", "right_foot"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if sid >= 0:
                fpos = data.site_xpos[sid]
                if fpos[2] < 0.08 and not (
                    TEE_BOX_X_RANGE[0] <= float(fpos[0]) <= TEE_BOX_X_RANGE[1]
                    and TEE_BOX_Y_RANGE[0] <= float(fpos[1]) <= TEE_BOX_Y_RANGE[1]
                ):
                    self.record_foul(
                        "TEE_BOX_FALL_FOUL",
                        f"{site_name} stepped outside tee box at ({fpos[0]:.2f}, {fpos[1]:.2f})",
                    )

        # Detect first ground/fairway carry impact after strike
        if (
            self.struck
            and self.impact_pos is None
            and self.strike_time is not None
            and (data.time - self.strike_time) > 0.06
            and float(ball_pos[2]) <= BALL_RADIUS + 0.015
        ):
            self.impact_pos = ball_pos.copy()
            self.impact_time = float(data.time)
            if abs(float(ball_pos[1])) > FAIRWAY_HALF_WIDTH or float(ball_pos[0]) <= MIN_CARRY_X:
                self.record_foul(
                    "OUT_OF_BOUNDS_FOUL",
                    f"Ball landed out of bounds at ({ball_pos[0]:.2f}, {ball_pos[1]:.2f})",
                )

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        ball_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "golf_ball")
        cgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "clubhead_geom")
        obs["ball_pos"] = data.xpos[ball_bid].copy()
        obs["ball_vel"] = data.cvel[ball_bid, 3:6].copy()
        obs["ball_spin"] = data.cvel[ball_bid, 0:3].copy()
        obs["clubhead_pos"] = (
            data.geom_xpos[cgid].copy() if cgid >= 0 else np.zeros(3, dtype=np.float64)
        )
        obs["clubhead_vel"] = self._clubhead_vel.copy()
        obs["tee_pos"] = np.array([0.0, 0.0, TEE_TOP_Z + BALL_RADIUS], dtype=np.float64)
        obs["struck"] = np.array([1.0 if self.struck else 0.0], dtype=np.float64)
        obs["fairway_half_width"] = np.array([FAIRWAY_HALF_WIDTH], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        return bool(self.impact_time is not None and (data.time - self.impact_time) >= 0.35)

    def get_hud_lines(self) -> list[str]:
        state = "LANDED" if self.impact_pos is not None else ("IN FLIGHT" if self.struck else "ADDRESS")
        if self.impact_pos is not None:
            carry = max(0.0, float(self.impact_pos[0]))
            lat = float(self.impact_pos[1])
            return [
                f"state={state} | carry={carry:.2f} m (y={lat:+.2f} m) | v0={self.launch_speed:.1f} m/s"
            ]
        return [
            f"state={state} | v_club={self.peak_clubhead_speed:.1f} m/s | v0={self.launch_speed:.1f} m/s"
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if not self.struck or self.impact_pos is None:
            self.record_foul(
                "NO_STRIKE_FOUL",
                "Golf ball was never struck cleanly onto the range before time limit",
            )

        raw_carry = max(0.0, float(self.impact_pos[0])) if self.impact_pos is not None else 0.0
        valid = (not self.has_foul()) and (self.impact_pos is not None) and raw_carry > MIN_CARRY_X

        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=round(raw_carry, 4) if valid else 0.0,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics={
                "strike_time": self.strike_time,
                "launch_speed_mps": round(self.launch_speed, 3),
                "launch_angle_deg": round(self.launch_angle_deg, 2),
                "launch_backspin_rps": round(self.launch_backspin_rps, 2),
                "peak_clubhead_speed_mps": round(self.peak_clubhead_speed, 3),
                "max_ball_height_m": round(self.max_ball_height, 3),
                "impact_xy": self.impact_pos[:2].tolist() if self.impact_pos is not None else None,
            },
        )


EVENT_CLS = GolfDriveEvent
