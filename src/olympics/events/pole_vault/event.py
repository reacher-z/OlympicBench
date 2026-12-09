"""Olympic Pole Vault event (Unitree G1 43-DoF + 7-segment elastic vaulting pole)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import (
    GripWeldHook,
    ProjectileAeroHook,
    WindField,
    add_weld_equality,
    set_joint_damping,
    set_joint_stiffness,
)
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    get_g1_stand_ctrl,
    load_g1_spec,
    reset_g1_pose,
)

# Arena geometry constants
H_BAR = 0.60  # Base crossbar height on pegs (m)
BAR_X = 0.35  # Crossbar & upright standards plane (m)
UPRIGHT_Y = 1.40  # Upright standard lateral offset (m)
BAR_HALF_SPAN = 1.35  # Legal lateral crossing span between standards (m)
BAR_KNOCK_TOL = 0.05  # Crossbar knocked threshold (bar_z < H_BAR - 0.05)
BAR_STABILITY_S = 0.60  # Required post-crossing crossbar intact duration (s)

MAT_X_MIN = 0.45
MAT_X_MAX = 3.20
MAT_HALF_Y = 1.50
MAT_TOP_Z = 0.25

PLANT_X_MIN = -0.25
PLANT_X_MAX = 0.20
PLANT_HALF_Y = 0.45
PLANT_Z_MAX = 0.20

# 7-segment elastic vaulting pole parameters
POLE_N_SEG = 7
POLE_SEG_LEN = 0.14
POLE_REAR_OVERHANG = 0.35
POLE_STIFFNESS = 220.0
POLE_DAMPING = 0.90
POLE_ARMATURE = 0.04
POLE_GRIP_DEG = 50.0
POLE_TORQUESCALE = 0.18
ATHLETE_X_START = -0.95


class PoleVaultEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="pole_vault",
        name="Pole Vault",
        category="jumping",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=3.2,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=0.65,
        silver_threshold=0.88,
        gold_threshold=1.00,
        world_record_anchor=1.20,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) pole vault with a real 7-segment spring-loaded "
            "elastic pole, recessed plant box, bilateral releasable hand welds, knockable "
            "physical crossbar, and soft landing mat."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.grip_right = GripWeldHook("pole_grip_right", one_shot_release=True)
        self.grip_left = GripWeldHook("pole_grip_left", one_shot_release=True)
        self.wind = WindField()
        self.aero = ProjectileAeroHook(
            body_name="torso_link",
            ref_area=0.30,
            cd0=0.95,
            cd_alpha2=0.0,
            cl_alpha=0.0,
            cm_alpha=0.0,
            wind=self.wind,
        )
        self._release_cmd: float = 0.0

        # Cached model IDs (initialized in on_reset)
        self._tip_sid: int = -1
        self._bar_bid: int = -1
        self._pelvis_bid: int = -1
        self._pole_root_bid: int = -1
        self._g1_body_ids: list[int] = []
        self._bend_qpos_adrs: list[int] = []

        # Attempt tracking state
        self.pole_planted: bool = False
        self.plant_time: float | None = None
        self.bar_knocked: bool = False
        self.bar_knock_time: float | None = None
        self.max_elastic_energy_j: float = 0.0
        self.max_pole_bend_rad: float = 0.0
        self.max_pelvis_z: float = 0.0
        self.landed_on_mat: bool = False
        self.land_time: float | None = None
        self._min_cross_z: float = float("inf")
        self._crossed_bodies: set[int] = set()
        self._all_crossed_time: float | None = None
        self._crossed_outside_uprights: bool = False
        self._prev_x: np.ndarray = np.zeros(0, dtype=np.float64)
        self._prev_z: np.ndarray = np.zeros(0, dtype=np.float64)
        self._prev_y: np.ndarray = np.zeros(0, dtype=np.float64)

    def configure_extra_actions(self) -> tuple[np.ndarray, np.ndarray]:
        # Extra channel [43]: bilateral pole release command (>0.5 releases both hands)
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
        add_standard_stadium_lighting(spec)

        # Stadium base ground plane recessed at z=-0.10 so the plant box sits genuinely below grade
        base_floor = spec.worldbody.add_geom()
        base_floor.name = "base_ground"
        base_floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        base_floor.size = [30.0, 30.0, 0.1]
        base_floor.pos = [0.0, 0.0, -0.10]
        base_floor.rgba = [0.22, 0.48, 0.25, 1.0]

        # Track runway (x < -0.26, top flush at z = 0.0)
        runway = spec.worldbody.add_geom()
        runway.name = "runway"
        runway.type = mujoco.mjtGeom.mjGEOM_BOX
        runway.size = [4.87, 1.50, 0.05]
        runway.pos = [-5.13, 0.0, -0.05]
        runway.rgba = [0.72, 0.26, 0.20, 1.0]
        runway.friction = [1.5, 0.01, 0.002]

        # Runway white sideline markings (visual only)
        for side, sy in (("left", 1.0), ("right", -1.0)):
            stripe = spec.worldbody.add_geom()
            stripe.name = f"runway_line_{side}"
            stripe.type = mujoco.mjtGeom.mjGEOM_BOX
            stripe.size = [4.85, 0.03, 0.002]
            stripe.pos = [-5.13, sy * 1.42, 0.002]
            stripe.rgba = [0.96, 0.96, 0.96, 1.0]
            stripe.contype = 0
            stripe.conaffinity = 0

        # Flanking runway slabs around the recessed plant box trough (|y| > 0.35)
        for side, sy in (("left", 1.0), ("right", -1.0)):
            slab = spec.worldbody.add_geom()
            slab.name = f"box_flank_{side}"
            slab.type = mujoco.mjtGeom.mjGEOM_BOX
            slab.size = [0.355, 1.15, 0.05]
            slab.pos = [0.095, sy * (0.35 + 1.15), -0.05]
            slab.rgba = [0.72, 0.26, 0.20, 1.0]
            slab.friction = [1.2, 0.01, 0.002]

        # Recessed plant box slide ramp sloping down into the back stopper pocket
        ramp = spec.worldbody.add_geom()
        ramp.name = "plant_box_ramp"
        ramp.type = mujoco.mjtGeom.mjGEOM_BOX
        ramp.size = [0.17, 0.35, 0.015]
        ramp_ang = math.atan2(0.09, 0.32)
        ramp.pos = [-0.10, 0.0, -0.06]
        ramp.quat = [math.cos(ramp_ang * 0.5), 0.0, math.sin(ramp_ang * 0.5), 0.0]
        ramp.rgba = [0.58, 0.62, 0.66, 1.0]
        ramp.friction = [0.15, 0.01, 0.002]

        # Angled steel stopper wall at x ~ 0.10 forming a 105-deg pocket that catches the pole tip
        stopper = spec.worldbody.add_geom()
        stopper.name = "plant_box_stopper"
        stopper.type = mujoco.mjtGeom.mjGEOM_BOX
        stopper.size = [0.04, 0.36, 0.14]
        stop_ang = math.radians(15.0)
        stopper.pos = [0.10, 0.0, 0.0]
        stopper.quat = [math.cos(stop_ang * 0.5), 0.0, math.sin(stop_ang * 0.5), 0.0]
        stopper.rgba = [0.34, 0.38, 0.44, 1.0]
        stopper.friction = [2.2, 0.03, 0.005]

        # Ground slab beneath landing mat
        post_slab = spec.worldbody.add_geom()
        post_slab.name = "mat_base_ground"
        post_slab.type = mujoco.mjtGeom.mjGEOM_BOX
        post_slab.size = [4.0, 3.0, 0.05]
        post_slab.pos = [4.1, 0.0, -0.05]
        post_slab.rgba = [0.22, 0.48, 0.25, 1.0]

        # Soft Olympic landing mat (x in [0.45, 3.20], y in [-1.50, +1.50], top z = 0.25)
        mat = spec.worldbody.add_geom()
        mat.name = "landing_mat"
        mat.type = mujoco.mjtGeom.mjGEOM_BOX
        mat.size = [(MAT_X_MAX - MAT_X_MIN) * 0.5, MAT_HALF_Y, MAT_TOP_Z * 0.5]
        mat.pos = [(MAT_X_MIN + MAT_X_MAX) * 0.5, 0.0, MAT_TOP_Z * 0.5]
        mat.rgba = [0.16, 0.34, 0.72, 1.0]
        mat.friction = [1.2, 0.02, 0.005]
        mat.solref = [0.04, 0.85]
        mat.solimp = [0.7, 0.92, 0.02, 0.5, 2.0]

        # Upright standards & crossbar pegs at (x = 0.35, y = ±1.40)
        for side, sy in (("left", 1.0), ("right", -1.0)):
            std = spec.worldbody.add_geom()
            std.name = f"standard_{side}"
            std.type = mujoco.mjtGeom.mjGEOM_BOX
            std.size = [0.03, 0.03, 1.50]
            std.pos = [BAR_X, sy * UPRIGHT_Y, 1.50]
            std.rgba = [0.84, 0.86, 0.90, 1.0]

            peg = spec.worldbody.add_geom()
            peg.name = f"peg_{side}"
            peg.type = mujoco.mjtGeom.mjGEOM_BOX
            peg.size = [0.025, 0.045, 0.008]
            peg.pos = [BAR_X, sy * 1.33, H_BAR - 0.015 - 0.008]
            peg.rgba = [0.25, 0.28, 0.32, 1.0]
            peg.friction = [0.25, 0.005, 0.001]

        # Real physical knockable crossbar resting freely on the pegs at H_BAR = 0.60 m
        bar_body = spec.worldbody.add_body()
        bar_body.name = "crossbar"
        bar_body.pos = [BAR_X, 0.0, H_BAR]
        bar_fj = bar_body.add_freejoint()
        bar_fj.name = "crossbar_freejoint"

        bar_geom = bar_body.add_geom()
        bar_geom.name = "crossbar_geom"
        bar_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        bar_geom.size = [0.014, 1.31, 0.0]
        bar_geom.quat = [math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0]
        bar_geom.mass = 0.28
        bar_geom.rgba = [0.94, 0.24, 0.18, 1.0]
        bar_geom.friction = [0.25, 0.005, 0.001]
        bar_geom.solref = [0.015, 1.0]

        for side, sy in (("left", 1.0), ("right", -1.0)):
            end = bar_body.add_geom()
            end.name = f"crossbar_end_{side}"
            end.type = mujoco.mjtGeom.mjGEOM_BOX
            end.size = [0.016, 0.035, 0.015]
            end.pos = [0.0, sy * 1.33, 0.0]
            end.mass = 0.04
            end.rgba = [0.96, 0.96, 0.96, 1.0]
            end.friction = [0.25, 0.005, 0.001]
            end.solref = [0.015, 1.0]

        # Real flexible 7-segment elastic vaulting pole (spring-loaded hinge joints store & release strain energy)
        parent = spec.worldbody
        for i in range(POLE_N_SEG):
            seg = parent.add_body()
            seg.name = f"pole_seg_{i}"
            if i == 0:
                seg.pos = [-1.0, 0.0, 1.0]
                pfj = seg.add_freejoint()
                pfj.name = "pole_freejoint"
            else:
                seg.pos = [POLE_SEG_LEN, 0.0, 0.0]
                jnt = seg.add_joint()
                jnt.name = f"pole_bend_{i}"
                jnt.type = mujoco.mjtJoint.mjJNT_HINGE
                jnt.axis = [0.0, 1.0, 0.0]
                set_joint_stiffness(jnt, POLE_STIFFNESS)
                set_joint_damping(jnt, POLE_DAMPING)
                jnt.armature = POLE_ARMATURE
                jnt.range = [-0.65, 0.65]
                jnt.limited = mujoco.mjtLimited.mjLIMITED_TRUE

            geom = seg.add_geom()
            geom.name = f"pole_geom_{i}"
            geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            geom.fromto = [-POLE_REAR_OVERHANG if i == 0 else 0.0, 0.0, 0.0, POLE_SEG_LEN, 0.0, 0.0]
            geom.size = [0.018, 0.0, 0.0]
            geom.mass = 0.14 if i == 0 else 0.07
            if i == 0:
                geom.rgba = [0.16, 0.18, 0.22, 1.0]  # Grip tape section
            elif i == POLE_N_SEG - 1:
                geom.rgba = [0.18, 0.18, 0.20, 1.0]  # Rubber plant plug
            else:
                geom.rgba = [0.95, 0.78, 0.14, 1.0]  # Fiberglass yellow shaft
            geom.friction = [2.2, 0.03, 0.005] if i == POLE_N_SEG - 1 else [0.3, 0.01, 0.005]
            geom.solref = [0.018, 1.0]
            # Collides with ground, plant box, and crossbar (bit 0) without finger self-collision explosions
            geom.contype = 4
            geom.conaffinity = 1

            if i == POLE_N_SEG - 1:
                tip = seg.add_site()
                tip.name = "pole_tip"
                tip.pos = [POLE_SEG_LEN, 0.0, 0.0]
                tip.size = [0.025, 0.025, 0.025]
                tip.rgba = [0.95, 0.25, 0.20, 0.85]
            parent = seg

        # Mirror-symmetric bilateral hand welds holding pole_seg_0 (released cleanly via action[43] > 0.5)
        grip_q = (
            math.cos(math.radians(POLE_GRIP_DEG * 0.5)),
            0.0,
            math.sin(math.radians(POLE_GRIP_DEG * 0.5)),
            0.0,
        )
        eq_r = add_weld_equality(
            spec,
            name="pole_grip_right",
            body1="right_wrist_roll_link",
            body2="pole_seg_0",
            anchor1=(0.0, -0.08, 0.0),
            relpose_pos=(0.115, 0.0, -0.01),
            relpose_quat=grip_q,
            torquescale=POLE_TORQUESCALE,
        )
        eq_r.solref = [0.018, 1.0]
        eq_l = add_weld_equality(
            spec,
            name="pole_grip_left",
            body1="left_wrist_roll_link",
            body2="pole_seg_0",
            anchor1=(0.0, 0.08, 0.0),
            relpose_pos=(0.115, 0.0, -0.01),
            relpose_quat=grip_q,
            torquescale=POLE_TORQUESCALE,
        )
        eq_l.solref = [0.018, 1.0]

        # Broadcast, side, and overhead cameras
        add_lookat_camera(spec, "broadcast", pos=(0.40, -3.55, 1.60), target=(0.35, 0.0, 0.78))
        add_lookat_camera(spec, "side", pos=(0.25, -3.85, 1.10), target=(0.25, 0.0, 0.75))
        add_lookat_camera(spec, "top", pos=(0.35, 0.0, 5.20), target=(0.35, 0.0, 0.0))

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 4201)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=0.8,
            max_cross=0.4,
            max_gust=0.2,
        )
        self.aero.wind = self.wind

        # Realistic small initial-pose & wind perturbations on non-nominal seeds
        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.003, 0.003))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.003, 0.003))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.003, 0.003))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.001

        reset_g1_pose(
            model,
            data,
            xy=(ATHLETE_X_START + dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )

        # Ready pole-carry arm posture aligned with the bilateral wrist welds
        stand = get_g1_stand_ctrl(model)
        act_names = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(G1_NU)
        }
        ready = stand.copy()
        for jname, val in (
            ("right_shoulder_pitch_joint", -1.00),
            ("right_shoulder_roll_joint", 0.06),
            ("right_elbow_joint", -0.10),
            ("left_shoulder_pitch_joint", -1.00),
            ("left_shoulder_roll_joint", -0.06),
            ("left_elbow_joint", -0.10),
        ):
            idx = act_names[jname]
            ready[idx] = float(
                np.clip(val, model.actuator_ctrlrange[idx, 0], model.actuator_ctrlrange[idx, 1])
            )

        data.qpos[7 : 7 + G1_NU] = ready + (rng.normal(0.0, j_noise, size=G1_NU) if j_noise > 0.0 else 0.0)
        data.ctrl[:G1_NU] = ready
        mujoco.mj_forward(model, data)

        # Snap vaulting pole root to exact palm midpoint & forearm pitch + grip angle (zero initial weld strain)
        rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_link")
        r_mat = data.xmat[rw_bid].reshape(3, 3)
        forearm_pitch = math.atan2(-float(r_mat[2, 0]), math.hypot(float(r_mat[0, 0]), float(r_mat[1, 0])))
        init_pitch = forearm_pitch + math.radians(POLE_GRIP_DEG)
        cy, sy = math.cos(dyaw * 0.5), math.sin(dyaw * 0.5)
        cp, sp = math.cos(init_pitch * 0.5), math.sin(init_pitch * 0.5)
        q_pole = np.array([cy * cp, -sy * sp, cy * sp, sy * cp], dtype=np.float64)

        rp = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")].copy()
        lp = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")].copy()
        pole_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pole_freejoint")
        qadr = int(model.jnt_qposadr[pole_jnt])
        data.qpos[qadr : qadr + 3] = 0.5 * (rp + lp)
        data.qpos[qadr + 3 : qadr + 7] = q_pole
        mujoco.mj_forward(model, data)

        self.grip_right.reset(model, data, initially_active=True)
        self.grip_left.reset(model, data, initially_active=True)
        self._release_cmd = 0.0

        # Cache model IDs for fast substep monitoring
        self._tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pole_tip")
        self._bar_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "crossbar")
        self._pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._pole_root_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pole_seg_0")
        self._g1_body_ids = [
            b
            for b in range(1, model.nbody)
            if not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("pole_")
            and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "") != "crossbar"
        ]
        self._bend_qpos_adrs = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"pole_bend_{i}")])
            for i in range(1, POLE_N_SEG)
        ]

        # Reset attempt metrics
        self.pole_planted = False
        self.plant_time = None
        self.bar_knocked = False
        self.bar_knock_time = None
        self.max_elastic_energy_j = 0.0
        self.max_pole_bend_rad = 0.0
        self.max_pelvis_z = float(data.xpos[self._pelvis_bid, 2])
        self.landed_on_mat = False
        self.land_time = None
        self._min_cross_z = float("inf")
        self._crossed_bodies = set()
        self._all_crossed_time = None
        self._crossed_outside_uprights = False
        self._prev_x = np.array([data.xpos[b, 0] for b in self._g1_body_ids], dtype=np.float64)
        self._prev_y = np.array([data.xpos[b, 1] for b in self._g1_body_ids], dtype=np.float64)
        self._prev_z = np.array([data.xpos[b, 2] for b in self._g1_body_ids], dtype=np.float64)

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]
        self._release_cmd = float(action[G1_NU])

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        self.grip_right.update(model, data, self._release_cmd)
        self.grip_left.update(model, data, self._release_cmd)
        self.aero.apply(model, data, active=True)

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        # 1. Detect pole tip plant inside the recessed plant box
        tip = data.site_xpos[self._tip_sid]
        if (
            not self.pole_planted
            and PLANT_X_MIN <= float(tip[0]) <= PLANT_X_MAX
            and abs(float(tip[1])) <= PLANT_HALF_Y
            and float(tip[2]) < PLANT_Z_MAX
        ):
            self.pole_planted = True
            self.plant_time = float(data.time)

        # 2. Measure genuine elastic strain energy stored in the segmented pole
        bend_angles = np.array([float(data.qpos[a]) for a in self._bend_qpos_adrs], dtype=np.float64)
        energy = float(0.5 * POLE_STIFFNESS * np.sum(bend_angles * bend_angles))
        self.max_elastic_energy_j = max(self.max_elastic_energy_j, energy)
        max_bend = float(np.max(np.abs(bend_angles)))
        self.max_pole_bend_rad = max(self.max_pole_bend_rad, max_bend)

        # 3. Monitor physical knockable crossbar
        bar_z = float(data.xpos[self._bar_bid, 2])
        if bar_z < H_BAR - BAR_KNOCK_TOL:
            if not self.bar_knocked:
                self.bar_knocked = True
                self.bar_knock_time = float(data.time)
            self.record_foul(
                "BAR_KNOCKED_FOUL",
                f"Crossbar knocked off pegs (z={bar_z:.3f} m < {H_BAR - BAR_KNOCK_TOL:.3f} m)",
            )

        # 4. Track lowest body part crossing the crossbar vertical plane x = BAR_X
        pel_pos = data.xpos[self._pelvis_bid]
        self.max_pelvis_z = max(self.max_pelvis_z, float(pel_pos[2]))

        cx = np.array([data.xpos[b, 0] for b in self._g1_body_ids], dtype=np.float64)
        cy = np.array([data.xpos[b, 1] for b in self._g1_body_ids], dtype=np.float64)
        cz = np.array([data.xpos[b, 2] for b in self._g1_body_ids], dtype=np.float64)
        for i in range(len(self._g1_body_ids)):
            if self._prev_x[i] < BAR_X <= cx[i]:
                alpha = (BAR_X - self._prev_x[i]) / max(cx[i] - self._prev_x[i], 1e-9)
                y_at = float((1.0 - alpha) * self._prev_y[i] + alpha * cy[i])
                z_at = float((1.0 - alpha) * self._prev_z[i] + alpha * cz[i])
                if abs(y_at) > BAR_HALF_SPAN:
                    self._crossed_outside_uprights = True
                self._min_cross_z = min(self._min_cross_z, z_at)
                self._crossed_bodies.add(i)
        self._prev_x = cx
        self._prev_y = cy
        self._prev_z = cz

        if self._all_crossed_time is None and len(self._crossed_bodies) == len(self._g1_body_ids):
            self._all_crossed_time = float(data.time)

        # 5. Detect landing on the soft mat after crossing
        if (
            self._all_crossed_time is not None
            and not self.landed_on_mat
            and MAT_X_MIN <= float(pel_pos[0]) <= MAT_X_MAX
            and abs(float(pel_pos[1])) <= MAT_HALF_Y
            and float(np.min(cz)) <= MAT_TOP_Z + 0.12
        ):
            self.landed_on_mat = True
            self.land_time = float(data.time)

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        bend_angles = np.array([float(data.qpos[a]) for a in self._bend_qpos_adrs], dtype=np.float64)
        energy = float(0.5 * POLE_STIFFNESS * np.sum(bend_angles * bend_angles))
        obs["pole_tip_pos"] = data.site_xpos[self._tip_sid].copy()
        obs["pole_root_pos"] = data.xpos[self._pole_root_bid].copy()
        obs["pole_bend_angles"] = bend_angles
        obs["pole_elastic_energy"] = np.array([energy], dtype=np.float64)
        obs["pole_planted"] = np.array([1.0 if self.pole_planted else 0.0], dtype=np.float64)
        obs["pole_released"] = np.array(
            [1.0 if (self.grip_right.released and self.grip_left.released) else 0.0],
            dtype=np.float64,
        )
        obs["bar_pos"] = data.xpos[self._bar_bid].copy()
        obs["bar_height"] = np.array([H_BAR], dtype=np.float64)
        obs["bar_intact"] = np.array([0.0 if self.bar_knocked else 1.0], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if (
            self.bar_knocked
            and self.bar_knock_time is not None
            and (data.time - self.bar_knock_time) >= 0.50
            and data.time >= 1.80
        ):
            return True
        return bool(
            self.landed_on_mat
            and self.land_time is not None
            and self._all_crossed_time is not None
            and (data.time - self._all_crossed_time) >= BAR_STABILITY_S
            and (data.time - self.land_time) >= 0.45
            and data.time >= 2.60
        )

    def get_hud_lines(self) -> list[str]:
        plant_str = "PLANTED" if self.pole_planted else "CARRY"
        rel_str = "RELEASED" if self.grip_right.released else "GRIP"
        bar_str = "KNOCKED" if self.bar_knocked else f"BAR {H_BAR:.2f}m"
        clr_str = f"{self._min_cross_z:.2f}m" if math.isfinite(self._min_cross_z) else "--"
        return [
            f"{plant_str} | {rel_str} | {bar_str} | E_max={self.max_elastic_energy_j:.1f}J | clr={clr_str}"
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        bar_final_z = float(data.xpos[self._bar_bid, 2])
        if bar_final_z < H_BAR - BAR_KNOCK_TOL:
            self.bar_knocked = True
            self.record_foul(
                "BAR_KNOCKED_FOUL",
                f"Crossbar fell off pegs (final z={bar_final_z:.3f} m)",
            )

        if not self.pole_planted:
            self.record_foul(
                "NO_PLANT_FOUL",
                "Pole tip never entered the recessed plant box region",
            )

        pel_pos = data.xpos[self._pelvis_bid]
        on_mat = (
            MAT_X_MIN <= float(pel_pos[0]) <= MAT_X_MAX
            and abs(float(pel_pos[1])) <= MAT_HALF_Y
        )
        all_crossed = len(self._crossed_bodies) == len(self._g1_body_ids)
        bar_stable = (
            self._all_crossed_time is not None
            and (float(data.time) - self._all_crossed_time) >= BAR_STABILITY_S
        )
        clearance = self._min_cross_z if math.isfinite(self._min_cross_z) else 0.0

        if (
            not all_crossed
            or not on_mat
            or self._crossed_outside_uprights
            or clearance < H_BAR
        ):
            self.record_foul(
                "NO_CROSSING_FOUL",
                (
                    f"Athlete failed clean crossing onto mat "
                    f"(crossed={len(self._crossed_bodies)}/{len(self._g1_body_ids)}, "
                    f"pelvis_x={float(pel_pos[0]):.2f} m, min_z={clearance:.3f} m)"
                ),
            )

        valid = (
            (not self.has_foul())
            and self.pole_planted
            and (not self.bar_knocked)
            and all_crossed
            and on_mat
            and bar_stable
            and clearance >= H_BAR
        )
        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=round(clearance, 4) if valid else 0.0,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics={
                "clearance_height_m": round(clearance, 4),
                "pole_planted": self.pole_planted,
                "plant_time_s": round(self.plant_time, 3) if self.plant_time is not None else None,
                "max_elastic_energy_j": round(self.max_elastic_energy_j, 3),
                "max_pole_bend_rad": round(self.max_pole_bend_rad, 3),
                "release_time_s": (
                    round(self.grip_right.release_time, 3)
                    if self.grip_right.release_time is not None
                    else None
                ),
                "bar_final_z_m": round(bar_final_z, 4),
                "max_pelvis_z_m": round(self.max_pelvis_z, 4),
                "landed_on_mat": on_mat,
                "final_pelvis_xy": [round(float(pel_pos[0]), 3), round(float(pel_pos[1]), 3)],
            },
        )


EVENT_CLS = PoleVaultEvent
