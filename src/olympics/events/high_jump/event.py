"""Olympic High Jump event for Unitree G1 (43 DoF)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

BAR_X = 0.0
BAR_HEIGHT = 0.45  # Physical crossbar center height resting on pegs (m)
BAR_RADIUS = 0.015  # Official 30 mm diameter crossbar
BAR_KNOCK_DROP = 0.05  # Knock threshold: bar_z < BAR_HEIGHT - 0.05
UPRIGHT_Y = 1.40  # Support peg lateral positions (y = +-1.40 m)

MAT_X_MIN = 0.15
MAT_X_MAX = 2.50
MAT_HALF_Y = 1.50
MAT_Z_TOP = 0.25
MAT_CROSS_X = 0.20  # Pelvis/torso crossing threshold onto landing mat

START_X = -0.50
POST_LANDING_SETTLE_S = 0.60


class HighJumpEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="high_jump",
        name="High Jump",
        category="jumping",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=5.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=0.48,
        silver_threshold=0.68,
        gold_threshold=0.86,
        world_record_anchor=1.72,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) high jump over a real physical "
            "dislodgable crossbar onto a soft damped landing mat, scored by "
            "clean minimum body clearance height across the bar plane."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self._bar_bid: int = -1
        self._bar_jnt: int = -1
        self._pelvis_bid: int = -1
        self._torso_bid: int = -1
        self._lfoot_sid: int = -1
        self._rfoot_sid: int = -1
        self._mat_gid: int = -1
        self._g1_geom_ids: np.ndarray = np.zeros(0, dtype=np.int32)
        self._prev_gpos: np.ndarray = np.zeros((0, 3), dtype=np.float64)

        self.min_plane_z: float = float("inf")
        self.lowest_crossing_body: str = "none"
        self.bar_knocked: bool = False
        self.bar_knock_time: float | None = None
        self.min_bar_z: float = BAR_HEIGHT
        self.landing_time: float | None = None
        self.max_pelvis_z: float = 0.0
        self.max_pelvis_x: float = START_X
        self._pelvis_crossed: bool = False
        self._torso_crossed: bool = False
        self._lfoot_crossed: bool = False
        self._rfoot_crossed: bool = False
        self._any_bar_plane_crossing: bool = False
        self._outside_standards: bool = False

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Stadium turf ground
        floor = spec.worldbody.add_geom()
        floor.name = "stadium_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [30.0, 30.0, 0.1]
        floor.rgba = [0.22, 0.48, 0.25, 1.0]
        floor.friction = [1.0, 0.01, 0.001]

        # Approach apron (visual Mondo terracotta track surface for x < 0.0)
        apron = spec.worldbody.add_geom()
        apron.name = "approach_apron"
        apron.type = mujoco.mjtGeom.mjGEOM_BOX
        apron.pos = [-3.0, 0.0, 0.0015]
        apron.size = [3.0, 2.5, 0.0015]
        apron.rgba = [0.74, 0.28, 0.20, 1.0]
        apron.contype = 0
        apron.conaffinity = 0

        # Bar-plane reference line on ground at x = 0.0
        bar_line = spec.worldbody.add_geom()
        bar_line.name = "bar_plane_line"
        bar_line.type = mujoco.mjtGeom.mjGEOM_BOX
        bar_line.pos = [BAR_X, 0.0, 0.003]
        bar_line.size = [0.018, UPRIGHT_Y + 0.1, 0.001]
        bar_line.rgba = [0.96, 0.96, 0.96, 1.0]
        bar_line.contype = 0
        bar_line.conaffinity = 0

        # Approach distance markers (-0.5m, -1.0m, -2.0m)
        for dist in (0.5, 1.0, 2.0):
            mark = spec.worldbody.add_geom()
            mark.name = f"approach_mark_{str(dist).replace('.', 'p')}m"
            mark.type = mujoco.mjtGeom.mjGEOM_BOX
            mark.pos = [-dist, 0.0, 0.003]
            mark.size = [0.012, 1.2, 0.001]
            mark.rgba = [0.95, 0.95, 0.95, 0.7]
            mark.contype = 0
            mark.conaffinity = 0

        # Thick soft damped landing mat: x in [0.15, 2.5], y in [-1.5, +1.5], z_top = 0.25m
        mat_cx = 0.5 * (MAT_X_MIN + MAT_X_MAX)
        mat_hx = 0.5 * (MAT_X_MAX - MAT_X_MIN)
        mat = spec.worldbody.add_geom()
        mat.name = "landing_mat"
        mat.type = mujoco.mjtGeom.mjGEOM_BOX
        mat.pos = [mat_cx, 0.0, 0.5 * MAT_Z_TOP]
        mat.size = [mat_hx, MAT_HALF_Y, 0.5 * MAT_Z_TOP]
        mat.rgba = [0.14, 0.36, 0.72, 1.0]
        mat.friction = [0.95, 0.02, 0.005]
        mat.solref = [0.06, 1.0]
        mat.solimp = [0.75, 0.95, 0.02, 0.5, 2.0]

        # Crisp white visual trim around top perimeter of landing mat
        for idx_t, (px, py, sx, sy) in enumerate(
            (
                (MAT_X_MIN + 0.02, 0.0, 0.02, MAT_HALF_Y),
                (MAT_X_MAX - 0.02, 0.0, 0.02, MAT_HALF_Y),
                (mat_cx, MAT_HALF_Y - 0.02, mat_hx, 0.02),
                (mat_cx, -MAT_HALF_Y + 0.02, mat_hx, 0.02),
            )
        ):
            trim = spec.worldbody.add_geom()
            trim.name = f"mat_trim_{idx_t}"
            trim.type = mujoco.mjtGeom.mjGEOM_BOX
            trim.pos = [px, py, MAT_Z_TOP + 0.001]
            trim.size = [sx, sy, 0.001]
            trim.rgba = [0.95, 0.95, 0.95, 0.9]
            trim.contype = 0
            trim.conaffinity = 0

        # Two vertical upright standards at (x=0.0, y=+-1.48m) with flat support pegs at y=+-1.40m
        peg_top_z = BAR_HEIGHT - BAR_RADIUS
        for side, sign in (("left", 1.0), ("right", -1.0)):
            # Base plate
            base = spec.worldbody.add_geom()
            base.name = f"upright_base_{side}"
            base.type = mujoco.mjtGeom.mjGEOM_BOX
            base.pos = [BAR_X, sign * (UPRIGHT_Y + 0.08), 0.015]
            base.size = [0.14, 0.14, 0.015]
            base.rgba = [0.25, 0.27, 0.30, 1.0]

            # Vertical standard pole
            post = spec.worldbody.add_geom()
            post.name = f"upright_post_{side}"
            post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            post.pos = [BAR_X, sign * (UPRIGHT_Y + 0.08), 0.90]
            post.size = [0.024, 0.90, 0.0]
            post.rgba = [0.82, 0.84, 0.88, 1.0]

            # Height ruler ticks at 0.5m, 0.75m, 1.0m, 1.25m, 1.5m (visual)
            for h_tick in (0.50, 0.75, 1.00, 1.25, 1.50):
                tick = spec.worldbody.add_geom()
                tick.name = f"upright_tick_{side}_{round(h_tick * 100)}"
                tick.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                tick.pos = [BAR_X, sign * (UPRIGHT_Y + 0.08), h_tick]
                tick.size = [0.027, 0.006, 0.0]
                tick.rgba = [0.92, 0.22, 0.18, 1.0]
                tick.contype = 0
                tick.conaffinity = 0

            # Small flat support peg extending inward to y = +-1.40m (top at BAR_HEIGHT - BAR_RADIUS)
            peg = spec.worldbody.add_geom()
            peg.name = f"support_peg_{side}"
            peg.type = mujoco.mjtGeom.mjGEOM_BOX
            peg.pos = [BAR_X, sign * UPRIGHT_Y, peg_top_z - 0.006]
            peg.size = [0.024, 0.035, 0.006]
            peg.rgba = [0.18, 0.20, 0.24, 1.0]
            peg.friction = [0.35, 0.005, 0.001]

            # Bracket connecting post to peg
            bracket = spec.worldbody.add_geom()
            bracket.name = f"peg_bracket_{side}"
            bracket.type = mujoco.mjtGeom.mjGEOM_BOX
            bracket.pos = [BAR_X, sign * (UPRIGHT_Y + 0.052), peg_top_z - 0.006]
            bracket.size = [0.016, 0.022, 0.006]
            bracket.rgba = [0.30, 0.32, 0.36, 1.0]
            bracket.contype = 0
            bracket.conaffinity = 0

        # Real physical dislodgable crossbar (freejoint body resting purely by gravity on pegs)
        bar = spec.worldbody.add_body()
        bar.name = "crossbar"
        bar.pos = [BAR_X, 0.0, BAR_HEIGHT]
        fj = bar.add_freejoint()
        fj.name = "crossbar_freejoint"

        # Main cylindrical fiberglass rod along Y axis
        rod = bar.add_geom()
        rod.name = "crossbar_rod"
        rod.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        rod.size = [BAR_RADIUS, 1.32, 0.0]
        rod.quat = [math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0]
        rod.mass = 0.45
        rod.rgba = [0.98, 0.82, 0.12, 1.0]
        rod.friction = [0.30, 0.005, 0.001]

        # High-visibility red visual stripes along crossbar
        for stripe_idx, sy in enumerate((-0.90, -0.30, 0.30, 0.90)):
            stripe = bar.add_geom()
            stripe.name = f"crossbar_stripe_{stripe_idx}"
            stripe.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            stripe.pos = [0.0, sy, 0.0]
            stripe.size = [BAR_RADIUS + 0.0008, 0.14, 0.0]
            stripe.quat = [math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0]
            stripe.mass = 0.0
            stripe.rgba = [0.90, 0.18, 0.14, 1.0]
            stripe.contype = 0
            stripe.conaffinity = 0

        # Official flat Olympic endpieces resting purely by gravity on the two support pegs
        for side, sign in (("left", 1.0), ("right", -1.0)):
            cap = bar.add_geom()
            cap.name = f"crossbar_end_{side}"
            cap.type = mujoco.mjtGeom.mjGEOM_BOX
            cap.pos = [0.0, sign * UPRIGHT_Y, 0.0]
            cap.size = [BAR_RADIUS, 0.055, BAR_RADIUS]
            cap.mass = 0.075
            cap.rgba = [0.95, 0.95, 0.95, 1.0]
            cap.friction = [0.35, 0.005, 0.001]

        # Stadium cameras: broadcast, side, top
        add_lookat_camera(spec, "broadcast", pos=(1.7, -4.3, 1.85), target=(0.30, 0.0, 0.65))
        add_lookat_camera(spec, "side", pos=(0.20, -4.5, 0.85), target=(0.20, 0.0, 0.65))
        add_lookat_camera(spec, "top", pos=(0.35, 0.0, 6.2), target=(0.35, 0.0, 0.25))

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 2001)

        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.03, 0.03))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.008

        reset_g1_pose(
            model,
            data,
            xy=(START_X + dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )

        # Cache MuJoCo IDs
        self._bar_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "crossbar")
        self._bar_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "crossbar_freejoint")
        self._pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._lfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self._mat_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "landing_mat")

        # Explicitly reset crossbar freejoint cleanly onto the pegs
        qadr = int(model.jnt_qposadr[self._bar_jnt])
        vadr = int(model.jnt_dofadr[self._bar_jnt])
        data.qpos[qadr : qadr + 3] = np.array([BAR_X, 0.0, BAR_HEIGHT], dtype=np.float64)
        data.qpos[qadr + 3 : qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        data.qvel[vadr : vadr + 6] = 0.0

        mujoco.mj_forward(model, data)

        # All physical collision geoms belonging to G1 (bodies 1 .. _bar_bid - 1)
        self._g1_geom_ids = np.array(
            [
                g
                for g in range(model.ngeom)
                if 1 <= model.geom_bodyid[g] < self._bar_bid and model.geom_contype[g] != 0
            ],
            dtype=np.int32,
        )
        self._prev_gpos = data.geom_xpos[self._g1_geom_ids].copy()

        # Reset attempt tracking state
        self.min_plane_z = float("inf")
        self.lowest_crossing_body = "none"
        self.bar_knocked = False
        self.bar_knock_time = None
        self.min_bar_z = BAR_HEIGHT
        self.landing_time = None
        self.max_pelvis_z = float(data.xpos[self._pelvis_bid, 2])
        self.max_pelvis_x = float(data.xpos[self._pelvis_bid, 0])
        self._pelvis_crossed = False
        self._torso_crossed = False
        self._lfoot_crossed = False
        self._rfoot_crossed = False
        self._any_bar_plane_crossing = False
        self._outside_standards = False

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]

    @property
    def _all_crossed(self) -> bool:
        return (
            self._pelvis_crossed
            and self._torso_crossed
            and self._lfoot_crossed
            and self._rfoot_crossed
        )

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        # 1. Monitor physical crossbar position on pegs
        bar_z = float(data.xpos[self._bar_bid, 2])
        self.min_bar_z = min(self.min_bar_z, bar_z)
        if bar_z < BAR_HEIGHT - BAR_KNOCK_DROP:
            self.bar_knocked = True
            if self.bar_knock_time is None:
                self.bar_knock_time = float(data.time)
            self.record_foul(
                "BAR_KNOCKED_FOUL",
                f"Crossbar knocked off pegs (bar_z={bar_z:.3f}m < {BAR_HEIGHT - BAR_KNOCK_DROP:.2f}m)",
            )

        # 2. Exact interpolated plane-crossing check at x = BAR_X (0.0 m) across all G1 collision geoms
        gpos = data.geom_xpos[self._g1_geom_ids]
        x0 = self._prev_gpos[:, 0]
        x1 = gpos[:, 0]
        crossed_mask = ((x0 < BAR_X) & (x1 >= BAR_X)) | ((x0 > BAR_X) & (x1 <= BAR_X))
        if np.any(crossed_mask):
            for ii in np.where(crossed_mask)[0]:
                dx = float(x1[ii] - x0[ii])
                alpha = (BAR_X - float(x0[ii])) / dx if abs(dx) > 1e-12 else 0.5
                yp = float(self._prev_gpos[ii, 1] + alpha * (gpos[ii, 1] - self._prev_gpos[ii, 1]))
                zp = float(self._prev_gpos[ii, 2] + alpha * (gpos[ii, 2] - self._prev_gpos[ii, 2]))
                gid = int(self._g1_geom_ids[ii])
                bid = int(model.geom_bodyid[gid])
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"

                if abs(yp) > UPRIGHT_Y:
                    self._outside_standards = True
                    self.record_foul(
                        "NO_CROSSING_FOUL",
                        f"Body part '{bname}' passed outside upright standards at y={yp:.2f}m",
                    )
                else:
                    self._any_bar_plane_crossing = True
                    if zp < self.min_plane_z:
                        self.min_plane_z = zp
                        self.lowest_crossing_body = bname
                    if zp < BAR_HEIGHT:
                        self.record_foul(
                            "UNDER_BAR_FOUL",
                            f"Body part '{bname}' passed underneath crossbar at z={zp:.3f}m < {BAR_HEIGHT:.2f}m",
                        )

        self._prev_gpos = gpos.copy()

        # 3. Track core body progression over x = 0.0 onto the landing mat
        pelvis_pos = data.xpos[self._pelvis_bid]
        torso_pos = data.xpos[self._torso_bid]
        lfoot_pos = data.site_xpos[self._lfoot_sid]
        rfoot_pos = data.site_xpos[self._rfoot_sid]

        self.max_pelvis_z = max(self.max_pelvis_z, float(pelvis_pos[2]))
        self.max_pelvis_x = max(self.max_pelvis_x, float(pelvis_pos[0]))

        if pelvis_pos[0] > MAT_CROSS_X and abs(pelvis_pos[1]) <= MAT_HALF_Y:
            self._pelvis_crossed = True
        if torso_pos[0] > MAT_CROSS_X and abs(torso_pos[1]) <= MAT_HALF_Y:
            self._torso_crossed = True
        if lfoot_pos[0] > MAT_X_MIN and abs(lfoot_pos[1]) <= MAT_HALF_Y:
            self._lfoot_crossed = True
        if rfoot_pos[0] > MAT_X_MIN and abs(rfoot_pos[1]) <= MAT_HALF_Y:
            self._rfoot_crossed = True

        # 4. Detect landing contact with the soft landing mat once full body has crossed
        if self.landing_time is None and self._all_crossed:
            for ci in range(data.ncon):
                con = data.contact[ci]
                if con.geom1 == self._mat_gid or con.geom2 == self._mat_gid:
                    other = con.geom2 if con.geom1 == self._mat_gid else con.geom1
                    if 1 <= model.geom_bodyid[other] < self._bar_bid:
                        self.landing_time = float(data.time)
                        break

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        bar_pos = data.xpos[self._bar_bid].copy()
        pelvis_x = float(data.xpos[self._pelvis_bid, 0])
        obs["bar_pos"] = bar_pos
        obs["bar_height"] = np.array([BAR_HEIGHT], dtype=np.float64)
        obs["bar_x"] = np.array([BAR_X], dtype=np.float64)
        obs["bar_intact"] = np.array([0.0 if self.bar_knocked else 1.0], dtype=np.float64)
        obs["dist_to_bar"] = np.array([BAR_X - pelvis_x], dtype=np.float64)
        obs["mat_bounds"] = np.array(
            [MAT_X_MIN, MAT_X_MAX, -MAT_HALF_Y, MAT_HALF_Y, MAT_Z_TOP],
            dtype=np.float64,
        )
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.landing_time is not None and (data.time - self.landing_time) >= POST_LANDING_SETTLE_S:
            return True
        return bool(
            self.bar_knocked
            and self.bar_knock_time is not None
            and (data.time - self.bar_knock_time) >= 0.45
        )

    def get_hud_lines(self) -> list[str]:
        bar_status = "KNOCKED" if self.bar_knocked else "INTACT"
        if self.landing_time is not None:
            phase = "SETTLING"
        elif self._any_bar_plane_crossing:
            phase = "CLEARING"
        else:
            phase = "APPROACH"
        clr_str = f"{self.min_plane_z:.3f} m" if math.isfinite(self.min_plane_z) else "--"
        return [f"phase={phase} | bar={bar_status} ({self.min_bar_z:.2f}m) | clear={clr_str}"]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        # Final bar integrity check
        bar_z = float(data.xpos[self._bar_bid, 2])
        self.min_bar_z = min(self.min_bar_z, bar_z)
        if bar_z < BAR_HEIGHT - BAR_KNOCK_DROP:
            self.bar_knocked = True
            self.record_foul(
                "BAR_KNOCKED_FOUL",
                f"Crossbar knocked off pegs at finish (bar_z={bar_z:.3f}m)",
            )

        settled = (
            self.landing_time is not None
            and (float(data.time) - self.landing_time) >= POST_LANDING_SETTLE_S - 1e-3
        )
        if (not self._all_crossed) or (not settled) or (self.max_pelvis_x <= MAT_CROSS_X):
            self.record_foul(
                "NO_CROSSING_FOUL",
                "Athlete did not cross cleanly over x=0.0 onto landing mat and settle for 0.6s",
            )

        if self._any_bar_plane_crossing and self.min_plane_z < BAR_HEIGHT:
            self.record_foul(
                "UNDER_BAR_FOUL",
                f"Minimum clearance height {self.min_plane_z:.3f}m was below bar height {BAR_HEIGHT:.2f}m",
            )

        valid = (
            (not self.has_foul())
            and (not self.bar_knocked)
            and self._all_crossed
            and settled
            and math.isfinite(self.min_plane_z)
            and self.min_plane_z >= BAR_HEIGHT
        )
        raw_score = round(float(self.min_plane_z), 4) if valid else 0.0

        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=raw_score,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics={
                "bar_height_m": BAR_HEIGHT,
                "bar_intact": not self.bar_knocked,
                "min_bar_z_m": round(self.min_bar_z, 4),
                "min_plane_z_m": round(self.min_plane_z, 4) if math.isfinite(self.min_plane_z) else None,
                "lowest_crossing_body": self.lowest_crossing_body,
                "max_pelvis_z_m": round(self.max_pelvis_z, 4),
                "max_pelvis_x_m": round(self.max_pelvis_x, 4),
                "landing_time_s": round(self.landing_time, 3) if self.landing_time is not None else None,
            },
        )


EVENT_CLS = HighJumpEvent
