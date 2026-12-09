"""Per-event annotation adapters: ``annotate(event, result, frames) -> {sync, marks, physics}``.

Adapters run after ``event.finalize()`` and only *read* the event's tracked state (gun time,
takeoff, impact point, splits, ...). Where an event keeps no record of a moment (e.g. when a
hurdle was knocked, or the y of a landing), it is reconstructed from the recorded frames by
re-running MuJoCo kinematics on a fresh ``MjData``; those spots are marked "from frames".

Mark vocabulary (``kind``): ``gun``, ``takeoff``, ``plant``, ``release``, ``landing_mark``
(measured distance, ``value`` == ``raw_score`` for a valid attempt), ``clearance`` (min body
height over the bar plane, ``value`` == ``raw_score`` when valid), ``under_bar`` (the lowest
crossing of the bar plane was below the bar), ``bar_knock``, ``landing``,
``hurdle_pass``, ``hurdle_knock``, ``split`` (triathlon legs), ``finish`` (timed events,
``value`` == ``raw_score`` when valid), ``foul`` (one per ``result.fouls`` entry, ``label`` =
foul code), ``result`` (fallback for events without an adapter). ``t`` is simulation time on the
frame timeline; ``pos`` is in the event's MuJoCo world frame.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent


class FrameKinematics:
    """Body/site world positions for every recorded frame (lazy, fresh ``MjData``)."""

    def __init__(self, model: mujoco.MjModel, frames: np.ndarray, times: np.ndarray) -> None:
        self.model = model
        self.frames = frames
        self.times = times
        self._xpos: np.ndarray | None = None
        self._xmat: np.ndarray | None = None
        self._site_xpos: np.ndarray | None = None

    def _compute(self) -> None:
        data = mujoco.MjData(self.model)
        n = self.frames.shape[0]
        xpos = np.zeros((n, self.model.nbody, 3))
        xmat = np.zeros((n, self.model.nbody, 9))
        site = np.zeros((n, self.model.nsite, 3))
        for k in range(n):
            data.qpos[:] = self.frames[k].astype(np.float64)
            mujoco.mj_kinematics(self.model, data)
            xpos[k] = data.xpos
            xmat[k] = data.xmat
            site[k] = data.site_xpos
        self._xpos, self._xmat, self._site_xpos = xpos, xmat, site

    def body_id(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)

    def body_traj(self, name: str) -> np.ndarray:
        if self._xpos is None:
            self._compute()
        assert self._xpos is not None
        return self._xpos[:, self.body_id(name)]

    def body_up_z(self, name: str) -> np.ndarray:
        """World z component of the body's local +Z axis per frame."""
        if self._xmat is None:
            self._compute()
        assert self._xmat is not None
        return self._xmat[:, self.body_id(name), 8]

    def site_traj(self, name: str) -> np.ndarray:
        if self._site_xpos is None:
            self._compute()
        assert self._site_xpos is not None
        return self._site_xpos[:, mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)]

    def at(self, traj: np.ndarray, t: float) -> np.ndarray:
        """Linear interpolation of a per-frame trajectory at time ``t``."""
        return np.array([np.interp(t, self.times, traj[:, i]) for i in range(traj.shape[1])])

    def body_at(self, name: str, t: float) -> np.ndarray:
        return self.at(self.body_traj(name), t)

    def body_before(self, name: str, t: float) -> np.ndarray:
        """Body position in the last frame strictly before ``t`` (no blending across a teleport)."""
        k = max(0, int(np.searchsorted(self.times, t, side="left")) - 1)
        return self.body_traj(name)[k].copy()

    def site_at(self, name: str, t: float) -> np.ndarray:
        return self.at(self.site_traj(name), t)

    def first_crossing(
        self, values: np.ndarray, threshold: float, t_from: float = 0.0
    ) -> float | None:
        """Time at which ``values`` first rises through ``threshold`` (linear between frames)."""
        for k in range(1, len(values)):
            if self.times[k] < t_from:
                continue
            v0, v1 = float(values[k - 1]), float(values[k])
            if v0 < threshold <= v1:
                frac = (threshold - v0) / (v1 - v0)
                return float(self.times[k - 1] + frac * (self.times[k] - self.times[k - 1]))
        if len(values) and float(values[0]) >= threshold and t_from <= self.times[0]:
            return float(self.times[0])
        return None


@dataclass
class AnnotationContext:
    event: BaseOlympicEvent
    result: AttemptResult
    frames: np.ndarray
    times: np.ndarray
    sync: dict[str, float] = field(default_factory=lambda: {"t_start": 0.0})
    marks: list[dict[str, Any]] = field(default_factory=list)
    physics: dict[str, Any] = field(default_factory=dict)
    _kin: FrameKinematics | None = None

    @property
    def module(self) -> ModuleType:
        """The event's module, for its (read-only) course constants."""
        return sys.modules[type(self.event).__module__]

    @property
    def kin(self) -> FrameKinematics:
        if self._kin is None:
            assert self.event.model is not None
            self._kin = FrameKinematics(self.event.model, self.frames, self.times)
        return self._kin

    @property
    def t_last(self) -> float:
        return float(self.times[-1])

    def mark(
        self,
        t: float,
        kind: str,
        pos: Any | None = None,
        value: float | None = None,
        label: str | None = None,
    ) -> None:
        m: dict[str, Any] = {"t": min(max(float(t), 0.0), self.t_last), "kind": kind}
        if pos is not None:
            m["pos"] = [float(v) for v in pos]
        if value is not None:
            m["value"] = float(value)
        if label is not None:
            m["label"] = label
        self.marks.append(m)


Adapter = Callable[[AnnotationContext], None]


def _wind(wind: Any) -> dict[str, Any]:
    return {
        "wind": [float(v) for v in wind.base_vec],
        "wind_gust": {
            "amp": float(wind.gust_amp),
            "freq_hz": float(wind.gust_freq_hz),
            "phase": float(wind.phase),
        },
    }


def _finish(ctx: AnnotationContext, t: float, value: float, pos: Any) -> None:
    ctx.mark(t, "finish", pos=pos, value=value, label=f"{value:.2f} s")


def _gun(ctx: AnnotationContext, t_gun: float) -> None:
    ctx.sync["t_gun"] = float(t_gun)
    ctx.mark(t_gun, "gun", label="GO")


# --------------------------------------------------------------------------- track


def _sprint_100m(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    _gun(ctx, ev.go_time)
    if ev.finish_time is not None and ev.sprint_time is not None:
        y = ctx.kin.body_at("torso_link", ev.finish_time)[1]  # from frames
        _finish(ctx, ev.finish_time, round(float(ev.sprint_time), 4), [mod.FINISH_X, y, 0.0])
    ctx.physics.update(
        start_x=0.0,
        finish_x=mod.FINISH_X,
        lane_width=mod.LANE_WIDTH,
        lane_foul_limit=mod.LANE_FOUL_LIMIT,
        track_friction=float(ev.track_friction),
    )


def _hurdles_110m(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    _gun(ctx, ev.gun_time)
    xs = [float(x) for x in mod.HURDLE_XS]
    kin = ctx.kin
    pelvis = kin.body_traj("pelvis")
    for i, hx in enumerate(xs):
        if ev.hurdle_passed[i]:
            # Crossing time of the pelvis through the hurdle plane, from frames.
            t = kin.first_crossing(pelvis[:, 0], hx, t_from=ev.gun_time)
            t = ctx.t_last if t is None else t
            ctx.mark(t, "hurdle_pass", pos=[hx, kin.at(pelvis, t)[1], 0.0], label=f"H{i + 1}")
        if ev.hurdle_knocked[i]:
            # The event latches "knocked" without a time; use the event's own criterion on frames.
            name = f"hurdle_{i}"
            traj = kin.body_traj(name)
            hit = (kin.body_up_z(name) < 0.80) | (np.abs(traj[:, 0] - hx) > 0.35)
            k = int(np.argmax(hit)) if bool(np.any(hit)) else int(np.argmin(kin.body_up_z(name)))
            ctx.mark(kin.times[k], "hurdle_knock", pos=traj[k], label=f"H{i + 1}")
    if ev.finished and ev.race_time is not None and ev.finish_sim_time is not None:
        y = kin.body_at("torso_link", ev.finish_sim_time)[1]  # from frames
        _finish(ctx, ev.finish_sim_time, round(float(ev.race_time), 4), [mod.FINISH_X, y, 0.0])
    ctx.physics.update(
        start_x=0.0,
        finish_x=mod.FINISH_X,
        hurdle_xs=xs,
        hurdle_height=mod.HURDLE_HEIGHT,
        lane_width=mod.LANE_WIDTH,
        lane_foul_limit=mod.LANE_FOUL_LIMIT,
    )


def _race_walk(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    _gun(ctx, ev.gun_time)
    if ev.finish_time is not None:
        value = round(max(0.01, float(ev.finish_time - ev.gun_time)), 4)
        y = ctx.kin.body_at("torso_link", ev.finish_time)[1]  # from frames
        _finish(ctx, ev.finish_time, value, [mod.FINISH_X, y, 0.0])
    ctx.physics.update(
        start_x=0.0,
        finish_x=mod.FINISH_X,
        lane_width=mod.LANE_WIDTH,
        lane_foul_y=mod.LANE_FOUL_Y,
        red_cards=int(ev.red_cards),
        loss_of_contact_cards=int(ev.loss_of_contact_cards),
        bent_knee_cards=int(ev.bent_knee_cards),
        max_red_cards=mod.MAX_RED_CARDS,
    )


# --------------------------------------------------------------------------- jumps


def _long_jump(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    kin = ctx.kin
    if ev.takeoff_time is not None:
        p = kin.body_at("pelvis", ev.takeoff_time)  # from frames
        ctx.mark(
            ev.takeoff_time, "takeoff", pos=[p[0], p[1], 0.0], label=f"{ev.takeoff_speed:.2f} m/s"
        )
    if ev.min_sand_touch_x is not None:
        value = round(max(0.0, float(ev.min_sand_touch_x)), 4)
        t = ev.first_landing_time if ev.first_landing_time is not None else ctx.t_last
        # The event keeps only the x of the rear-most sand contact; y is the rear-most body's
        # position at first landing, from frames.
        body = (
            ev.rearmost_body
            if ev.rearmost_body and kin.body_id(ev.rearmost_body) >= 0
            else "pelvis"
        )
        y = kin.body_at(body, t)[1]
        ctx.mark(
            t,
            "landing_mark",
            pos=[float(ev.min_sand_touch_x), y, 0.0],
            value=value,
            label=f"{value:.2f} m",
        )
    ctx.physics.update(
        takeoff_line_x=mod.TAKEOFF_BOARD_X_MAX,
        takeoff_board=[mod.TAKEOFF_BOARD_X_MIN, mod.TAKEOFF_BOARD_X_MAX],
        foul_strip=[mod.FOUL_STRIP_X_MIN, mod.FOUL_STRIP_X_MAX],
        pit=[mod.PIT_X_MIN, mod.PIT_X_MAX, -mod.PIT_HALF_WIDTH, mod.PIT_HALF_WIDTH],
        runway=[mod.RUNWAY_X_MIN, mod.RUNWAY_X_MAX, -mod.RUNWAY_HALF_WIDTH, mod.RUNWAY_HALF_WIDTH],
        **_wind(ev.wind),
    )


def _lowest_bar_crossing(ctx: AnnotationContext, bar_x: float) -> tuple[float, float, float] | None:
    """(t, y, z) of the robot body passing lowest through the plane x = bar_x, from frames."""
    kin = ctx.kin
    model = kin.model
    pelvis = kin.body_id("pelvis")
    best: tuple[float, float, float] | None = None
    for b in range(1, model.nbody):
        r = b
        while r > 0 and r != pelvis:
            r = int(model.body_parentid[r])
        if r != pelvis:
            continue
        traj = kin.body_traj(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b))
        t = kin.first_crossing(traj[:, 0], bar_x)
        if t is None:
            continue
        p = kin.at(traj, t)
        if best is None or p[2] < best[2]:
            best = (t, float(p[1]), float(p[2]))
    return best


def _takeoff_from_frames(ctx: AnnotationContext) -> float | None:
    """Last frame before peak pelvis height with a foot on the ground (from frames)."""
    kin = ctx.kin
    feet = np.minimum(kin.site_traj("left_foot")[:, 2], kin.site_traj("right_foot")[:, 2])
    k_peak = int(np.argmax(kin.body_traj("pelvis")[:, 2]))
    grounded = np.nonzero(feet[: k_peak + 1] <= float(feet[0]) + 0.02)[0]
    if grounded.size == 0 or k_peak == 0:
        return None
    return float(kin.times[int(grounded[-1])])


def _high_jump(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    kin = ctx.kin
    t_to = _takeoff_from_frames(ctx)
    if t_to is not None:
        p = kin.body_at("pelvis", t_to)
        ctx.mark(t_to, "takeoff", pos=[p[0], p[1], 0.0])
    if math.isfinite(ev.min_plane_z):
        value = round(float(ev.min_plane_z), 4)
        # The event records the lowest crossing height and body, not when; time and y from frames.
        crossing = None
        name = ev.lowest_crossing_body
        if name and kin.body_id(name) >= 0:
            traj = kin.body_traj(name)
            t = kin.first_crossing(traj[:, 0], mod.BAR_X)
            if t is not None:
                crossing = (t, float(kin.at(traj, t)[1]))
        if crossing is None:
            low = _lowest_bar_crossing(ctx, mod.BAR_X)
            crossing = (low[0], low[1]) if low else (ctx.t_last, 0.0)
        kind = "clearance" if ev.min_plane_z >= mod.BAR_HEIGHT else "under_bar"
        ctx.mark(
            crossing[0],
            kind,
            pos=[mod.BAR_X, crossing[1], float(ev.min_plane_z)],
            value=value,
            label=f"{value:.2f} m",
        )
    if ev.bar_knock_time is not None:
        ctx.mark(ev.bar_knock_time, "bar_knock", pos=kin.body_at("crossbar", ev.bar_knock_time))
    if ev.landing_time is not None:
        ctx.mark(ev.landing_time, "landing", pos=kin.body_at("pelvis", ev.landing_time))
    ctx.physics.update(
        bar_height=mod.BAR_HEIGHT,
        bar_x=mod.BAR_X,
        upright_y=mod.UPRIGHT_Y,
        mat=[mod.MAT_X_MIN, mod.MAT_X_MAX, -mod.MAT_HALF_Y, mod.MAT_HALF_Y, mod.MAT_Z_TOP],
    )


def _pole_vault(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    kin = ctx.kin
    if ev.plant_time is not None:
        ctx.mark(ev.plant_time, "plant", pos=kin.site_at("pole_tip", ev.plant_time))
    releases = [t for t in (ev.grip_right.release_time, ev.grip_left.release_time) if t is not None]
    if releases:
        t_rel = min(releases)
        ctx.mark(t_rel, "release", pos=kin.body_at("pelvis", t_rel))
    min_cross_z = float(getattr(ev, "_min_cross_z", math.inf))
    if math.isfinite(min_cross_z):
        value = round(min_cross_z, 4)
        # Time and y of the lowest crossing from frames; the height is the event's own value.
        low = _lowest_bar_crossing(ctx, mod.BAR_X)
        t, y = (low[0], low[1]) if low else (ctx.t_last, 0.0)
        kind = "clearance" if min_cross_z >= mod.H_BAR else "under_bar"
        ctx.mark(t, kind, pos=[mod.BAR_X, y, min_cross_z], value=value, label=f"{value:.2f} m")
    if ev.bar_knock_time is not None:
        ctx.mark(ev.bar_knock_time, "bar_knock", pos=kin.body_at("crossbar", ev.bar_knock_time))
    if ev.land_time is not None:
        ctx.mark(ev.land_time, "landing", pos=kin.body_at("pelvis", ev.land_time))
    ctx.physics.update(
        bar_height=mod.H_BAR,
        bar_x=mod.BAR_X,
        upright_y=mod.UPRIGHT_Y,
        plant_box=[mod.PLANT_X_MIN, mod.PLANT_X_MAX, -mod.PLANT_HALF_Y, mod.PLANT_HALF_Y],
        mat=[mod.MAT_X_MIN, mod.MAT_X_MAX, -mod.MAT_HALF_Y, mod.MAT_HALF_Y, mod.MAT_TOP_Z],
        **_wind(ev.wind),
    )


# --------------------------------------------------------------------------- throws


def _release(ctx: AnnotationContext, body: str) -> None:
    ev = ctx.event
    t = ev.grip.release_time
    if t is not None:
        ctx.mark(t, "release", pos=ctx.kin.body_at(body, t), label=f"{ev.release_speed:.1f} m/s")


def _circle_landing(ctx: AnnotationContext, radius: float) -> None:
    ev = ctx.event
    if ev.impact_pos is not None and ev.impact_time is not None:
        x, y = float(ev.impact_pos[0]), float(ev.impact_pos[1])
        value = round(max(0.0, math.hypot(x, y) - radius), 4)
        ctx.mark(
            ev.impact_time, "landing_mark", pos=[x, y, 0.0], value=value, label=f"{value:.2f} m"
        )


def _circle_physics(ctx: AnnotationContext) -> None:
    mod = ctx.module
    ctx.physics.update(
        circle_radius=mod.CIRCLE_RADIUS,
        sector_half_angle_deg=round(math.degrees(mod.SECTOR_HALF_ANGLE_RAD), 6),
        **_wind(ctx.event.wind),
    )


def _javelin_throw(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    _release(ctx, "javelin")
    if ev.impact_pos is not None and ev.impact_time is not None:
        x, y = float(ev.impact_pos[0]), float(ev.impact_pos[1])
        value = round(max(0.0, x), 4)
        ctx.mark(
            ev.impact_time, "landing_mark", pos=[x, y, 0.0], value=value, label=f"{value:.2f} m"
        )
    ctx.physics.update(
        foul_line_x=mod.RUNWAY_END_X,
        runway=[
            mod.RUNWAY_START_X,
            mod.RUNWAY_END_X,
            -0.5 * mod.RUNWAY_WIDTH,
            0.5 * mod.RUNWAY_WIDTH,
        ],
        throwing_arc_radius=mod.THROWING_ARC_RADIUS,
        sector_half_angle_deg=round(math.degrees(mod.SECTOR_HALF_ANGLE_RAD), 6),
        **_wind(ev.wind),
    )


def _discus_throw(ctx: AnnotationContext) -> None:
    _release(ctx, "discus")
    _circle_landing(ctx, ctx.module.CIRCLE_RADIUS)
    _circle_physics(ctx)


def _hammer_throw(ctx: AnnotationContext) -> None:
    _release(ctx, "hammer_head")
    _circle_landing(ctx, ctx.module.CIRCLE_RADIUS)
    _circle_physics(ctx)


def _shot_put(ctx: AnnotationContext) -> None:
    _release(ctx, "shot_ball")
    _circle_landing(ctx, ctx.module.CIRCLE_RADIUS)
    _circle_physics(ctx)


# --------------------------------------------------------------------------- water / wheels


def _swimming(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    if ev.finish_time is not None:
        y = ctx.kin.body_at("torso_link", ev.finish_time)[1]  # from frames
        _finish(
            ctx, ev.finish_time, round(float(ev.finish_time), 4), [mod.POOL_LENGTH, y, mod.WATER_Z]
        )
    ctx.physics.update(
        water_z=mod.WATER_Z,
        pool_length=mod.POOL_LENGTH,
        lane_width=mod.LANE_WIDTH,
        start_wall_x=mod.START_WALL_X,
        current=[float(v) for v in ev.current_vec],
    )


def _cycling(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    if ev.finish_time is not None:
        y = ctx.kin.body_at("bike_frame", ev.finish_time)[1]  # from frames
        _finish(ctx, ev.finish_time, round(float(ev.finish_time), 4), [mod.TRACK_LENGTH_M, y, 0.0])
    ctx.physics.update(
        start_x=0.0,
        finish_x=mod.TRACK_LENGTH_M,
        lane_half_width=mod.LANE_HALF_WIDTH_M,
        track_bounds_foul_y=mod.TRACK_BOUNDS_FOUL_Y_M,
        **_wind(ev.wind),
    )


def _triathlon(ctx: AnnotationContext) -> None:
    ev, mod = ctx.event, ctx.module
    kin = ctx.kin
    if ev.t1_time is not None and ev.swim_split_s is not None:
        v = round(float(ev.swim_split_s), 4)
        y = kin.body_before("torso_link", ev.t1_time)[1]  # from frames
        ctx.mark(
            ev.t1_time,
            "split",
            pos=[mod.SWIM_END_X_M, y, mod.WATER_Z_M],
            value=v,
            label=f"SWIM {v:.2f} s",
        )
    if ev.t2_time is not None and ev.bike_split_s is not None:
        v = round(float(ev.bike_split_s), 4)
        y = kin.body_before("bike_frame", ev.t2_time)[1]  # from frames
        ctx.mark(
            ev.t2_time, "split", pos=[mod.BIKE_END_X_M, y, 0.0], value=v, label=f"BIKE {v:.2f} s"
        )
    if ev.finish_time is not None:
        y = kin.body_at("torso_link", ev.finish_time)[1]  # from frames
        if ev.run_split_s is not None:
            v = round(float(ev.run_split_s), 4)
            ctx.mark(
                ev.finish_time,
                "split",
                pos=[mod.FINISH_X_M, y, 0.0],
                value=v,
                label=f"RUN {v:.2f} s",
            )
        _finish(ctx, ev.finish_time, round(float(ev.finish_time), 4), [mod.FINISH_X_M, y, 0.0])
    ctx.physics.update(
        water_z=mod.WATER_Z_M,
        swim_start_x=mod.SWIM_START_X_M,
        swim_end_x=mod.SWIM_END_X_M,
        bike_start_x=mod.BIKE_START_X_M,
        bike_end_x=mod.BIKE_END_X_M,
        run_start_x=mod.RUN_START_X_M,
        finish_x=mod.FINISH_X_M,
        corridor_half_width=mod.CORRIDOR_HALF_WIDTH_M,
        stage_reached=_stage_name(ev),
        # T1/T2 teleport athlete and bike between legs: no interpolation across these times.
        discontinuities=[float(t) for t in (ev.t1_time, ev.t2_time) if t is not None],
        current=[float(v) for v in ev.current_vec],
        **_wind(ev.wind),
    )


def _stage_name(ev: Any) -> str:
    return {0: "SWIM", 1: "BIKE", 2: "RUN"}.get(int(ev.stage), "UNKNOWN")


def _alpine_skiing(ctx: AnnotationContext) -> None:
    ev = ctx.event
    if ev.finished and ev.finish_sim_time is not None and ev.race_time is not None:
        pos = ctx.kin.body_at("pelvis", ev.finish_sim_time)
        _finish(ctx, ev.finish_sim_time, round(float(ev.race_time), 4), pos)
    ctx.physics.update(
        gates_passed=sum(bool(g) for g in ev.gate_passed),
        total_gates=len(ev.gate_passed),
        **_wind(ev.wind),
    )


def _ski_jumping(ctx: AnnotationContext) -> None:
    ev = ctx.event
    if ev.takeoff_time is not None:
        ctx.mark(ev.takeoff_time, "takeoff", pos=ctx.kin.body_at("pelvis", ev.takeoff_time))
    if ev.landed and ev.first_landing_time is not None and ctx.result.valid:
        pos = ctx.kin.body_at("pelvis", ev.first_landing_time)
        val = float(ctx.result.raw_score)
        ctx.mark(
            ev.first_landing_time,
            "landing_mark",
            pos=[pos[0], pos[1], 0.0],
            value=val,
            label=f"{val:.2f} m",
        )
    ctx.physics.update(
        takeoff_speed=float(ev.takeoff_speed),
        max_height_above_slope=float(ev.max_height_above_slope),
        **_wind(ev.wind),
    )


def _freestyle_skiing(ctx: AnnotationContext) -> None:
    ev = ctx.event
    if ev.takeoff_time is not None:
        ctx.mark(ev.takeoff_time, "takeoff", pos=ctx.kin.body_at("pelvis", ev.takeoff_time))
    if ev.landed and ev.landing_time is not None:
        ctx.mark(ev.landing_time, "landing", pos=ctx.kin.body_at("pelvis", ev.landing_time))
    if ctx.result.valid and math.isfinite(ctx.result.raw_score):
        val = float(ctx.result.raw_score)
        ctx.mark(ctx.t_last, "result", value=val, label=f"{val:.2f} pts")
    ctx.physics.update(
        peak_air_height_m=float(ev.peak_air_height_m),
        air_pitch_rad=float(ev.air_pitch_rad),
        air_yaw_rad=float(ev.air_yaw_rad),
    )


def _curling(ctx: AnnotationContext) -> None:
    ev = ctx.event
    rel_t = getattr(ev.grip, "release_time", None)
    if rel_t is not None:
        pos = ev.release_pos if ev.release_pos is not None else ctx.kin.body_at("curling_stone", rel_t)
        ctx.mark(rel_t, "release", pos=pos)
    if ctx.result.valid and math.isfinite(ctx.result.raw_score):
        val = float(ctx.result.raw_score)
        ctx.mark(
            ctx.t_last,
            "result",
            pos=ctx.kin.body_at("curling_stone", ctx.t_last),
            value=val,
            label=f"{val:.2f} pts",
        )
    ctx.physics.update(
        ice_friction=float(ev.ice_friction),
        curl_coeff=float(ev.curl_coeff),
        release_speed=float(ev.release_speed),
    )


def _golf_drive(ctx: AnnotationContext) -> None:
    ev = ctx.event
    if ev.struck and ev.strike_time is not None:
        ctx.mark(
            ev.strike_time,
            "release",
            pos=ctx.kin.body_at("golf_ball", ev.strike_time),
            label="strike",
        )
    if ev.impact_time is not None and ev.impact_pos is not None and ctx.result.valid:
        val = float(ctx.result.raw_score)
        ctx.mark(
            ev.impact_time,
            "landing_mark",
            pos=[float(ev.impact_pos[0]), float(ev.impact_pos[1]), 0.0],
            value=val,
            label=f"{val:.2f} m",
        )
    ctx.physics.update(
        launch_speed=float(ev.launch_speed),
        launch_angle_deg=float(ev.launch_angle_deg),
        launch_backspin_rps=float(ev.launch_backspin_rps),
        **_wind(ev.wind),
    )


def _shooting_pistol(ctx: AnnotationContext) -> None:
    ev = ctx.event
    tx = float(ev.target_center[0])
    for st, (iy, iz), sc in zip(ev.shot_times, ev.shot_impacts_yz, ev.shot_scores, strict=False):
        ctx.mark(st, "shot", pos=[tx, float(iy), float(iz)], value=float(sc), label=f"{sc:.1f}")
    if ctx.result.valid and math.isfinite(ctx.result.raw_score):
        val = float(ctx.result.raw_score)
        ctx.mark(ctx.t_last, "result", pos=ev.target_center, value=val, label=f"{val:.2f} pts")
    ctx.physics.update(
        shots_fired=int(ev.shots_fired),
        target_center=[float(v) for v in ev.target_center],
    )


ADAPTERS: dict[str, Adapter] = {
    "sprint_100m": _sprint_100m,
    "hurdles_110m": _hurdles_110m,
    "race_walk": _race_walk,
    "long_jump": _long_jump,
    "high_jump": _high_jump,
    "pole_vault": _pole_vault,
    "javelin_throw": _javelin_throw,
    "discus_throw": _discus_throw,
    "hammer_throw": _hammer_throw,
    "shot_put": _shot_put,
    "swimming": _swimming,
    "cycling": _cycling,
    "triathlon": _triathlon,
    "alpine_skiing": _alpine_skiing,
    "ski_jumping": _ski_jumping,
    "freestyle_skiing": _freestyle_skiing,
    "curling": _curling,
    "golf_drive": _golf_drive,
    "shooting_pistol": _shooting_pistol,
}


def _frame_times(event: BaseOlympicEvent, n: int) -> np.ndarray:
    times = np.arange(n, dtype=np.float64) * float(event.META.control_dt)
    if n and event.data is not None:
        times[-1] = min(times[-1], float(event.data.time))
    return times


def annotate(
    event: BaseOlympicEvent,
    result: AttemptResult,
    frames: np.ndarray,
    times: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return ``{"sync", "marks", "physics"}`` for a finalized attempt and its recorded frames.

    ``times`` are the frames' simulation times; by default frame k is at ``k * control_dt`` and
    the last frame at the event's final ``data.time``.
    """
    n = int(frames.shape[0])
    if times is None:
        times = _frame_times(event, n)
    ctx = AnnotationContext(
        event=event, result=result, frames=frames, times=np.asarray(times, dtype=np.float64)
    )
    adapter = ADAPTERS.get(event.META.event_id)
    if adapter is not None:
        adapter(ctx)
    elif result.valid and math.isfinite(result.raw_score):
        ctx.mark(ctx.t_last, "result", value=float(result.raw_score))
    for foul in result.fouls:
        ctx.mark(foul.time, "foul", label=foul.code)
    marks = sorted(ctx.marks, key=lambda m: m["t"])
    return {"sync": dict(ctx.sync), "marks": marks, "physics": dict(ctx.physics)}
