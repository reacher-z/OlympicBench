// Cycling camera rigs. Each is a pure function of broadcast time T (positions come from the
// recorded root trajectories through RigContext.posAt, including coasting and falling past
// the end of a recording), so paused frames and scripted screenshots are reproducible.
// Rig ids: low_start (alias start, start_gate), rail, trackside (alias low_trackside),
// finish, photo_finish, finish_replay (alias replay), wide, overhead, orbit.
//
// The director only names the rig it wants, so `low_start` serves both of its uses: the gate
// row at the start, and (once the leader is past half distance, which is where the director's
// finish replay asks for it) the low head-on angle beyond the finish line.
import { type PerspectiveCamera, Quaternion, Vector3 } from 'three/webgpu';
import type { Entrant } from '../../entrants/entrant';
import type { Course, Oval } from './layout';

export const CYCLING_RIGS = ['low_start', 'rail', 'trackside', 'finish', 'photo_finish', 'finish_replay', 'wide', 'overhead', 'orbit'] as const;
export type CyclingRig = (typeof CYCLING_RIGS)[number];
const ALIASES: Record<string, CyclingRig> = {
  start: 'low_start',
  start_gate: 'low_start',
  low_trackside: 'trackside',
  follow_rail: 'rail',
  replay: 'finish_replay',
};

export function cyclingRigId(rig: string): CyclingRig | null {
  if ((CYCLING_RIGS as readonly string[]).includes(rig)) return rig as CyclingRig;
  return ALIASES[rig] ?? null;
}

export interface RigContext {
  entrants: readonly Entrant[];
  course: Course;
  oval: Oval;
  /** world y of each entrant's lane centre */
  laneY: number[];
  /**
   * World root position of entrant i at broadcast time T including any motion past its
   * recording (coasting, falling); defaults to Entrant.rootPosAt.
   */
  posAt?(i: number, T: number, out: Vector3): Vector3;
  /** whether entrant i is still moving at T (racing or coasting; false once down or stopped) */
  moving?(i: number, T: number): boolean;
  /** broadcast time each entrant crosses the line (null: no finish) */
  finishT?: (number | null)[];
}

/** Post look a rig asks for: letterbox bars and depth of field on its subject. */
export interface RigCinema {
  letterbox: boolean;
  dof: { aperture: number; range: number } | null;
}

/** Leader past half distance: `low_start` has become the finish-line angle. */
function lateLowStart(ctx: RigContext, T: number): boolean {
  const { course } = ctx;
  return leadX(ctx, T) > course.startX + 0.5 * (course.finishX - course.startX);
}

export function rigCinema(rig: string, T = 0, ctx: RigContext | null = null): RigCinema {
  switch (cyclingRigId(rig)) {
    case 'photo_finish':
      return { letterbox: true, dof: { aperture: 1.0, range: 3.0 } };
    case 'finish':
      return { letterbox: true, dof: null };
    case 'finish_replay':
      return { letterbox: true, dof: { aperture: 1.1, range: 3.5 } };
    case 'rail':
      return { letterbox: false, dof: { aperture: 1.1, range: 5 } };
    case 'low_start':
      if (ctx && lateLowStart(ctx, T)) return { letterbox: true, dof: { aperture: 1.1, range: 3.5 } };
      return { letterbox: false, dof: { aperture: 1.2, range: 8 } };
    case 'trackside':
      return { letterbox: false, dof: { aperture: 1.3, range: 4 } };
    default:
      return { letterbox: false, dof: null };
  }
}

const tmp = new Vector3();
const look = new Vector3();
const Z = new Vector3(0, 0, 1);
const qYaw = new Quaternion();

function riderAt(ctx: RigContext, i: number, T: number, out: Vector3): Vector3 {
  const e = ctx.entrants[i];
  return ctx.posAt ? ctx.posAt(i, T, out) : e.rootPosAt(T, out);
}

function positions(ctx: RigContext, T: number): Vector3[] {
  return ctx.entrants.map((_, i) => riderAt(ctx, i, T, new Vector3()));
}

function leadX(ctx: RigContext, T: number): number {
  let m = -Infinity;
  for (let i = 0; i < ctx.entrants.length; i++) m = Math.max(m, riderAt(ctx, i, T, tmp).x);
  return m;
}

/** Leading group: mean root position of entrants within `within` m of the leader at T. */
export function packAt(ctx: RigContext, T: number, out = new Vector3(), within = 12): Vector3 {
  const ps = positions(ctx, T);
  if (!ps.length) return out.set(0, 0, 0.8);
  const lead = Math.max(...ps.map((p) => p.x));
  const pack = ps.filter((p) => p.x > lead - within);
  out.set(0, 0, 0);
  for (const p of pack) out.add(p);
  return out.divideScalar(pack.length);
}

/**
 * Pack position averaged over a `win`-second window centred on T: smooth without lagging
 * behind the riders (the replay is known ahead of time, so this stays a pure function of T).
 */
export function smoothPack(ctx: RigContext, T: number, win = 0.35, out = new Vector3(), within = 12): Vector3 {
  const taps = 5;
  const acc = new Vector3();
  for (let i = 0; i < taps; i++) acc.add(packAt(ctx, T + win * (i / (taps - 1) - 0.5), tmp, within));
  return out.copy(acc).divideScalar(taps);
}

/** Index of the leading rider at T (largest x on the straight). */
function leaderIndex(ctx: RigContext, T: number): number {
  let best = 0;
  let bx = -Infinity;
  for (let i = 0; i < ctx.entrants.length; i++) {
    const x = riderAt(ctx, i, T, tmp).x;
    if (x > bx) {
      bx = x;
      best = i;
    }
  }
  return best;
}

/** Position of entrant i averaged over a centred window (no lag, pure in T). */
function smoothRider(ctx: RigContext, i: number, T: number, win: number, out: Vector3): Vector3 {
  const taps = 5;
  const acc = new Vector3();
  for (let k = 0; k < taps; k++) acc.add(riderAt(ctx, i, T + win * (k / (taps - 1) - 0.5), tmp));
  return out.copy(acc).divideScalar(taps);
}

/**
 * The rider the photo-finish lens watches: the next to arrive (the leader of those still short
 * of the line, within 25 m of it), else whoever is nearest the line.
 */
function lineSubject(ctx: RigContext, T: number): number {
  const fx = ctx.course.finishX;
  let best = -1;
  let bx = -Infinity;
  let near = 0;
  let nd = Infinity;
  for (let i = 0; i < ctx.entrants.length; i++) {
    const moving = ctx.moving ? ctx.moving(i, T) : true;
    const x = riderAt(ctx, i, T, tmp).x;
    if (moving && x < fx + 0.6 && x > fx - 25 && x > bx) {
      bx = x;
      best = i;
    }
    const d = Math.abs(x - fx - 1) + (moving ? 0 : 50);
    if (d < nd) {
      nd = d;
      near = i;
    }
  }
  return best >= 0 ? best : near;
}

/** The winner (first across the line) and the time it crosses, if anyone finishes. */
function winner(ctx: RigContext): { i: number; T: number } | null {
  let best: { i: number; T: number } | null = null;
  (ctx.finishT ?? []).forEach((t, i) => {
    if (t !== null && (!best || t < best.T)) best = { i, T: t };
  });
  return best;
}

/**
 * Subject of the finish-line angle: the winner, whose crossing is the replayed moment (the
 * director ghosts every other entrant during the replay), before and after it crosses; without
 * a finisher, whoever is next to the line.
 */
function finishSubject(ctx: RigContext, T: number): number {
  const w = winner(ctx);
  if (w) return w.i;
  return lineSubject(ctx, T);
}

/**
 * Sets the vertical fov. On a portrait screen the horizontal coverage of the landscape frame
 * is held instead (the riders spread sideways), up to a 100 degree vertical fov; `hold` < 1
 * keeps only that share of it (single-subject angles: the subject stays large on a phone).
 */
export function setFov(cam: PerspectiveCamera, fov: number, hold = 1): void {
  let v = fov;
  const aspect = cam.aspect || 16 / 9;
  if (aspect < 1) {
    const h = Math.tan((fov * Math.PI) / 360) * (16 / 9) * hold;
    v = Math.min(100, (2 * Math.atan(h / aspect) * 180) / Math.PI);
  }
  if (Math.abs(cam.fov - v) > 1e-3) {
    cam.fov = v;
    cam.updateProjectionMatrix();
  }
}

/**
 * Smallest vertical fov (deg, within [lo, hi]) that keeps every point inside `margin` of the
 * frame (NDC) for the camera's current pose; the camera's matrices are updated.
 */
export function fitFov(cam: PerspectiveCamera, pts: Vector3[], margin: number, lo: number, hi: number): number {
  cam.updateMatrixWorld(true);
  const aspect = cam.aspect || 16 / 9;
  let need = 0;
  for (const p of pts) {
    const v = tmp.copy(p).applyMatrix4(cam.matrixWorldInverse);
    if (v.z > -0.5) continue;
    need = Math.max(need, Math.abs(v.y / v.z), Math.abs(v.x / v.z) / aspect);
  }
  const fov = (2 * Math.atan(need / margin) * 180) / Math.PI;
  return Math.min(hi, Math.max(lo, fov));
}

/** Turns the camera about world up so a point it looks at lands at horizontal NDC `ndcX`. */
function yawToNdc(cam: PerspectiveCamera, ndcX: number): void {
  const tH = Math.tan((cam.fov * Math.PI) / 360) * (cam.aspect || 16 / 9);
  cam.quaternion.premultiply(qYaw.setFromAxisAngle(Z, Math.atan(ndcX * tH)));
  cam.updateMatrixWorld(true);
}

const smooth01 = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** World point the rig's depth of field focuses on at T (its subject). */
export function rigFocus(rig: string, T: number, ctx: RigContext, out: Vector3): Vector3 {
  switch (cyclingRigId(rig)) {
    case 'rail':
    case 'trackside':
      return smoothRider(ctx, leaderIndex(ctx, T), T, 0.3, out);
    case 'photo_finish':
      return smoothRider(ctx, lineSubject(ctx, T), T, 0.2, out);
    case 'finish_replay':
      return smoothRider(ctx, finishSubject(ctx, T), T, 0.2, out);
    case 'low_start':
      if (lateLowStart(ctx, T)) return smoothRider(ctx, finishSubject(ctx, T), T, 0.2, out);
      return smoothPack(ctx, T, 0.2, out);
    default:
      return smoothPack(ctx, T, 0.2, out);
  }
}

/** The finish-line angle: low on the infield beyond the line, a slow dolly, the arriving rider. */
function placeFinishReplay(T: number, cam: PerspectiveCamera, ctx: RigContext, yMid: number): void {
  const { course, oval } = ctx;
  const i = finishSubject(ctx, T);
  const p = smoothRider(ctx, i, T, 0.3, look);
  // dolly drifts 0.4 m/s along the line, centred on the subject's crossing
  const dx = Math.max(-1.2, Math.min(1.2, 0.4 * ((p.x - course.finishX) / 14)));
  cam.position.set(course.finishX + 3 + dx, oval.p.yIn + 1.6, 0.9);
  cam.lookAt(look.set(p.x - 0.6, 0.65 * p.y + 0.35 * yMid, 0.85));
  // the lens lengthens as the subject rolls away (it keeps ~a quarter of the frame height)
  const dist = cam.position.distanceTo(look);
  setFov(cam, Math.min(32, Math.max(14, (2 * Math.atan(3.4 / Math.max(1, dist)) * 180) / Math.PI)), 0.6);
}

/** Places `cam` for rig `id` at broadcast time T; false when the rig id is not a cycling rig. */
export function placeCyclingCamera(rig: string, T: number, cam: PerspectiveCamera, ctx: RigContext): boolean {
  const id = cyclingRigId(rig);
  if (!id || !ctx.entrants.length) return false;
  const { course, oval } = ctx;
  const yIn = oval.p.yIn;
  const ys = ctx.laneY.length ? ctx.laneY : [0];
  const yTop = Math.max(...ys);
  const yBot = Math.min(...ys);
  const yMid = (yTop + yBot) / 2;
  cam.up.set(0, 0, 1);
  switch (id) {
    case 'low_start': {
      if (lateLowStart(ctx, T)) {
        placeFinishReplay(T, cam, ctx, yMid);
        return true;
      }
      // low, in front of the gates on the infield side, looking back along the row of bikes
      const push = smooth01(-6, 0, T);
      cam.position.set(course.startX + 4.6 - 0.5 * push, yTop + 5.2 - 0.4 * push, 0.72 - 0.04 * push);
      const pack = smoothPack(ctx, T, 0.25, look);
      const follow = smooth01(0.2, 1.6, T);
      look.set(course.startX - 0.4 + (pack.x - course.startX) * follow, yMid - (0.4 * (yTop - yMid)) / 3, 0.52 + 0.1 * follow);
      cam.lookAt(look);
      // every bike whole in frame: centre the row's horizontal span, then fit the fov to it
      const bikes = positions(ctx, T).flatMap((p) => [p.clone().setX(p.x - 1).setZ(0.05), p.clone().setX(p.x + 1).setZ(1.55)]);
      setFov(cam, 34 - 4 * push);
      cam.updateMatrixWorld(true);
      let lo = Infinity;
      let hi = -Infinity;
      for (const q of bikes) {
        const v = tmp.copy(q).project(cam);
        lo = Math.min(lo, v.x);
        hi = Math.max(hi, v.x);
      }
      yawToNdc(cam, -(lo + hi) / 2);
      setFov(cam, fitFov(cam, bikes, 0.9, 30 - 4 * push, 44));
      return true;
    }
    case 'finish_replay': {
      placeFinishReplay(T, cam, ctx, yMid);
      return true;
    }
    case 'rail': {
      // infield rail dolly running just ahead of the leading group (riders within 6 m of the
      // leader), three-quarter front: the leader at 60 % of the frame width, the group
      // trailing to the left, boards in the lower third, the barrier and crowd behind
      const ps = positions(ctx, T);
      const li = leaderIndex(ctx, T);
      const lead = smoothRider(ctx, li, T, 0.4, new Vector3());
      const group = ps.map((_, i) => i).filter((i) => ps[i].x > ps[li].x - 6);
      const pts = group.map((i) => smoothRider(ctx, i, T, 0.4, new Vector3()));
      // the dolly track ends with the home straight; past it the camera pans with the riders
      const x = Math.min(lead.x + 4.6, course.deckMaxX - 2);
      const nearY = Math.max(...pts.map((p) => p.y));
      const railY = Math.max(yIn + 1.2, nearY + course.laneHalfWidth + 2.2);
      cam.position.set(x, railY, 1.3);
      const frame = pts.flatMap((p) => [p.clone().setZ(0.12), p.clone().setZ(1.6)]);
      // fit the group with the leader held at 60 % of the width (a few fixed-point steps)
      let fov = 28;
      for (let k = 0; k < 6; k++) {
        setFov(cam, fov);
        cam.lookAt(look.set(lead.x, lead.y, 1.05));
        yawToNdc(cam, 0.2);
        let m = 0;
        for (const q of frame) {
          const v = tmp.copy(q).project(cam);
          m = Math.max(m, Math.abs(v.x), Math.abs(v.y));
        }
        if (m <= 0.86 || fov >= 46) break;
        fov = Math.min(46, fov * Math.min(1.5, Math.max(1.05, m / 0.84)));
      }
      return true;
    }
    case 'trackside': {
      // static low camera on the infield apron between distance boards, panning with the leader
      const mid = course.startX + (course.finishX - course.startX) * 0.5;
      const x0 = mid + 5;
      cam.position.set(x0, yIn + 1.35, 0.32);
      const p = smoothRider(ctx, leaderIndex(ctx, T), T, 0.3, look);
      cam.lookAt(look.set(p.x, 0.6 * p.y + 0.4 * yMid, 0.78));
      setFov(cam, 26, 0.65);
      return true;
    }
    case 'finish': {
      // low, just past the line on the infield side: gantry, timing beam and riders crossing
      cam.position.set(course.finishX + 5.2, yIn + 1.5, 0.82);
      const p = smoothPack(ctx, T, 0.2, look);
      const toward = smooth01(course.finishX - 14, course.finishX, p.x);
      cam.lookAt(look.set(course.finishX - 2.2 + 0.9 * toward, yMid - 0.6, 1.0));
      setFov(cam, 40);
      return true;
    }
    case 'photo_finish': {
      // low on the infield apron, on the line: it whips from the approaching rider to straight
      // across the line as they arrive, so the riders cross side-on with the line splitting
      // the frame (letterboxed); the mast, the near post and its photocell are hidden
      const near = yTop + course.laneHalfWidth;
      cam.position.set(course.finishX, near + 3.2, 1.25);
      const p = smoothRider(ctx, lineSubject(ctx, T), T, 0.3, new Vector3());
      const gap = Math.max(0, course.finishX - p.x);
      const back = Math.min(18, 0.75 * gap) * smooth01(0.6, 3.5, gap);
      cam.lookAt(look.set(course.finishX - back, yMid - 1 + 0.25 * Math.min(1, gap / 10) * (p.y - yMid), 0.62 + 0.1 * Math.min(1, gap / 10)));
      // a long lens on the approach, opening up to every lane at the line
      // (the lanes lie in depth across the line, so a phone may crop the sides)
      setFov(cam, 30 - 12 * smooth01(2, 12, gap), 0.6);
      return true;
    }
    case 'wide': {
      // TV platform high in the main stand: the riders on the home straight in the foreground,
      // the dressed infield and the banked turn behind. It tracks every rider still moving
      // (racers and finishers coasting into the turn) and widens to keep them all in frame.
      const moving = ctx.entrants.map((_, i) => i).filter((i) => (ctx.moving ? ctx.moving(i, T) : true));
      const subj = moving.length ? moving : ctx.entrants.map((_, i) => i);
      const pts = subj.map((i) => smoothRider(ctx, i, T, 1.0, new Vector3()));
      let x0 = Infinity;
      let x1 = -Infinity;
      for (const p of pts) {
        x0 = Math.min(x0, p.x);
        x1 = Math.max(x1, p.x);
      }
      const cxp = (x0 + x1) / 2;
      const cx = Math.min(oval.p.x1 + 4, Math.max(course.startX + 8, cxp));
      const outer = yIn - oval.p.width - oval.p.outer;
      const ymean = pts.reduce((a, p) => a + p.y, 0) / pts.length;
      const frame = pts.flatMap((p) => [p.clone().setZ(0), p.clone().setZ(1.6)]);
      // as close as the field allows: the platform climbs the stand until everyone fits
      for (let k = 0; k < 8; k++) {
        cam.position.set(cx - 6, outer - 3.6 - 1.6 * k, 9.5 + 1.4 * k);
        cam.lookAt(look.set(cxp + 2, ymean + 6, 0.3));
        setFov(cam, fitFov(cam, frame, 0.86, 40, 64));
        let m = 0;
        for (const q of frame) {
          const v = tmp.copy(q).project(cam);
          m = Math.max(m, Math.abs(v.x), Math.abs(v.y));
        }
        if (m <= 0.92) break;
      }
      return true;
    }
    case 'overhead': {
      // spider-cam over the leading group, tilted forward along the straight: the boards,
      // lines and the riders' shadows read, with the banking rising ahead
      // low enough (7.5 m) that the leading riders fill ~15 % of the frame height; the lens
      // opens up only as far as the leading group's spread across the lanes needs
      const p = smoothPack(ctx, T, 0.5, look, 5);
      const cy = 0.6 * p.y + 0.4 * yMid;
      cam.position.set(p.x - 3.4, cy + 0.6, 7.5);
      cam.lookAt(look.set(p.x + 1.5, cy - 0.2, 0.3));
      const lx = leadX(ctx, T);
      const grp = positions(ctx, T).filter((q) => q.x > lx - 5);
      setFov(cam, 30);
      setFov(cam, fitFov(cam, grp.flatMap((q) => [q.clone().setX(q.x - 0.9).setZ(0.1), q.clone().setX(q.x + 0.9).setZ(1.4)]), 0.85, 30, 44));
      return true;
    }
    case 'orbit': {
      // slow orbit around the leading group, held inside the track: never closer than ~6 m to
      // the first row of the stands, never inside the infield furniture
      const c = smoothPack(ctx, T, 0.6, new Vector3(), 6);
      const a = 0.22 * T + 2.2;
      const R = 7.5;
      const W = oval.p.width;
      const px = c.x + R * Math.cos(a);
      const py = Math.min(yIn + 2.5, Math.max(yIn - W + 3, c.y + R * Math.sin(a)));
      cam.position.set(px, py, 2.3 + 0.5 * Math.sin(0.5 * a));
      cam.lookAt(look.set(c.x, c.y, 0.75));
      const ps = positions(ctx, T).filter((q) => q.x > c.x - 8 && q.x < c.x + 8);
      setFov(cam, fitFov(cam, ps.flatMap((q) => [q.clone().setZ(0.1), q.clone().setZ(1.5)]), 0.8, 34, 60));
      return true;
    }
  }
}
