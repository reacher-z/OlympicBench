// Broadcast cameras for the throws, served through EventScene.cameraRig:
//  - 'implement' (the auto program's live throw shot and its replay): a 3/4 camera behind
//    and to the main-stand side of the circle (runway: tracking the approach), lens at
//    2.3 m, pitched down so the far stand and the floodlights hold the top third of the frame
//    and the field the rest. Every subject (thrower, implement, mark) is composed inside the
//    broadcast safe box: clear of the lower third (bottom left), the standings (top right)
//    and the player bar. Through the wind-up the thrower stands right of centre; after
//    release the head pans and tilts with the implement and pushes in on the landing.
//  - 'follow' (the replay's release angle): a front 3/4 lens on the thrower.
//  - 'wide': a cable camera over the inside of the home straight, high enough to see every
//    throwing area and sector, looking across the field to the far stand.
// Portrait frames (phones) use a higher lens with a wider lens that holds the thrower in the
// free band between the standings and the player bar.
// Every pose is a pure function of broadcast time (deterministic spring smoothing), so paused
// frames, scrubbing and screenshots match playback.
import { MathUtils, type PerspectiveCamera, Vector3 } from 'three/webgpu';
import type { FieldBounds } from '../../core/types';
import { springScalar } from '../../director/smooth';
import type { Entrant } from '../../entrants/entrant';
import { type Flight, pathAt } from './flight';

export interface ThrowCamContext {
  entrants: Entrant[];
  flights: Flight[];
  laneYs: number[];
  runway: boolean;
  /** circle radius (0 for the runway) */
  circleR: number;
  /** sector half angle (rad) */
  sectorHalf: number;
  bounds: FieldBounds;
}

const DEG = Math.PI / 180;
const tmp = [0, 0, 0];
const _a = new Vector3();
const _b = new Vector3();
const _c = new Vector3();
const _look = new Vector3();
const _pos = new Vector3();

/** Lens placement for the 3/4 throw camera relative to the lane origin (circle centre). */
export const THROW_CAM = {
  /** behind the circle (m, -x) */
  back: 8.9,
  /** toward the main stand (m, -y) */
  side: 4.7,
  /** lens height (m) */
  height: 2.3,
  /** vertical field of view through the wind-up (deg) */
  fov: 30,
};

/** Portrait (phone) placement: higher, closer behind, a wide lens. */
export const THROW_CAM_PORTRAIT = { back: 7.0, side: 2.4, height: 3.8, fov: 50 };

/**
 * Screen boxes (fractions of the frame, u right, v down). SAFE: where subjects are composed in
 * a landscape frame: right of the lower third (left 0-47 %, bottom 72-100 %), left of the
 * standings (right 27 %, top 14-56 %) and above the player bar. PORTRAIT: the free band
 * between the standings (top ~38 %) and the player bar (bottom ~22 %).
 */
export const SAFE = { u0: 0.36, u1: 0.7, v0: 0.17, v1: 0.7 };
export const PORTRAIT_BAND = { v0: 0.42, v1: 0.78 };
/** Lower-third keep-out (fractions of a landscape frame): left 47 %, bottom 28 %. */
export const LOWER_THIRD = { u1: 0.47, v0: 0.72 };
/** Horizon (stand base) no lower than this fraction of the frame on the composed holds. */
const HORIZON_V = 0.34;

interface Times {
  /** broadcast release time */
  rel: number;
  /** broadcast first ground contact (trail end) */
  end: number;
  /** the implement flew far enough to follow */
  arc: boolean;
  /** broadcast time of the flight's apex */
  apexT: number;
  /** broadcast time the thrower goes down in the circle (a fall foul), else Infinity */
  fallT: number;
}

const timesCache = new WeakMap<Flight, Times>();

function timesOf(e: Entrant, f: Flight): Times {
  const hit = timesCache.get(f);
  if (hit) return hit;
  const a = e.anchor;
  const rel = f.release ? f.release.t - a : e.span.start + 1.5;
  const end = Math.max(f.trailEnd - a, rel);
  // apex of the flight between release and first contact
  let apexT = rel;
  let top = -Infinity;
  for (let t = rel; t <= end; t += 0.02) {
    pathAt(f, t + a, tmp, f.origin);
    if (tmp[2] > top) {
      top = tmp[2];
      apexT = t;
    }
  }
  const fall = e.replay.header.marks.find((m) => m.kind === 'foul' && /FALL/i.test(m.label ?? ''));
  const tm: Times = { rel, end, arc: f.arc, apexT, fallT: fall ? fall.t - a : Infinity };
  timesCache.set(f, tm);
  return tm;
}

/** Thrower chest (world) at broadcast t; follows a fall down toward the turf. */
function thrower(e: Entrant, t: number, out: Vector3): Vector3 {
  e.rootPosAt(t, out);
  out.z = MathUtils.clamp(out.z + 0.12, 0.35, 1.0);
  return out;
}

/** Implement (world) at broadcast t, held at its first ground contact afterwards. */
function implement(e: Entrant, f: Flight, oy: number, t: number, tm: Times, out: Vector3): Vector3 {
  const rt = Math.min(Math.max(t, tm.rel), tm.end) + e.anchor;
  pathAt(f, rt, tmp, f.origin);
  return out.set(tmp[0], tmp[1] + oy, tmp[2]);
}

interface Aim {
  yaw: number;
  pitch: number;
  fov: number;
}

interface Box {
  u0: number;
  u1: number;
  v0: number;
  v1: number;
}

/** Azimuth (+ = screen left), elevation and horizontal distance of q from the lens. */
function angles(pos: Vector3, q: Vector3): [number, number, number] {
  const dx = q.x - pos.x;
  const dy = q.y - pos.y;
  const h = Math.hypot(dx, dy);
  return [Math.atan2(dy, dx), Math.atan2(q.z - pos.z, h), h];
}

/**
 * Aim that composes the angular box of `pts` (azimuth, elevation pairs) inside the screen box
 * `box`: the lens opens between fovMin and fovMax (vertical, rad) as needed. Returns false
 * when the points do not fit at fovMax (the aim then centres them in the box).
 */
function compose(pts: [number, number][], box: Box, aspect: number, fovMin: number, fovMax: number, out: Aim): boolean {
  let a0 = Infinity;
  let a1 = -Infinity;
  let e0 = Infinity;
  let e1 = -Infinity;
  for (const [a, e] of pts) {
    a0 = Math.min(a0, a);
    a1 = Math.max(a1, a);
    e0 = Math.min(e0, e);
    e1 = Math.max(e1, e);
  }
  const needV = Math.max(Math.tan((e1 - e0) / 2) / (box.v1 - box.v0), Math.tan((a1 - a0) / 2) / ((box.u1 - box.u0) * aspect));
  const tanV = MathUtils.clamp(needV, Math.tan(fovMin / 2), Math.tan(fovMax / 2));
  const tanH = tanV * aspect;
  const uc = (box.u0 + box.u1) / 2;
  const vc = (box.v0 + box.v1) / 2;
  out.fov = 2 * Math.atan(tanV);
  out.yaw = (a0 + a1) / 2 + Math.atan((uc - 0.5) * 2 * tanH);
  out.pitch = (e0 + e1) / 2 + Math.atan((vc - 0.5) * 2 * tanV);
  return needV <= Math.tan(fovMax / 2) + 1e-9;
}

/** Highest pitch that keeps the horizon at or above screen v (fraction from the top). */
function horizonCap(fov: number, v: number): number {
  return Math.atan((v - 0.5) * 2 * Math.tan(fov / 2));
}

/** Thrower's body as two points (feet and head) under the chest at broadcast t. */
function body(e: Entrant, t: number, pos: Vector3, out: [number, number][]): void {
  const c = thrower(e, t, _b);
  const fallen = c.z < 0.6;
  _a.set(c.x, c.y, 0);
  out.push(angles(pos, _a).slice(0, 2) as [number, number]);
  _a.set(c.x, c.y, fallen ? 0.55 : 1.32);
  out.push(angles(pos, _a).slice(0, 2) as [number, number]);
}

/**
 * Landscape framing at broadcast t from the lens at `pos` (angles in radians, fov vertical):
 *  - before release: the thrower right of centre, feet at ~3/4 of the frame height, the
 *    horizon (far stand base) in the upper third;
 *  - release: the thrower and the implement leaving the hand, inside the safe box;
 *  - flight: the implement and the spot it is coming down on (the thrower too while the
 *    lens can hold all three), the lens opening up to 56 deg;
 *  - after first contact: a push-in on the mark (dust, divot, peg, label) inside the safe box.
 */
function aimLandscape(ctx: ThrowCamContext, i: number, tm: Times, pos: Vector3, aspect: number, t: number, out: Aim): Aim {
  const e = ctx.entrants[i];
  const f = ctx.flights[i];
  const oy = ctx.laneYs[i] ?? 0;
  const V0 = THROW_CAM.fov * DEG;
  const pts: [number, number][] = [];
  body(e, t, pos, pts);
  // wind-up: the thrower's box centred at (0.58, 0.63)
  compose(pts, { u0: 0.5, u1: 0.66, v0: 0.5, v1: 0.76 }, aspect, V0, V0, out);
  out.pitch = Math.min(out.pitch, horizonCap(out.fov, HORIZON_V) + 0.02);
  if (!tm.arc || t <= tm.rel - 0.12) return out;
  const im = implement(e, f, oy, t, tm, _c);
  const ip = angles(pos, im).slice(0, 2) as [number, number];
  const lm = implement(e, f, oy, tm.end, tm, _a);
  const [ly, lp, ld] = angles(pos, lm);
  const Vmax = 56 * DEG;
  // in the air the thrower (feet) holds above v 0.68 and right of u 0.4: clear of the lower third
  const fly: Box = { u0: 0.4, u1: SAFE.u1, v0: SAFE.v0 + 0.08, v1: 0.68 };
  // a thrower going down in the circle is the story: it stays in the frame, the implement
  // joins it only while both fit
  if (t > tm.fallT - 0.4) {
    if (!compose([...pts, ip], SAFE, aspect, V0, 44 * DEG, out)) compose(pts, SAFE, aspect, V0, V0, out);
    return out;
  }
  if (t < tm.rel + 0.5) {
    compose([...pts, ip], fly, aspect, V0, Vmax, out);
  } else if (t < tm.end + 0.12) {
    // the operator anticipates: the rest of the arc (apex still ahead) and the landing spot
    const path: [number, number][] = [ip, [ly, lp]];
    if (t < tm.apexT) path.push(angles(pos, implement(e, f, oy, tm.apexT, tm, _b)).slice(0, 2) as [number, number]);
    if (!compose([...pts, ...path], fly, aspect, V0 * 0.9, Vmax, out) && !compose(path, fly, aspect, V0 * 0.9, Vmax, out)) {
      // the flight outgrows the lens: hold the implement in the box
      compose([ip], fly, aspect, Vmax, Vmax, out);
    }
  } else {
    // on the mark: ~7 m around it at its distance, the mark low in the safe box and the label
    // above it; the horizon stays in the upper third
    const fov = MathUtils.clamp(2 * Math.atan(3.6 / Math.max(1, ld)), 14 * DEG, V0);
    compose([[ly, lp]], { u0: 0.5, u1: 0.62, v0: 0.62, v1: 0.68 }, aspect, fov, fov, out);
    out.pitch = Math.min(out.pitch, horizonCap(fov, HORIZON_V - 0.04) + 0.02);
  }
  return out;
}

/**
 * Portrait framing: the thrower (chest) at v ~0.58 in the free band, the implement followed
 * only while the band holds it with the thrower, then a push-in on the mark at v ~0.6.
 */
function aimPortrait(ctx: ThrowCamContext, i: number, tm: Times, pos: Vector3, aspect: number, t: number, out: Aim): Aim {
  const e = ctx.entrants[i];
  const f = ctx.flights[i];
  const oy = ctx.laneYs[i] ?? 0;
  const V = THROW_CAM_PORTRAIT.fov * DEG;
  const pts: [number, number][] = [];
  body(e, t, pos, pts);
  const band: Box = { u0: 0.28, u1: 0.72, v0: PORTRAIT_BAND.v0 + 0.06, v1: PORTRAIT_BAND.v1 - 0.04 };
  compose(pts, band, aspect, V, V, out);
  if (!tm.arc || t <= tm.rel - 0.12) return out;
  const lm = implement(e, f, oy, tm.end, tm, _a);
  const [ly, lp, ld] = angles(pos, lm);
  if (t < tm.end + 0.12) {
    // the implement joins the frame only while thrower + implement fit in the band
    const im = implement(e, f, oy, t, tm, _c);
    const ip = angles(pos, im).slice(0, 2) as [number, number];
    const both: Aim = { yaw: 0, pitch: 0, fov: 0 };
    if (compose([...pts, ip], band, aspect, V, V, both)) Object.assign(out, both);
    return out;
  }
  const fov = MathUtils.clamp(2 * Math.atan(5.5 / Math.max(1, ld)), 26 * DEG, V);
  compose([[ly, lp]], { u0: 0.45, u1: 0.55, v0: 0.6, v1: 0.64 }, aspect, fov, fov, out);
  return out;
}

/**
 * Throw camera ('implement' rig). Returns false when the entrant has no implement track (the
 * director's own follow rig takes over).
 */
export function placeThrowCam(ctx: ThrowCamContext, i: number, T: number, cam: PerspectiveCamera, hold = false): boolean {
  const e = ctx.entrants[i];
  const f = ctx.flights[i];
  if (!e || !f || f.bodyId < 0) return false;
  const oy = ctx.laneYs[i] ?? 0;
  const tm = timesOf(e, f);
  // a held shot (the viewer picked this camera) cuts to the landing camera on the mark
  if (hold && T >= tm.end + LANDING_CUT && placeLandingCam(ctx, i, T, cam, tm)) return true;
  const aspect = cam.aspect || 16 / 9;
  const portrait = aspect < 1;
  const P = portrait ? THROW_CAM_PORTRAIT : THROW_CAM;
  // lens: fixed behind the circle; on the runway it tracks the approach until the release
  if (ctx.runway) {
    const relX = thrower(e, tm.rel, _a).x;
    const xs = springScalar((t) => Math.min(thrower(e, Math.min(t, tm.rel), _b).x, relX), T, 2.2);
    _pos.set(Math.min(xs, relX) - P.back, oy - P.side, P.height);
  } else {
    // a slow creep toward the circle keeps the frame alive through the wind-up
    const creep = MathUtils.clamp(T - tm.rel, -4, 3) * 0.08;
    _pos.set(-P.back - ctx.circleR * 0.15 + creep, oy - P.side, P.height);
  }
  const pos = _pos.clone();
  // one aim per spring tap (yaw, pitch and fov share the taps' sample times)
  const cache = new Map<number, Aim>();
  const aim = (t: number): Aim => {
    let a = cache.get(t);
    if (!a) {
      a = { yaw: 0, pitch: 0, fov: 0 };
      if (portrait) aimPortrait(ctx, i, tm, pos, aspect, t, a);
      else aimLandscape(ctx, i, tm, pos, aspect, t, a);
      cache.set(t, a);
    }
    return a;
  };
  const yaw = springScalar((t) => aim(t).yaw, T, 3.6);
  const pitch = springScalar((t) => aim(t).pitch, T, 3.6);
  const fov = springScalar((t) => aim(t).fov, T, 3.6) / DEG;
  cam.position.copy(pos);
  cam.up.set(0, 0, 1);
  _look.set(pos.x + Math.cos(yaw) * Math.cos(pitch) * 10, pos.y + Math.sin(yaw) * Math.cos(pitch) * 10, pos.z + Math.sin(pitch) * 10);
  cam.lookAt(_look);
  if (Math.abs(cam.fov - fov) > 1e-3) {
    cam.fov = fov;
    cam.updateProjectionMatrix();
  }
  return true;
}

/** Seconds after first contact a held throw shot cuts to the landing camera. */
export const LANDING_CUT = 0.3;

/**
 * Landing camera (reverse angle): beside and beyond the mark on the main-stand side, lens at
 * 2.4 m, looking back across the mark toward the circle. The mark, its peg and label sit in
 * the foreground right of centre, the thrower in the mid-ground and the end stand behind.
 * A slow lateral creep keeps the hold alive.
 */
function placeLandingCam(ctx: ThrowCamContext, i: number, T: number, cam: PerspectiveCamera, tm: Times): boolean {
  const e = ctx.entrants[i];
  const f = ctx.flights[i];
  const L = f.landing?.pos;
  if (!L || !tm.arc) return false;
  const oy = ctx.laneYs[i] ?? 0;
  const d = Math.hypot(L[0], L[1]);
  if (d < 2) return false;
  const ux = L[0] / d;
  const uy = L[1] / d;
  // lateral toward the main stand (-y side of the throw direction)
  const nx = uy;
  const ny = -ux;
  const aspect = cam.aspect || 16 / 9;
  const portrait = aspect < 1;
  const beyond = MathUtils.clamp(0.4 * d, 5, 10);
  const side = portrait ? 4.2 : 3.6;
  const creep = Math.min(2.5, Math.max(0, T - tm.end - LANDING_CUT)) * 0.25;
  _pos.set(L[0] + ux * (beyond - creep) + nx * side, L[1] + oy + uy * (beyond - creep) + ny * side, portrait ? 3.0 : 2.4);
  const pos = _pos.clone();
  const mark = angles(pos, _a.set(L[0], L[1] + oy, 0)).slice(0, 2) as [number, number];
  const label = angles(pos, _a.set(L[0], L[1] + oy, 1.6)).slice(0, 2) as [number, number];
  // the throwing area (circle, or the javelin release spot) closes the frame near the horizon,
  // with the end stand and the floodlights above it
  const rel = thrower(e, tm.rel, _b);
  const origin = angles(pos, _b.set(rel.x, rel.y, 0.9)).slice(0, 2) as [number, number];
  const aim: Aim = { yaw: 0, pitch: 0, fov: 0 };
  const box = portrait ? { u0: 0.3, u1: 0.7, v0: PORTRAIT_BAND.v0, v1: PORTRAIT_BAND.v1 - 0.06 } : { u0: 0.36, u1: 0.7, v0: 0.3, v1: 0.72 };
  if (!compose([mark, label, origin], box, aspect, 26 * DEG, (portrait ? 64 : 46) * DEG, aim)) compose([mark, label], box, aspect, 30 * DEG, 30 * DEG, aim);
  cam.position.copy(pos);
  cam.up.set(0, 0, 1);
  _look.set(pos.x + Math.cos(aim.yaw) * Math.cos(aim.pitch) * 10, pos.y + Math.sin(aim.yaw) * Math.cos(aim.pitch) * 10, pos.z + Math.sin(aim.pitch) * 10);
  cam.lookAt(_look);
  const fov = aim.fov / DEG;
  if (Math.abs(cam.fov - fov) > 1e-3) {
    cam.fov = fov;
    cam.updateProjectionMatrix();
  }
  return true;
}

/**
 * Replay angle on the thrower ('follow'): a front 3/4 lens beside the throwing area on the
 * main-stand side, ~6 m from the release point at chest height, panning with the thrower's
 * chest, which it holds right of centre (clear of the lower third). The ~32 deg lens holds the
 * whole robot, also when it goes down in the circle.
 */
export function placeFollowCam(ctx: ThrowCamContext, i: number, T: number, cam: PerspectiveCamera): boolean {
  const e = ctx.entrants[i];
  const f = ctx.flights[i];
  if (!e || !f) return false;
  const tm = timesOf(e, f);
  const c = thrower(e, tm.rel, _a);
  const aspect = cam.aspect || 16 / 9;
  const portrait = aspect < 1;
  _pos.set(c.x + 3.4, c.y - 4.7, portrait ? 1.9 : 1.45);
  const fovDeg = portrait ? 46 : 32;
  const pos = _pos.clone();
  const cache = new Map<number, Aim>();
  const aim = (t: number): Aim => {
    let a = cache.get(t);
    if (!a) {
      a = { yaw: 0, pitch: 0, fov: 0 };
      const pts: [number, number][] = [];
      body(e, t, pos, pts);
      const box = portrait ? { u0: 0.4, u1: 0.6, v0: 0.46, v1: 0.74 } : { u0: 0.54, u1: 0.68, v0: 0.3, v1: 0.7 };
      compose(pts, box, aspect, fovDeg * DEG, fovDeg * DEG, a);
      cache.set(t, a);
    }
    return a;
  };
  const yaw = springScalar((t) => aim(t).yaw, T, 2.0);
  const pitch = springScalar((t) => aim(t).pitch, T, 2.0);
  cam.position.copy(pos);
  cam.up.set(0, 0, 1);
  _look.set(pos.x + Math.cos(yaw) * Math.cos(pitch) * 10, pos.y + Math.sin(yaw) * Math.cos(pitch) * 10, pos.z + Math.sin(pitch) * 10);
  cam.lookAt(_look);
  if (Math.abs(cam.fov - fovDeg) > 1e-3) {
    cam.fov = fovDeg;
    cam.updateProjectionMatrix();
  }
  return true;
}

/**
 * Wide: a high camera on the infield corner behind the circles and toward the main stand,
 * looking diagonally down every throwing area: the circles (runways) step away in the
 * foreground, the sectors fan out toward the far end and the far stand and floodlights close
 * the top of the frame. The lens is fitted to the field of play up to the 80th-percentile
 * landing.
 */
export function placeWideCam(ctx: ThrowCamContext, cam: PerspectiveCamera, aspect: number): boolean {
  const b = ctx.bounds;
  const lands = ctx.flights
    .map((f) => (f.landing?.pos ? f.landing.pos[0] : null))
    .filter((x): x is number => x !== null)
    .sort((p, q) => p - q);
  const p80 = lands.length ? lands[Math.min(lands.length - 1, Math.floor(lands.length * 0.8))] : b.max[0];
  const x0 = b.min[0];
  const x1 = Math.max(x0 + 12, Math.min(b.max[0], p80 + 4));
  const nearY = b.min[1];
  const farY = b.max[1];
  const depth = farY - nearY;
  const cy = (nearY + farY) / 2;
  const back = 10 + 0.12 * depth;
  _pos.set(x0 - back, nearY - 4 - 0.08 * depth, 9 + 0.1 * depth);
  _look.set(x0 + 0.42 * (x1 - x0) + 2, cy + 0.08 * depth, 0);
  cam.position.copy(_pos);
  cam.up.set(0, 0, 1);
  cam.lookAt(_look);
  cam.updateMatrixWorld();
  // lens that holds the near circle and the far lane's landing area
  const corners = [
    [x0, nearY + 2, 0],
    [x1, nearY + 2, 0],
    [x0 + 2, farY - 2, 0],
    [x1, farY - 2, 2.5],
  ];
  const inv = cam.matrixWorldInverse;
  let maxTanX = 0;
  let maxTanY = 0;
  for (const c of corners) {
    _a.set(c[0], c[1], c[2]).applyMatrix4(inv);
    const d = Math.max(0.5, -_a.z);
    maxTanX = Math.max(maxTanX, Math.abs(_a.x) / d);
    maxTanY = Math.max(maxTanY, Math.abs(_a.y) / d);
  }
  const tanV = Math.max(maxTanY, maxTanX / Math.max(0.5, aspect)) * 1.06;
  const fov = MathUtils.clamp((2 * Math.atan(tanV)) / DEG, 26, 60);
  if (Math.abs(cam.fov - fov) > 1e-3) {
    cam.fov = fov;
    cam.updateProjectionMatrix();
  }
  return true;
}
