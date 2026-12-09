// Per-entrant implement analysis, precomputed once per scene from the recorded qpos:
// the trail point's lane-local path at every replay frame, release / landing from the
// header marks, and the lane extents used for spacing, nets and camera hints.
import type { OlyrMark, Replay, Vec3 } from '../../core/types';
import { KinematicModel } from '../../kinematics/fk';

export interface ImplementSpec {
  /** body whose path is traced (e.g. javelin, discus, hammer_head, shot_ball) */
  body: string;
  /** point in that body's frame used for the trail (javelin: the tail end) */
  offset: Vec3;
  /** the trail also runs before release (hammer spins), with this tail length (s) */
  preReleaseTail?: number;
  /** implement origin height (m) at which it touches the turf (first contact ends the trail) */
  contactZ?: number;
  /**
   * trace the flight as a fitted parabola: the body origin of a tumbling javelin circles its
   * centre of mass and would draw a wobble
   */
  ballistic?: boolean;
}

export interface Flight {
  /** body id of the traced implement body, or -1 when the replay has none */
  bodyId: number;
  /** body name, for director hints */
  body: string;
  /** lane-local trail point per replay frame (xyz, nFrames * 3) */
  path: Float32Array;
  /** lane-local implement body origin per replay frame (xyz) */
  origin: Float32Array;
  nFrames: number;
  dt: number;
  t0: number;
  release: OlyrMark | null;
  landing: OlyrMark | null;
  /** replay time the trail starts (release, or 0 for spin trails), null = no trail */
  trailStart: number | null;
  /** replay time the trail ends: first ground contact after release (the landing mark, or
   * the first frame the implement is down), else the last frame */
  trailEnd: number;
  /** the implement flew (>= 1.5 m from release to first contact): draw and follow its arc */
  arc: boolean;
  valid: boolean;
  /** first foul label from the header, if any */
  foul: string | null;
  /** max |y| (lane-local) of the implement up to landing, robot root and landing mark */
  maxAbsY: number;
  /** max x reached by the implement (whole replay) */
  maxX: number;
  /** horizontal heading of the flight at landing (radians about +Z), 0 when unknown */
  heading: number;
  /** implement speed (m/s) just before landing, 0 when unknown */
  impactSpeed: number;
  /** lane-local origin track (xyz per frame) of every listed body, with its role */
  tracks: { name: string; role: 'robot' | 'equipment'; xyz: Float32Array }[];
}

function rotate(q: ArrayLike<number>, qo: number, v: Vec3, out: number[]): void {
  // MuJoCo [w,x,y,z] rotation of v
  const w = q[qo];
  const x = q[qo + 1];
  const y = q[qo + 2];
  const z = q[qo + 3];
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  out[0] = v[0] + w * tx + (y * tz - z * ty);
  out[1] = v[1] + w * ty + (z * tx - x * tz);
  out[2] = v[2] + w * tz + (x * ty - y * tx);
}

/** Header mark helpers (the header lists marks sorted by t). */
export function firstMark(replay: Replay, kind: string): OlyrMark | null {
  return replay.header.marks.find((m) => m.kind === kind) ?? null;
}

export function analyzeFlight(replay: Replay, spec: ImplementSpec): Flight {
  const kin = new KinematicModel(replay.header.model);
  const poses = kin.createPoses();
  const bodyId = kin.bodyIndex(spec.body);
  const n = replay.nFrames;
  const nq = replay.nq;
  const path = new Float32Array(n * 3);
  const origin = new Float32Array(n * 3);
  const qpos = new Float64Array(nq);
  const tmp = [0, 0, 0];
  const rootId = kin.bodies.find((b) => b.role === 'robot' && b.parent === 0)?.id ?? -1;
  const release = firstMark(replay, 'release');
  const landing = firstMark(replay, 'landing_mark');
  const fouls = replay.header.result.fouls ?? [];
  const t0 = replay.header.timing.t0 ?? 0;
  const dt = replay.dt;
  const tLast = t0 + (n - 1) * dt;
  const landT = landing ? landing.t : tLast;
  let maxAbsY = 0;
  let maxX = -Infinity;
  const tracks = kin.bodies.map((b) => ({ name: b.name, role: b.role, id: b.id, xyz: new Float32Array(n * 3) }));
  for (let k = 0; k < n; k++) {
    for (let j = 0; j < nq; j++) qpos[j] = replay.frames[k * nq + j];
    kin.compute(qpos, poses);
    for (const tr of tracks) {
      tr.xyz[k * 3] = poses.pos[tr.id * 3];
      tr.xyz[k * 3 + 1] = poses.pos[tr.id * 3 + 1];
      tr.xyz[k * 3 + 2] = poses.pos[tr.id * 3 + 2];
    }
    const t = t0 + k * dt;
    if (bodyId >= 0) {
      const p = poses.pos;
      origin[k * 3] = p[bodyId * 3];
      origin[k * 3 + 1] = p[bodyId * 3 + 1];
      origin[k * 3 + 2] = p[bodyId * 3 + 2];
      rotate(poses.quat, bodyId * 4, spec.offset, tmp);
      path[k * 3] = origin[k * 3] + tmp[0];
      path[k * 3 + 1] = origin[k * 3 + 1] + tmp[1];
      path[k * 3 + 2] = origin[k * 3 + 2] + tmp[2];
      if (t <= landT + 1e-9) maxAbsY = Math.max(maxAbsY, Math.abs(origin[k * 3 + 1]));
      maxX = Math.max(maxX, origin[k * 3]);
    }
    if (rootId >= 0) maxAbsY = Math.max(maxAbsY, Math.abs(poses.pos[rootId * 3 + 1]));
  }
  if (landing?.pos) maxAbsY = Math.max(maxAbsY, Math.abs(landing.pos[1]));
  if (!Number.isFinite(maxX)) maxX = 0;

  let trailStart: number | null = null;
  if (bodyId >= 0) {
    if (spec.preReleaseTail !== undefined) trailStart = t0;
    else if (release) trailStart = release.t;
  }

  // heading and speed over the last ~0.1 s before landing
  let heading = 0;
  let impactSpeed = 0;
  if (bodyId >= 0 && landing) {
    const k1 = Math.min(n - 1, Math.max(1, Math.round((landing.t - t0) / dt)));
    const k0 = Math.max(0, k1 - 5);
    const dx = origin[k1 * 3] - origin[k0 * 3];
    const dy = origin[k1 * 3 + 1] - origin[k0 * 3 + 1];
    const dz = origin[k1 * 3 + 2] - origin[k0 * 3 + 2];
    if (k1 > k0) {
      heading = Math.atan2(dy, dx);
      impactSpeed = Math.hypot(dx, dy, dz) / ((k1 - k0) * dt);
    }
  }

  // first ground contact after release: an implement that bounces, rolls or is carried down
  // by a falling robot is not traced past it
  let contact = landing ? landing.t : tLast;
  let arc = false;
  if (bodyId >= 0 && release) {
    const zc = spec.contactZ ?? 0.1;
    const k0 = Math.max(0, Math.ceil((release.t + 0.06 - t0) / dt - 1e-9));
    for (let k = k0; k < n; k++) {
      const t = t0 + k * dt;
      if (t >= contact) break;
      if (origin[k * 3 + 2] <= zc) {
        contact = t;
        break;
      }
    }
    const kr = Math.min(n - 1, Math.max(0, Math.round((release.t - t0) / dt)));
    const kc = Math.min(n - 1, Math.max(0, Math.round((contact - t0) / dt)));
    arc = Math.hypot(origin[kc * 3] - origin[kr * 3], origin[kc * 3 + 1] - origin[kr * 3 + 1]) >= 1.5;
    if (arc && spec.ballistic) fitBallistic(path, kr, kc);
  }

  return {
    bodyId,
    body: spec.body,
    path,
    origin,
    nFrames: n,
    dt,
    t0,
    release,
    landing,
    trailStart,
    trailEnd: contact,
    arc,
    valid: replay.header.result.valid,
    foul: fouls[0]?.code ?? replay.header.marks.find((m) => m.kind === 'foul')?.label ?? null,
    maxAbsY,
    maxX,
    heading,
    impactSpeed,
    tracks: tracks.map(({ name, role, xyz }) => ({ name, role, xyz })),
  };
}

/**
 * Replaces the points k0..k1 (xyz per frame) with a least-squares parabola per axis, the
 * centre-of-mass path of a thrown body, blended so both ends stay on the recorded points.
 */
export function fitBallistic(path: Float32Array, k0: number, k1: number): void {
  const m = k1 - k0;
  if (m < 4) return;
  for (let c = 0; c < 3; c++) {
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let s4 = 0;
    let y0 = 0;
    let y1 = 0;
    let y2 = 0;
    for (let k = k0; k <= k1; k++) {
      const u = (k - k0) / m;
      const y = path[k * 3 + c];
      const u2 = u * u;
      s0 += 1;
      s1 += u;
      s2 += u2;
      s3 += u2 * u;
      s4 += u2 * u2;
      y0 += y;
      y1 += y * u;
      y2 += y * u2;
    }
    // normal equations [s0 s1 s2; s1 s2 s3; s2 s3 s4] [a b q] = [y0 y1 y2] (Cramer)
    const det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2);
    if (Math.abs(det) < 1e-12) continue;
    const a = (y0 * (s2 * s4 - s3 * s3) - s1 * (y1 * s4 - s3 * y2) + s2 * (y1 * s3 - s2 * y2)) / det;
    const b = (s0 * (y1 * s4 - y2 * s3) - y0 * (s1 * s4 - s3 * s2) + s2 * (s1 * y2 - y1 * s2)) / det;
    const q = (s0 * (s2 * y2 - s3 * y1) - s1 * (s1 * y2 - s2 * y1) + y0 * (s1 * s3 - s2 * s2)) / det;
    const fit = (u: number) => a + b * u + q * u * u;
    const r0 = path[k0 * 3 + c] - fit(0);
    const r1 = path[k1 * 3 + c] - fit(1);
    for (let k = k0 + 1; k < k1; k++) {
      const u = (k - k0) / m;
      path[k * 3 + c] = fit(u) + r0 * (1 - u) + r1 * u;
    }
  }
}

/** Lane-local trail point at replay time t (linear between recorded frames). */
export function pathAt(f: Flight, t: number, out: number[] | Float32Array, src: Float32Array = f.path): void {
  const u = Math.min(Math.max((t - f.t0) / f.dt, 0), f.nFrames - 1);
  const i0 = Math.floor(u);
  const i1 = Math.min(i0 + 1, f.nFrames - 1);
  const a = u - i0;
  for (let c = 0; c < 3; c++) out[c] = src[i0 * 3 + c] + (src[i1 * 3 + c] - src[i0 * 3 + c]) * a;
}

// ---------------------------------------------------------------------------
// Parallel field layout

export interface SpacingRule {
  /** minimum lane pitch (m): room for the circle cage / runway */
  min: number;
  /** maximum lane pitch (m) */
  max: number;
  /** clearance added on each side of the widest recorded |y| */
  margin: number;
}

/**
 * Total width (m) the parallel throwing areas may span: the venue infield is ~73 m across,
 * so the lanes stay inside it with room for the apron and camera positions.
 */
export const FIELD_SPAN = 60;

/**
 * Lane pitch that keeps every recorded flight and landing inside its own strip, capped so
 * `count` lanes span at most FIELD_SPAN (never below the rule's minimum: room for a cage).
 * Flights wider than the capped strip cross into the neighbour's strip; the sector paint is
 * clipped per strip and cage panels the recorded motion passes through are left open.
 */
export function laneSpacing(maxAbsYs: readonly number[], rule: SpacingRule, count = maxAbsYs.length): number {
  const widest = maxAbsYs.reduce((m, v) => Math.max(m, Number.isFinite(v) ? v : 0), 0);
  const want = 2 * (widest + rule.margin);
  const cap = Math.min(rule.max, Math.max(rule.min, FIELD_SPAN / Math.max(1, count)));
  return Math.min(Math.floor(cap * 4) / 4, Math.round(Math.max(rule.min, want) * 4) / 4);
}

export type Vec2 = [number, number];

/**
 * Clips segment a→b (lane-local xy) to the lane strip |y| <= halfW. Returns null when
 * nothing is left. Used to stop each lane's sector lines where they meet the neighbour's.
 */
export function clipToStrip(a: Vec2, b: Vec2, halfW: number): [Vec2, Vec2] | null {
  let t0 = 0;
  let t1 = 1;
  const dy = b[1] - a[1];
  for (const [p, q] of [
    [-dy, a[1] + halfW],
    [dy, halfW - a[1]],
  ] as const) {
    if (Math.abs(p) < 1e-12) {
      if (q < 0) return null;
      continue;
    }
    const r = q / p;
    if (p < 0) t0 = Math.max(t0, r);
    else t1 = Math.min(t1, r);
  }
  if (t1 - t0 <= 1e-9) return null;
  const at = (t: number): Vec2 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  return [at(t0), at(t1)];
}

/**
 * Angular range [-phi, phi] of an arc of radius r (centred on the lane origin) that lies
 * inside both the sector (half angle `half`) and the strip |y| <= halfW.
 */
export function arcSpan(r: number, half: number, halfW: number): number {
  if (r <= 0) return 0;
  if (r * Math.sin(half) <= halfW) return half;
  return Math.asin(Math.min(1, halfW / r));
}

/** Gap (m) kept between a lane's distance graphics and the strip edge it shares with a neighbour. */
export const STRIP_GAP = 0.15;

/**
 * Angular range [lo, hi] of one lane's distance arc of radius r through the mark at angle
 * `mark` (rad, about the arc centre): the sector clipped to the lane's strip |y| <= halfW -
 * STRIP_GAP, stretched past the strip only on the mark's side and only as far as the mark
 * (plus `pad` metres), so a flight that drifted toward a neighbour never draws across the
 * neighbour's strip on the other side.
 */
export function laneArc(r: number, half: number, halfW: number, mark: number, pad = 0.25): [number, number] {
  const phi = arcSpan(r, half, Number.isFinite(halfW) ? Math.max(0.05, halfW - STRIP_GAP) : halfW);
  const ext = pad / Math.max(r, 1);
  let lo = -phi;
  let hi = phi;
  if (mark - ext < lo) lo = mark - ext;
  if (mark + ext > hi) hi = mark + ext;
  return [lo, hi];
}

/** Straight distance line x = d across the sector (javelin), clipped to the strip. */
export function lineHalfWidth(d: number, half: number, halfW: number): number {
  return Math.min(d * Math.tan(half), halfW);
}

// ---------------------------------------------------------------------------
// Cage panels vs recorded motion

/** 2D segment intersection test (proper or touching). */
export function segmentsIntersect(p1: Vec2, p2: Vec2, q1: Vec2, q2: Vec2): boolean {
  const d = (a: Vec2, b: Vec2, c: Vec2) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const d1 = d(q1, q2, p1);
  const d2 = d(q1, q2, p2);
  const d3 = d(p1, p2, q1);
  const d4 = d(p1, p2, q2);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

export function pointSegmentDistance(p: Vec2, a: Vec2, b: Vec2): number {
  const vx = b[0] - a[0];
  const vy = b[1] - a[1];
  const len2 = vx * vx + vy * vy;
  const t = len2 > 0 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2)) : 0;
  return Math.hypot(p[0] - (a[0] + vx * t), p[1] - (a[1] + vy * t));
}

/**
 * True when a recorded track (xyz per frame) passes through the vertical panel a→b below
 * height `top`, or comes within `clearance` of it. Cages are visual only in the physics,
 * so a panel that the recorded motion crosses is left open rather than drawn through.
 */
export function trackHitsPanel(track: Float32Array, a: Vec2, b: Vec2, top: number, clearance: number): boolean {
  const n = track.length / 3;
  for (let k = 0; k < n; k++) {
    const z = track[k * 3 + 2];
    if (z > top) continue;
    const p: Vec2 = [track[k * 3], track[k * 3 + 1]];
    if (pointSegmentDistance(p, a, b) < clearance) return true;
    if (k > 0 && track[k * 3 - 1] <= top) {
      const q: Vec2 = [track[k * 3 - 3], track[k * 3 - 2]];
      if (segmentsIntersect(q, p, a, b)) return true;
    }
  }
  return false;
}
