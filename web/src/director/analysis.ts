// Scene analysis for the director: everything the cameras need, precomputed once per scene
// from the entrants' recordings (world-space root and implement tracks at the control rate,
// marks in broadcast time and world space, course geometry, the hero). All queries are pure
// functions of broadcast time T, which keeps every camera deterministic for a given T.
import { Matrix4, Vector3 } from 'three/webgpu';
import { rankOrder } from '../core/timeline';
import type { EventScene, FieldBounds, KeyMoment, OlyrBody, Replay, Vec3 } from '../core/types';
import type { Entrant } from '../entrants/entrant';

/** Broad event families; each gets its own shot grammar. */
export type EventKind = 'race' | 'swim' | 'tri' | 'hjump' | 'vjump' | 'throw' | 'other';

const KIND_BY_ID: Record<string, EventKind> = {
  sprint_100m: 'race',
  hurdles_110m: 'race',
  race_walk: 'race',
  cycling: 'race',
  swimming: 'swim',
  triathlon: 'tri',
  long_jump: 'hjump',
  high_jump: 'vjump',
  pole_vault: 'vjump',
  javelin_throw: 'throw',
  discus_throw: 'throw',
  hammer_throw: 'throw',
  shot_put: 'throw',
  alpine_skiing: 'race',
  ski_jumping: 'other',
  freestyle_skiing: 'other',
  curling: 'throw',
  golf_drive: 'throw',
  shooting_pistol: 'other',
};

/** Implement bodies followed by the `implement` rig, in preference order. */
const IMPLEMENT_BODIES = ['javelin', 'discus', 'shot_ball', 'shot', 'hammer_head', 'golf_ball', 'curling_stone'];

export interface TrackMark {
  /** broadcast time */
  T: number;
  kind: string;
  /** world position (lane transform applied) when the mark has one */
  pos?: Vector3;
  value?: number;
  label?: string;
}

/** Per-entrant tracks in world space, sampled at the replay's control rate. */
export class EntrantTrack {
  readonly index: number;
  /** broadcast time of frame 0 */
  readonly T0: number;
  readonly dt: number;
  readonly n: number;
  /** robot root (pelvis) world xyz per frame */
  readonly root: Float32Array;
  /** implement world xyz per frame (throws), else null */
  readonly impl: Float32Array | null;
  readonly implName: string | null;
  /** broadcast times where the recording teleports (triathlon transitions) */
  readonly disc: number[];
  readonly marks: TrackMark[];
  readonly valid: boolean;
  readonly score: number | null;
  /** lane offset: world y of the recording's y = 0 line */
  readonly laneY: number;
  /** lane transform (recording frame -> world) */
  readonly laneMatrix: Matrix4;
  /** header physics of this recording */
  readonly physics: Record<string, unknown>;
  readonly finishT: number | null;
  readonly fallT: number | null;
  readonly releaseT: number | null;
  readonly landing: TrackMark | null;
  readonly takeoffT: number | null;
  readonly maxX: number;

  constructor(index: number, e: Entrant, implBody: OlyrBody | null) {
    this.index = index;
    const r = e.replay;
    this.dt = r.dt;
    this.n = r.nFrames;
    this.T0 = (r.header.timing.t0 ?? 0) - e.anchor;
    e.root.updateMatrixWorld(true);
    const M = new Matrix4().copy(e.root.matrixWorld);
    const v = new Vector3();
    this.laneY = v.set(0, 0, 0).applyMatrix4(M).y;
    this.laneMatrix = M;
    this.physics = (r.header.physics ?? {}) as Record<string, unknown>;

    // root track straight from the free joint (or FK when the root is not free-floating)
    const root = new Float32Array(this.n * 3);
    const rootBody = e.modelBodies.find((b) => b.id === e.rootBodyId);
    const freeAdr = rootBody?.joints.length === 1 && rootBody.joints[0].type === 'free' ? rootBody.joints[0].qposadr : -1;
    const needFK = freeAdr < 0 || implBody !== null;
    const qpos = needFK ? new Float64Array(r.nq) : null;
    const poses = needFK ? e.kin.createPoses() : null;
    const impl = implBody ? new Float32Array(this.n * 3) : null;
    let maxX = -Infinity;
    for (let k = 0; k < this.n; k++) {
      const o = k * r.nq;
      if (qpos && poses) {
        for (let i = 0; i < r.nq; i++) qpos[i] = r.frames[o + i];
        e.kin.compute(qpos, poses);
      }
      if (freeAdr >= 0) v.set(r.frames[o + freeAdr], r.frames[o + freeAdr + 1], r.frames[o + freeAdr + 2]);
      else {
        const p = poses!.pos;
        const id = e.rootBodyId;
        v.set(p[id * 3], p[id * 3 + 1], p[id * 3 + 2]);
      }
      v.applyMatrix4(M);
      root[k * 3] = v.x;
      root[k * 3 + 1] = v.y;
      root[k * 3 + 2] = v.z;
      if (v.x > maxX) maxX = v.x;
      if (impl && poses && implBody) {
        const p = poses.pos;
        v.set(p[implBody.id * 3], p[implBody.id * 3 + 1], p[implBody.id * 3 + 2]).applyMatrix4(M);
        impl[k * 3] = v.x;
        impl[k * 3 + 1] = v.y;
        impl[k * 3 + 2] = v.z;
      }
    }
    this.root = root;
    this.impl = impl;
    this.implName = implBody?.name ?? null;
    this.maxX = Number.isFinite(maxX) ? maxX : 0;

    const disc = r.header.physics?.discontinuities;
    this.disc = Array.isArray(disc) ? disc.filter((x): x is number => typeof x === 'number').map((t) => t - e.anchor) : [];

    this.marks = r.header.marks.map((m) => ({
      T: m.t - e.anchor,
      kind: m.kind,
      pos: m.pos ? new Vector3(m.pos[0], m.pos[1], m.pos[2]).applyMatrix4(M) : undefined,
      value: m.value,
      label: m.label,
    }));
    this.valid = r.header.result.valid;
    this.score = r.header.result.raw_score ?? null;
    const find = (...kinds: string[]) => this.marks.find((m) => kinds.includes(m.kind)) ?? null;
    this.finishT = find('finish')?.T ?? null;
    this.releaseT = find('release')?.T ?? null;
    this.takeoffT = find('takeoff', 'plant')?.T ?? null;
    this.landing = find('landing_mark') ?? find('landing');
    const fall = r.header.result.fouls.find((f) => /FALL/i.test(f.code));
    this.fallT = fall ? fall.t - e.anchor : null;
    // first frame the pelvis drops near the ground after standing (falls, landings in the pit)
    let downT: number | null = null;
    const z0 = root[2];
    if (z0 > 0.6) {
      for (let k = 1; k < this.n; k++) {
        if (root[k * 3 + 2] < 0.45) {
          downT = this.T0 + k * this.dt;
          break;
        }
      }
    }
    this.downT = downT;
  }

  /** broadcast time the pelvis first drops below 0.45 m (a fall or a sitting landing), if ever */
  readonly downT: number | null;

  get T1(): number {
    return this.T0 + (this.n - 1) * this.dt;
  }

  private moveEndCache: number | null = null;

  /**
   * Last broadcast time the root still travels (over 0.08 m/s across a second, so a slow
   * shuffle counts): where an athlete who never finishes comes to a stop, or the end of the
   * recording if they never do.
   */
  get moveEnd(): number {
    if (this.moveEndCache !== null) return this.moveEndCache;
    const win = Math.max(1, Math.round(1 / this.dt));
    let last = this.T0;
    const r = this.root;
    for (let k = this.n - 1; k >= win; k--) {
      const a = (k - win) * 3;
      const b = k * 3;
      const d = Math.hypot(r[b] - r[a], r[b + 1] - r[a + 1]);
      if (d / (win * this.dt) > 0.08) {
        last = this.T0 + k * this.dt;
        break;
      }
    }
    this.moveEndCache = last;
    return last;
  }

  private sampleArr(arr: Float32Array, T: number, out: Vector3): Vector3 {
    let f = (T - this.T0) / this.dt;
    if (!(f > 0)) f = 0;
    if (f > this.n - 1) f = this.n - 1;
    const i0 = Math.floor(f);
    const i1 = Math.min(i0 + 1, this.n - 1);
    const u = f - i0;
    const a = i0 * 3;
    const b = i1 * 3;
    return out.set(
      arr[a] + (arr[b] - arr[a]) * u,
      arr[a + 1] + (arr[b + 1] - arr[a + 1]) * u,
      arr[a + 2] + (arr[b + 2] - arr[a + 2]) * u,
    );
  }

  /** World root position at broadcast time T (holds first/last frame outside the recording). */
  rootAt(T: number, out: Vector3): Vector3 {
    return this.sampleArr(this.root, T, out);
  }

  /** World implement position at T, or the root when there is no implement. */
  implAt(T: number, out: Vector3): Vector3 {
    return this.impl ? this.sampleArr(this.impl, T, out) : this.rootAt(T, out);
  }

  /** [lo, hi] broadcast-time segment between teleports that contains T. */
  segment(T: number): [number, number] {
    let lo = -Infinity;
    let hi = Infinity;
    for (const d of this.disc) {
      if (d <= T) lo = Math.max(lo, d);
      else hi = Math.min(hi, d);
    }
    return [lo, hi];
  }
}

export interface AnalysisInput {
  eventId: string;
  entrants: readonly Entrant[];
  scene?: Pick<EventScene, 'shots' | 'fieldBounds'> | null;
}

function implementBody(replay: Replay): OlyrBody | null {
  const eq = replay.header.model.bodies.filter((b) => b.role === 'equipment');
  for (const name of IMPLEMENT_BODIES) {
    const b = eq.find((x) => x.name === name);
    if (b) return b;
  }
  return null;
}

function inferKind(eventId: string, replay: Replay | undefined): EventKind {
  const known = KIND_BY_ID[eventId];
  if (known) return known;
  if (!replay) return 'other';
  const ph = replay.header.physics ?? {};
  if (typeof ph.water_z === 'number') return 'swim';
  if (implementBody(replay)) return 'throw';
  if (replay.header.marks.some((m) => m.kind === 'landing_mark')) return 'hjump';
  if (replay.header.marks.some((m) => m.kind === 'clearance')) return 'vjump';
  if (replay.header.marks.some((m) => m.kind === 'finish' || m.kind === 'gun')) return 'race';
  return 'other';
}

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

export class Analysis {
  readonly eventId: string;
  readonly kind: EventKind;
  readonly tracks: EntrantTrack[];
  /** broadcast-time span of the recordings (data, without the director's tail) */
  readonly start: number;
  readonly end: number;
  /** pool / open-water surface height when the event has water */
  readonly waterZ: number | undefined;
  /** course start / finish along +x (races) */
  readonly startX: number;
  readonly finishX: number | undefined;
  /** lane offsets (world y of each lane's recording line) */
  readonly laneMinY: number;
  readonly laneMaxY: number;
  readonly bounds: FieldBounds;
  readonly keyMoments: KeyMoment[];
  /** entrant indexes in results order (valid first) */
  readonly order: number[];
  /** the entrant the cameras favour: best valid result, else furthest progress */
  readonly hero: number;
  /** hip height of a standing G1 (m) */
  readonly hipZ: number;
  /** T of the first finish (races) */
  readonly firstFinishT: number | null;
  private readonly tmp = new Vector3();

  constructor(input: AnalysisInput) {
    const { entrants } = input;
    this.eventId = input.eventId;
    const r0 = entrants[0]?.replay;
    this.kind = inferKind(input.eventId, r0);
    this.tracks = entrants.map((e, i) => new EntrantTrack(i, e, this.kind === 'throw' ? implementBody(e.replay) : null));
    this.start = this.tracks.length ? Math.min(0, ...this.tracks.map((t) => t.T0)) : 0;
    this.end = this.tracks.length ? Math.max(...this.tracks.map((t) => t.T1)) : 0;
    const ph = (r0?.header.physics ?? {}) as Record<string, unknown>;
    this.waterZ = num(ph.water_z);
    this.startX = num(ph.start_x) ?? num(ph.swim_start_x) ?? 0;
    const finishMark = this.tracks.flatMap((t) => t.marks).find((m) => m.kind === 'finish' && m.pos);
    this.finishX = num(ph.finish_x) ?? (this.kind === 'swim' ? num(ph.pool_length) : undefined) ?? finishMark?.pos?.x;
    const laneYs = this.tracks.map((t) => t.laneY);
    this.laneMinY = laneYs.length ? Math.min(...laneYs) : 0;
    this.laneMaxY = laneYs.length ? Math.max(...laneYs) : 0;
    this.hipZ = this.kind === 'swim' ? (this.waterZ ?? 1.4) - 0.1 : 0.75;

    this.order = rankOrder(entrants);
    const validFirst = this.order.find((i) => this.tracks[i].valid);
    if (validFirst !== undefined) this.hero = validFirst;
    else {
      // nobody valid: the one who got furthest (races) or stayed up longest
      let best = 0;
      let bestV = -Infinity;
      this.tracks.forEach((t, i) => {
        const v = this.kind === 'race' || this.kind === 'swim' || this.kind === 'tri' ? t.maxX : (t.fallT ?? t.T1);
        if (v > bestV + 1e-9) {
          bestV = v;
          best = i;
        }
      });
      this.hero = best;
    }
    const finishes = this.tracks.map((t) => t.finishT).filter((x): x is number => x !== null);
    this.firstFinishT = finishes.length ? Math.min(...finishes) : null;

    let km: KeyMoment[] = [];
    try {
      km = input.scene?.shots().keyMoments ?? [];
    } catch {
      km = [];
    }
    if (!km.length) {
      km = this.tracks.flatMap((t) => t.marks.map((m) => ({ T: m.T, kind: m.kind, entrant: t.index })));
    }
    this.keyMoments = [...km].sort((a, b) => a.T - b.T);

    let fb: FieldBounds | undefined;
    try {
      fb = input.scene?.fieldBounds?.(entrants as Entrant[]);
    } catch {
      fb = undefined;
    }
    this.bounds = fb ?? this.computeBounds();
  }

  private computeBounds(): FieldBounds {
    const min: Vec3 = [Infinity, Infinity, 0];
    const max: Vec3 = [-Infinity, -Infinity, 2];
    const add = (x: number, y: number) => {
      min[0] = Math.min(min[0], x);
      min[1] = Math.min(min[1], y);
      max[0] = Math.max(max[0], x);
      max[1] = Math.max(max[1], y);
    };
    for (const t of this.tracks) {
      for (let k = 0; k < t.n; k += 5) add(t.root[k * 3], t.root[k * 3 + 1]);
      if (t.impl) for (let k = 0; k < t.n; k += 5) add(t.impl[k * 3], t.impl[k * 3 + 1]);
      for (const m of t.marks) if (m.pos) add(m.pos.x, m.pos.y);
    }
    if (this.finishX !== undefined) add(this.finishX, this.laneMinY);
    if (!Number.isFinite(min[0])) return { min: [-5, -5, 0], max: [5, 5, 2] };
    return { min: [min[0] - 1, min[1] - 1, 0], max: [max[0] + 1, max[1] + 1, 2] };
  }

  get count(): number {
    return this.tracks.length;
  }

  get centerY(): number {
    return (this.laneMinY + this.laneMaxY) / 2;
  }

  /** Smallest lateral distance between two lanes (m); 0 with a single entrant. */
  get lanePitch(): number {
    const ys = [...new Set(this.tracks.map((t) => +t.laneY.toFixed(4)))].sort((a, b) => a - b);
    let best = Infinity;
    for (let i = 1; i < ys.length; i++) best = Math.min(best, ys[i] - ys[i - 1]);
    return Number.isFinite(best) ? best : 0;
  }

  /** Half the lateral extent of the lanes (m). */
  get laneHalfSpan(): number {
    return (this.laneMaxY - this.laneMinY) / 2;
  }

  /** Index of the entrant furthest along +x at T (ties: lower index). */
  leaderAt(T: number): number {
    let best = 0;
    let bx = -Infinity;
    for (const t of this.tracks) {
      const x = t.rootAt(T, this.tmp).x;
      if (x > bx + 1e-6) {
        bx = x;
        best = t.index;
      }
    }
    return best;
  }

  /** Leading x at T: max root x over entrants (continuous in T). */
  leaderX(T: number): number {
    let bx = -Infinity;
    for (const t of this.tracks) bx = Math.max(bx, t.rootAt(T, this.tmp).x);
    return Number.isFinite(bx) ? bx : 0;
  }

  /**
   * Lane y of the leader at T, blended continuously between entrants that are nearly level
   * (soft-max over x), so cameras re-frame smoothly when the lead changes.
   */
  leaderY(T: number): number {
    if (!this.tracks.length) return 0;
    const lx = this.leaderX(T);
    let wsum = 0;
    let y = 0;
    for (const t of this.tracks) {
      const w = Math.exp((t.rootAt(T, this.tmp).x - lx) / 0.25);
      wsum += w;
      y += w * t.laneY;
    }
    return y / wsum;
  }

  /** Mean root position of all entrants at T. */
  centroid(T: number, out: Vector3): Vector3 {
    out.set(0, 0, 0);
    if (!this.tracks.length) return out.set(0, 0, this.hipZ);
    for (const t of this.tracks) out.add(t.rootAt(T, this.tmp));
    return out.divideScalar(this.tracks.length);
  }

  /** x extent [min, max] of entrants still upright at T (all entrants if none). */
  packX(T: number): [number, number] {
    let lo = Infinity;
    let hi = -Infinity;
    for (const t of this.tracks) {
      const p = t.rootAt(T, this.tmp);
      if (p.z < 0.5 && this.kind !== 'swim' && this.kind !== 'tri') continue;
      lo = Math.min(lo, p.x);
      hi = Math.max(hi, p.x);
    }
    if (!Number.isFinite(lo)) {
      for (const t of this.tracks) {
        const p = t.rootAt(T, this.tmp);
        lo = Math.min(lo, p.x);
        hi = Math.max(hi, p.x);
      }
    }
    return Number.isFinite(lo) ? [lo, hi] : [0, 0];
  }

  track(i: number | undefined): EntrantTrack | undefined {
    return this.tracks[i ?? this.hero] ?? this.tracks[this.hero];
  }

  /** Is entrant i's root under the water surface region at T (swim legs)? */
  inWater(i: number, T: number): boolean {
    if (this.waterZ === undefined) return false;
    const t = this.tracks[i];
    if (!t) return false;
    const p = t.rootAt(T, this.tmp);
    return p.z > this.waterZ - 0.45 && p.z < this.waterZ + 0.2;
  }

  /** World landing marks of every entrant (field events). */
  landingMarks(): { index: number; pos: Vector3; value?: number }[] {
    const out: { index: number; pos: Vector3; value?: number }[] = [];
    for (const t of this.tracks) {
      const m = t.marks.find((x) => x.kind === 'landing_mark' && x.pos);
      if (m?.pos) out.push({ index: t.index, pos: m.pos, value: m.value });
    }
    return out;
  }
}
