// Leg timeline of one triathlon recording, in broadcast time T (T = 0 at the horn):
// swim -> T1 teleport -> bike -> T2 teleport -> run. The recorder moves the robot to the
// next leg between two control frames (physics.discontinuities), so nothing may be
// interpolated across those instants: poses snap to the frame on the same side of the
// teleport and camera tracks are clamped to the segment that contains T.
import type { OlyrHeader } from '../../core/types';

export type Leg = 'swim' | 'bike' | 'run';
export const LEGS: readonly Leg[] = ['swim', 'bike', 'run'];

/** pre: before the start; racing: on course; finished: crossed the line; out: fell, crashed or stopped */
export type Status = 'pre' | 'racing' | 'finished' | 'out';

export interface TimelineInput {
  header: Pick<OlyrHeader, 'physics' | 'marks' | 'result' | 'timing' | 'sync'>;
  nFrames: number;
  dt: number;
}

const FALL = /FALL|CRASH|DNF|STALL|TIMEOUT/i;

export class LegTimeline {
  /** replay time of broadcast T = 0 */
  readonly anchor: number;
  /** replay time of frame 0 */
  readonly t0: number;
  readonly dt: number;
  readonly n: number;
  /** teleports in replay time, sorted (at most two: T1, T2) */
  readonly discLocal: number[];
  /** teleports in broadcast time */
  readonly disc: number[];
  /** broadcast time of the finish crossing, if any */
  readonly finishT: number | null;
  /** broadcast time the attempt ended on course (fall/crash foul), if any */
  readonly outT: number | null;
  /** broadcast time of the first and last recorded frame */
  readonly startT: number;
  readonly endT: number;
  readonly valid: boolean;
  /** highest leg the recording reached */
  readonly lastLeg: Leg;

  constructor(r: TimelineInput) {
    const h = r.header;
    this.t0 = h.timing.t0 ?? 0;
    this.anchor = h.sync?.t_gun ?? h.sync?.t_start ?? this.t0;
    this.dt = r.dt;
    this.n = r.nFrames;
    const raw = (h.physics as Record<string, unknown> | undefined)?.discontinuities;
    const end = this.t0 + (this.n - 1) * this.dt;
    this.discLocal = (Array.isArray(raw) ? raw : [])
      .filter((x): x is number => typeof x === 'number' && Number.isFinite(x) && x > this.t0 && x <= end)
      .sort((a, b) => a - b)
      .slice(0, 2);
    this.disc = this.discLocal.map((t) => t - this.anchor);
    const fin = h.marks.find((m) => m.kind === 'finish');
    this.finishT = fin ? fin.t - this.anchor : null;
    const foul = h.result.fouls.find((f) => FALL.test(f.code)) ?? h.result.fouls[0];
    const valid = h.result.valid && h.result.raw_score !== null && h.result.raw_score !== undefined;
    this.valid = valid;
    this.outT = !valid && foul ? Math.min(foul.t, end) - this.anchor : null;
    this.startT = this.t0 - this.anchor;
    this.endT = end - this.anchor;
    this.lastLeg = LEGS[this.discLocal.length];
  }

  /** Leg index (0 swim, 1 bike, 2 run) at broadcast time T: the number of teleports at or before T. */
  legIndex(T: number): number {
    let k = 0;
    for (const d of this.disc) if (T >= d) k++;
    return k;
  }

  leg(T: number): Leg {
    return LEGS[this.legIndex(T)];
  }

  /** Broadcast time the leg starts (start of recording for the swim) and ends (teleport or end). */
  legSpan(leg: Leg): [number, number] | null {
    const i = LEGS.indexOf(leg);
    if (i > this.disc.length) return null;
    const lo = i === 0 ? this.startT : this.disc[i - 1];
    const hi = i < this.disc.length ? this.disc[i] : this.endT;
    return [lo, hi];
  }

  /** [lo, hi] of the teleport-free segment containing T. */
  segment(T: number): [number, number] {
    let lo = -Infinity;
    let hi = Infinity;
    for (const d of this.disc) {
      if (d <= T) lo = Math.max(lo, d);
      else hi = Math.min(hi, d);
    }
    return [lo, hi];
  }

  status(T: number): Status {
    if (T < 0) return 'pre';
    if (this.finishT !== null && T >= this.finishT) return 'finished';
    if (this.outT !== null && T >= this.outT) return 'out';
    if (T > this.endT + 1e-6) return this.finishT !== null ? 'finished' : 'out';
    return 'racing';
  }

  /**
   * Replay time to sample for replay time t so that no interpolation spans a teleport: inside
   * the control step that contains a teleport, snap to the frame on the same side of it (the
   * first frame at or after the teleport instant is the first frame of the next leg).
   */
  snapLocal(t: number): number {
    for (const d of this.discLocal) {
      const k = Math.ceil((d - this.t0) / this.dt - 1e-9); // first frame at or after d
      const tk = this.t0 + k * this.dt;
      const tp = tk - this.dt;
      if (t > tp && t < tk) return t < d ? tp : tk;
    }
    return t;
  }

  /** Index of the first frame of the leg that starts at teleport `i` (0 = T1, 1 = T2). */
  firstFrameAfter(i: number): number {
    const d = this.discLocal[i];
    return d === undefined ? -1 : Math.ceil((d - this.t0) / this.dt - 1e-9);
  }
}

/**
 * World track of one entrant's robot root at the control rate, sampled without crossing a
 * teleport: positions between two frames are interpolated only inside one segment.
 */
export class RootTrack {
  readonly xyz: Float32Array;

  constructor(
    readonly tl: LegTimeline,
    frames: Float32Array,
    nq: number,
    rootAdr: number,
    readonly laneY: number,
  ) {
    const n = tl.n;
    this.xyz = new Float32Array(n * 3);
    for (let k = 0; k < n; k++) {
      const o = k * nq + Math.max(0, rootAdr);
      this.xyz[k * 3] = frames[o];
      this.xyz[k * 3 + 1] = frames[o + 1] + laneY;
      this.xyz[k * 3 + 2] = frames[o + 2];
    }
  }

  /** frame index range [a, b] of the segment containing broadcast time T */
  private segFrames(T: number): [number, number] {
    const tl = this.tl;
    let a = 0;
    let b = tl.n - 1;
    for (let i = 0; i < tl.disc.length; i++) {
      const k = tl.firstFrameAfter(i);
      if (T >= tl.disc[i]) a = Math.max(a, k);
      else b = Math.min(b, k - 1);
    }
    return [a, Math.max(a, b)];
  }

  /** Root position at broadcast time T (holds the first/last frame of the segment outside it). */
  at(T: number, out: { x: number; y: number; z: number }): { x: number; y: number; z: number } {
    const tl = this.tl;
    const [a, b] = this.segFrames(T);
    let f = (T + tl.anchor - tl.t0) / tl.dt;
    f = Math.min(Math.max(f, a), b);
    const i0 = Math.floor(f);
    const i1 = Math.min(i0 + 1, b);
    const u = f - i0;
    const p = this.xyz;
    out.x = p[i0 * 3] + (p[i1 * 3] - p[i0 * 3]) * u;
    out.y = p[i0 * 3 + 1] + (p[i1 * 3 + 1] - p[i0 * 3 + 1]) * u;
    out.z = p[i0 * 3 + 2] + (p[i1 * 3 + 2] - p[i0 * 3 + 2]) * u;
    return out;
  }

  /**
   * Mean position over the window [T - back, T + ahead], clamped to T's segment (no smearing
   * across a teleport). Smooths stroke and pedalling bob for camera targets.
   */
  smooth(T: number, back: number, ahead: number, out: { x: number; y: number; z: number }): { x: number; y: number; z: number } {
    const [lo, hi] = this.tl.segment(T);
    const a = Math.max(T - back, lo, this.tl.startT);
    const b = Math.max(a, Math.min(T + ahead, hi - 1e-4, this.tl.endT));
    const taps = 7;
    let x = 0;
    let y = 0;
    let z = 0;
    const tmp = { x: 0, y: 0, z: 0 };
    for (let i = 0; i < taps; i++) {
      this.at(a + ((b - a) * i) / (taps - 1), tmp);
      x += tmp.x;
      y += tmp.y;
      z += tmp.z;
    }
    out.x = x / taps;
    out.y = y / taps;
    out.z = z / taps;
    return out;
  }

  /** Ground speed (m/s) along x around T inside its segment. */
  speedX(T: number): number {
    const [lo, hi] = this.tl.segment(T);
    const a = Math.max(T - 0.25, lo, this.tl.startT);
    const b = Math.min(T + 0.25, hi - 1e-4, this.tl.endT);
    if (b - a < 0.05) return 0;
    const p = { x: 0, y: 0, z: 0 };
    const q = { x: 0, y: 0, z: 0 };
    this.at(a, p);
    this.at(b, q);
    return (q.x - p.x) / (b - a);
  }
}
