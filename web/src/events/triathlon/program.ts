// Directed triathlon broadcast: an edit decision list over broadcast time, a pure function
// of the recordings. The story follows the race leader leg by leg:
//   overview    the whole course from the air during the pre-start (starter's commands)
//   horn        wide establishing over the tanks while the field waits for the horn
//   swim        underwater tracking / side rail / overhead of the swim leader
//   T1, T2      a cut on the teleport into a transition shot (the arch, the racks)
//   bike        motorbike tracking, helicopter overhead, wide from the stands
//   run         low tracking ahead of the leader
//   finish      head-on at the gantry as the winner crosses the line
//   crash       a fall or bike crash gets its own shot (and extends a transition shot)
//   results     a slow overview of the whole course after the last recording ends
// Cuts never fall inside a teleport: a transition shot starts exactly on its teleport, and
// coverage is split wherever its subject changes leg.
import type { Leg, LegTimeline } from './legs';

export type ShotKind =
  | 'overview'
  | 'horn'
  | 'swim_under'
  | 'swim_rail'
  | 'swim_top'
  | 't1'
  | 'bike_moto'
  | 'bike_top'
  | 'bike_wide'
  | 't2'
  | 'run_low'
  | 'run_chase'
  | 'run_wide'
  | 'finish'
  | 'photo'
  | 'crash'
  | 'results';

export interface TriShot {
  t0: number;
  t1: number;
  kind: ShotKind;
  /** entrant the camera is about */
  subject: number;
  /** broadcast time of the moment the shot was cut for (teleport, crash, finish) */
  at?: number;
}

export interface ProgramInput {
  timelines: readonly LegTimeline[];
  /** course progress of entrant i at broadcast time T (root x; legs run along +x) */
  progress(i: number, T: number): number;
  /** seconds after the last recording (closing shot) */
  tail?: number;
  /** broadcast time the clock starts (pre-start pre-roll, <= 0) */
  start?: number;
}

export const MIN_SHOT = 1.5;
/** the horn wide starts this long before the horn when the pre-start allows an overview first */
const HORN_LEAD = 2.4;
const OVERVIEW_MIN = 2.0;
const FILL_LEN = 3.6;
const COVERAGE: Record<Leg, ShotKind[]> = {
  swim: ['swim_under', 'swim_rail', 'swim_top'],
  bike: ['bike_moto', 'bike_top', 'bike_wide'],
  run: ['run_low', 'run_chase'],
};

interface Moment {
  T: number;
  kind: 't1' | 't2' | 'crash' | 'finish';
  subject: number;
  importance: number;
  t0: number;
  t1: number;
}

/** Entrant leading the race at T among those still racing (else the best placed one). */
export function leaderAt(input: ProgramInput, T: number, exclude: number[] = []): number {
  const tls = input.timelines;
  let best = -1;
  let bx = -Infinity;
  tls.forEach((tl, i) => {
    if (exclude.includes(i) || tl.status(T) !== 'racing') return;
    const x = input.progress(i, T);
    if (x > bx + 1e-6) {
      bx = x;
      best = i;
    }
  });
  if (best >= 0) return best;
  // nobody racing: the first finisher, else whoever got furthest
  let bf = Infinity;
  tls.forEach((tl, i) => {
    if (tl.finishT !== null && tl.finishT <= T && tl.finishT < bf) {
      bf = tl.finishT;
      best = i;
    }
  });
  if (best >= 0) return best;
  tls.forEach((_, i) => {
    const x = input.progress(i, T);
    if (x > bx + 1e-6) {
      bx = x;
      best = i;
    }
  });
  return Math.max(0, best);
}

function moments(input: ProgramInput): Moment[] {
  const tls = input.timelines;
  const finishes = tls.map((t) => t.finishT).filter((x): x is number => x !== null);
  const firstFinish = finishes.length ? Math.min(...finishes) : null;
  const out: Moment[] = [];
  tls.forEach((tl, i) => {
    tl.disc.forEach((d, k) => {
      const lead = leaderAt(input, d - 1e-3) === i;
      out.push({ T: d, kind: k === 0 ? 't1' : 't2', subject: i, importance: lead ? 80 : 40, t0: d, t1: d + 2.6 });
    });
    if (tl.outT !== null) {
      const lead = leaderAt(input, tl.outT - 0.6) === i;
      out.push({ T: tl.outT, kind: 'crash', subject: i, importance: lead ? 75 : 55, t0: tl.outT - 1.3, t1: tl.outT + 1.4 });
    }
    if (tl.finishT !== null) {
      const win = tl.finishT === firstFinish;
      out.push({ T: tl.finishT, kind: 'finish', subject: i, importance: win ? 100 : 60, t0: tl.finishT - 2.4, t1: tl.finishT + 1.7 });
    }
  });
  return out.sort((a, b) => a.T - b.T || b.importance - a.importance);
}

/** Places the key moments: chronological, the more important one wins an overlap. */
function placeMoments(ms: Moment[], start: number): Moment[] {
  const placed: Moment[] = [];
  for (const m0 of ms) {
    const m = { ...m0, t0: Math.max(m0.t0, start) };
    const prev = placed[placed.length - 1];
    // a crash during (or just after) the same entrant's transition or crash shot extends it
    if (prev && m.kind === 'crash' && prev.subject === m.subject && m.t0 < prev.t1 + 2.5) {
      prev.t1 = Math.max(prev.t1, m.t1);
      prev.importance = Math.max(prev.importance, m.importance);
      continue;
    }
    if (!prev || m.t0 >= prev.t1 - 1e-6) {
      placed.push(m);
      continue;
    }
    const anchored = m.kind === 't1' || m.kind === 't2'; // must start on its teleport
    if (m.importance > prev.importance) {
      // shorten the previous moment if it keeps its own instant and a minimum length
      if (m.t0 - prev.t0 >= MIN_SHOT && m.t0 >= prev.T + 0.4) {
        prev.t1 = m.t0;
        placed.push(m);
      } else if (!anchored && prev.t1 <= m.T - 0.3 && m.t1 - prev.t1 >= MIN_SHOT) {
        m.t0 = prev.t1;
        placed.push(m);
      } else {
        placed.pop();
        const before = placed[placed.length - 1];
        if (before && before.t1 > m.t0) before.t1 = m.t0;
        placed.push(m);
      }
    } else if (!anchored && m.T - 0.3 >= prev.t1 && m.t1 - prev.t1 >= MIN_SHOT) {
      m.t0 = prev.t1;
      placed.push(m);
    }
    // else: dropped (covered by the more important shot already on screen)
  }
  return placed;
}

/** Coverage between key moments: the leader at the start of each piece, split on its teleports. */
function fill(input: ProgramInput, a: number, b: number, rot: Record<Leg, number>): TriShot[] {
  const out: TriShot[] = [];
  let t = a;
  while (b - t > 1e-6) {
    const subject = leaderAt(input, t + 1e-3);
    const tl = input.timelines[subject];
    const leg = tl.leg(t + 1e-3);
    // cut where the subject changes leg
    const next = tl.disc.find((d) => d > t + 1e-6 && d < b);
    let e = Math.min(b, next ?? b);
    if (e - t > FILL_LEN * 1.6) e = t + FILL_LEN;
    const kinds = COVERAGE[leg];
    const kind = kinds[rot[leg] % kinds.length];
    rot[leg]++;
    out.push({ t0: t, t1: e, kind, subject });
    t = e;
  }
  return out;
}

/** Folds shots shorter than MIN_SHOT into a neighbour (never moving a teleport-anchored start). */
function normalize(shots: TriShot[]): TriShot[] {
  const s = shots.filter((x) => x.t1 > x.t0 + 1e-6);
  for (let guard = 0; guard < 64; guard++) {
    // merge identical neighbours
    for (let i = s.length - 1; i > 0; i--) {
      const p = s[i - 1];
      const c = s[i];
      if (p.kind === c.kind && p.subject === c.subject && c.kind !== 't1' && c.kind !== 't2') {
        p.t1 = c.t1;
        s.splice(i, 1);
      }
    }
    const i = s.findIndex((x) => x.t1 - x.t0 < MIN_SHOT - 1e-6);
    if (i < 0 || s.length === 1) break;
    const cur = s[i];
    const prev = s[i - 1];
    const next = s[i + 1];
    const curAnchored = cur.kind === 't1' || cur.kind === 't2';
    const nextAnchored = next && (next.kind === 't1' || next.kind === 't2');
    if (prev && (!next || nextAnchored || !curAnchored)) {
      prev.t1 = cur.t1;
      s.splice(i, 1);
    } else if (next) {
      // the short shot swallows the next one when it carries the cut on a teleport
      cur.t1 = next.t1;
      s.splice(i + 1, 1);
    } else break;
  }
  return s;
}

export interface TriProgram {
  start: number;
  end: number;
  shots: TriShot[];
}

export function buildTriProgram(input: ProgramInput): TriProgram {
  const tls = input.timelines;
  if (!tls.length) return { start: 0, end: 0, shots: [] };
  const start = Math.min(0, input.start ?? 0, ...tls.map((t) => t.startT));
  const dataEnd = Math.max(...tls.map((t) => t.endT));
  const end = dataEnd + (input.tail ?? 4);
  const placed = placeMoments(moments(input), start);
  const hornEnd = Math.max(start + MIN_SHOT, Math.min(2.8, placed[0]?.t0 ?? 2.8));
  const shots: TriShot[] = [];
  // a long pre-start opens on the whole course, then the horn wide takes over
  const hornStart = start < -(OVERVIEW_MIN + HORN_LEAD) ? -HORN_LEAD : start;
  if (hornStart > start) shots.push({ t0: start, t1: hornStart, kind: 'overview', subject: leaderAt(input, 0) });
  shots.push({ t0: hornStart, t1: hornEnd, kind: 'horn', subject: leaderAt(input, 0) });
  const rot: Record<Leg, number> = { swim: 0, bike: 0, run: 0 };
  // the race is over once everyone has finished or stopped
  const doneT = Math.max(...tls.map((t) => (t.finishT ?? t.outT ?? t.endT)));
  const resultsT = Math.max(doneT + 1.8, ...placed.map((m) => m.t1));
  let cursor = hornEnd;
  for (const m of placed) {
    if (m.t1 <= cursor + 1e-6) continue;
    const t0 = Math.max(m.t0, cursor);
    if (t0 > cursor + 1e-6) shots.push(...fill(input, cursor, t0, rot));
    shots.push({ t0, t1: Math.min(m.t1, end), kind: m.kind, subject: m.subject, at: m.T });
    cursor = Math.min(m.t1, end);
  }
  const closing = Math.min(Math.max(resultsT, cursor), end);
  if (closing > cursor + 1e-6) shots.push(...fill(input, cursor, closing, rot));
  if (end > closing + 1e-6) shots.push({ t0: closing, t1: end, kind: 'results', subject: leaderAt(input, end) });
  const out = normalize(shots);
  if (out.length) {
    out[0].t0 = start;
    out[out.length - 1].t1 = end;
  }
  return { start, end, shots: out };
}

/** Index of the shot on screen at T (clamped to the first/last shot). */
export function shotIndexAt(shots: readonly TriShot[], T: number): number {
  if (!shots.length) return -1;
  let lo = 0;
  let hi = shots.length - 1;
  if (T < shots[0].t1) return 0;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (shots[mid].t0 <= T) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export function shotAt(shots: readonly TriShot[], T: number): TriShot | undefined {
  const i = shotIndexAt(shots, T);
  return i < 0 ? undefined : shots[i];
}
