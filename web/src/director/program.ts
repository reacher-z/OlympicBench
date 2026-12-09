// Auto-direction: turns the scene analysis + EventScene.shots() key moments into a broadcast
// program — an edit decision list of live shots over broadcast time, plus slow-motion replay
// sequences that play after key moments. Pure function of the analysis, so the shot at any T
// is reproducible. Cinematic rules enforced here:
//   - no cut faster than MIN_SHOT seconds of screen time (live and replay),
//   - consistent screen direction (every rig works from the -y side; see rigs.ts),
//   - one replay per key moment, from an angle different to the live shot it replays.
import type { CameraRigId, KeyMoment } from '../core/types';
import type { Analysis } from './analysis';
import { Vector3 } from 'three/webgpu';
import { clamp } from './smooth';

const tmpV = new Vector3();
const tmpV2 = new Vector3();

/** Shortest shot on screen (s, wall clock). */
export const MIN_SHOT = 1.5;
/** Clock speed during slow-motion replays. */
export const REPLAY_SPEED = 0.25;
/** Broadcast seconds added after the last recorded frame for the closing shot (results). */
export const TAIL = 4;
/** Longest live shot (s) before the director cuts to another angle (backdrops excepted). */
export const MAX_LIVE = 8;
/** Shortest results backdrop at the end of a race (s). */
const RESULTS_MIN = 3.5;

export interface Shot {
  t0: number;
  t1: number;
  rig: CameraRigId;
  subject?: number;
  variant?: string;
  /** short name for logs/UI */
  label?: string;
}

export interface ReplaySeq {
  /** the key moment replayed */
  key: KeyMoment;
  /** live broadcast time at which the replay starts (and where live resumes afterwards) */
  trigger: number;
  /** replayed broadcast-time window */
  from: number;
  to: number;
  speed: number;
  subject: number;
  /** angles over [from, to] (each >= MIN_SHOT * speed of broadcast time) */
  shots: Shot[];
}

export interface Program {
  start: number;
  /** end of the program (data end + TAIL) */
  end: number;
  shots: Shot[];
  replays: ReplaySeq[];
  /** when each lower-third call-out is on air (live auto direction), sorted by `from` */
  airs?: CalloutAir[];
}

/** A lower-third moment as the director sees it (broadcast/model.ts Callout). */
export interface CalloutCue {
  T: number;
  dur: number;
  kind: string;
  index: number;
}

/** A call-out on air over [from, to): the shots under it frame its entrant or the field. */
export interface CalloutAir {
  /** the call-out's own T (identifies it) */
  T: number;
  index: number;
  from: number;
  to: number;
}

/** Shortest time a call-out is worth putting on air (s). */
export const MIN_AIR = 1.5;
/** Longest a call-out waits for a shot of its entrant before it is dropped (s). */
export const CALLOUT_LATE = 3;
/** Camera time given to a call-out about an entrant the live shot is not on (s). */
const CALLOUT_SHOT = 2.8;

function same(a: Shot, b: Shot): boolean {
  return a.rig === b.rig && a.subject === b.subject && a.variant === b.variant;
}

/**
 * Makes a shot list contiguous over [start, end], merges identical neighbours and folds
 * shots shorter than `min` into a neighbour (pinned boundaries in `pins` are kept when the
 * shots on both sides can stay >= min).
 */
export function normalizeShots(input: Shot[], start: number, end: number, min: number, pins: number[] = []): Shot[] {
  let shots = input
    .map((s) => ({ ...s, t0: clamp(s.t0, start, end), t1: clamp(s.t1, start, end) }))
    .filter((s) => s.t1 > s.t0 + 1e-6)
    .sort((a, b) => a.t0 - b.t0);
  if (!shots.length) return [];
  // contiguous: each shot ends where the next starts; first starts at start, last ends at end
  shots[0].t0 = start;
  for (let i = 0; i < shots.length - 1; i++) shots[i].t1 = shots[i + 1].t0;
  shots[shots.length - 1].t1 = end;
  const isPin = (t: number) => pins.some((p) => Math.abs(p - t) < 1e-6);
  for (let guard = 0; guard < 64; guard++) {
    // merge identical neighbours
    const merged: Shot[] = [];
    for (const s of shots) {
      const prev = merged[merged.length - 1];
      if (prev && same(prev, s)) prev.t1 = s.t1;
      else merged.push(s);
    }
    shots = merged;
    const i = shots.findIndex((s) => s.t1 - s.t0 < min - 1e-6);
    if (i < 0 || shots.length === 1) break;
    const s = shots[i];
    const prev = shots[i - 1];
    const next = shots[i + 1];
    // prefer folding into the side whose shared boundary is not pinned
    const canPrev = !!prev && !isPin(s.t0);
    const canNext = !!next && !isPin(s.t1);
    if (canPrev && (!canNext || prev.t1 - prev.t0 <= next.t1 - next.t0)) {
      prev.t1 = s.t1;
      shots.splice(i, 1);
    } else if (canNext) {
      next.t0 = s.t0;
      shots.splice(i, 1);
    } else if (prev) {
      prev.t1 = s.t1;
      shots.splice(i, 1);
    } else if (next) {
      next.t0 = s.t0;
      shots.splice(i, 1);
    }
  }
  return shots;
}

/** Index of the shot covering T (binary search; clamps to the first/last shot). */
export function shotIndexAt(shots: readonly Shot[], T: number): number {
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

export function shotAt(shots: readonly Shot[], T: number): Shot | undefined {
  const i = shotIndexAt(shots, T);
  return i < 0 ? undefined : shots[i];
}

/** A cycling pattern of live coverage between two times. */
function coverage(t0: number, t1: number, pattern: [CameraRigId, number, string?][], subject?: number): Shot[] {
  const out: Shot[] = [];
  let t = t0;
  let k = 0;
  while (t < t1 - 1e-6 && k < 400) {
    const [rig, dur, variant] = pattern[k % pattern.length];
    const s: Shot = { t0: t, t1: Math.min(t1, t + dur), rig, variant };
    if (rig === 'follow' && subject !== undefined) s.subject = subject;
    out.push(s);
    t += dur;
    k++;
  }
  return out;
}

/** Live race coverage after the start shot: the field wide (falls off the blocks read), then tracking. */
const RACE_OPEN: [CameraRigId, number, string?][] = [['wide', 3]];
const RACE_PATTERN: [CameraRigId, number, string?][] = [
  ['rail', 5],
  ['follow', 3.5],
  ['rail', 4.5],
  ['overhead', 3],
];
const SWIM_PATTERN: [CameraRigId, number, string?][] = [
  ['overhead', 4],
  ['underwater', 4],
  ['rail', 4.5],
  ['underwater', 3.5],
  ['wide', 3.5],
];

interface Plan {
  live: Shot[];
  pins: number[];
  replay: ReplaySeq | null;
}

function replayShots(from: number, to: number, angles: Shot[]): Shot[] {
  const min = MIN_SHOT * REPLAY_SPEED;
  return normalizeShots(angles, from, to, min);
}

/** First broadcast time in [lo, hi] at which the leader is `dx` metres past the start line. */
function leaderPast(an: Analysis, dx: number, lo: number, hi: number): number {
  for (let T = lo; T <= hi; T += 0.05) if (an.leaderX(T) >= an.startX + dx) return T;
  return hi;
}

/** Valid finishers in crossing order: [entrant, finish T]. */
function finishOrder(an: Analysis): [number, number][] {
  return an.tracks
    .filter((t) => t.valid && t.finishT !== null)
    .map((t) => [t.index, t.finishT!] as [number, number])
    .sort((a, b) => a[1] - b[1] || a[0] - b[0]);
}

function planRace(an: Analysis, end: number): Plan {
  const hero = an.hero;
  const tr = an.tracks[hero];
  const dataEnd = an.end;
  const start = an.start;
  const live: Shot[] = [];
  const pins: number[] = [];
  // head-on at the blocks through the gun, until the leader is ~3 m out (the start official
  // stands beside the blocks: the tracking cameras pick the race up once the field is past him)
  const startShotEnd = Math.max(start + MIN_SHOT, clamp(leaderPast(an, 3.2, 0, 3.2), 2.0, 3.0));
  if (start < -2.5) live.push({ t0: start, t1: -1.2, rig: 'wide', label: 'establishing' });
  live.push({ t0: live.length ? -1.2 : start, t1: startShotEnd, rig: 'low_start', label: 'start' });

  // the replayed moment: the first finish; without finishers, the hero's fall or furthest point
  const f = an.firstFinishT;
  const order = finishOrder(an);
  let key: KeyMoment;
  let from: number;
  let to: number;
  let angles: Shot[];
  if (f !== null) {
    const winner = order[0]?.[0] ?? an.tracks.findIndex((t) => t.finishT === f);
    key = { T: f, kind: 'finish', entrant: winner };
    from = f - 1.7;
    to = f + 0.45;
    const sub = winner;
    // tight alongside, then the line from the finish tower (swimming: head-on at the wall)
    angles = [
      { t0: from, t1: f - 0.45, rig: 'rail', variant: 'tight', subject: sub },
      an.kind === 'swim'
        ? { t0: f - 0.45, t1: to, rig: 'low_start', variant: 'finish', subject: sub }
        : { t0: f - 0.45, t1: to, rig: 'photo_finish', subject: sub },
    ];
  } else {
    const fall = tr.downT ?? tr.fallT;
    const kT = fall ?? Math.max(0, tr.T1 - 1);
    key = { T: kT, kind: fall !== null ? 'foul' : 'mark', entrant: hero };
    from = Math.max(start, kT - 1.6);
    to = Math.min(dataEnd, kT + 0.9);
    angles = [
      { t0: from, t1: (from + to) / 2, rig: 'rail', variant: 'tight', subject: hero },
      { t0: (from + to) / 2, t1: to, rig: 'follow', subject: hero },
    ];
  }
  const keyEnd = f ?? key.T;
  // replay right after the moment, before the recordings end (results come after it)
  let trigger = clamp(keyEnd + 1.2, keyEnd + 0.3, Math.max(keyEnd + 0.3, dataEnd - 0.05));
  trigger = Math.min(trigger, end - MIN_SHOT);

  // finish coverage: head-on down the run-in from beyond the line (the pool's own finish camera
  // for swimming) from ~2 s before the first finish up to the replay
  const finishShot = (t0: number, t1: number): Shot =>
    an.kind === 'swim'
      ? { t0, t1, rig: 'photo_finish', label: 'finish' }
      : { t0, t1, rig: 'low_start', variant: 'finishwide', label: 'finish' };
  // the finish camera takes over once the leader is inside its field of view: ~18 m out on the
  // track (head-on telephoto), 14 m for the velodrome's line camera, 1.8 m for the pool wall camera
  const reach = an.kind === 'swim' ? 1.8 : an.eventId === 'cycling' ? 14 : 18;
  const nearLine =
    f === null ? trigger : an.finishX !== undefined ? leaderPast(an, an.finishX - an.startX - reach, 0, f) : f - 2.0;
  const runEnd = f !== null ? Math.max(startShotEnd, Math.min(Math.max(f - 2.0, nearLine), trigger - MIN_SHOT)) : trigger;
  const opening = an.kind === 'swim' ? [] : RACE_OPEN;
  const pattern = an.kind === 'swim' ? SWIM_PATTERN : RACE_PATTERN;
  const openEnd = Math.min(runEnd, startShotEnd + opening.reduce((a, s) => a + s[1], 0));
  live.push(...coverage(startShotEnd, openEnd, opening, hero));
  live.push(...coverage(openEnd, runEnd, pattern, hero));
  if (f !== null && runEnd < trigger) live.push(finishShot(runEnd, trigger));
  pins.push(trigger);

  // after the replay: the rest of the field still racing (tracked onto the line), then a
  // backdrop for the results
  let cursor = trigger;
  // back from the replay on the winner while their time is on air, unless the next
  // finisher is about to cross
  if (f !== null && key.entrant !== undefined) {
    // (finishers who crossed before the replay were on the finish camera already)
    const next = order.slice(1).find(([, t]) => t > trigger + 0.6)?.[1] ?? Infinity;
    const t1 = Math.min(end - RESULTS_MIN, trigger + 2.2);
    if (t1 - trigger >= MIN_SHOT) {
      // with the next finisher close behind, the line from the side (winner and pack; the
      // pool from above)
      const pack: Shot = an.kind === 'swim' ? { t0: trigger, t1, rig: 'overhead', label: 'pack' } : { t0: trigger, t1, rig: 'photo_finish', label: 'pack' };
      live.push(next > t1 + 0.6 ? { t0: trigger, t1, rig: 'rail', subject: key.entrant, label: 'winner' } : pack);
      cursor = t1;
    }
  }
  for (const [i, fT] of order.slice(1)) {
    if (fT <= cursor + 0.6 || fT > dataEnd + 0.01) continue;
    const pf = Math.max(cursor, fT - (an.kind === 'swim' ? 1.0 : 1.8));
    // the finish camera holds while the finisher's time is on air (their lower third)
    const hold = Math.min(end, fT + 2.4);
    // live resumes on a fresh angle: track the next finisher, then the finish camera
    if (pf - cursor >= MIN_SHOT) {
      live.push({ t0: cursor, t1: pf, rig: 'rail', subject: i, label: 'chase' });
      live.push(finishShot(pf, hold));
    } else live.push({ t0: cursor, t1: hold, rig: 'rail', subject: i, label: 'chase' });
    cursor = hold;
  }
  // whoever is still racing after that (a walker who never finishes, a straggler) stays on
  // air in short shots, nearest the line first, until they stop or the results come up
  const stillT = (t: (typeof an.tracks)[number]): number => {
    if (t.valid && t.finishT !== null) return t.finishT;
    return Math.min(t.moveEnd, t.downT ?? Infinity, t.fallT ?? Infinity);
  };
  const chaseEnd = Math.min(end - RESULTS_MIN, Math.max(cursor, ...an.tracks.map(stillT)));
  const chase: [CameraRigId, number, string?][] = [
    ['rail', 5],
    ['follow', 4],
    ['low_start', 4.5, 'finishwide'],
  ];
  let k = 0;
  while (cursor < chaseEnd - MIN_SHOT && k < 200) {
    const active = an.tracks.filter((t) => stillT(t) > cursor + 1);
    if (!active.length) break;
    const lead = active.reduce((a, b) => (b.rootAt(cursor, tmpV).x > a.rootAt(cursor, tmpV2).x ? b : a));
    const [rig, dur, variant] = chase[k % chase.length];
    let t1 = Math.min(chaseEnd, cursor + dur);
    // never leave a sliver before the results
    if (chaseEnd - t1 < MIN_SHOT) t1 = chaseEnd;
    live.push({ t0: cursor, t1, rig, variant, subject: variant ? undefined : lead.index, label: 'chase' });
    cursor = t1;
    k++;
  }
  if (cursor < end) live.push({ t0: cursor, t1: end, rig: 'wide', variant: 'results', label: 'results' });
  const replay: ReplaySeq = {
    key,
    trigger,
    from,
    to,
    speed: REPLAY_SPEED,
    subject: key.entrant ?? hero,
    shots: replayShots(from, to, angles),
  };
  return { live, pins, replay };
}

function planSwim(an: Analysis, end: number): Plan {
  const plan = planRace(an, end);
  // swimming opens wide (not on the blocks) and replays the touch from the underwater wall camera
  plan.live = plan.live.map((s) => (s.rig === 'low_start' ? { ...s, rig: 'wide' as CameraRigId } : s));
  if (plan.replay && plan.replay.key.kind === 'finish') {
    const r = plan.replay;
    r.shots = replayShots(r.from, r.to, [
      { t0: r.from, t1: r.key.T - 0.5, rig: 'overhead', subject: r.subject },
      { t0: r.key.T - 0.5, t1: r.to, rig: 'underwater', variant: 'wall', subject: r.subject },
    ]);
  }
  return plan;
}

function planTri(an: Analysis, end: number): Plan {
  const plan = planRace(an, end);
  // split live coverage at the hero's teleports and use pool rigs only while swimming
  const tr = an.tracks[an.hero];
  const cuts = tr.disc.filter((d) => d > an.start + MIN_SHOT && d < plan.replay!.trigger - MIN_SHOT);
  const live: Shot[] = [];
  for (const s of plan.live) {
    const inner = cuts.filter((c) => c > s.t0 + 1e-6 && c < s.t1 - 1e-6);
    const bounds = [s.t0, ...inner, s.t1];
    for (let i = 0; i < bounds.length - 1; i++) {
      const piece: Shot = { ...s, t0: bounds[i], t1: bounds[i + 1] };
      const mid = (piece.t0 + piece.t1) / 2;
      const swimming = an.inWater(an.hero, mid);
      if (!swimming && piece.rig === 'underwater') piece.rig = 'rail';
      if (swimming && piece.rig === 'low_start') piece.rig = 'wide';
      if (swimming && piece.rig === 'follow') piece.rig = 'underwater';
      if (i > 0 && piece.rig === live[live.length - 1]?.rig) piece.rig = piece.rig === 'rail' ? 'follow' : 'rail';
      live.push(piece);
    }
  }
  plan.live = live;
  plan.pins.push(...cuts);
  return plan;
}

function planField(an: Analysis, end: number): Plan {
  const hero = an.hero;
  const tr = an.tracks[hero];
  const start = an.start;
  const dataEnd = an.end;
  const live: Shot[] = [];
  const pins: number[] = [];
  const landT = tr.landing?.T ?? tr.downT ?? Math.max(start + 1, dataEnd - 0.8);
  const keyKind = tr.landing?.kind ?? 'landing';
  const key: KeyMoment = { T: landT, kind: keyKind, entrant: hero, pos: tr.landing?.pos ? [tr.landing.pos.x, tr.landing.pos.y, tr.landing.pos.z] : undefined };
  let trigger = Math.min(landT + 0.8, dataEnd - 0.05);
  trigger = Math.max(trigger, start + MIN_SHOT, landT + 0.2);
  trigger = Math.min(trigger, end - MIN_SHOT);
  let from: number;
  let to: number;
  let angles: Shot[];
  if (an.kind === 'throw') {
    const rel = tr.releaseT ?? landT - 1.5;
    live.push({ t0: start, t1: Math.min(trigger, landT + 0.7), rig: 'implement', subject: hero, label: 'throw' });
    if (landT + 0.7 < trigger) live.push({ t0: landT + 0.7, t1: trigger, rig: 'wide' });
    from = Math.max(start, rel - 1.0);
    to = Math.min(dataEnd, landT + 0.25);
    angles = [
      { t0: from, t1: rel + 0.3, rig: 'follow', variant: 'release', subject: hero },
      { t0: rel + 0.3, t1: to, rig: 'implement', subject: hero },
    ];
  } else if (an.kind === 'hjump') {
    const take = tr.takeoffT ?? landT - 0.6;
    live.push({ t0: start, t1: trigger, rig: 'rail', subject: hero, label: 'approach' });
    from = Math.max(start, take - 0.9);
    to = Math.min(dataEnd, landT + 0.5);
    angles = [
      { t0: from, t1: take + 0.15, rig: 'rail', variant: 'tight', subject: hero },
      { t0: take + 0.15, t1: to, rig: 'low_start', variant: 'pit', subject: hero },
    ];
  } else {
    // vertical jumps: the bar seen side-on live, replay tight + head-on low
    const take = tr.takeoffT ?? tr.marks.find((m) => m.kind === 'clearance')?.T ?? landT - 0.8;
    const clear = tr.marks.find((m) => m.kind === 'clearance')?.T ?? take + 0.3;
    live.push({ t0: start, t1: trigger, rig: 'rail', subject: hero, label: 'approach' });
    from = Math.max(start, take - 0.7);
    to = Math.min(dataEnd, landT + 0.3);
    angles = [
      { t0: from, t1: clear - 0.05, rig: 'rail', variant: 'tight', subject: hero },
      { t0: clear - 0.05, t1: to, rig: 'photo_finish', subject: hero },
    ];
  }
  pins.push(trigger);
  // closing shot: overhead comparison of every mark (heights: side line-up of the bars)
  if (an.kind === 'vjump') live.push({ t0: trigger, t1: end, rig: 'wide', variant: 'lineup', label: 'compare' });
  else live.push({ t0: trigger, t1: end, rig: 'overhead', variant: 'compare', label: 'compare' });
  const replay: ReplaySeq = { key, trigger, from, to, speed: REPLAY_SPEED, subject: hero, shots: replayShots(from, to, angles) };
  return { live, pins, replay };
}

function planOther(an: Analysis, end: number): Plan {
  return { live: coverage(an.start, end, [['wide', 5], ['orbit', 6]]), pins: [], replay: null };
}

const BACKDROPS = new Set(['results', 'compare', 'lineup']);

/** The angle a long live shot alternates with. */
function altRig(rig: CameraRigId, swim: boolean): CameraRigId {
  if (rig === 'rail') return swim ? 'underwater' : 'follow';
  if (rig === 'underwater' || rig === 'follow') return 'rail';
  return 'rail';
}

/** Splits live shots longer than MAX_LIVE into alternating angles (backdrops stay whole). */
export function capLive(shots: Shot[], an: Analysis): Shot[] {
  const out: Shot[] = [];
  const swim = an.kind === 'swim';
  for (const s of shots) {
    const dur = s.t1 - s.t0;
    if (dur <= MAX_LIVE + 1e-6 || BACKDROPS.has(s.variant ?? '') || BACKDROPS.has(s.label ?? '')) {
      out.push(s);
      continue;
    }
    const n = Math.ceil(dur / 6);
    for (let i = 0; i < n; i++) {
      const piece: Shot = { ...s, t0: s.t0 + (dur * i) / n, t1: s.t0 + (dur * (i + 1)) / n };
      if (i % 2 === 1) {
        piece.rig = altRig(s.rig, swim);
        piece.variant = undefined;
        if (piece.subject === undefined && (piece.rig === 'follow' || piece.rig === 'rail')) piece.subject = an.hero;
      }
      out.push(piece);
    }
  }
  return out;
}

/** How the director covers lower-third call-outs (see coverCallouts). */
export interface CoverOptions {
  callouts: readonly CalloutCue[];
  /** entrant a shot frames at T, or -1 for a shot of the whole field */
  subjectAt(shot: Shot, T: number): number;
  /** call-outs from this T on are left to the results board */
  until: number;
  /** the camera that covers a call-out the live edit is not on */
  rigFor(c: CalloutCue): { rig: CameraRigId; variant?: string };
}

/** Puts `ins` into a contiguous shot list (shots under it are cut away). */
function insertShot(shots: readonly Shot[], ins: Shot, start: number, end: number, pins: number[]): Shot[] {
  const out: Shot[] = [];
  for (const s of shots) {
    if (s.t1 <= ins.t0 + 1e-6 || s.t0 >= ins.t1 - 1e-6) {
      out.push({ ...s });
      continue;
    }
    if (s.t0 < ins.t0 - 1e-6) out.push({ ...s, t1: ins.t0 });
    if (s.t1 > ins.t1 + 1e-6) out.push({ ...s, t0: ins.t1 });
  }
  out.push(ins);
  return normalizeShots(out, start, end, MIN_SHOT, [...pins, ins.t0, ins.t1]);
}

/**
 * Lower thirds tell the story of the shot on screen: a call-out goes on air only while the
 * camera frames its entrant or the whole field. Each call-out takes the first moment within
 * CALLOUT_LATE s of its T where the planned edit already does that for MIN_AIR s; otherwise
 * the edit cuts to the entrant for CALLOUT_SHOT s (never inside a protected window: the
 * start, the replayed moment). A call-out that finds neither stays off air (the entrant's
 * name tag carries the result). Call-outs never overlap.
 */
export function coverCallouts(
  shots: readonly Shot[],
  start: number,
  end: number,
  pins: readonly number[],
  protect: readonly [number, number][],
  o: CoverOptions,
): { shots: Shot[]; airs: CalloutAir[] } {
  let list = shots.map((s) => ({ ...s }));
  const keep = [...pins];
  const airs: CalloutAir[] = [];
  const STEP = 0.25;
  const frames = (t: number, who: number): boolean => {
    const s = shotAt(list, t);
    if (!s) return false;
    const k = o.subjectAt(s, t);
    return k < 0 || k === who;
  };
  // from t, how long the edit keeps framing `who` (or the field), up to `limit`
  const held = (t: number, who: number, limit: number): number => {
    if (!frames(t, who)) return t;
    let u = t;
    while (u < limit - 1e-6) {
      const next = Math.min(limit, u + STEP);
      if (!frames(next - 1e-3, who)) return u;
      u = next;
    }
    return limit;
  };
  const isProtected = (a: number, b: number) => protect.some(([p0, p1]) => a < p1 - 1e-6 && b > p0 + 1e-6);
  // call-outs the planned edit already frames at their moment go first (a result told the
  // instant it happens, on its own shot); the rest find room around them, earliest first
  const prompt = (c: CalloutCue) => held(c.T, c.index, Math.min(c.T + c.dur, o.until)) - c.T >= MIN_AIR - 1e-6;
  const byT = (a: CalloutCue, b: CalloutCue) => a.T - b.T || a.index - b.index;
  const live = o.callouts.filter((c) => c.T < o.until);
  const first = live.filter(prompt).sort(byT);
  const rest = live.filter((c) => !first.includes(c)).sort(byT);
  // the free stretch around u between call-outs already on air
  const room = (u: number): [number, number] | null => {
    let lo = -Infinity;
    let hi = Infinity;
    for (const a of airs) {
      if (u >= a.from - 1e-6 && u < a.to - 1e-6) return null;
      if (a.to <= u + 1e-6) lo = Math.max(lo, a.to);
      else hi = Math.min(hi, a.from);
    }
    return [lo, hi];
  };
  for (const c of [...first, ...rest]) {
    const last = Math.min(c.T + CALLOUT_LATE, o.until - MIN_AIR, end - MIN_AIR);
    let air: CalloutAir | null = null;
    // the earliest moment that either already frames the entrant (or the field) for MIN_AIR s,
    // or where the edit is free to cut to them
    for (let u = c.T; u <= last + 1e-6 && !air; u += STEP) {
      const free = room(u);
      if (!free) continue;
      const limit = Math.min(u + c.dur, o.until, free[1]);
      const to0 = held(u, c.index, limit);
      if (to0 - u >= MIN_AIR - 1e-6) {
        air = { T: c.T, index: c.index, from: u, to: to0 };
        break;
      }
      // the cut leads the lower third slightly, never into the one before it
      let t0 = Math.max(start, free[0], u - 0.3);
      let t1 = Math.min(end, t0 + CALLOUT_SHOT, free[1]);
      const pin = keep.find((p) => p > t0 + 1e-6 && p < t1 - 1e-6);
      if (pin !== undefined) t1 = pin;
      // a sliver of the shot before / after would be folded into its neighbour: the cut
      // takes it instead
      const before = shotAt(list, t0);
      if (before && before.t0 > start + 1e-6 && t0 - before.t0 < MIN_SHOT && before.t0 >= free[0] - 1e-6 && !isProtected(before.t0, t0) && !keep.some((p) => p > before.t0 + 1e-6 && p < t0 - 1e-6)) t0 = before.t0;
      const after = shotAt(list, t1 - 1e-6);
      if (after && after.t1 < end - 1e-6 && after.t1 - t1 < MIN_SHOT && after.t1 <= free[1] + 1e-6 && !isProtected(t1, after.t1) && !keep.some((p) => p > t1 + 1e-6 && p < after.t1 - 1e-6)) t1 = after.t1;
      // a sliver that is left would stretch the shot beside it: wait for a cleaner cut
      const b2 = shotAt(list, t0);
      const a2 = shotAt(list, t1 - 1e-6);
      if ((b2 && t0 - b2.t0 > 1e-6 && t0 - b2.t0 < MIN_SHOT) || (a2 && a2.t1 - t1 > 1e-6 && a2.t1 - t1 < MIN_SHOT)) continue;
      if (t1 - t0 < MIN_SHOT - 1e-6 || isProtected(t0, t1)) continue;
      // the shots on either side must still frame the call-outs already on air there
      const { rig, variant } = o.rigFor(c);
      const prev = list;
      list = insertShot(list, { t0, t1, rig, variant, subject: c.index, label: 'callout' }, start, end, [...keep, ...airs.flatMap((a) => [a.from, a.to])]);
      const to = held(u, c.index, limit);
      const intact = airs.every((a) => held(a.from, a.index, a.to) >= a.to - 1e-6);
      if (to - u >= MIN_AIR - 1e-6 && intact) {
        keep.push(t0, t1);
        air = { T: c.T, index: c.index, from: u, to };
      } else list = prev;
    }
    if (air) {
      airs.push(air);
      airs.sort((x, y) => x.from - y.from);
    }
  }
  return { shots: list, airs };
}

/** The call-out on air at T (live), or null. */
export function airAt(airs: readonly CalloutAir[] | undefined, T: number): CalloutAir | null {
  if (!airs) return null;
  for (const a of airs) if (T >= a.from && T < a.to) return a;
  return null;
}

export function buildProgram(an: Analysis, tail = TAIL, cover?: CoverOptions): Program {
  const start = an.start;
  const end = an.end + tail;
  if (!an.count) return { start, end, shots: [{ t0: start, t1: end, rig: 'orbit' }], replays: [] };
  let plan: Plan;
  switch (an.kind) {
    case 'race':
      plan = planRace(an, end);
      break;
    case 'swim':
      plan = planSwim(an, end);
      break;
    case 'tri':
      plan = planTri(an, end);
      break;
    case 'hjump':
    case 'vjump':
    case 'throw':
      plan = planField(an, end);
      break;
    default:
      plan = planOther(an, end);
  }
  let shots = normalizeShots(capLive(plan.live, an), start, end, MIN_SHOT, plan.pins);
  const replays: ReplaySeq[] = [];
  const r = plan.replay;
  if (r && r.to - r.from >= MIN_SHOT * REPLAY_SPEED && r.trigger > start && r.trigger < end) {
    // the replay must not replay the live shot's own angle at the cut: fine by construction
    replays.push(r);
  }
  let airs: CalloutAir[] | undefined;
  if (cover) {
    // the start and the live run-up to each replayed moment keep their planned angles
    const opening = shots.find((s) => s.label === 'start');
    const protect: [number, number][] = [[start, Math.max(0.5, opening?.t1 ?? start)]];
    for (const rp of replays) protect.push([rp.from - 0.4, rp.trigger]);
    const res = coverCallouts(shots, start, end, plan.pins, protect, cover);
    shots = res.shots;
    airs = res.airs;
  }
  return { start, end, shots, replays, airs };
}
