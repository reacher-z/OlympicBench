// Pure broadcast data model: per-entrant facts from the replay header (finish, foul,
// reveal times in broadcast T), race standings and field-event mark tables at any T,
// formatting and status labels. No DOM; everything here is a function of (headers, T).
import type { IndexEntry, OlyrHeader, Replay } from '../core/types';
import { entrantAnchor, replaySpan } from '../entrants/clock';
import { frameAt } from '../kinematics/interp';

export type Discipline = 'race' | 'distance' | 'height';
export type Status = 'DNF' | 'DQ' | 'FOUL' | 'NM';
export type Tier = 'record' | 'gold' | 'silver' | 'bronze' | 'participant' | 'none';

const HEIGHT_EVENTS = new Set(['high_jump', 'pole_vault']);

export function disciplineOf(h: Pick<OlyrHeader, 'event'>): Discipline {
  if (h.event.unit === 's') return 'race';
  return HEIGHT_EVENTS.has(h.event.id) ? 'height' : 'distance';
}

/**
 * Red status for an invalid result: DQ / DNF from the foul code, FOUL otherwise. In a race a
 * crash or fall is a DNF and leaving the lane or corridor a DQ (races have no fouls). A high
 * jump or pole vault with no valid clearance is NM (no mark), as athletics scores it.
 * `kind` is the discipline (`true` = race, kept for older call sites).
 */
export function statusOf(r: OlyrHeader['result'], kind: Discipline | boolean = 'distance'): Status | null {
  if (r.valid) return null;
  const disc: Discipline = kind === true ? 'race' : kind === false ? 'distance' : kind;
  const code = (r.fouls?.[0]?.code ?? '').toUpperCase();
  if (!code || /(^|_)DNF$/.test(code)) return disc === 'height' ? 'NM' : 'DNF';
  if (/(^|_)DQ$/.test(code)) return 'DQ';
  if (disc === 'race') return /LANE|CORRIDOR/.test(code) ? 'DQ' : 'DNF';
  if (disc === 'height') return 'NM';
  return 'FOUL';
}

const FOUL_TEXT: Record<string, string> = {
  FALL_DNF: 'Fell',
  RUN_FALL_DNF: 'Fell on the run',
  LOSS_OF_CONTACT_DQ: 'Loss of contact',
  LANE_FOUL: 'Left the lane',
  PIT_MISS_FOUL: 'Missed the pit',
  SECTOR_FOUL: 'Landed out of sector',
  CIRCLE_FALL_FOUL: 'Fell in the circle',
  NO_RELEASE: 'No release',
  NO_CROSSING_FOUL: 'Did not cross the bar',
  UNDER_BAR_FOUL: 'Went under the bar',
  BAR_KNOCKED_FOUL: 'Bar knocked off',
  NO_PLANT_FOUL: 'No pole plant',
  CRASH_FOUL: 'Crashed',
  BIKE_CRASH_FOUL: 'Bike crash',
  CORRIDOR_FOUL: 'Left the corridor',
};

export function foulText(code: string | undefined): string {
  if (!code) return 'Did not finish';
  const known = FOUL_TEXT[code.toUpperCase()];
  if (known) return known;
  const words = code.replace(/_(FOUL|DNF|DQ)$/i, '').replace(/_/g, ' ').toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function formatTime(s: number, digits = 2): string {
  if (!Number.isFinite(s)) return '—';
  const sign = s < 0 ? '-' : '';
  const a = Math.abs(s);
  if (a < 60) return `${sign}${a.toFixed(digits)}`;
  const m = Math.floor(a / 60);
  const rest = a - m * 60;
  return `${sign}${m}:${rest.toFixed(digits).padStart(digits + 3, '0')}`;
}

/** Number + unit for a result value ("12.50" + "s", "2.00" + "m"). */
export function formatValue(value: number | null | undefined, unit: string, digits = 2): { num: string; unit: string } {
  if (value === null || value === undefined || !Number.isFinite(value)) return { num: '—', unit: '' };
  return { num: unit === 's' ? formatTime(value, digits) : value.toFixed(digits), unit };
}

export function ordinal(n: number): string {
  const s = ['th', 'st', 'nd', 'rd'];
  const v = n % 100;
  return `${n}${s[(v - 20) % 10] ?? s[v] ?? s[0]}`;
}

export interface TierBadge {
  tier: Tier;
  /** "GOLD tier" */
  label: string;
  /** "927 pts" or null */
  pts: string | null;
  /** "GOLD tier · 927 pts" */
  text: string;
}

const TIERS: Record<string, [Tier, string]> = {
  world_record: ['record', 'World record'],
  gold: ['gold', 'GOLD tier'],
  silver: ['silver', 'SILVER tier'],
  bronze: ['bronze', 'BRONZE tier'],
  participant: ['participant', 'Participant'],
};

/** The benchmark tier recorded for this attempt (secondary to on-screen placings). */
export function tierBadge(r: Pick<OlyrHeader['result'], 'medal' | 'normalized_score'>): TierBadge {
  const [tier, label] = TIERS[String(r.medal ?? '').toLowerCase()] ?? ['none', 'No tier'];
  const pts = r.normalized_score === null || r.normalized_score === undefined ? null : `${Math.round(r.normalized_score)} pts`;
  return { tier, label, pts, text: pts ? `${label} · ${pts}` : label };
}

export interface Course {
  /** lane-local x of the start (m) */
  start: number;
  /** lane-local x of the finish (m) */
  finish: number;
  /** course length shown on air (m) */
  length: number;
}

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

/** Start/finish of a race course from header physics; null for field events. */
export function courseOf(h: Pick<OlyrHeader, 'physics' | 'marks'>): Course | null {
  const p = h.physics ?? {};
  const poolLength = num(p.pool_length);
  const start = num(p.start_x) ?? num(p.start_wall_x) ?? num(p.swim_start_x) ?? 0;
  const finishMark = h.marks?.find((m) => m.kind === 'finish' && m.pos)?.pos?.[0];
  const finish = num(p.finish_x) ?? poolLength ?? finishMark;
  if (finish === undefined || !(finish > start)) return null;
  return { start, finish, length: poolLength ?? +(finish - start).toFixed(2) };
}

const rootAdrCache = new WeakMap<OlyrHeader['model'], number>();

/** qpos address of the robot's floating-base free joint, or -1. */
export function rootQposAdr(model: OlyrHeader['model']): number {
  let adr = rootAdrCache.get(model);
  if (adr === undefined) {
    const root = model.bodies.find((b) => b.role === 'robot' && b.parent === 0) ?? model.bodies[0];
    const free = root?.joints.find((j) => j.type === 'free');
    adr = free ? free.qposadr : -1;
    rootAdrCache.set(model, adr);
  }
  return adr;
}

/** Lane-local x of the robot root at replay time t (linear between recorded frames). */
export function rootXAt(replay: Replay, t: number): number {
  const adr = rootQposAdr(replay.header.model);
  if (adr < 0) return 0;
  const f = frameAt(replay, t);
  const i0 = Math.min(Math.floor(f), replay.nFrames - 1);
  const i1 = Math.min(i0 + 1, replay.nFrames - 1);
  const a = replay.frames[i0 * replay.nq + adr];
  const b = replay.frames[i1 * replay.nq + adr];
  return a + (b - a) * (f - i0);
}

/** Everything the graphics need about one entrant, in broadcast time (T = 0 at the start). */
export interface EntrantFacts {
  index: number;
  anchor: number;
  /** broadcast span of the recording */
  start: number;
  end: number;
  valid: boolean;
  status: Status | null;
  value: number | null;
  /** broadcast T of the finish crossing (races) */
  finishT: number | null;
  /** official time from the finish mark (races) */
  finishValue: number | null;
  /** broadcast T of the first foul */
  foulT: number | null;
  foulCode: string | null;
  /** broadcast T of the measured mark (landing_mark / clearance) */
  markT: number | null;
  /** broadcast T at which this entrant's result is known on air */
  revealT: number;
}

export function entrantFacts(replay: Replay, index: number): EntrantFacts {
  const h = replay.header;
  const anchor = entrantAnchor(replay);
  const { start, end } = replaySpan(replay, anchor);
  const r = h.result;
  const toT = (t: number) => t - anchor;
  const mark = (kind: string) => h.marks.find((m) => m.kind === kind);
  const lastMark = (kinds: string[]) => [...h.marks].reverse().find((m) => kinds.includes(m.kind));
  const finish = mark('finish');
  const foulMark = mark('foul');
  const foul0 = r.fouls?.[0];
  const foulT = foulMark ? toT(foulMark.t) : foul0 ? toT(foul0.t) : null;
  const disc = disciplineOf(h);
  const measured = disc === 'height' ? lastMark(['landing', 'clearance']) : mark('landing_mark');
  const value = r.valid && typeof r.raw_score === 'number' && Number.isFinite(r.raw_score) ? r.raw_score : null;
  const finishT = finish ? toT(finish.t) : null;
  const markT = measured ? toT(measured.t) : null;
  let revealT: number;
  if (r.valid) revealT = (disc === 'race' ? finishT : markT) ?? end;
  else revealT = foulT ?? end;
  return {
    index,
    anchor,
    start,
    end,
    valid: !!r.valid,
    status: statusOf(r, disc),
    value,
    finishT,
    finishValue: finish?.value ?? (finishT !== null ? value : null),
    foulT,
    foulCode: foul0?.code ?? foulMark?.label ?? null,
    markT,
    revealT: Math.min(revealT, end),
  };
}

export type RaceState = 'waiting' | 'running' | 'finished' | 'out';

export interface StandingRow {
  index: number;
  state: RaceState;
  /** 1-based running order; null for entrants out of the race */
  rank: number | null;
  /** metres from the start line (clamped to the course) */
  dist: number;
  /** official time once finished */
  time: number | null;
  /** metres behind the leader on the course (running rows) */
  gap: number | null;
}

/** Running order at broadcast T: finishers by time, runners by distance, then the fallen. */
export function raceStandings(replays: readonly Replay[], facts: readonly EntrantFacts[], T: number): StandingRow[] {
  const course = replays[0] ? courseOf(replays[0].header) : null;
  const rows: StandingRow[] = replays.map((rep, i) => {
    const f = facts[i];
    const c = courseOf(rep.header) ?? course;
    const t = Math.min(Math.max(T + f.anchor, rep.header.timing.t0 ?? 0), (rep.header.timing.t0 ?? 0) + (rep.nFrames - 1) * rep.dt);
    const x = rootXAt(rep, t);
    const dist = c ? Math.min(Math.max(x - c.start, 0), c.finish - c.start) : 0;
    let state: RaceState;
    if (T < 0) state = 'waiting';
    else if (f.finishT !== null && T >= f.finishT) state = 'finished';
    else if ((f.foulT !== null && T >= f.foulT) || (!f.valid && T >= f.end)) state = 'out';
    else state = 'running';
    return { index: i, state, rank: null, dist, time: state === 'finished' ? f.finishValue : null, gap: null };
  });
  const order: Record<RaceState, number> = { finished: 0, running: 1, waiting: 1, out: 2 };
  rows.sort((a, b) => {
    if (order[a.state] !== order[b.state]) return order[a.state] - order[b.state];
    if (a.state === 'finished') return (a.time ?? Infinity) - (b.time ?? Infinity) || a.index - b.index;
    if (a.state === 'waiting') return a.index - b.index;
    return b.dist - a.dist || a.index - b.index;
  });
  const leader = rows.find((r) => r.state === 'running');
  let rank = 0;
  for (const r of rows) {
    // before the gun the rows are the start list in lane order: no places yet
    if (r.state !== 'out' && r.state !== 'waiting') r.rank = ++rank;
    if (r.state === 'running' && leader) r.gap = leader.dist - r.dist;
  }
  return rows;
}

export type FieldState = 'waiting' | 'mark' | 'foul';

export interface FieldRow {
  index: number;
  state: FieldState;
  rank: number | null;
  value: number | null;
  /** broadcast T the row was decided (for "latest" highlighting) */
  at: number | null;
}

/** Field-event mark table at broadcast T: measured marks best-first, then fouls, then waiting. */
export function fieldStandings(facts: readonly EntrantFacts[], higherIsBetter: boolean, T: number): FieldRow[] {
  const rows: FieldRow[] = facts.map((f) => {
    if (T < f.revealT) return { index: f.index, state: 'waiting', rank: null, value: null, at: null };
    if (f.valid && f.value !== null) return { index: f.index, state: 'mark', rank: null, value: f.value, at: f.revealT };
    return { index: f.index, state: 'foul', rank: null, value: null, at: f.revealT };
  });
  const order: Record<FieldState, number> = { mark: 0, foul: 1, waiting: 2 };
  rows.sort((a, b) => {
    if (order[a.state] !== order[b.state]) return order[a.state] - order[b.state];
    if (a.state === 'mark') {
      const d = higherIsBetter ? (b.value ?? 0) - (a.value ?? 0) : (a.value ?? 0) - (b.value ?? 0);
      return d || a.index - b.index;
    }
    return a.index - b.index;
  });
  let rank = 0;
  for (const r of rows) if (r.state === 'mark') r.rank = ++rank;
  return rows;
}

export interface BenchRecord {
  value: number;
  holder: string;
  entry: IndexEntry;
}

/** Best valid score for an event across the loaded replay index ("bench record"); preview
 * baselines never hold it. Ties go to the entry listed first. */
export function benchRecord(entries: readonly IndexEntry[], event: string, higherIsBetter: boolean): BenchRecord | null {
  let best: IndexEntry | null = null;
  for (const e of entries) {
    if (e.event !== event || !e.valid || e.preview || typeof e.raw_score !== 'number' || !Number.isFinite(e.raw_score)) continue;
    if (e.raw_score <= 0) continue;
    if (!best || (higherIsBetter ? e.raw_score > best.raw_score : e.raw_score < best.raw_score)) best = e;
  }
  return best ? { value: best.raw_score, holder: best.display_name, entry: best } : null;
}

export type CalloutKind = 'finish' | 'out' | 'mark';

/** A lower-third moment: shown from T for `dur` seconds of broadcast time. */
export interface Callout {
  T: number;
  dur: number;
  kind: CalloutKind;
  index: number;
  /** place at that moment (finish order / mark rank), null when out */
  place: number | null;
  /** the mark leads the field at that moment */
  leads: boolean;
}

export const CALLOUT_SECONDS = 3.2;

/** Lower-third moments for the whole broadcast, sorted by T. */
export function callouts(facts: readonly EntrantFacts[], discipline: Discipline, higherIsBetter: boolean): Callout[] {
  const list: Callout[] = [];
  const finishers = facts.filter((f) => f.valid && f.finishT !== null).sort((a, b) => (a.finishT ?? 0) - (b.finishT ?? 0));
  for (const f of facts) {
    if (discipline === 'race' && f.valid && f.finishT !== null) {
      list.push({ T: f.finishT, dur: CALLOUT_SECONDS, kind: 'finish', index: f.index, place: finishers.indexOf(f) + 1, leads: finishers[0] === f });
    } else if (discipline !== 'race' && f.valid && f.value !== null) {
      const at = f.revealT;
      const better = facts.filter(
        (o) => o !== f && o.valid && o.value !== null && o.revealT <= at && (higherIsBetter ? o.value > f.value! : o.value < f.value!),
      ).length;
      list.push({ T: at, dur: CALLOUT_SECONDS, kind: 'mark', index: f.index, place: better + 1, leads: better === 0 });
    } else if (!f.valid) {
      list.push({ T: f.revealT, dur: CALLOUT_SECONDS, kind: 'out', index: f.index, place: null, leads: false });
    }
  }
  return list.sort((a, b) => a.T - b.T || a.index - b.index);
}

/**
 * The lower third on air at T: the most recent callout whose window contains T. With `focus`,
 * only that entrant's callouts (the athlete the camera is on).
 */
export function activeCallout(list: readonly Callout[], T: number, focus: number | null = null): Callout | null {
  let best: Callout | null = null;
  for (const c of list) if (T >= c.T && T < c.T + c.dur && (focus === null || c.index === focus)) best = c;
  return best;
}

/** Broadcast T when the last entrant stops moving. */
export function motionEnd(facts: readonly EntrantFacts[]): number {
  return facts.reduce((m, f) => Math.max(m, f.end), 0);
}

/** 1st-to-2nd margin (s) under which a race gets the photo-finish strip. */
export function photoFinishThreshold(eventId: string): number {
  return eventId === 'swimming' || eventId === 'triathlon' ? 0.5 : 0.25;
}

/** Widest time window the strip shows after the winner (s). */
export const PF_MAX_WINDOW = 0.3;

export interface PhotoFinishPlan {
  /** the strip goes on air */
  active: boolean;
  /** 1st-to-2nd margin (s), or null with fewer than two finishers */
  margin: number | null;
  /** time axis [from, to] (s) */
  from: number;
  to: number;
  /** how many of the (sorted) finish times fall inside the axis */
  shown: number;
  /** finishers left off the axis ("+N more") */
  more: number;
}

/**
 * What the photo-finish strip shows for finish times sorted fastest first: on air only when
 * 1st and 2nd are closer than the event threshold; the axis covers the winner and the pack
 * within PF_MAX_WINDOW of it (at least 0.05 s), padded 12 % each side.
 */
export function photoFinishPlan(times: readonly number[], eventId: string): PhotoFinishPlan {
  const t0 = times.length ? times[0] : 0;
  // on air to the thousandth: the margin is the difference of the two times as displayed
  // (formatTime rounds with toFixed, so the same rounding is used here)
  const shown3 = (t: number) => Math.round(Number(t.toFixed(3)) * 1000);
  const margin = times.length >= 2 ? (shown3(times[1]) - shown3(t0)) / 1000 : null;
  const pack = times.filter((t) => t - t0 <= PF_MAX_WINDOW);
  const span = pack.length ? pack[pack.length - 1] - t0 : 0;
  const win = Math.min(PF_MAX_WINDOW, Math.max(0.05, span));
  const pad = win * 0.12;
  const to = t0 + win + pad;
  const shown = times.filter((t) => t <= to).length;
  return { active: margin !== null && margin < photoFinishThreshold(eventId), margin, from: t0 - pad, to, shown, more: times.length - shown };
}
