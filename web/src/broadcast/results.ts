// Results table: placings among the on-screen entrants (medals 1/2/3 as at the Games),
// benchmark tier as a secondary badge, invalid attempts (FOUL / DNF / DQ) ranked last.
import type { Replay } from '../core/types';
import { type Status, type TierBadge, disciplineOf, entrantFacts, foulText, formatTime, formatValue, statusOf, tierBadge } from './model';

export type Medal = 'gold' | 'silver' | 'bronze';

export interface ResultRow {
  /** entrant index (lane order on stage) */
  index: number;
  /** shared place for equal scores; null for invalid attempts */
  place: number | null;
  medal: Medal | null;
  valid: boolean;
  status: Status | null;
  value: number | null;
  /** "12.50" / "2.00" or the status for invalid rows */
  scoreNum: string;
  unit: string;
  tier: TierBadge;
  /** "Fell · 0.50 s after the start" for invalid rows */
  reason: string | null;
  preview: boolean;
}

const MEDALS: Medal[] = ['gold', 'silver', 'bronze'];

function scored(replay: Replay): boolean {
  const r = replay.header.result;
  return !!r.valid && typeof r.raw_score === 'number' && Number.isFinite(r.raw_score);
}

/** Entrant indexes best-first: scored attempts by score, then invalid ones in lane order. */
export function resultOrder(entrants: readonly { replay: Replay }[]): number[] {
  return entrants
    .map((e, i) => ({ i, ok: scored(e.replay), s: e.replay.header.result.raw_score, hib: e.replay.header.event.higher_is_better }))
    .sort((a, b) => {
      if (a.ok !== b.ok) return a.ok ? -1 : 1;
      if (!a.ok) return a.i - b.i;
      return (a.hib ? b.s - a.s : a.s - b.s) || a.i - b.i;
    })
    .map((x) => x.i);
}

export function buildResults(entrants: readonly { replay: Replay }[]): ResultRow[] {
  const order = resultOrder(entrants);
  const rows: ResultRow[] = [];
  let lastScore: number | null = null;
  let lastPlace = 0;
  order.forEach((i, pos) => {
    const replay = entrants[i].replay;
    const h = replay.header;
    const r = h.result;
    const valid = scored(replay);
    const status = valid ? null : (statusOf(r, disciplineOf(h)) ?? 'DNF');
    let place: number | null = null;
    if (valid) {
      place = lastScore !== null && r.raw_score === lastScore ? lastPlace : pos + 1;
      lastScore = r.raw_score;
      lastPlace = place;
    }
    const v = formatValue(valid ? r.raw_score : null, h.event.unit);
    let reason: string | null = null;
    if (!valid) {
      const f = entrantFacts(replay, i);
      const when = f.foulT !== null ? ` · ${formatTime(Math.max(0, f.foulT))} s` : '';
      reason = `${foulText(r.fouls?.[0]?.code)}${when}`;
    }
    rows.push({
      index: i,
      place,
      medal: place !== null && place <= 3 ? MEDALS[place - 1] : null,
      valid,
      status,
      value: valid ? r.raw_score : null,
      scoreNum: valid ? v.num : (status ?? 'DNF'),
      unit: valid ? v.unit : '',
      tier: tierBadge(r),
      reason,
      preview: !!h.agent.preview,
    });
  });
  return rows;
}
