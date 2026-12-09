import { describe, expect, it } from 'vitest';
import { makeReplay } from '../../test/helpers/synthetic';
import type { OlyrHeader, Replay } from '../core/types';
import { buildResults } from './results';
import { statusTag } from './lowerthird';
import { callouts, entrantFacts, fieldStandings, raceStandings, statusOf, tierBadge } from './model';

type Res = OlyrHeader['result'];

function sprint(result: Partial<Res>, opts: { xs?: number[]; marks?: OlyrHeader['marks']; tGun?: number } = {}): Replay {
  const xs = opts.xs ?? [0, 1, 2, 3, 4];
  const rows = xs.map((x) => [x, 0, 0.8, 1, 0, 0, 0, 0]);
  return makeReplay(rows, {
    event: { id: 'sprint_100m', name: '100m Sprint', category: 'track', unit: 's', higher_is_better: false },
    result: { valid: true, raw_score: 10, medal: 'GOLD', normalized_score: 900, fouls: [], metrics: {}, ...result },
    sync: { t_start: 0, t_gun: opts.tGun ?? 0 },
    marks: opts.marks ?? [],
    physics: { start_x: 0, finish_x: 25 },
  });
}

const fall = (t: number): Partial<Res> => ({
  valid: false,
  raw_score: null as unknown as number,
  medal: 'NONE',
  normalized_score: 0,
  fouls: [{ t, code: 'FALL_DNF', message: 'Torso fell to ground' }],
});

describe('results board', () => {
  it('ranks invalid last', () => {
    const entrants = [
      { replay: sprint(fall(0.8)) },
      { replay: sprint({ raw_score: 15.0, medal: 'BRONZE', normalized_score: 600 }) },
      { replay: sprint({ valid: false, raw_score: 0, medal: 'NONE', normalized_score: 0, fouls: [{ t: 2, code: 'LOSS_OF_CONTACT_DQ', message: '' }] }) },
      { replay: sprint({ raw_score: 12.4, medal: 'GOLD', normalized_score: 927.4 }) },
      { replay: sprint({ valid: false, raw_score: 0, medal: 'NONE', normalized_score: 0, fouls: [{ t: 1, code: 'LANE_FOUL', message: '' }] }) },
    ];
    const rows = buildResults(entrants);
    expect(rows.map((r) => r.index)).toEqual([3, 1, 0, 2, 4]);
    expect(rows.map((r) => r.place)).toEqual([1, 2, null, null, null]);
    expect(rows.map((r) => r.medal)).toEqual(['gold', 'silver', null, null, null]);
    expect(rows.map((r) => r.status)).toEqual([null, null, 'DNF', 'DQ', 'DQ']);
    expect(rows[0].scoreNum).toBe('12.40');
    expect(rows[0].tier.text).toBe('GOLD tier · 927 pts');
    expect(rows[2].scoreNum).toBe('DNF');
    expect(rows[2].reason).toBe('Fell · 0.80 s');
  });

  it('shares places on equal scores and orders field events higher-is-better', () => {
    const jump = (score: number, valid = true) => ({
      replay: makeReplay([[0, 0, 0.8, 1, 0, 0, 0, 0]], {
        event: { id: 'long_jump', name: 'Long Jump', category: 'jumping', unit: 'm', higher_is_better: true },
        result: { valid, raw_score: score, medal: 'SILVER', normalized_score: null, fouls: valid ? [] : [{ t: 1, code: 'PIT_MISS_FOUL', message: '' }], metrics: {} },
      }),
    });
    const rows = buildResults([jump(1.5), jump(2.0), jump(0, false), jump(1.5)]);
    expect(rows.map((r) => r.index)).toEqual([1, 0, 3, 2]);
    expect(rows.map((r) => r.place)).toEqual([1, 2, 2, null]);
    expect(rows.map((r) => r.medal)).toEqual(['gold', 'silver', 'silver', null]);
    expect(rows[3].status).toBe('FOUL');
    expect(rows[1].tier.text).toBe('SILVER tier');
  });

  it('scores a failed high jump as NM on the board', () => {
    const hj = (score: number, valid = true) => ({
      replay: makeReplay([[0, 0, 0.8, 1, 0, 0, 0, 0]], {
        event: { id: 'high_jump', name: 'High Jump', category: 'jumping', unit: 'm', higher_is_better: true },
        result: { valid, raw_score: score, medal: 'SILVER', normalized_score: null, fouls: valid ? [] : [{ t: 1, code: 'BAR_KNOCKED_FOUL', message: '' }], metrics: {} },
      }),
    });
    const rows = buildResults([hj(1.2), hj(0, false)]);
    expect(rows[1].status).toBe('NM');
    expect(rows[1].scoreNum).toBe('NM');
    expect(rows[1].reason).toMatch(/^Bar knocked off/);
  });
});

describe('broadcast model', () => {
  it('maps foul codes to red states', () => {
    const base = { valid: false, raw_score: 0, medal: 'NONE', normalized_score: 0, metrics: {} };
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'FALL_DNF', message: '' }] })).toBe('DNF');
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'LOSS_OF_CONTACT_DQ', message: '' }] })).toBe('DQ');
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'SECTOR_FOUL', message: '' }] })).toBe('FOUL');
    expect(statusOf({ ...base, fouls: [] })).toBe('DNF');
    // races have no fouls: a crash did not finish, leaving the lane is a disqualification
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'CRASH_FOUL', message: '' }] }, true)).toBe('DNF');
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'LANE_FOUL', message: '' }] }, true)).toBe('DQ');
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'CRASH_FOUL', message: '' }] })).toBe('FOUL');
    expect(statusOf({ ...base, valid: true, fouls: [] })).toBeNull();
    // high jump / pole vault: a failed attempt is no mark, not a foul
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'BAR_KNOCKED_FOUL', message: '' }] }, 'height')).toBe('NM');
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'NO_CROSSING_FOUL', message: '' }] }, 'height')).toBe('NM');
    expect(statusOf({ ...base, fouls: [{ t: 0, code: 'PIT_MISS_FOUL', message: '' }] }, 'distance')).toBe('FOUL');
    expect(statusTag('NM', 'height')).toBe('No height');
    expect(statusTag('FOUL', 'distance')).toBe('No mark');
    expect(statusTag('DQ', 'race')).toBe('Disqualified');
    expect(tierBadge({ medal: 'NONE', normalized_score: null }).label).toBe('No tier');
  });

  it('orders a race by finish time, then distance, with the fallen last', () => {
    // dt 0.02: 5 frames; gun at replay t=0
    const a = sprint({ raw_score: 0.07 }, { xs: [0, 1, 2, 3, 4], marks: [{ t: 0.07, kind: 'finish', value: 0.07 }] });
    const b = sprint(fall(0.03), { xs: [0, 2, 3, 3, 3], marks: [{ t: 0.03, kind: 'foul', label: 'FALL_DNF' }] });
    const c = sprint({ raw_score: 0.08 }, { xs: [0, 0.5, 1, 1.5, 2] });
    const replays = [a, b, c];
    const facts = replays.map((r, i) => entrantFacts(r, i));
    const early = raceStandings(replays, facts, 0.02);
    expect(early.map((r) => r.index)).toEqual([1, 0, 2]);
    expect(early[0].rank).toBe(1);
    const late = raceStandings(replays, facts, 0.075);
    expect(late.map((r) => [r.index, r.state])).toEqual([
      [0, 'finished'],
      [2, 'running'],
      [1, 'out'],
    ]);
    expect(late[2].rank).toBeNull();
    expect(late[0].time).toBeCloseTo(0.07, 9);
    // before the gun: the start list in lane order, no places
    const pre = raceStandings(replays, facts, -1);
    expect(pre.map((r) => [r.index, r.state, r.rank])).toEqual([
      [0, 'waiting', null],
      [1, 'waiting', null],
      [2, 'waiting', null],
    ]);
    const list = callouts(facts, 'race', false);
    expect(list.map((c) => [c.kind, c.index])).toEqual([
      ['out', 1],
      ['finish', 0],
    ]);
  });

  it('reveals field marks at the landing and keeps fouls below marks', () => {
    const mk = (score: number, t: number, valid = true) =>
      makeReplay([[0, 0, 0.8, 1, 0, 0, 0, 0], [0, 0, 0.8, 1, 0, 0, 0, 0]], {
        event: { id: 'long_jump', name: 'Long Jump', category: 'jumping', unit: 'm', higher_is_better: true },
        result: { valid, raw_score: score, medal: 'GOLD', normalized_score: 800, fouls: valid ? [] : [{ t, code: 'PIT_MISS_FOUL', message: '' }], metrics: {} },
        marks: valid ? [{ t, kind: 'landing_mark', value: score }] : [{ t, kind: 'foul', label: 'PIT_MISS_FOUL' }],
        timing: { dt: 2, n_frames: 2, t0: 0 },
      });
    const facts = [mk(1.5, 1.0), mk(0, 0.5, false), mk(1.8, 1.5)].map((r, i) => entrantFacts(r, i));
    const at = fieldStandings(facts, true, 1.2);
    expect(at.map((r) => [r.index, r.state])).toEqual([
      [0, 'mark'],
      [1, 'foul'],
      [2, 'waiting'],
    ]);
    const end = fieldStandings(facts, true, 2);
    expect(end.map((r) => [r.index, r.rank])).toEqual([
      [2, 1],
      [0, 2],
      [1, null],
    ]);
  });
});
