// Result statistics shown on air: bench record, benchmark tier badges, photo-finish margin,
// checked on hand-made cases and against the published replay index.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { IndexEntry } from '../core/types';
import { EVENTS } from '../core/events';
import { eventCards } from '../ui/landing';
import { benchRecord, formatTime, photoFinishPlan, tierBadge } from './model';

function entry(p: Partial<IndexEntry>): IndexEntry {
  return {
    event: 'sprint_100m',
    agent_id: 'a',
    display_name: 'A',
    provider: 'openai',
    source: 'agent_submission',
    preview: false,
    seed: 0,
    valid: true,
    raw_score: 10,
    unit: 's',
    medal: 'GOLD',
    normalized_score: 900,
    featured: true,
    path: 'x.olyr',
    bytes: 1,
    ...p,
  } as IndexEntry;
}

const INDEX: IndexEntry[] = JSON.parse(readFileSync(resolve(import.meta.dirname, '../../public/replays/index.json'), 'utf8')).entries;

describe('bench record', () => {
  it('takes the lowest time and the highest mark', () => {
    const times = [entry({ raw_score: 12.1, display_name: 'Slow' }), entry({ raw_score: 10.4, display_name: 'Fast' }), entry({ raw_score: 11 })];
    expect(benchRecord(times, 'sprint_100m', false)?.holder).toBe('Fast');
    const marks = [entry({ event: 'long_jump', unit: 'm', raw_score: 1.2, display_name: 'Short' }), entry({ event: 'long_jump', unit: 'm', raw_score: 2.04, display_name: 'Long' })];
    expect(benchRecord(marks, 'long_jump', true)).toMatchObject({ value: 2.04, holder: 'Long' });
  });

  it('ignores preview baselines, invalid attempts, zero or missing scores and other events', () => {
    const list = [
      entry({ raw_score: 8.0, preview: true, display_name: 'Preview' }),
      entry({ raw_score: 7.5, valid: false, display_name: 'Fouled' }),
      entry({ raw_score: 0, display_name: 'Zero' }),
      entry({ raw_score: null as unknown as number, display_name: 'None' }),
      entry({ raw_score: 5.0, event: 'hurdles_110m', display_name: 'Other' }),
      entry({ raw_score: 10.02, display_name: 'Record' }),
    ];
    expect(benchRecord(list, 'sprint_100m', false)).toMatchObject({ value: 10.02, holder: 'Record' });
    expect(benchRecord([entry({ preview: true })], 'sprint_100m', false)).toBeNull();
  });

  it('keeps the first entry on a tie', () => {
    const list = [entry({ raw_score: 1.05, display_name: 'First', event: 'pole_vault' }), entry({ raw_score: 1.05, display_name: 'Second', event: 'pole_vault' })];
    expect(benchRecord(list, 'pole_vault', true)?.holder).toBe('First');
  });

  it('matches the published index for every event', () => {
    const hib = (unit: string) => unit !== 's';
    for (const ev of EVENTS) {
      const list = INDEX.filter((e) => e.event === ev.id);
      const pool = list.filter((e) => e.valid && !e.preview && typeof e.raw_score === 'number' && e.raw_score > 0);
      const unit = list[0]?.unit ?? 'm';
      const want = pool.reduce<IndexEntry | null>((b, e) => (!b || (hib(unit) ? e.raw_score > b.raw_score : e.raw_score < b.raw_score) ? e : b), null);
      const got = benchRecord(INDEX, ev.id, hib(unit));
      expect(got?.value ?? null, ev.id).toBe(want?.raw_score ?? null);
      expect(got?.holder ?? null, ev.id).toBe(want?.display_name ?? null);
    }
    expect(benchRecord(INDEX, 'sprint_100m', false)).toMatchObject({ value: 10.0227, holder: 'Reference' });
    expect(benchRecord(INDEX, 'hammer_throw', true)).toMatchObject({ value: 18.7116, holder: 'GPT 6.1 Sol' });
    expect(benchRecord(INDEX, 'swimming', false)).toMatchObject({ value: 15.588, holder: 'Gemini 4 Neon' });
  });

  it('gives every event card its record and model count', () => {
    const cards = eventCards(INDEX);
    expect(cards).toHaveLength(19);
    for (const c of cards) expect(c.available, c.id).toBe(true);
    const sprint = cards.find((c) => c.id === 'sprint_100m')!;
    expect(sprint).toMatchObject({ best: '10.02 s', holder: 'Reference', available: true, models: 3 });
    expect(cards.find((c) => c.id === 'discus_throw')).toMatchObject({ best: '22.47 m', holder: 'Gemini 4 Neon', models: 4 });
    expect(cards.find((c) => c.id === 'curling')).toMatchObject({ holder: 'Reference', models: 0 });
    // agent models, counted like the front page: no preview or reference baselines
    const runs = [
      entry({ agent_id: 'agent-a', display_name: 'Agent A', seed: 0, raw_score: 9.91 }),
      entry({ agent_id: 'agent-a', display_name: 'Agent A', seed: 101, raw_score: 10.4 }),
      entry({ agent_id: 'agent-b', display_name: 'Agent B', provider: 'google', raw_score: 12.5 }),
      entry({ agent_id: 'agent-c', display_name: 'Agent C', preview: true, raw_score: 9.5 }),
    ];
    const withRuns = eventCards([...INDEX, ...runs]).find((c) => c.id === 'sprint_100m')!;
    expect(withRuns).toMatchObject({ models: 5, best: '9.91 s', holder: 'Agent A' });
  });
});

describe('benchmark tier badge', () => {
  it('maps every medal value in the index', () => {
    expect(tierBadge({ medal: 'WORLD_RECORD', normalized_score: 1034.6 })).toMatchObject({ tier: 'record', label: 'World record', pts: '1035 pts' });
    expect(tierBadge({ medal: 'GOLD', normalized_score: 927.4 }).text).toBe('GOLD tier · 927 pts');
    expect(tierBadge({ medal: 'silver', normalized_score: null }).text).toBe('SILVER tier');
    expect(tierBadge({ medal: 'BRONZE', normalized_score: 600 }).tier).toBe('bronze');
    expect(tierBadge({ medal: 'PARTICIPANT', normalized_score: 210 })).toMatchObject({ tier: 'participant', label: 'Participant', text: 'Participant · 210 pts' });
    expect(tierBadge({ medal: 'NONE', normalized_score: 0 })).toMatchObject({ tier: 'none', label: 'No tier' });
    expect(tierBadge({ medal: 'SOMETHING_NEW', normalized_score: null }).tier).toBe('none');
    const seen = new Set(INDEX.map((e) => tierBadge(e).tier));
    expect([...seen].sort()).toEqual(['bronze', 'gold', 'none', 'participant', 'record', 'silver']);
  });
});

describe('photo finish margin', () => {
  it('is first to second, as the times read on air', () => {
    // the strip prints 6.000 and 6.101: the margin it prints with them is 0.101
    expect(formatTime(6.0005, 3)).toBe('6.000');
    expect(photoFinishPlan([6.0005, 6.1009, 6.2, 7.0], 'cycling').margin).toBe(0.101);
    expect(photoFinishPlan([12.0004, 12.0041], 'sprint_100m').margin).toBe(0.004);
    // never first to last
    const p = photoFinishPlan([10.0, 10.1, 13.5], 'sprint_100m');
    expect(p.margin).toBe(0.1);
    expect(p.active).toBe(true);
    expect(p.more).toBe(1);
  });

  it('stays off air for a lone finisher or a clear win', () => {
    expect(photoFinishPlan([10.0], 'sprint_100m')).toMatchObject({ active: false, margin: null });
    expect(photoFinishPlan([10.0, 12.0], 'sprint_100m').active).toBe(false);
    expect(photoFinishPlan([15.0, 15.8], 'swimming').active).toBe(false);
  });
});

describe('race tracker values', () => {
  it('stays blank just after the gun, then one-decimal gaps, then distance to go once a robot is home', async () => {
    const { runningValue, GAP_FROM } = await import('./tracker');
    expect(runningValue(0.4, 0.16, 0.8, null)).toBe('');
    expect(runningValue(6.21, null, GAP_FROM + 0.1, null)).toBe('6.2 m');
    expect(runningValue(5.9, 0.53, 3, null)).toBe('−0.5 m');
    expect(runningValue(5.9, 5.94, 3, null)).toBe('−5.9 m');
    // a gap under 5 cm reads as level with the front runner
    expect(runningValue(5.9, 0.02, 3, null)).toBe('5.9 m');
    // after the winner crosses, rows keep one meaning: what is left of the course
    expect(runningValue(5.4, 14.6, 30, 20)).toBe('14.6 m to go');
    expect(runningValue(21, 0, 30, 20)).toBe('0.0 m to go');
  });
});
