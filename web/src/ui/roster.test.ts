import { describe, expect, it } from 'vitest';
import type { IndexEntry } from '../core/types';
import { Roster, agentsForEvent, centreSeed, defaultRoster, featuredEntries } from './roster';

function entry(agent: string, seed: number, over: Partial<IndexEntry> = {}): IndexEntry {
  return {
    event: 'sprint_100m',
    agent_id: agent,
    display_name: agent.toUpperCase(),
    provider: 'openai',
    source: 'agent_submission',
    preview: false,
    seed,
    valid: true,
    raw_score: 16 + seed / 1000,
    unit: 's',
    medal: 'BRONZE',
    normalized_score: 500 - seed,
    featured: false,
    path: `sprint_100m/${agent}__s${seed}.olyr`,
    bytes: 1000,
    ...over,
  };
}

describe('roster', () => {
  it('caps entrants at event lane count', () => {
    const pool = Array.from({ length: 10 }, (_, i) => entry(`m${i}`, 0, { featured: true }));
    const roster = defaultRoster(pool, 'sprint_100m', 8);
    expect(roster.size).toBe(8);
    expect(roster.full).toBe(true);
    expect(roster.add(pool[9])).toEqual({ ok: false, reason: 'full' });
    expect(roster.size).toBe(8);

    // a one-lane event holds a single entrant
    const solo = defaultRoster(pool, 'sprint_100m', 1);
    expect(solo.size).toBe(1);
    expect(solo.add(pool[1])).toEqual({ ok: false, reason: 'full' });

    // the same model twice (two seeds) gets two lanes; the same file is refused
    const r = new Roster('sprint_100m', 3);
    expect(r.add(entry('gpt', 0))).toEqual({ ok: true });
    expect(r.add(entry('gpt', 101))).toEqual({ ok: true });
    expect(r.add(entry('gpt', 101))).toEqual({ ok: false, reason: 'duplicate' });
    expect(r.add(entry('gpt', 0, { event: 'long_jump', path: 'long_jump/gpt__s0.olyr' }))).toEqual({ ok: false, reason: 'event' });
    expect(r.add(entry('gem', 0))).toEqual({ ok: true });
    expect(r.add(entry('agent-c', 0))).toEqual({ ok: false, reason: 'full' });
    expect(new Set(r.lanes().map((e) => e.path)).size).toBe(3);

    // removing frees a lane
    expect(r.toggle(entry('gem', 0))).toEqual({ ok: true });
    expect(r.size).toBe(2);
    expect(r.add(entry('agent-c', 0))).toEqual({ ok: true });
  });

  it('defaults to the featured seed per model', () => {
    const pool = [
      entry('gpt', 0, { valid: false, normalized_score: 0 }),
      entry('gpt', 202, { featured: true, normalized_score: 590 }),
      entry('gpt', 101, { normalized_score: 600 }),
      entry('gem', 0, { valid: false, normalized_score: 0, featured: true }),
    ];
    const groups = agentsForEvent(pool, 'sprint_100m');
    expect(groups.map((g) => [g.agent_id, g.featured.seed])).toEqual([
      ['gpt', 202],
      ['gem', 0],
    ]);
    expect(groups[0].seeds.map((e) => e.seed)).toEqual([0, 101, 202]);
  });

  it('seeds the strongest entrants into the centre lanes', () => {
    expect(centreSeed(['a', 'b', 'c', 'd', 'e', 'f'])).toEqual(['f', 'd', 'b', 'a', 'c', 'e']);
    expect(centreSeed(['a'])).toEqual(['a']);
    expect(centreSeed(['a', 'b'])).toEqual(['b', 'a']);
  });
  it('leaves preview stand-ins out of the default line-up when real recordings exist', () => {
    const pool = [
      entry('gpt', 0, { featured: true }),
      entry('reference_oracle', 101, { featured: true, source: 'baseline', provider: 'baseline' }),
      entry('reference', 0, { featured: true, preview: true, source: 'baseline' }),
      entry('naive', 0, { featured: true, preview: true, source: 'baseline' }),
    ];
    const ids = defaultRoster(pool, 'sprint_100m', 8).lanes().map((e) => e.agent_id).sort();
    expect(ids).toEqual(['gpt', 'reference_oracle']);
    // with nothing real recorded, the preview set is the line-up
    const previews = pool.filter((e) => e.preview);
    expect(defaultRoster(previews, 'sprint_100m', 8).size).toBe(2);
  });

  it('gives the line-up panel’s Featured seeds the default line-up', () => {
    const pool = [
      entry('gpt', 0),
      entry('gpt', 101, { featured: true }),
      entry('reference_oracle', 101, { featured: true, source: 'baseline', provider: 'baseline' }),
      entry('reference', 0, { featured: true, preview: true, source: 'baseline' }),
    ];
    const featured = featuredEntries(agentsForEvent(pool, 'sprint_100m')).map((e) => e.path).sort();
    expect(featured).toEqual(defaultRoster(pool, 'sprint_100m', 8).entries.map((e) => e.path).sort());
    expect(featured).toEqual(['sprint_100m/gpt__s101.olyr', 'sprint_100m/reference_oracle__s101.olyr']);
  });
});
