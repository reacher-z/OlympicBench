import { existsSync, readdirSync, statSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { describe, expect, it } from 'vitest';
import { REPLAYS, loadReplay, publicIndex } from '../../test/helpers/replays';
import { EVENTS } from '../core/events';
import type { IndexEntry } from '../core/types';
import { defaultRoster } from '../ui/roster';
import { pickEntries, resolveReplayUrl } from './index';

const entry = (o: Partial<IndexEntry>): IndexEntry => ({
  event: 'long_jump', agent_id: 'a', display_name: 'A', provider: 'baseline', source: 'baseline', preview: true,
  seed: 0, valid: true, raw_score: 1, unit: 'm', medal: 'NONE', normalized_score: null, path: 'x.olyr', bytes: 1, ...o,
});

describe('replay index', () => {
  it('resolves entry paths', () => {
    const base = 'https://site.example/app/';
    expect(resolveReplayUrl('long_jump/a.olyr', 'replays/index.json', base)).toBe('https://site.example/app/replays/long_jump/a.olyr');
    expect(resolveReplayUrl('replays/long_jump/a.olyr', 'replays/index.json', base)).toBe('https://site.example/app/replays/long_jump/a.olyr');
    expect(resolveReplayUrl('/fixtures/s.olyr', 'replays/index.json', base)).toBe('https://site.example/fixtures/s.olyr');
  });

  it('picks featured entries, one per agent', () => {
    const es = [
      entry({ agent_id: 'a', seed: 0 }),
      entry({ agent_id: 'a', seed: 101, featured: true }),
      entry({ agent_id: 'b', valid: false }),
      entry({ agent_id: 'c', event: 'sprint_100m' }),
    ];
    const got = pickEntries(es, 'long_jump', 8);
    expect(got.map((e) => `${e.agent_id}:${e.seed}`)).toEqual(['a:101', 'b:0']);
    expect(pickEntries(es, 'long_jump', 1)).toHaveLength(1);
  });

  it('uses only real (non-preview) entries when the event has any', () => {
    const es = [
      entry({ agent_id: 'naive', featured: true }),
      entry({ agent_id: 'gpt', source: 'agent_submission', preview: false, featured: true, valid: false }),
      entry({ agent_id: 'gemini', source: 'agent_submission', preview: false, featured: true }),
      entry({ agent_id: 'reference_oracle', preview: false, featured: true }),
    ];
    const got = pickEntries(es, 'long_jump', 6);
    expect(got.map((e) => e.agent_id).sort()).toEqual(['gemini', 'gpt', 'reference_oracle']);
    expect(got.every((e) => !e.preview)).toBe(true);
  });

  it('falls back to preview entries when no real ones exist', () => {
    const es = [entry({ agent_id: 'naive', featured: true }), entry({ agent_id: 'reference', featured: true })];
    expect(pickEntries(es, 'long_jump', 6)).toHaveLength(2);
  });

  it('gives every event a default line-up of every recorded entrant from the published index', () => {
    const index = publicIndex();
    for (const ev of EVENTS) {
      const picks = pickEntries(index, ev.id, 6);
      expect(picks.length, ev.id).toBeGreaterThan(0);
      for (const e of picks) {
        expect(e.preview, ev.id).toBe(false);
        expect(existsSync(resolve(REPLAYS, e.path)), e.path).toBe(true);
      }
      // Reference plus every model with a replay of this event, one lane each
      const agents = new Set(index.filter((e) => e.event === ev.id && !e.preview).map((e) => e.agent_id));
      expect(picks.map((e) => e.agent_id).sort(), ev.id).toEqual([...agents].sort());
      expect(agents.has('reference_oracle'), ev.id).toBe(true);
      // the line-up picker opens on the same entrants
      const lanes = defaultRoster(index, ev.id, 8).lanes();
      expect(lanes.map((e) => e.path).sort(), ev.id).toEqual(picks.map((e) => e.path).sort());
    }
  });

  it('lists every shipped replay with the header it carries', async () => {
    const index = publicIndex();
    const onDisk = readdirSync(REPLAYS, { recursive: true, encoding: 'utf8' }).filter((f) => f.endsWith('.olyr')).map((f) => f.split(sep).join('/'));
    expect(index.map((e) => e.path).sort()).toEqual(onDisk.sort());
    for (const e of index) {
      const file = resolve(REPLAYS, e.path);
      expect(statSync(file).size, e.path).toBe(e.bytes);
      const r = await loadReplay(e.path);
      const a = r.header.agent;
      expect([r.header.event.id, a.id, a.display_name, a.provider, a.source, a.preview, r.header.seed], e.path).toEqual([
        e.event, e.agent_id, e.display_name, e.provider, e.source, e.preview, e.seed,
      ]);
      expect(e.path, e.path).toBe(`${e.event}/${e.agent_id}__s${e.seed}.olyr`);
    }
  });
});
