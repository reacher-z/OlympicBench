import { readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { IndexEntry, Replay } from '../core/types';
import { EVENTS, eventName } from '../core/events';
import { Entrant } from '../entrants/entrant';
import { GenericEventScene } from '../events/generic/index';
import { decodeOlyr } from '../replay/decode';
import { pickEntries } from '../replay/index';
import { Analysis, type EventKind } from './analysis';
import { buildProgram } from './program';

const ROOT = resolve(import.meta.dirname, '../../..');
const REPLAYS = resolve(ROOT, 'web/public/replays');

function load(path: string): Promise<Replay> {
  const b = readFileSync(resolve(REPLAYS, path));
  return decodeOlyr(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer, path);
}

async function analyse(event: string): Promise<Analysis> {
  const index = JSON.parse(readFileSync(resolve(REPLAYS, 'index.json'), 'utf8')) as { entries: IndexEntry[] };
  const replays = await Promise.all(pickEntries(index.entries, event, 6).map((e) => load(e.path)));
  const scene = new GenericEventScene(event);
  const entrants = replays.map(
    (replay, lane) =>
      new Entrant({
        replay,
        team: { id: 'baseline', name: 'Baseline', primary: '#888888', secondary: '#222222', logo: null },
        displayName: replay.header.agent.display_name,
        lane,
        bib: lane + 1,
      }),
  );
  entrants.forEach((e, i) => e.setLaneTransform(scene.laneTransform(i, entrants.length)));
  return new Analysis({ eventId: event, entrants, scene });
}

const V13: [string, string, EventKind][] = [
  ['alpine_skiing', 'Alpine Skiing Slalom', 'race'],
  ['ski_jumping', 'Ski Jumping', 'other'],
  ['freestyle_skiing', 'Freestyle Skiing Big Air', 'other'],
  ['curling', 'Curling', 'throw'],
  ['golf_drive', 'Golf Long Drive', 'throw'],
  ['shooting_pistol', '10m Air Pistol', 'other'],
];

describe('v1.3 events', () => {
  it('every benchmark event is listed for the front page', () => {
    const ids = readdirSync(resolve(ROOT, 'src/olympics/events'), { withFileTypes: true })
      .filter((d) => d.isDirectory() && !d.name.startsWith('_'))
      .map((d) => d.name)
      .sort();
    expect(EVENTS.map((e) => e.id).sort()).toEqual(ids);
  });

  for (const [id, name, kind] of V13) {
    it(`${id}: named, directed as ${kind}, with a program over the whole attempt`, async () => {
      expect(eventName(id)).toBe(name);
      const an = await analyse(id);
      expect(an.kind).toBe(kind);
      if (kind === 'throw') expect(an.tracks.every((t) => t.impl !== null)).toBe(true);
      const prog = buildProgram(an);
      expect(prog.shots.length).toBeGreaterThan(0);
      expect(prog.shots[0].t0).toBeLessThanOrEqual(an.start + 1e-6);
      expect(prog.shots.at(-1)!.t1).toBeGreaterThanOrEqual(an.end - 1e-6);
      for (let i = 1; i < prog.shots.length; i++) expect(prog.shots[i].t0).toBeCloseTo(prog.shots[i - 1].t1, 6);
    });
  }
});
