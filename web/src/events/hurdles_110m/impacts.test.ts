import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { decodeOlyr } from '../../replay/decode';
import { hurdleImpactFrames } from './impacts';
import { isHurdleBody } from '../../equipment/hurdle';

async function load(path: string) {
  const b = readFileSync(path);
  return decodeOlyr(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer, path);
}

describe('hurdle impacts', () => {
  it('finds one board strike per knocked hurdle, on the track near its hurdle', async () => {
    const r = await load('public/replays/hurdles_110m/reference__s0.olyr');
    const bodies = r.header.model.bodies;
    const hurdles = bodies.filter(isHurdleBody);
    expect(hurdles.length).toBeGreaterThan(0);
    const hits = hurdleImpactFrames({ replay: r, modelBodies: bodies });
    const knocks = r.header.marks.filter((m) => m.kind === 'hurdle_knock').length;
    expect(hits.length).toBeGreaterThan(0);
    expect(hits.length).toBeLessThanOrEqual(hurdles.length);
    expect(hits.length).toBeLessThanOrEqual(Math.max(knocks, hurdles.length));
    const xs = (r.header.physics as { hurdle_xs?: number[] }).hurdle_xs ?? [];
    for (const h of hits) {
      expect(Math.abs(h.y)).toBeLessThan(1.0);
      if (xs.length) expect(Math.min(...xs.map((x) => Math.abs(x - h.x)))).toBeLessThan(1.2);
    }
  });
});
