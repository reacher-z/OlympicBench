import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { decodeOlyr } from '../../../replay/decode';
import { laneAt, laneCenterY, laneNumber, paintRects, straightFromHeader, trackEdges, classifyStatic } from './layout';
import { clockText } from './finish';
import { GenericEventScene } from '../../generic/index';
import { SprintScene } from '../index';

async function load(path: string) {
  const b = readFileSync(path);
  return decodeOlyr(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer, path);
}

describe('track layout', () => {
  it('centres N entrants in the middle lanes with the recorded lane as lane 4', () => {
    expect([0, 1, 2, 3, 4, 5, 6, 7].map((i) => laneNumber(i, 8))).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect([0, 1, 2, 3, 4, 5].map((i) => laneNumber(i, 6))).toEqual([2, 3, 4, 5, 6, 7]);
    expect(laneNumber(0, 1)).toBe(4);
    expect(laneCenterY(4, 1.22)).toBe(0);
    expect(laneCenterY(1, 1.22)).toBeCloseTo(3.66, 12);
    expect(laneCenterY(8, 1.22)).toBeCloseTo(-4.88, 12);
    const { inner, outer } = trackEdges(1.22);
    expect(inner - outer).toBeCloseTo(8 * 1.22, 12);
    expect(laneAt(0, 1.22)).toBe(4);
    expect(laneAt(inner - 0.01, 1.22)).toBe(1);
    expect(laneAt(outer + 0.01, 1.22)).toBe(8);
    expect(laneAt(inner + 0.01, 1.22)).toBe(0);
  });

  it('lane transforms match the generic scene for every entrant count (whole lanes from y = 0)', () => {
    const sprint = new SprintScene();
    const generic = new GenericEventScene('sprint_100m');
    for (let n = 1; n <= 8; n++) {
      for (let i = 0; i < n; i++) {
        expect(sprint.laneTransform(i, n).elements[13]).toBeCloseTo(generic.laneTransform(i, n).elements[13], 12);
      }
    }
  });

  it('reads the exact straight and marks from the sprint header', async () => {
    const r = await load('public/replays/sprint_100m/reference__s0.olyr');
    const st = straightFromHeader(r.header, { laneWidth: 1, finishX: 1 });
    expect(st).toMatchObject({ laneWidth: 1.22, startX: 0, finishX: 25 });
    expect(st.startHalf).toBeCloseTo(0.035, 6);
    const rects = paintRects(r.header.static_geoms, 1.22);
    const names = rects.map((p) => p.name);
    expect(names).toContain('start_line');
    expect(names).toContain('finish_line');
    expect(names.some((n) => n.startsWith('lane_line'))).toBe(false);
    const start = rects.find((p) => p.name === 'start_line')!;
    const { inner, outer } = trackEdges(1.22);
    expect(start.cy + start.hy).toBeGreaterThanOrEqual(inner);
    expect(start.cy - start.hy).toBeLessThanOrEqual(outer);
    expect(classifyStatic(r.header.static_geoms.find((g) => g.name === 'starting_block_left')!)).toBe('blocks');
    expect(classifyStatic(r.header.static_geoms.find((g) => g.name === 'finish_tape')!)).toBe('skip');
  });

  it('paints the hurdles finish line plain white (no recorded checker blocks)', async () => {
    const r = await load('public/replays/hurdles_110m/reference_oracle__s303.olyr');
    expect(r.header.static_geoms.some((g) => g.name.startsWith('finish_check_'))).toBe(true);
    const names = paintRects(r.header.static_geoms, 1.22).map((p) => p.name);
    expect(names).toContain('finish_line');
    expect(names.some((n) => n.startsWith('finish_check_'))).toBe(false);
  });

  it('race walk finish comes from the 20 m line', async () => {
    const r = await load('public/replays/race_walk/reference__s0.olyr');
    const st = straightFromHeader(r.header, { laneWidth: 1, finishX: 1 });
    expect(st).toMatchObject({ laneWidth: 1.4, startX: 0, finishX: 20 });
  });

  it('race clock runs from the gun and freezes on the winner', () => {
    expect(clockText(-1, null, 10)).toBe('0.00');
    expect(clockText(3.456, { T: 9.88, value: 9.882 }, 12)).toBe('3.46');
    expect(clockText(11, { T: 9.88, value: 9.882 }, 12)).toBe('9.88');
    expect(clockText(30, null, 12)).toBe('12.00');
  });
});
