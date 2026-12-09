import { describe, expect, it } from 'vitest';
import type { OlyrGeom } from '../../core/types';
import { laneOffsets, planFieldLayout, type Placement } from './layout';

const box = (name: string, pos: [number, number, number], size: [number, number, number]): OlyrGeom => ({
  name, type: 'box', size, pos, quat: [1, 0, 0, 0], rgba: [1, 1, 1, 1],
});
const ropeBuoy = (x: number, y: number): OlyrGeom => ({
  name: `buoy_${x}_${y}`, type: 'cylinder', size: [0.04, 0.36], pos: [x, y, 1.4], quat: [0.7071068, 0.7071068, 0, 0], rgba: [1, 0, 0, 1],
});
const byName = (ps: Placement[], name: string) => ps.filter((p) => p.geom.name.startsWith(name));

// Swimming header geometry: one 2.5 m lane at y = 0 inside a 3-lane, 8 m wide pool.
const POOL: OlyrGeom[] = [
  { name: 'pool_floor', type: 'plane', size: [35, 12, 0.1], pos: [0, 0, 0], quat: [1, 0, 0, 0], rgba: [0.7, 0.8, 0.9, 1] },
  box('pool_deck_left', [12.35, 5.2, 0.82], [14, 1.2, 0.82]),
  box('pool_deck_right', [12.35, -5.2, 0.82], [14, 1.2, 0.82]),
  box('water_surface', [12.35, 0, 1.4], [12.65, 4, 0.008]),
  box('finish_touch_pad', [25.1, 0, 1.32], [0.025, 1.12, 0.36]),
  ropeBuoy(3, 1.25),
  ropeBuoy(3, -1.25),
  ropeBuoy(3, 3.75),
];

describe('laneOffsets', () => {
  it('centres lanes on the recorded lane, lane 0 at +y', () => {
    expect(laneOffsets(1, 2.5)).toEqual([0]);
    expect(laneOffsets(6, 2.5)).toEqual([5, 2.5, 0, -2.5, -5, -7.5]);
  });
});

describe('planFieldLayout', () => {
  it('draws everything once as recorded for a single entrant', () => {
    const plan = planFieldLayout(POOL, 2.5, 1);
    expect(plan.every((p) => p.kind === 'once')).toBe(true);
    expect(plan).toHaveLength(POOL.length);
  });

  it('moves geometry outside the lane band with the outermost lane instead of copying it into every lane', () => {
    const plan = planFieldLayout(POOL, 2.5, 6);
    expect(byName(plan, 'pool_deck_left')).toEqual([expect.objectContaining({ kind: 'shift', dy: 5 })]);
    expect(byName(plan, 'pool_deck_right')).toEqual([expect.objectContaining({ kind: 'shift', dy: -7.5 })]);
  });

  it('stretches geometry that spans the lane band so it covers every lane', () => {
    const [water] = byName(planFieldLayout(POOL, 2.5, 6), 'water_surface');
    expect(water.kind).toBe('stretch');
    if (water.kind !== 'stretch') return;
    const map = (y: number) => water.scaleY * y + water.dy;
    expect(map(-4)).toBeCloseTo(-11.5);
    expect(map(4)).toBeCloseTo(9);
  });

  it('copies lane geometry into each lane', () => {
    const [pad] = byName(planFieldLayout(POOL, 2.5, 6), 'finish_touch_pad');
    expect(pad).toEqual(expect.objectContaining({ kind: 'lanes', offsets: [5, 2.5, 0, -2.5, -5, -7.5] }));
  });

  it('places one rope on each lane boundary, without coincident duplicates', () => {
    const plan = planFieldLayout(POOL, 2.5, 6);
    const ys = byName(plan, 'buoy_3_').flatMap((p) => {
      if (p.kind === 'lanes') return p.offsets.map((o) => p.geom.pos[1] + o);
      if (p.kind === 'shift') return [p.geom.pos[1] + p.dy];
      return [p.geom.pos[1]];
    });
    // 7 boundaries for 6 lanes plus the decorative outer rope that moved with lane 0
    expect(ys.sort((a, b) => a - b)).toEqual([-8.75, -6.25, -3.75, -1.25, 1.25, 3.75, 6.25, 8.75]);
  });

  it('drops lane copies that would overlap a copy already placed (pennants on a wire)', () => {
    // pennants every 0.29 m across the pool; lane copies are 2.5 m apart, so a copy lands part-way onto a neighbour
    const pennants = Array.from({ length: 9 }, (_, k) => ({
      name: `flag_pennant_${k}`, type: 'box' as const, size: [0.006, 0.16, 0.16], pos: [5, -1.16 + 0.29 * k, 2.4] as [number, number, number],
      quat: [1, 0, 0, 0] as [number, number, number, number], rgba: [k % 2, 0.8, 0.1, 1] as [number, number, number, number],
    }));
    const ys = planFieldLayout(pennants, 2.5, 3).flatMap((p) => (p.kind === 'lanes' ? p.offsets.map((o) => p.geom.pos[1] + o) : []));
    ys.sort((a, b) => a - b);
    for (let i = 1; i < ys.length; i++) expect(ys[i] - ys[i - 1]).toBeGreaterThan(0.29 * 0.9);
    expect(ys.length).toBeGreaterThanOrEqual(23);
  });

  it('keeps touching geoms (buoys end to end along a rope)', () => {
    const buoys = [0, 0.72, 1.44].map((x) => ropeBuoy(x, 1.25));
    const plan = planFieldLayout(buoys, 2.5, 2);
    expect(plan.flatMap((p) => (p.kind === 'lanes' ? p.offsets : []))).toHaveLength(6);
  });

  it('keeps planes once', () => {
    expect(byName(planFieldLayout(POOL, 2.5, 6), 'pool_floor')).toEqual([expect.objectContaining({ kind: 'once' })]);
  });
});
