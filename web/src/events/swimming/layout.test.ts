import { describe, expect, it } from 'vitest';
import type { OlyrGeom } from '../../core/types';
import { POOL_LANES, entrantSlot, firstSlot, poolLayout, ropeYs, slotLabel, slotY } from './layout';

const g = (name: string, pos: [number, number, number], size: [number, number, number]): OlyrGeom =>
  ({ name, type: 'box', pos, size, quat: [1, 0, 0, 0], rgba: [1, 0.2, 0.2, 1] }) as OlyrGeom;

// the static geoms and physics block of a recorded 25 m swimming replay
const header = {
  physics: { water_z: 1.4, pool_length: 25, lane_width: 2.5, start_wall_x: -0.3 },
  static_geoms: [
    g('water_surface', [12.5, 0, 1.4], [12.8, 1.5, 0.001]),
    g('lane_rope_cable_0', [12.5, 1.25, 1.4], [12.8, 0.01, 0.01]),
    g('finish_wall', [25.33, 0, 0.82], [0.2, 1.5, 0.82]),
    g('finish_touch_pad', [25.105, 0, 1.32], [0.025, 1.12, 0.36]),
    g('start_block', [-0.6, 0, 1.8], [0.28, 0.28, 0.16]),
    g('flag_wire_20', [20, 0, 3.45], [0.005, 1.5, 0.005]),
    g('flag_wire_5', [5, 0, 3.45], [0.005, 1.5, 0.005]),
    g('deck_mark_15_l', [15, 1.7, 1.64], [0.05, 0.2, 0.001]),
    g('deck_mark_5_l', [5, 1.7, 1.64], [0.05, 0.2, 0.001]),
    g('deck_mark_5_r', [5, -1.7, 1.64], [0.05, 0.2, 0.001]),
  ],
};

describe('pool layout', () => {
  it('matches the replay physics and static geoms', () => {
    const L = poolLayout(header);
    expect(L.waterZ).toBe(1.4);
    expect(L.floorZ).toBe(0);
    expect(L.length).toBe(25);
    expect(L.laneWidth).toBe(2.5);
    expect(L.startX).toBe(-0.3);
    expect(L.padX).toBeCloseTo(25.08, 9);
    expect(L.endX).toBeCloseTo(25.13, 9);
    expect(L.deckZ).toBeCloseTo(1.64, 9);
    expect(L.pad).toEqual({ z: 1.32, hz: 0.36, hy: 1.12, hx: 0.025 });
    expect(L.block).toEqual({ x: -0.6, z: 1.8, hx: 0.28, hy: 0.28, hz: 0.16 });
    expect(L.wallMargin).toBeCloseTo(0.25, 9);
    expect(L.halfWidth).toBeCloseTo((POOL_LANES * 2.5) / 2 + 0.25, 9);
    expect(L.flagX).toEqual([5, 20]);
    expect(L.flagWireZ).toBe(3.45);
    expect(L.deckMarks.map((m) => m.x)).toEqual([5, 15]);
    // the touch pad face sits in front of the finish wall, inside the pool
    expect(L.padX).toBeLessThan(L.endX);
    expect(L.pad.z - L.pad.hz).toBeLessThan(L.waterZ);
    expect(L.pad.z + L.pad.hz).toBeGreaterThan(L.waterZ);
  });

  it('falls back to the benchmark pool without a header', () => {
    const L = poolLayout();
    expect(L.waterZ).toBe(1.4);
    expect(L.padX).toBe(25.08);
    expect(L.flagX).toEqual([5, 20]);
    expect(L.deckMarks).toHaveLength(4);
  });
});

describe('pool lanes', () => {
  it('puts entrants in the centre lanes', () => {
    expect(firstSlot(1)).toBe(3);
    expect(firstSlot(6)).toBe(1);
    expect(firstSlot(8)).toBe(0);
    expect(firstSlot(12)).toBe(0);
    expect([0, 1, 2, 3, 4, 5].map((i) => entrantSlot(i, 6))).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it('spaces lanes symmetrically about the pool axis', () => {
    expect(slotY(0, 2.5)).toBeCloseTo(8.75, 12);
    expect(slotY(7, 2.5)).toBeCloseTo(-8.75, 12);
    for (let s = 0; s < POOL_LANES; s++) expect(slotY(s, 2.5) + slotY(POOL_LANES - 1 - s, 2.5)).toBeCloseTo(0, 12);
  });

  it('runs a rope between every pair of lanes and along both walls', () => {
    const ys = ropeYs(2.5);
    expect(ys).toHaveLength(POOL_LANES + 1);
    expect(ys[0]).toBe(10);
    expect(ys[POOL_LANES]).toBe(-10);
    for (let s = 0; s < POOL_LANES; s++) {
      const y = slotY(s, 2.5);
      expect(ys[s]).toBeGreaterThan(y);
      expect(ys[s + 1]).toBeLessThan(y);
      expect(ys[s] - y).toBeCloseTo(1.25, 12);
    }
  });

  it('numbers each block with the lane on the bib of the entrant who starts from it', () => {
    for (const n of [1, 2, 4, 6, 7, 8]) {
      for (let i = 0; i < n; i++) expect(slotLabel(entrantSlot(i, n), n)).toBe(i + 1);
    }
    // six finalists: lanes 1-6 in the centre, 0 and 7 empty outside them
    expect(Array.from({ length: POOL_LANES }, (_, s) => slotLabel(s, 6))).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    expect(Array.from({ length: POOL_LANES }, (_, s) => slotLabel(s, 8))).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(slotLabel(0, 2)).toBeNull();
  });
});
