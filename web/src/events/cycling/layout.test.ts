import { describe, expect, it } from 'vitest';
import type { OlyrGeom } from '../../core/types';
import { LANE_SLOTS, courseFromHeader, laneSlot, ovalForCourse, slotY } from './layout';

const box = (name: string, pos: [number, number, number], size: [number, number, number], rgba: [number, number, number, number] = [1, 1, 1, 1]): OlyrGeom =>
  ({ name, type: 'box', pos, quat: [1, 0, 0, 0], size, rgba }) as unknown as OlyrGeom;

/** The recorded cycling course (subset of its static_geoms). */
function header() {
  const g: OlyrGeom[] = [
    { name: 'floor', type: 'plane', pos: [0, 0, 0], quat: [1, 0, 0, 0], size: [0, 0, 0.05], rgba: [0, 0, 0, 1] } as unknown as OlyrGeom,
    box('wood_deck', [34, 0, -0.005], [38, 1.5, 0.005]),
    box('lane_boundary_l', [34, 1.5, 0.001], [38, 0.035, 0.001], [0.85, 0.1, 0.1, 1]),
    box('lane_boundary_r', [34, -1.5, 0.001], [38, 0.035, 0.001], [0.85, 0.1, 0.1, 1]),
    box('stayers_l', [34, 0.75, 0.001], [38, 0.015, 0.001], [0.1, 0.2, 0.8, 0.85]),
    box('center_pursuit', [34, 0, 0.001], [38, 0.018, 0.001], [0, 0, 0, 1]),
    box('mark_0m', [0, 0, 0.0015], [0.06, 1.5, 0.0015]),
    box('mark_10m', [10, 0, 0.0015], [0.025, 1.5, 0.0015]),
    box('mark_60m', [60, 0, 0.0015], [0.06, 1.5, 0.0015], [1, 0.85, 0.1, 1]),
    box('curb_l', [34, 1.6, 0.02], [38, 0.05, 0.02]),
    box('finish_post_l', [60, 1.85, 1.45], [0.09, 0.09, 1.45], [0.1, 0.1, 0.1, 1]),
    box('finish_gantry_beam', [60, 0, 2.75], [0.12, 1.98, 0.22], [0.9, 0.7, 0.1, 1]),
    box('finish_checker_0', [60, -1.65, 2.75], [0.13, 0.15, 0.2]),
    box('finish_checker_1', [60, -1.35, 2.75], [0.13, 0.15, 0.2]),
  ];
  return { static_geoms: g, physics: { lane_half_width: 1.5, start_x: 0, finish_x: 60 } };
}

describe('cycling course from header', () => {
  it('classifies paint, marks, posts and the gantry exactly', () => {
    const c = courseFromHeader(header());
    expect(c.pitch).toBe(3);
    expect([c.startX, c.finishX]).toEqual([0, 60]);
    expect([c.deckMinX, c.deckMaxX]).toEqual([-4, 72]);
    expect(c.lines.map((l) => l.at).sort((a, b) => a - b)).toEqual([-1.5, 0, 0.75, 1.5]);
    expect(c.lines.find((l) => l.name === 'stayers_l')?.alpha).toBeCloseTo(0.85);
    expect(c.marks.map((m) => m.at)).toEqual([0, 10, 60]);
    expect(c.posts.map((p) => p.name)).toEqual(['finish_post_l']); // curbs are not posts
    expect(c.gantry).toMatchObject({ x: 60, z: 2.75, halfZ: 0.22 });
    expect(c.checker?.pitch).toBeCloseTo(0.3);
  });

  it('falls back to deck and mark extents without physics', () => {
    const h = header();
    const c = courseFromHeader({ static_geoms: h.static_geoms, physics: {} });
    expect(c.laneHalfWidth).toBe(1.5);
    expect([c.startX, c.finishX]).toEqual([0, 60]);
  });
});

describe('velodrome lanes', () => {
  it('centres any line-up on the six-lane track, slot 0 on the infield side', () => {
    expect(laneSlot(0, 1)).toBe(2);
    expect([0, 1, 2, 3].map((i) => laneSlot(i, 4))).toEqual([1, 2, 3, 4]);
    expect([0, 1, 2, 3, 4, 5].map((i) => laneSlot(i, 6))).toEqual([0, 1, 2, 3, 4, 5]);
    expect(laneSlot(9, 9)).toBe(LANE_SLOTS - 1);
    const ys = [0, 1, 2, 3, 4, 5].map((s) => slotY(s, 3));
    expect(ys).toEqual([7.5, 4.5, 1.5, -1.5, -4.5, -7.5]);
    // lanes touch: adjacent centres are one pitch apart and the set is symmetric about y = 0
    expect(ys[0] + ys[5]).toBe(0);
  });
});

describe('velodrome oval', () => {
  const c = courseFromHeader(header());
  const oval = ovalForCourse(c);

  it('keeps the recorded home straight flat and on the deck', () => {
    for (const s of [0, 10, 40, oval.straight]) {
      expect(oval.bank(s)).toBe(0);
      const p = oval.at(s, oval.p.width / 2);
      expect(p.z).toBe(0);
      expect(p.y).toBeCloseTo(0, 12); // the lane block is centred on y = 0
    }
    expect(oval.at(0, 0).x).toBe(c.deckMinX);
    expect(oval.at(oval.straight, 0).x).toBe(c.deckMaxX);
  });

  it('is continuous around the whole lap', () => {
    const N = 4000;
    const ds = oval.length / N;
    let prev = oval.at(0, oval.p.width);
    for (let i = 1; i <= N; i++) {
      const p = oval.at(i * ds, oval.p.width);
      const step = Math.hypot(p.x - prev.x, p.y - prev.y, p.z - prev.z);
      expect(step).toBeLessThan(ds * 2.2);
      prev = p;
    }
    const end = oval.at(oval.length, 0);
    const start = oval.at(0, 0);
    expect(Math.hypot(end.x - start.x, end.y - start.y)).toBeLessThan(1e-9);
  });

  it('banks the turns up to the configured angle and never below the back straight', () => {
    const mid1 = oval.straight + oval.turn / 2;
    expect(oval.bank(mid1 - oval.turn * 0.05)).toBeCloseTo(oval.p.bankTurn, 12);
    expect(oval.bank(oval.straight + oval.turn + oval.straight / 2)).toBeCloseTo(oval.p.bankBack, 12);
    expect(oval.at(mid1, oval.p.width).z).toBeGreaterThan(5);
    // the cote d'azur and apron stay flat everywhere
    expect(oval.at(mid1, -0.5).z).toBe(0);
  });
});
