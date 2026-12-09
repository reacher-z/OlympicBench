import { describe, expect, it } from 'vitest';
import { type Post, cagePanels, startOutside } from './field';
import { getEventScene, listEventScenes } from '../registry';

const post = (deg: number, r = 1.75): Post => {
  const a = (deg * Math.PI) / 180;
  return { x: r * Math.cos(a), y: r * Math.sin(a), r: 0.04, h: 2.8, angle: Math.atan2(Math.sin(a), Math.cos(a)), extra: false };
};

describe('startOutside', () => {
  it('moves a sector line that starts at the circle centre out to the rim', () => {
    const p = startOutside([0, 0], [20, 6], 0.87);
    expect(Math.hypot(p[0], p[1])).toBeCloseTo(0.87, 9);
    expect(p[1] / p[0]).toBeCloseTo(6 / 20, 9);
  });
  it('keeps a start point that is already outside the rim', () => {
    expect(startOutside([1.2, 0.3], [20, 6], 0.87)).toEqual([1.2, 0.3]);
  });
});

describe('cagePanels', () => {
  it('nets every gap except the widest one (the mouth toward the sector)', () => {
    // hammer cage: posts behind the circle plus two decorative ones at +-82 degrees
    const posts = [82, 118, 154, 206, 242, -82].map((d) => post(d)).sort((p, q) => ((p.angle + 2 * Math.PI) % (2 * Math.PI)) - ((q.angle + 2 * Math.PI) % (2 * Math.PI)));
    const panels = cagePanels(posts);
    expect(panels).toHaveLength(posts.length - 1);
    // no panel spans the front (+x) opening
    for (const p of panels) expect(Math.min(p.a.x, p.b.x)).toBeLessThan(0.3);
  });
  it('returns nothing for fewer than two posts', () => {
    expect(cagePanels([post(180)])).toEqual([]);
  });
});

describe('throws event registration', () => {
  it('registers the four throwing events with eight lanes', async () => {
    const ids = ['javelin_throw', 'discus_throw', 'hammer_throw', 'shot_put'];
    for (const id of ids) expect(listEventScenes()).toContain(id);
    for (const id of ids) {
      const s = await getEventScene(id);
      expect(s.id).toBe(id);
      expect(s.maxLanes).toBe(8);
      // lanes are side by side in y, symmetric about the recorded position
      const y0 = s.laneTransform(0, 3).elements[13];
      const y2 = s.laneTransform(2, 3).elements[13];
      expect(Math.abs(y0 - y2)).toBeGreaterThan(4);
      expect(y0 + y2).toBeCloseTo(0, 9);
    }
  });
});
