import { describe, expect, it } from 'vitest';
import { ovalDistance, ovalForStraight, ovalPerimeter, ovalPoint, sweepOval } from './oval';

describe('stadium oval', () => {
  const o = ovalForStraight(4.27, 12.5);

  it('puts the home-straight kerb at the given y with the field outward (-y)', () => {
    expect(ovalDistance(o, 12.5, 4.27)).toBeCloseTo(0, 9);
    expect(ovalDistance(o, 0, -5.49)).toBeCloseTo(9.76, 9);
    expect(ovalDistance(o, 12.5, 30)).toBeLessThan(0);
  });

  it('samples points at the requested offset all the way round', () => {
    const per = ovalPerimeter(o);
    expect(per).toBeCloseTo(4 * 42.195 + 2 * Math.PI * 36.5, 6);
    for (let i = 0; i < 40; i++) {
      const s = (i / 40) * per;
      for (const d of [0, 5, 26]) {
        const p = ovalPoint(o, s, d);
        expect(ovalDistance(o, p.x, p.y)).toBeCloseTo(d, 6);
        // outward normal points away from the infield
        expect(ovalDistance(o, p.x + p.nx * 0.1, p.y + p.ny * 0.1)).toBeCloseTo(d + 0.1, 6);
      }
    }
  });

  it('sweeps a vertical profile with field-facing normals', () => {
    const g = sweepOval(o, [
      [20, 0],
      [20, 2],
    ], { straightSteps: 2, arcSteps: 8 });
    const n = g.getAttribute('normal');
    const p = g.getAttribute('position');
    // first vertex sits on the home straight: field side is +y
    expect(p.getY(0)).toBeCloseTo(4.27 - 20, 6);
    expect(n.getY(0)).toBeGreaterThan(0.99);
    expect(g.getAttribute('uv1').count).toBe(p.count);
  });
});
