import { describe, expect, it } from 'vitest';
import { Oval } from './oval';
import { floorWithHoles } from '../venue/shared';

describe('stadium oval', () => {
  const o = new Oval(10, 20, 42.2, 36.5);

  it('measures a 400 m-class lane 1', () => {
    expect(o.perimeter(0)).toBeCloseTo(4 * 42.2 + 2 * Math.PI * 36.5, 6);
    expect(o.perimeter(0.3)).toBeGreaterThan(o.perimeter(0));
  });

  it('starts at the west end of the home straight and runs counter-clockwise', () => {
    const p = o.at(0);
    expect(p.x).toBeCloseTo(10 - 42.2);
    expect(p.y).toBeCloseTo(20 - 36.5);
    expect(p.segment).toBe(0);
    expect(o.at(2 * 42.2 + 1).segment).toBe(1);
    expect(o.at(2 * 42.2 + Math.PI * 36.5 + 1).segment).toBe(2);
  });

  it('is continuous across every segment joint', () => {
    const P = o.perimeter(0);
    let prev = o.at(0);
    for (let i = 1; i <= 2000; i++) {
      const p = o.at((P * i) / 2000);
      expect(Math.hypot(p.x - prev.x, p.y - prev.y)).toBeLessThan((P / 2000) * 1.01);
      prev = { ...p };
    }
  });

  it('keeps outward normals unit length and offsets along them', () => {
    for (const s of [0, 50, 120, 200, 300]) {
      const a = o.atBase(s, 0);
      const b = o.atBase(s, 5);
      expect(Math.hypot(a.nx, a.ny)).toBeCloseTo(1);
      expect(Math.hypot(b.x - a.x, b.y - a.y)).toBeCloseTo(5);
    }
  });

  it('sweeps from 0 to the full perimeter', () => {
    const ss = o.sweepParams(16, 2);
    expect(ss[0]).toBe(0);
    expect(ss[ss.length - 1]).toBeCloseTo(o.perimeter(0));
    for (let i = 1; i < ss.length; i++) expect(ss[i]).toBeGreaterThan(ss[i - 1]);
  });
});

describe('floorWithHoles', () => {
  it('covers the outer rectangle minus the holes', () => {
    const g = floorWithHoles({ x0: 0, x1: 10, y0: 0, y1: 10 }, [{ x0: 2, x1: 4, y0: 2, y1: 6 }], 0);
    const pos = g.getAttribute('position');
    let area = 0;
    for (let i = 0; i < pos.count; i += 3) {
      const ax = pos.getX(i + 1) - pos.getX(i);
      const ay = pos.getY(i + 1) - pos.getY(i);
      const bx = pos.getX(i + 2) - pos.getX(i);
      const by = pos.getY(i + 2) - pos.getY(i);
      area += Math.abs(ax * by - ay * bx) / 2;
    }
    expect(area).toBeCloseTo(100 - 8, 4);
  });
});
