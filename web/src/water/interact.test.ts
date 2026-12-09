import { describe, expect, it } from 'vitest';
import { G1_PROBES, classifyCrossing, rng } from './interact';
import { waterTier } from './types';

describe('surface crossings', () => {
  it('classifies moves against the water level', () => {
    expect(classifyCrossing(1.5, 1.3, 1.4)).toBe('entry');
    expect(classifyCrossing(1.3, 1.5, 1.4)).toBe('exit');
    expect(classifyCrossing(1.2, 1.3, 1.4)).toBe('under');
    expect(classifyCrossing(1.5, 1.6, 1.4)).toBe('air');
    // touching the surface from above counts as entering it
    expect(classifyCrossing(1.41, 1.4, 1.4)).toBe('entry');
  });
});

describe('interaction rng', () => {
  it('is deterministic per seed tuple and uniform in [0, 1)', () => {
    const a = rng(3, 7, 120);
    const b = rng(3, 7, 120);
    const c = rng(3, 7, 121);
    const xs = Array.from({ length: 2000 }, () => a());
    expect(xs.slice(0, 10)).toEqual(Array.from({ length: 10 }, () => b()));
    expect(c()).not.toBe(xs[0]);
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...xs)).toBeLessThan(1);
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    expect(mean).toBeGreaterThan(0.45);
    expect(mean).toBeLessThan(0.55);
  });
});

describe('G1 probes', () => {
  it('cover both hands, both feet and the head', () => {
    const kinds = G1_PROBES.map((p) => p.kind);
    expect(kinds.filter((k) => k === 'hand').length).toBeGreaterThanOrEqual(2);
    expect(kinds.filter((k) => k === 'foot')).toHaveLength(2);
    expect(kinds).toContain('head');
    for (const p of G1_PROBES) expect(p.radius).toBeGreaterThan(0);
  });
});

describe('water tiers', () => {
  it('scale the budget down with the tier', () => {
    const order = ['ultra', 'high', 'medium', 'low'] as const;
    const t = order.map((k) => waterTier(k));
    for (let i = 1; i < t.length; i++) {
      expect(t[i].reflection).toBeLessThanOrEqual(t[i - 1].reflection);
      expect(t[i].particles).toBeLessThanOrEqual(t[i - 1].particles);
      expect(t[i].cell).toBeGreaterThanOrEqual(t[i - 1].cell);
    }
    expect(waterTier('low').reflection).toBe(0);
  });
});
