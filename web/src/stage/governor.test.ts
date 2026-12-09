import { describe, expect, it } from 'vitest';
import { ResolutionGovernor, governorEnabled } from './governor';

/** Runs `n` frames of `ms` each starting at `t0`; returns the ratios it changed to and the end time. */
function run(g: ResolutionGovernor, ms: number, n: number, t0 = 0): { changes: number[]; t: number } {
  const changes: number[] = [];
  let t = t0;
  for (let i = 0; i < n; i++) {
    t += ms;
    const r = g.sample(ms, t);
    if (r !== null) changes.push(r);
  }
  return { changes, t };
}

describe('ResolutionGovernor', () => {
  it('holds the ratio while frames fit the budget', () => {
    const g = new ResolutionGovernor({ max: 2, min: 0.6 });
    expect(run(g, 16.7, 600).changes).toEqual([]);
    expect(g.ratio).toBe(2);
  });

  it('steps down under sustained load, one step per cooldown, never below min', () => {
    const g = new ResolutionGovernor({ max: 2, min: 0.6 });
    const { changes } = run(g, 20, 2000);
    expect(changes[0]).toBe(1.7);
    for (let i = 1; i < changes.length; i++) expect(changes[i]).toBeLessThan(changes[i - 1]);
    expect(g.ratio).toBeGreaterThanOrEqual(0.6);
    expect(g.ratio * 0.85).toBeLessThan(0.6);
  });

  it('ignores isolated hitches and the warm-up after a reset', () => {
    const g = new ResolutionGovernor({ max: 1.25, min: 0.6 });
    let t = 0;
    for (let i = 0; i < 600; i++) {
      const ms = i % 10 === 0 ? 120 : 16.7;
      t += ms;
      expect(g.sample(ms, t)).toBeNull();
    }
    g.reset();
    expect(run(g, 40, 37, t).changes).toEqual([]); // 1.48 s of warm-up
  });

  it('drops several levels at once when every frame is far over budget', () => {
    const g = new ResolutionGovernor({ max: 2, min: 0.65 });
    const { changes, t } = run(g, 400, 12); // 2.5 fps: decides after 1.5 s warm-up + 1 s of samples
    expect(changes).toEqual([1.228]);
    run(g, 400, 12, t);
    expect(g.ratio).toBeGreaterThanOrEqual(0.65);
    expect(g.ratio).toBeLessThan(0.8);
  });

  it('counts a long stall as a slow frame, not as nothing', () => {
    const g = new ResolutionGovernor({ max: 1.25, min: 0.6 });
    expect(run(g, 3000, 30).changes.length).toBeGreaterThan(0);
  });

  it('climbs back after a long stretch at the refresh rate', () => {
    const g = new ResolutionGovernor({ max: 1.25, min: 0.6 });
    const down = run(g, 40, 200);
    expect(g.ratio).toBeLessThan(1.25);
    const up = run(g, 16.7, 2000, down.t);
    expect(up.changes.length).toBeGreaterThan(0);
    expect(g.ratio).toBe(1.25);
  });

  it('caps the ratio below a raise that immediately ran over budget', () => {
    const g = new ResolutionGovernor({ max: 2, min: 0.6 });
    let t = 0;
    while (g.ratio === 2) t = run(g, 20, 1, t).t; // one step down to 1.7
    expect(g.ratio).toBe(1.7);
    while (g.ratio !== 2) t = run(g, 16.7, 1, t).t; // back up to 2
    expect(t).toBeLessThan(20000);
    while (g.ratio === 2) t = run(g, 20, 1, t).t; // 2 is too much: down again, ceiling learned
    expect(g.ratio).toBe(1.7);
    run(g, 16.7, 3000, t);
    expect(g.ratio).toBe(1.7);
  });
});

describe('governorEnabled', () => {
  const loc = (hash: string) => ({ hash, search: '' });
  it('is on for people and off under automation unless forced', () => {
    expect(governorEnabled(loc(''), { webdriver: false } as Navigator)).toBe(true);
    expect(governorEnabled(loc(''), { webdriver: true } as Navigator)).toBe(false);
    expect(governorEnabled(loc('#e=swimming&gov=1'), { webdriver: true } as Navigator)).toBe(true);
    expect(governorEnabled(loc('#gov=0'), { webdriver: false } as Navigator)).toBe(false);
  });
});
