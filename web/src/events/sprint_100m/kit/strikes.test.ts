import { describe, expect, it } from 'vitest';
import { editFrames, loadReplay } from '../../../../test/helpers/replays';
import { detectGroundStrikes } from './strikes';

describe('ground strikes', () => {
  it('finds alternating foot strikes along a sprint, inside the lane', async () => {
    const r = await loadReplay('sprint_100m/reference__s0.olyr');
    const strikes = detectGroundStrikes(r).filter((s) => s.kind === 'foot');
    expect(strikes.length).toBeGreaterThan(30);
    for (let i = 1; i < strikes.length; i++) expect(strikes[i].t).toBeGreaterThanOrEqual(strikes[i - 1].t);
    for (const s of strikes) {
      expect(Math.abs(s.y)).toBeLessThan(0.61);
      expect(s.x).toBeGreaterThan(-0.5);
      expect(s.x).toBeLessThan(27);
    }
    const left = strikes.filter((s) => s.side === 'left').length;
    const right = strikes.length - left;
    expect(Math.abs(left - right)).toBeLessThanOrEqual(3);
    // fast strides strike harder than the first steps
    const late = strikes.filter((s) => s.x > 10);
    expect(late.reduce((m, s) => Math.max(m, s.hspeed), 0)).toBeGreaterThan(2);
  });

  it('a robot holding its pose produces no foot strikes', async () => {
    for (const path of ['sprint_100m/reference__s0.olyr', 'sprint_100m/reference_oracle__s101.olyr']) {
      const r = await loadReplay(path);
      // crouched in the set position until the gun: at most each foot settling once
      const gun = r.header.sync.t_gun!;
      const set = detectGroundStrikes(r).filter((s) => s.kind === 'foot' && s.t < gun);
      expect(set.length, path).toBeLessThanOrEqual(2);
      expect(new Set(set.map((s) => s.side)).size, path).toBe(set.length);
      // standing in the first recorded pose for the whole recording
      const first = r.frames.slice(0, r.nq);
      const still = editFrames(r, (q) => q.set(first));
      expect(detectGroundStrikes(still).filter((s) => s.kind === 'foot'), path).toEqual([]);
    }
  });
});
