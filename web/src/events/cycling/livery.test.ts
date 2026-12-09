import { describe, expect, it } from 'vitest';
import type { TeamStyle } from '../../core/types';
import { deltaE, distinctLiveries } from './livery';

const team = (id: string, primary: string, secondary: string): TeamStyle => ({ id, name: id, primary, secondary, logo: null });

describe('bike liveries', () => {
  it('measures colour difference in CIELAB', () => {
    expect(deltaE('#4285f4', '#4285f4')).toBeCloseTo(0, 6);
    expect(deltaE('#000000', '#ffffff')).toBeCloseTo(100, 0);
    expect(deltaE('#4488ff', '#4285f4')).toBeLessThan(15);
  });

  it('keeps distinct teams and repeats a team for its second rider', () => {
    const a = team('a', '#cc3333', '#222222');
    const b = team('b', '#0d0d0d', '#ffffff');
    const out = distinctLiveries([a, b, a]);
    expect(out[0]).toBe(a);
    expect(out[1]).toBe(b);
    expect(out[2]).toBe(a);
  });

  it('moves a later team off an earlier primary', () => {
    const blue = team('blue', '#4488ff', '#112244');
    const gemini = team('gemini', '#8e75b2', '#4285f4');
    const twin = team('twin', '#4589fe', '#ffffff');
    const [first, second, third] = distinctLiveries([blue, gemini, twin]);
    expect(first).toBe(blue);
    // gemini's blue secondary collides with the first team's primary: it falls back to a dark purple
    expect(second.primary).toBe('#8e75b2');
    expect(deltaE(second.secondary, blue.primary)).toBeGreaterThan(15);
    // a near-identical primary rides its secondary
    expect(third.primary).toBe('#ffffff');
    expect(third.id).not.toBe('twin');
  });
});
