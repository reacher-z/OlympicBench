import { Color } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { laneColors } from './scene';

const lightness = (hex: string) => {
  const hsl = { h: 0, s: 0, l: 0 };
  new Color(hex).getHSL(hsl);
  return hsl.l;
};

describe('laneColors', () => {
  it('lifts near-black team colours so trails and rings read on night turf', () => {
    const [c] = laneColors(['#0d0d0d']);
    expect(lightness(c)).toBeGreaterThanOrEqual(0.5);
  });

  it('separates lanes that share a team colour', () => {
    const cols = laneColors(['#2f6bff', '#2f6bff', '#2f6bff']);
    expect(new Set(cols).size).toBe(3);
  });

  it('keeps one colour per lane in order', () => {
    const cols = laneColors(['#e0402a', '#2f6bff', '#18a058']);
    expect(cols).toHaveLength(3);
    for (const c of cols) expect(c).toMatch(/^#[0-9a-f]{6}$/);
  });
});
