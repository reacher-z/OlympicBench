import { describe, expect, it } from 'vitest';
import { BroadcastClock } from './clock';

describe('BroadcastClock', () => {
  it('advances by speed while playing and clamps to its span', () => {
    const c = new BroadcastClock({ start: -0.5, duration: 2 });
    expect(c.T).toBe(-0.5);
    expect(c.playing).toBe(false);
    expect(c.tick(1)).toBe(-0.5);
    c.playing = true;
    c.speed = 0.25;
    expect(c.tick(1)).toBeCloseTo(-0.25, 12);
    c.speed = 1;
    c.tick(10);
    expect(c.T).toBe(2);
    expect(c.playing).toBe(false);
    c.seek(-9);
    expect(c.T).toBe(-0.5);
    c.seek(1.25);
    expect(c.T).toBe(1.25);
  });

  it('loops when asked', () => {
    const c = new BroadcastClock({ start: 0, duration: 1, loop: true });
    c.playing = true;
    c.tick(1.25);
    expect(c.T).toBeCloseTo(0.25, 12);
    expect(c.playing).toBe(true);
  });
});
