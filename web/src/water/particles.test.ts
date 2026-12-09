import { describe, expect, it } from 'vitest';
import { MAX_DROP_LIFE, MAX_SPRAY_HSPEED, MAX_SPRAY_UP, type ParticleBounds, SplashParticles } from './particles';

const LEVEL = 1.4;
const BOUNDS: ParticleBounds = { minX: -0.25, minY: -10.25, maxX: 25.25, maxY: 10.25, maxZ: LEVEL + 0.9 };

function fresh(): SplashParticles {
  return new SplashParticles({ droplets: 64, mist: 8, bubbles: 8 });
}

describe('splash spray limits', () => {
  it('clamps the launch speed and lifetime of a violent splash', () => {
    const fx = fresh();
    fx.droplets.spawn(12, 0, LEVEL + 0.01, 30, -40, 12, 5, 0.005);
    const d = fx.droplets;
    expect(Math.hypot(d.vel[0], d.vel[1])).toBeCloseTo(MAX_SPRAY_HSPEED, 5);
    expect(d.vel[2]).toBeCloseTo(MAX_SPRAY_UP, 5);
    expect(d.life[0]).toBeCloseTo(MAX_DROP_LIFE, 5);
    fx.dispose();
  });

  it('leaves bubbles unclamped', () => {
    const fx = fresh();
    fx.bubbles.spawn(12, 0, LEVEL - 0.1, 3, 3, -0.1, 3, 0.01);
    expect(fx.bubbles.vel[0]).toBe(3);
    expect(fx.bubbles.life[0]).toBe(3);
    fx.dispose();
  });

  it('never carries a droplet above the pool ceiling or past its edge', () => {
    const fx = fresh();
    // a fan of the strongest throws from a wall touch at the finish end
    for (let i = 0; i < 64; i++) {
      const a = (i / 64) * Math.PI * 2;
      fx.droplets.spawn(25, 0, LEVEL + 0.01, Math.cos(a) * 9, Math.sin(a) * 9, 9, 3, 0.006);
    }
    let maxZ = -Infinity;
    for (let s = 0; s < 120; s++) {
      fx.step(1 / 60, LEVEL, undefined, BOUNDS);
      const d = fx.droplets;
      for (let i = 0; i < d.capacity; i++) {
        if (d.life[i] <= 0) continue;
        maxZ = Math.max(maxZ, d.pos[i * 3 + 2]);
        expect(d.pos[i * 3]).toBeLessThanOrEqual(BOUNDS.maxX);
        expect(d.pos[i * 3]).toBeGreaterThanOrEqual(BOUNDS.minX);
      }
    }
    expect(maxZ).toBeLessThanOrEqual(BOUNDS.maxZ);
    // everything is gone within the capped lifetime
    expect(fx.droplets.live).toBe(0);
    fx.dispose();
  });
});
