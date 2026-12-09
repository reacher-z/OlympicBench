import { describe, expect, it } from 'vitest';
import type { Replay } from '../core/types';
import { capsuleEnds, chainPath, isBikeBody, jointRate, measuredGearRatio } from './bike';

const RING_R = (42 * 0.0127) / (2 * Math.PI);
const COG_R = (15 * 0.0127) / (2 * Math.PI);
const RING: [number, number] = [0, 0.24];
const COG: [number, number] = [-0.36, 0.27];

describe('bike chain path', () => {
  const path = chainPath(RING, RING_R, COG, COG_R);
  const o = { x: 0, z: 0, a: 0 };

  it('has the open-belt length and closes on itself', () => {
    const d = Math.hypot(COG[0] - RING[0], COG[1] - RING[1]);
    const phi = Math.acos((RING_R - COG_R) / d);
    const L = 2 * Math.sqrt(d * d - (RING_R - COG_R) ** 2) + RING_R * (2 * Math.PI - 2 * phi) + COG_R * 2 * phi;
    expect(path.length).toBeCloseTo(L, 12);
    path.at(0, o);
    const a = { ...o };
    path.at(path.length, o);
    expect(Math.hypot(o.x - a.x, o.z - a.z)).toBeLessThan(1e-9);
  });

  it('is continuous with each point on the ring, the cog or a tangent run', () => {
    const N = 2000;
    let prev = { x: 0, z: 0 };
    for (let i = 0; i <= N; i++) {
      path.at((path.length * i) / N, o);
      if (i) expect(Math.hypot(o.x - prev.x, o.z - prev.z)).toBeLessThan((path.length / N) * 1.01);
      prev = { x: o.x, z: o.z };
      const dr = Math.abs(Math.hypot(o.x - RING[0], o.z - RING[1]) - RING_R);
      const dc = Math.abs(Math.hypot(o.x - COG[0], o.z - COG[1]) - COG_R);
      // tangent runs lie outside both circles
      expect(Math.min(dr, dc) < 1e-9 || (Math.hypot(o.x - RING[0], o.z - RING[1]) >= RING_R - 1e-9 && Math.hypot(o.x - COG[0], o.z - COG[1]) >= COG_R - 1e-9)).toBe(true);
    }
  });

  it('runs the top strand forward (+x), from cog to ring, above the bottom strand', () => {
    path.at(0.01, o);
    const top = { ...o };
    expect(Math.cos(top.a)).toBeGreaterThan(0.95);
    const d = Math.hypot(COG[0] - RING[0], COG[1] - RING[1]);
    const phi = Math.acos((RING_R - COG_R) / d);
    const straight = Math.sqrt(d * d - (RING_R - COG_R) ** 2);
    path.at(straight + RING_R * (2 * Math.PI - 2 * phi) + 0.01, o);
    expect(Math.cos(o.a)).toBeLessThan(-0.95);
    expect(top.z).toBeGreaterThan(o.z + RING_R);
  });
});

describe('bike helpers', () => {
  it('recognises the bike bodies', () => {
    expect(isBikeBody('rear_wheel')).toBe(true);
    expect(isBikeBody('pelvis')).toBe(false);
  });

  it('finds capsule end points along the rotated local z axis', () => {
    // 90 deg about y: local z -> world x
    const s = Math.SQRT1_2;
    const { a, b, r } = capsuleEnds({ pos: [0.1, 0, 0.5], quat: [s, 0, s, 0], size: [0.02, 0.2, 0] });
    expect(r).toBe(0.02);
    expect(a.x).toBeCloseTo(-0.1, 12);
    expect(b.x).toBeCloseTo(0.3, 12);
    expect(a.z).toBeCloseTo(0.5, 12);
  });

  it('measures joint rates and the fixed-gear ratio from frames', () => {
    const nq = 2;
    const nFrames = 11;
    const dt = 0.1;
    const frames = new Float32Array(nq * nFrames);
    for (let i = 0; i < nFrames; i++) {
      frames[i * nq] = i * 0.5; // crank: 5 rad/s
      frames[i * nq + 1] = i * 0.5 * 2.8; // rear wheel: 14 rad/s
    }
    const replay = { frames, nq, nFrames, dt, header: { timing: { dt, n_frames: nFrames, t0: 0 } } } as unknown as Replay;
    expect(jointRate(replay, 0, 0.42)).toBeCloseTo(5, 4);
    expect(jointRate(replay, 1, 0.42)).toBeCloseTo(14, 4);
    expect(jointRate(replay, 1, 5)).toBe(0); // held last frame
    expect(measuredGearRatio(replay, 0, 1)).toBeCloseTo(2.8, 5);
  });
});
