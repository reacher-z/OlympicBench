import { describe, expect, it } from 'vitest';
import { makeReplay } from '../../test/helpers/synthetic';
import { sampleQpos } from './interp';

function quatAngle(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const d = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return 2 * Math.acos(Math.min(1, d));
}

describe('sampleQpos', () => {
  it('slerp shortest path', () => {
    // free joint: identity -> 90 deg about z, but the 2nd frame stored in the opposite hemisphere
    const h = Math.PI / 4;
    const replay = makeReplay([
      [0, 0, 0, 1, 0, 0, 0, 0],
      [2, 0, 0, -Math.cos(h), 0, 0, -Math.sin(h), 1],
    ]);
    const out = new Float64Array(8);
    sampleQpos(replay, 0.01, out); // halfway
    // shortest path midpoint = 45 deg about z (either sign)
    const q8 = Math.PI / 8;
    expect(quatAngle(out.subarray(3, 7), [Math.cos(q8), 0, 0, Math.sin(q8)])).toBeLessThan(1e-6);
    expect(Math.hypot(...out.subarray(3, 7))).toBeCloseTo(1, 6);
    // translation and hinge are lerped
    expect(out[0]).toBeCloseTo(1, 6);
    expect(out[7]).toBeCloseTo(0.5, 6);
  });

  it('slerps ball joints and clamps to the replay range', () => {
    const bodies = [
      {
        id: 1, name: 'ballbody', parent: 0, pos: [0, 0, 0] as [number, number, number], quat: [1, 0, 0, 0] as [number, number, number, number],
        role: 'robot' as const, geoms: [],
        joints: [{ type: 'ball' as const, qposadr: 1, axis: [0, 0, 1] as [number, number, number], pos: [0, 0, 0] as [number, number, number] }],
      },
    ];
    const s = Math.SQRT1_2;
    const replay = makeReplay(
      [
        [0, 1, 0, 0, 0],
        [10, s, s, 0, 0],
        [20, 0, 1, 0, 0],
      ],
      { bodies },
    );
    const out = new Float64Array(5);
    sampleQpos(replay, 0.01, out); // between frame 0 and 1: 45 deg about x
    const q8 = Math.PI / 8;
    expect(quatAngle(out.subarray(1, 5), [Math.cos(q8), Math.sin(q8), 0, 0])).toBeLessThan(1e-6);
    expect(out[0]).toBeCloseTo(5, 5);
    sampleQpos(replay, -3, out);
    expect(Array.from(out)).toEqual([0, 1, 0, 0, 0]);
    sampleQpos(replay, 99, out);
    expect(out[0]).toBe(20);
    expect(quatAngle(out.subarray(1, 5), [0, 1, 0, 0])).toBeLessThan(1e-6);
  });

  it('honours t0 and returns exact frames on frame times', () => {
    const replay = makeReplay([[1], [2], [4]], { bodies: [], timing: { dt: 0.5, n_frames: 3, t0: 1 } });
    const out = new Float64Array(1);
    sampleQpos(replay, 1.5, out);
    expect(out[0]).toBe(2);
    sampleQpos(replay, 1.75, out);
    expect(out[0]).toBeCloseTo(3, 6);
    sampleQpos(replay, 0, out);
    expect(out[0]).toBe(1);
  });
});
