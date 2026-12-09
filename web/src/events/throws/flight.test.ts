import { describe, expect, it } from 'vitest';
import type { Replay } from '../../core/types';
import { fallsInCircle, loadReplay, spunInFlight } from '../../../test/helpers/replays';
import { THROWS } from './config';
import { FIELD_SPAN, analyzeFlight, arcSpan, clipToStrip, fitBallistic, laneSpacing, lineHalfWidth, pointSegmentDistance, segmentsIntersect, trackHitsPanel } from './flight';

const deg = (d: number) => (d * Math.PI) / 180;

describe('laneSpacing', () => {
  const rule = { min: 5.5, max: 14, margin: 1.2 };
  it('widens the pitch for the widest recorded flight and rounds to 0.25 m', () => {
    expect(laneSpacing([1.0, 4.03, 2.2], rule)).toBe(10.5);
  });
  it('clamps to the min and max pitch', () => {
    expect(laneSpacing([0.2], rule)).toBe(5.5);
    expect(laneSpacing([30], rule)).toBe(14);
  });
  it('caps the pitch so all lanes span at most FIELD_SPAN', () => {
    // 8 lanes of discus: 60 m / 8 = 7.5 m even when the flights would want 14 m
    expect(laneSpacing([9, 3, 2, 1, 1, 1, 1, 1], rule)).toBe(7.5);
    expect(laneSpacing([9, 3, 2, 1, 1, 1, 1, 1], rule) * 8).toBeLessThanOrEqual(FIELD_SPAN);
    // never below the minimum pitch (room for a cage), even with many lanes
    expect(laneSpacing(new Array(20).fill(9), rule)).toBe(5.5);
  });
  it('ignores non-finite widths', () => {
    expect(laneSpacing([Number.NaN, Infinity, 1.5], rule)).toBe(5.5);
  });
});

describe('clipToStrip', () => {
  it('keeps a segment that lies inside the strip', () => {
    expect(clipToStrip([0, 0], [10, 1], 2)).toEqual([
      [0, 0],
      [10, 1],
    ]);
  });
  it('cuts a sector line where it leaves the lane strip', () => {
    const r = clipToStrip([0, 0], [10, 5], 2)!;
    expect(r[1][0]).toBeCloseTo(4, 9);
    expect(r[1][1]).toBeCloseTo(2, 9);
  });
  it('drops a segment entirely outside the strip', () => {
    expect(clipToStrip([0, 3], [10, 3], 2)).toBeNull();
  });
});

describe('arc and line spans inside a lane', () => {
  it('uses the full sector while the arc fits in the strip', () => {
    expect(arcSpan(5, deg(17.46), 5)).toBeCloseTo(deg(17.46), 12);
  });
  it('limits far arcs to the strip half width', () => {
    const phi = arcSpan(40, deg(17.46), 5);
    expect(40 * Math.sin(phi)).toBeCloseTo(5, 9);
  });
  it('straight javelin lines follow the sector then the strip', () => {
    expect(lineHalfWidth(10, deg(14.48), 10)).toBeCloseTo(10 * Math.tan(deg(14.48)), 12);
    expect(lineHalfWidth(80, deg(14.48), 4)).toBe(4);
  });
});

describe('cage panel vs recorded tracks', () => {
  it('detects crossings and near misses', () => {
    expect(segmentsIntersect([0, -1], [0, 1], [-1, 0], [1, 0])).toBe(true);
    expect(segmentsIntersect([0, -1], [0, 1], [0.5, 0.5], [1, 0.5])).toBe(false);
    expect(pointSegmentDistance([0, 1], [-1, 0], [1, 0])).toBeCloseTo(1, 12);
    expect(pointSegmentDistance([3, 0], [-1, 0], [1, 0])).toBeCloseTo(2, 12);
  });
  it('flags a panel the recorded implement passes through below the top rope', () => {
    const a: [number, number] = [-1.6, 1];
    const b: [number, number] = [-1.6, -1];
    // straight line from inside the cage to x = -3 at hip height
    const through = new Float32Array([0, 0, 1, -1, 0, 1, -2, 0, 1, -3, 0, 1]);
    expect(trackHitsPanel(through, a, b, 2.6, 0.08)).toBe(true);
    // same path but above the cage
    const over = new Float32Array([0, 0, 3, -1, 0, 3, -2, 0, 3, -3, 0, 3]);
    expect(trackHitsPanel(over, a, b, 2.6, 0.08)).toBe(false);
    // passes 5 cm from the net: within clearance
    const close = new Float32Array([-1.55, 0.5, 1, -1.55, -0.5, 1]);
    expect(trackHitsPanel(close, a, b, 2.6, 0.08)).toBe(true);
    expect(trackHitsPanel(close, a, b, 2.6, 0.03)).toBe(false);
  });
});

describe('first ground contact', () => {
  const flightOf = (event: keyof typeof THROWS, r: Replay) => analyzeFlight(r, THROWS[event].implement);
  it('ends the trail at the landing mark of a clean throw', async () => {
    for (const file of ['discus_throw/reference__s0.olyr', 'discus_throw/reference_oracle__s101.olyr']) {
      const f = flightOf('discus_throw', await loadReplay(file));
      expect(f.arc, file).toBe(true);
      expect(f.trailEnd).toBeLessThanOrEqual(f.landing!.t + 1e-9);
      expect(f.trailEnd).toBeGreaterThan(f.landing!.t - 0.1);
    }
  });
  it('draws no arc for a shot dropped in the circle (fall foul)', async () => {
    const r = await loadReplay('shot_put/reference_oracle__s303.olyr');
    const release = r.header.marks.find((m) => m.kind === 'release')!;
    const clean = flightOf('shot_put', r);
    expect(clean.valid && clean.arc).toBe(true);
    const f = flightOf('shot_put', fallsInCircle(r, 'shot_ball', release.t + 0.02));
    expect(f.release).not.toBeNull();
    expect(f.valid).toBe(false);
    expect(f.arc).toBe(false);
    expect(f.trailEnd).toBeLessThan(release.t + 0.7);
  });
  it('stops a javelin trail at the tip touching down', async () => {
    for (const file of ['javelin_throw/reference__s0.olyr', 'javelin_throw/reference_oracle__s303.olyr']) {
      const f = flightOf('javelin_throw', await loadReplay(file));
      expect(f.arc, file).toBe(true);
      expect(f.trailEnd).toBeCloseTo(f.landing!.t, 6);
    }
  });
});

describe('fitBallistic', () => {
  it('leaves an exact parabola unchanged and keeps both ends', () => {
    const n = 30;
    const p = new Float32Array(n * 3);
    for (let k = 0; k < n; k++) {
      const t = k * 0.02;
      p[k * 3] = 1 + 9 * t;
      p[k * 3 + 1] = 0.2 - 0.5 * t;
      p[k * 3 + 2] = 1.8 + 7 * t - 4.905 * t * t;
    }
    const q = p.slice();
    fitBallistic(q, 3, 25);
    for (let i = 0; i < q.length; i++) expect(q[i]).toBeCloseTo(p[i], 4);
  });
  it('takes the wobble out of a tumbling javelin and keeps the release and contact points', async () => {
    // the javelin spins flat about a centre of mass 0.4 m ahead of its body origin
    const r = spunInFlight(await loadReplay('javelin_throw/reference_oracle__s303.olyr'), 'javelin', 0.4, 2.5);
    const raw = analyzeFlight(r, { ...THROWS.javelin_throw.implement, ballistic: false });
    const fit = analyzeFlight(r, THROWS.javelin_throw.implement);
    const kr = Math.round((fit.release!.t - fit.t0) / fit.dt);
    const kc = Math.round((fit.trailEnd - fit.t0) / fit.dt);
    for (const k of [kr, kc]) for (let c = 0; c < 3; c++) expect(fit.path[k * 3 + c]).toBeCloseTo(raw.path[k * 3 + c], 5);
    // lateral wobble: largest second difference of y over 0.1 s steps
    const step = Math.max(1, Math.round(0.1 / fit.dt));
    const wob = (P: Float32Array) => {
      let m = 0;
      for (let k = kr + step; k + step <= kc; k++) m = Math.max(m, Math.abs(P[(k - step) * 3 + 1] - 2 * P[k * 3 + 1] + P[(k + step) * 3 + 1]));
      return m;
    };
    expect(wob(raw.path)).toBeGreaterThan(0.03);
    expect(wob(fit.path)).toBeLessThan(0.01);
  });
});
