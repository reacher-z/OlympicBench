import { describe, expect, it } from 'vitest';
import { applause, crowdLoop, pinkNoise, rng, stadiumImpulse } from './dsp';
import { SOUND_NAMES } from './synth';
import {
  excitementAt,
  findLanding,
  finishReaction,
  gunReaction,
  landingReaction,
  markReaction,
  startReaction,
  starterReaction,
} from './triggers';

const sounds = (r: { cues: { sound: string }[] }) => r.cues.map((c) => c.sound);

describe('sound triggers', () => {
  it('sounds the signal of each start', () => {
    expect(sounds(starterReaction('go', 'gun'))).toEqual(['gun']);
    expect(sounds(starterReaction('go', 'horn'))).toEqual(['horn']);
    expect(sounds(starterReaction('go', 'beep'))).toEqual(['beepGo']);
    expect(sounds(starterReaction('count', 'beep'))).toEqual(['beep']);
    expect(sounds(starterReaction('whistle', 'horn'))).toEqual(['whistle']);
    expect(sounds(starterReaction('go', 'flag'))).toEqual([]);
  });

  it('hushes the crowd on the commands', () => {
    expect(starterReaction('marks', 'gun').excitement).toBeLessThan(0.2);
    expect(starterReaction('set', 'gun').excitement).toBeLessThan(starterReaction('marks', 'gun').excitement!);
  });

  it('fires the timeline gun only without a start official', () => {
    expect(sounds(gunReaction(false))).toEqual(['gun']);
    expect(sounds(gunReaction(true))).toEqual([]);
  });

  it('roars on the start of a race, splashes in the pool', () => {
    expect(sounds(startReaction('sprint_100m'))).toContain('roar');
    expect(sounds(startReaction('swimming'))).toEqual(['splash', 'roar']);
    expect(sounds(startReaction('long_jump'))).toEqual([]);
  });

  it('maps marks and landings to field sounds', () => {
    expect(sounds(markReaction('javelin_throw', 'release'))).toContain('whoosh');
    expect(sounds(markReaction('long_jump', 'foul'))).toEqual(['groan']);
    expect(sounds(landingReaction('long_jump'))[0]).toBe('sand');
    expect(sounds(landingReaction('high_jump'))[0]).toBe('thud');
    expect(sounds(landingReaction('sprint_100m'))).toEqual([]);
  });

  it('roars and applauds the winner only', () => {
    expect(sounds(finishReaction('sprint_100m', 0))).toEqual(['roar', 'applause']);
    expect(sounds(finishReaction('sprint_100m', 2))).toEqual([]);
    expect(sounds(finishReaction('swimming', 0))[0]).toBe('splash');
  });

  it('only names sounds the synth can make', () => {
    const all = [
      starterReaction('go', 'gun'),
      starterReaction('go', 'horn'),
      starterReaction('go', 'beep'),
      starterReaction('count', 'beep'),
      starterReaction('whistle', 'horn'),
      startReaction('swimming'),
      startReaction('sprint_100m'),
      markReaction('javelin_throw', 'release'),
      markReaction('long_jump', 'foul'),
      markReaction('high_jump', 'clearance'),
      landingReaction('long_jump'),
      landingReaction('high_jump'),
      finishReaction('swimming', 0),
    ].flatMap(sounds);
    for (const s of all) expect(SOUND_NAMES).toContain(s);
  });

  it('holds then relaxes the crowd', () => {
    expect(excitementAt(1, 0, 1, 2, 0.3)).toBe(1);
    const later = excitementAt(6, 0, 1, 2, 0.3);
    expect(later).toBeLessThan(1);
    expect(later).toBeGreaterThan(0.3);
    expect(excitementAt(60, 0, 1, 2, 0.3)).toBeCloseTo(0.3, 3);
  });
});

describe('landing detection', () => {
  it('finds the impact after a jump flight', () => {
    // ballistic pelvis from 1.0 m at 3 m/s up, landing in the pit at 0.45 m and staying there
    const T0 = 2;
    const z = (T: number) => {
      const t = T - T0;
      if (t < 0) return 1;
      const h = 1 + 3 * t - 4.905 * t * t;
      return Math.max(0.45, h);
    };
    const land = findLanding(z, T0);
    expect(land).not.toBeNull();
    // analytic: 1 + 3t - 4.905t^2 = 0.45 -> t ~ 0.758
    expect(land! - T0).toBeGreaterThan(0.74);
    expect(land! - T0).toBeLessThan(0.79);
  });

  it('returns null without a fall', () => {
    expect(findLanding(() => 0.9, 0)).toBeNull();
  });
});

describe('synthesized buffers', () => {
  const sr = 8000;
  const finite = (x: Float32Array) => x.every((v) => Number.isFinite(v));
  const peak = (x: Float32Array) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

  it('is deterministic per seed', () => {
    const a = rng(9);
    const b = rng(9);
    for (let i = 0; i < 5; i++) expect(a()).toBe(b());
    expect(pinkNoise(256, 4)).toEqual(pinkNoise(256, 4));
  });

  it('builds a decaying stereo stadium impulse', () => {
    const [l, r] = stadiumImpulse(sr, 2.5);
    expect(l.length).toBe(2.5 * sr);
    expect(finite(l) && finite(r)).toBe(true);
    expect(peak(l)).toBeCloseTo(0.9, 5);
    const energy = (x: Float32Array, a: number, b: number) => x.slice(a * sr, b * sr).reduce((s, v) => s + v * v, 0);
    expect(energy(l, 0, 0.5)).toBeGreaterThan(10 * energy(l, 2, 2.5));
    expect(l).not.toEqual(r);
  });

  it('builds a seamless crowd loop and applause', () => {
    const [l] = crowdLoop(sr, 2);
    expect(finite(l)).toBe(true);
    expect(peak(l)).toBeGreaterThan(0.5);
    // loop seam: the jump from the last sample to the first is like any other step
    const steps = l.slice(1).map((v, i) => Math.abs(v - l[i]));
    const mean = steps.reduce((a, b) => a + b, 0) / steps.length;
    expect(Math.abs(l[0] - l[l.length - 1])).toBeLessThan(mean * 8);
    const [cl] = applause(sr, 2, 600);
    expect(finite(cl)).toBe(true);
    expect(peak(cl)).toBeCloseTo(0.8, 5);
  });
});
