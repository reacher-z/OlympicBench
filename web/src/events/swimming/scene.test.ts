import { describe, expect, it } from 'vitest';
import { getEventScene, hasEventScene } from '../registry';
import { isWaterHost } from '../../water/host';
import { slotY } from './layout';

describe('swimming scene', () => {
  it('registers as a water host with its own camera rigs', async () => {
    expect(hasEventScene('swimming')).toBe(true);
    const scene = await getEventScene('swimming');
    expect(scene.environment).toBe('aquatics');
    expect(scene.maxLanes).toBe(8);
    expect(isWaterHost(scene)).toBe(true);
    const host = scene as unknown as { ownRigs: readonly string[] };
    expect(host.ownRigs).toEqual(expect.arrayContaining(['wide', 'low_start', 'rail', 'underwater', 'photo_finish']));
  });

  it('places entrants in the centre lanes of the pool', async () => {
    const scene = await getEventScene('swimming');
    const ys = [0, 1, 2, 3, 4, 5].map((i) => scene.laneTransform(i, 6).elements[13]);
    expect(ys).toEqual([1, 2, 3, 4, 5, 6].map((s) => slotY(s, 2.5)));
    expect(scene.laneTransform(0, 1).elements[13]).toBeCloseTo(slotY(3, 2.5), 12);
  });

  it('puts the starter on the deck beside the blocks and bounds the pool', async () => {
    const scene = await getEventScene('swimming');
    const a = scene.starterAnchor?.([]);
    expect(a?.signal).toBe('horn');
    expect(a && a.pos[0]).toBeLessThan(-0.3);
    expect(a && a.pos[2]).toBeCloseTo(1.64, 6);
    expect(a?.venueGround).toBe(true);
    const b = scene.fieldBounds?.([]);
    expect(b).toBeDefined();
    if (!b) return;
    expect(b.min[0]).toBeLessThan(-0.3);
    expect(b.max[0]).toBeGreaterThan(25.08);
    expect(b.min[1]).toBeLessThan(-10);
    expect(b.max[1]).toBeGreaterThan(10);
    expect(b.min[2]).toBeLessThanOrEqual(0);
  });

  it('plans the start, the race and the finish touch', async () => {
    const scene = await getEventScene('swimming');
    const plan = scene.shots();
    expect(plan.keyMoments[0]).toMatchObject({ T: 0, kind: 'start' });
    expect(plan.preferred).toEqual(['low_start', 'rail', 'underwater', 'wide', 'photo_finish']);
    expect(plan.trackLength).toEqual([-0.3, 25.08]);
  });
});
