import { describe, expect, it } from 'vitest';
import { getEventScene, hasEventScene, listEventScenes } from './registry';

describe('event registry', () => {
  it('falls back to the generic scene for unknown ids', async () => {
    expect(hasEventScene('generic')).toBe(true);
    expect(listEventScenes()).not.toContain('generic');
    const scene = await getEventScene('definitely_not_an_event');
    expect(scene.id).toBe('definitely_not_an_event');
    expect(scene.maxLanes).toBeGreaterThanOrEqual(1);
    const m0 = scene.laneTransform(0, 3);
    const m2 = scene.laneTransform(2, 3);
    const y0 = m0.elements[13];
    const y2 = m2.elements[13];
    expect(Math.abs(y0 - y2)).toBeGreaterThan(2);
    expect(scene.laneTransform(0, 1).elements[13]).toBe(0);
    expect(scene.laneTransform(1, 3).elements[13]).toBe(0); // middle lane keeps the recorded position
    const sprint = await getEventScene('sprint_100m');
    expect(sprint.laneTransform(0, 2).elements[13]).toBe(0);
    expect(sprint.laneTransform(1, 2).elements[13]).toBeCloseTo(-1.22, 12);
  });
});
