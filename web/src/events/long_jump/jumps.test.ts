import { describe, expect, it } from 'vitest';
import { getEventScene, hasEventScene } from '../registry';
import { SandPit } from './sand';
import type { Stamp } from './contacts';

describe('jumps events', () => {
  it('registers long jump, high jump and pole vault with centred parallel lanes', async () => {
    for (const [id, spacing] of [
      ['long_jump', 4.0],
      ['high_jump', 4.4],
      ['pole_vault', 4.4],
    ] as const) {
      expect(hasEventScene(id)).toBe(true);
      const scene = await getEventScene(id);
      expect(scene.id).toBe(id);
      expect(scene.maxLanes).toBe(8);
      const ys = [0, 1, 2, 3].map((i) => scene.laneTransform(i, 4).elements[13]);
      expect(ys[0] - ys[1]).toBeCloseTo(spacing, 9);
      expect(ys[0] + ys[3]).toBeCloseTo(0, 9);
      expect(scene.laneTransform(0, 1).elements[13]).toBe(0);
      expect(scene.shots().preferred.length).toBeGreaterThan(0);
    }
  });
});

describe('sand pit', () => {
  const rect = { x0: 0.2, x1: 3.2, y0: -1.4, y1: 1.4 };
  const stamp = (T: number, x: number, y: number, depth = 0.03): Stamp => ({ T, x, y, r: 0.08, depth, rim: depth * 0.55 });

  it('carves a soft-walled crater with a raised ridge and keeps the untouched sand level', () => {
    const pit = new SandPit(rect, { texel: 0.01, meshStep: 0.05, seed: 3 });
    const before = { c: pit.heightAt(1.5, 0), wall: pit.heightAt(1.5 + 0.08, 0), rim: pit.heightAt(1.5 + 0.18, 0), far: pit.heightAt(2.8, 1.0) };
    pit.setStamps([stamp(0.5, 1.5, 0)]);
    pit.update(0.4);
    expect(pit.heightAt(1.5, 0)).toBeCloseTo(before.c, 9);
    pit.update(0.6);
    expect(before.c - pit.heightAt(1.5, 0)).toBeGreaterThan(0.025);
    // one radius out the wall is part-way down, not a vertical cut
    const wallDepth = before.wall - pit.heightAt(1.5 + 0.08, 0);
    expect(wallDepth).toBeGreaterThan(0.03 * 0.35);
    expect(wallDepth).toBeLessThan(0.03 * 0.85);
    expect(pit.heightAt(1.5 + 0.18, 0)).toBeGreaterThan(before.rim);
    expect(pit.heightAt(2.8, 1.0)).toBeCloseTo(before.far, 9);
    pit.dispose();
  });

  it('replays imprints deterministically after a rewind', () => {
    const pit = new SandPit(rect, { texel: 0.01, meshStep: 0.05, seed: 3 });
    pit.setStamps([stamp(0.5, 1.0, 0.2), stamp(0.9, 1.3, -0.1, 0.02)]);
    pit.update(1.0);
    const a = [pit.heightAt(1.0, 0.2), pit.heightAt(1.3, -0.1)];
    pit.update(0.7);
    expect(pit.heightAt(1.3, -0.1)).toBeGreaterThan(a[1]);
    expect(pit.heightAt(1.0, 0.2)).toBeCloseTo(a[0], 9);
    pit.update(1.0);
    expect(pit.heightAt(1.3, -0.1)).toBeCloseTo(a[1], 9);
    pit.dispose();
  });
});
