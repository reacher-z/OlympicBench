import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import type { Entrant } from '../../entrants/entrant';
import { HOLD_AFTER_TOUCH, SwimCameras } from './cameras';
import { poolLayout } from './layout';

/** Minimal swimmer: constant speed v from x = 0 at T = 0, touching at 25 m (or stopping at stopX). */
function swimmer(v: number, y: number, opts: { finish?: boolean; stopX?: number; end?: number } = {}): Entrant {
  const finish = opts.finish ?? true;
  const tf = 25 / v;
  const marks = finish ? [{ kind: 'finish', t: tf }] : [];
  const stopX = opts.stopX ?? 25;
  return {
    anchor: 0,
    span: { start: 0, end: opts.end ?? 40 },
    root: { position: new Vector3(0, y, 0) },
    replay: { header: { marks, result: { valid: finish, raw_score: finish ? tf : null }, event: { higher_is_better: false } } },
    rootPosAt: (T: number, out: Vector3) => out.set(Math.min(stopX, Math.max(0, T) * v), y, 1.3),
  } as unknown as Entrant;
}

describe('swim cameras: who the close rigs follow', () => {
  const L = poolLayout();
  // winner 0 (15.6 s), a mid swimmer 1 (17.9 s), a slow one 2 (31 s), a DNF 3 stopping at 12 m
  const field = [swimmer(1.6, 3.75), swimmer(1.4, 1.25), swimmer(0.8, -1.25), swimmer(1.2, -3.75, { finish: false, stopX: 12, end: 20 })];

  it('stays on the winner through the touch', () => {
    const c = new SwimCameras(L, field);
    expect(c.featuredAt(5)).toBe(0);
    expect(c.featuredAt(25 / 1.6 + HOLD_AFTER_TOUCH - 0.1)).toBe(0);
  });

  it('moves on to the leading swimmer still racing, then to the slowest', () => {
    const c = new SwimCameras(L, field);
    expect(c.featuredAt(25 / 1.6 + HOLD_AFTER_TOUCH + 0.2)).toBe(1);
    expect(c.featuredAt(25 / 1.4 + HOLD_AFTER_TOUCH + 0.2)).toBe(2);
  });

  it('ends on the entrant who never finished', () => {
    const c = new SwimCameras(L, field);
    expect(c.featuredAt(25 / 0.8 + HOLD_AFTER_TOUCH + 1)).toBe(3);
  });

  it('follows the director when its shot names a subject', () => {
    const c = new SwimCameras(L, field);
    c.setShot({ rig: 'rail', subject: 2 });
    expect(c.featuredAt(5)).toBe(2);
    c.setShot(null);
    expect(c.featuredAt(5)).toBe(0);
  });

  it('swings the rail round to the side of the touch, swimmer and pads in frame', () => {
    const c = new SwimCameras(L, field);
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 500);
    c.update('rail', 6, cam);
    const dir = new Vector3();
    cam.getWorldDirection(dir);
    expect(cam.position.x).toBeLessThan(6 * 1.6);
    expect(dir.x).toBeGreaterThan(0.5);
    for (const rig of ['rail', 'follow']) {
      const T = 25 / 1.6 + 0.5;
      c.update(rig, T, cam);
      cam.updateMatrixWorld();
      cam.getWorldDirection(dir);
      expect(cam.position.x).toBeLessThan(L.padX);
      expect(dir.x).toBeLessThan(-0.1);
      const head = field[0].rootPosAt(T, new Vector3()).project(cam);
      expect(Math.abs(head.x)).toBeLessThan(0.8);
      expect(Math.abs(head.y)).toBeLessThan(0.8);
      const pad = new Vector3(L.padX, 3.75, L.waterZ).project(cam);
      expect(Math.abs(pad.x)).toBeLessThan(1);
    }
  });
});
