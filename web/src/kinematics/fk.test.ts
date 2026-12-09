import { readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { BodyPoses, MjQuat, OlyrBody, OlyrHeader, Vec3 } from '../core/types';
import { KinematicModel } from './fk';

const FIXTURES = resolve(import.meta.dirname, '../../test/fixtures');

function quatAngle(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const na = Math.hypot(a[0], a[1], a[2], a[3]);
  const nb = Math.hypot(b[0], b[1], b[2], b[3]);
  const d = Math.abs((a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]) / (na * nb));
  return 2 * Math.acos(Math.min(1, d));
}

function posesFor(kin: KinematicModel): BodyPoses {
  return { pos: new Float64Array(kin.nbody * 3), quat: new Float64Array(kin.nbody * 4) };
}

const I: MjQuat = [1, 0, 0, 0];
const body = (id: number, parent: number, pos: Vec3, joints: OlyrBody['joints'], quat: MjQuat = I): OlyrBody => ({
  id, name: `b${id}`, parent, pos, quat, joints, geoms: [], role: 'robot',
});

describe('KinematicModel', () => {
  it('hinge chain matches hand-computed', () => {
    // planar 2-link arm about z, raised 1 m: tip = (cos a + cos(a+b), sin a + sin(a+b), 1)
    const model: OlyrHeader['model'] = {
      nq: 2,
      bodies: [
        body(1, 0, [0, 0, 1], [{ type: 'hinge', qposadr: 0, axis: [0, 0, 1], pos: [0, 0, 0] }]),
        body(2, 1, [1, 0, 0], [{ type: 'hinge', qposadr: 1, axis: [0, 0, 1], pos: [0, 0, 0] }]),
        body(3, 2, [1, 0, 0], []),
      ],
    };
    const kin = new KinematicModel(model);
    expect(kin.nbody).toBe(4);
    expect(kin.bodyIndex('b3')).toBe(3);
    expect(kin.bodyIndex('nope')).toBe(-1);
    const out = posesFor(kin);
    const a = 0.7;
    const b = -1.9;
    kin.compute([a, b], out);
    const tip = Array.from(out.pos.subarray(9, 12));
    expect(tip[0]).toBeCloseTo(Math.cos(a) + Math.cos(a + b), 12);
    expect(tip[1]).toBeCloseTo(Math.sin(a) + Math.sin(a + b), 12);
    expect(tip[2]).toBeCloseTo(1, 12);
    // body 2 orientation = rotation a+b about z
    const h = (a + b) / 2;
    expect(quatAngle(out.quat.subarray(8, 12), [Math.cos(h), 0, 0, Math.sin(h)])).toBeLessThan(1e-7); // acos near 1 limits precision to ~1e-8
    // world body is identity
    expect(Array.from(out.pos.subarray(0, 3))).toEqual([0, 0, 0]);
    expect(Array.from(out.quat.subarray(0, 4))).toEqual([1, 0, 0, 0]);
  });

  it('hinge about an off-center anchor, slide, and ball match hand-computed', () => {
    const model: OlyrHeader['model'] = {
      nq: 6,
      bodies: [
        // hinge about z through anchor (1,0,0) of a body sitting at (0,0,0.5)
        body(1, 0, [0, 0, 0.5], [{ type: 'hinge', qposadr: 0, axis: [0, 0, 1], pos: [1, 0, 0] }]),
        // slide along x of a child offset by 0.25 in y
        body(2, 1, [0, 0.25, 0], [{ type: 'slide', qposadr: 1, axis: [1, 0, 0], pos: [0, 0, 0] }]),
        // ball (quat in qpos[2..6]) about anchor (0,0,1) at world (3,0,0)
        body(3, 0, [3, 0, 0], [{ type: 'ball', qposadr: 2, axis: [0, 0, 1], pos: [0, 0, 1] }]),
      ],
    };
    const kin = new KinematicModel(model);
    const out = posesFor(kin);
    const th = Math.PI / 2;
    // ball: 90 deg about x, deliberately scaled (non-unit) to check normalization
    const s = 2;
    kin.compute([th, 0.4, s * Math.cos(Math.PI / 4), s * Math.sin(Math.PI / 4), 0, 0], out);
    // body1: origin rotates about anchor (1,0,0) by 90 deg -> (1,-1,0) + z 0.5
    expect(out.pos[3]).toBeCloseTo(1, 12);
    expect(out.pos[4]).toBeCloseTo(-1, 12);
    expect(out.pos[5]).toBeCloseTo(0.5, 12);
    // body2: parent frame rotated 90 deg about z: local (0.4, 0.25, 0) -> (-0.25, 0.4, 0)
    expect(out.pos[6]).toBeCloseTo(1 - 0.25, 12);
    expect(out.pos[7]).toBeCloseTo(-1 + 0.4, 12);
    expect(out.pos[8]).toBeCloseTo(0.5, 12);
    // body3: rotating about x through (3,0,1): origin (3,0,0) -> offset (0,0,-1) -> (0,1,0) -> (3,1,1)
    expect(out.pos[9]).toBeCloseTo(3, 12);
    expect(out.pos[10]).toBeCloseTo(1, 12);
    expect(out.pos[11]).toBeCloseTo(1, 12);
    expect(Math.hypot(...out.quat.subarray(12, 16))).toBeCloseTo(1, 12);
  });

  it('free joint ignores body_pos/body_quat and normalizes', () => {
    const model: OlyrHeader['model'] = {
      nq: 7,
      bodies: [body(1, 0, [5, 5, 5], [{ type: 'free', qposadr: 0, axis: [0, 0, 1], pos: [0, 0, 0] }], [0, 1, 0, 0])],
    };
    const kin = new KinematicModel(model);
    const out = posesFor(kin);
    kin.compute([1, 2, 3, 0, 0, 0, 3], out);
    expect(Array.from(out.pos.subarray(3, 6))).toEqual([1, 2, 3]);
    expect(Array.from(out.quat.subarray(4, 8))).toEqual([0, 0, 0, 1]);
  });

  it('geomWorld composes body pose with geom pos/quat', () => {
    const model: OlyrHeader['model'] = {
      nq: 1,
      bodies: [body(1, 0, [0, 0, 1], [{ type: 'hinge', qposadr: 0, axis: [0, 0, 1], pos: [0, 0, 0] }])],
    };
    const kin = new KinematicModel(model);
    const out = posesFor(kin);
    kin.compute([Math.PI / 2], out);
    const p: Vec3 = [0, 0, 0];
    const q: MjQuat = [0, 0, 0, 0];
    kin.geomWorld(1, { name: 'g', type: 'box', size: [1, 1, 1], pos: [1, 0, 0], quat: [1, 0, 0, 0], rgba: [1, 1, 1, 1] }, out, p, q);
    expect(p[0]).toBeCloseTo(0, 12);
    expect(p[1]).toBeCloseTo(1, 12);
    expect(p[2]).toBeCloseTo(1, 12);
    expect(quatAngle(q, [Math.SQRT1_2, 0, 0, Math.SQRT1_2])).toBeLessThan(1e-7); // acos near 1 limits precision to ~1e-8
  });

  it('rejects a child listed before its parent', () => {
    expect(() => new KinematicModel({ nq: 0, bodies: [body(2, 1, [0, 0, 0], []), body(1, 0, [0, 0, 0], [])] })).toThrow(/parent/);
  });
});

interface GoldenFrame { k: number; qpos: number[]; xpos: number[][]; xquat: number[][];
  geoms?: Record<string, { pos: number[]; quat: number[] }> }
interface Golden { event: string; model?: OlyrHeader['model']; header?: { model: OlyrHeader['model'] }; frames: GoldenFrame[] }

const goldenFiles = readdirSync(FIXTURES).filter((f) => f.endsWith('_golden.json')).sort();

describe('golden fixtures', () => {
  it('has at least the synthetic golden fixture', () => {
    expect(goldenFiles).toContain('synthetic_golden.json');
  });

  for (const file of goldenFiles) {
    it(`${file}: pos < 1e-4 m, quat angle < 1e-3 rad`, () => {
      const g = JSON.parse(readFileSync(resolve(FIXTURES, file), 'utf8')) as Golden;
      const model = g.model ?? g.header?.model;
      expect(model, 'golden fixture must embed the header model').toBeTruthy();
      const kin = new KinematicModel(model!);
      const out = posesFor(kin);
      let worstPos = 0;
      let worstAng = 0;
      let geomsChecked = 0;
      for (const fr of g.frames) {
        kin.compute(fr.qpos, out);
        for (const b of model!.bodies) {
          const ex = fr.xpos[b.id];
          const eq = fr.xquat[b.id];
          const dp = Math.hypot(out.pos[b.id * 3] - ex[0], out.pos[b.id * 3 + 1] - ex[1], out.pos[b.id * 3 + 2] - ex[2]);
          const da = quatAngle(out.quat.subarray(b.id * 4, b.id * 4 + 4), eq);
          worstPos = Math.max(worstPos, dp);
          worstAng = Math.max(worstAng, da);
          for (const geom of b.geoms) {
            const eg = fr.geoms?.[geom.name];
            if (!geom.name || !eg) continue;
            const gp: Vec3 = [0, 0, 0];
            const gq: MjQuat = [1, 0, 0, 0];
            kin.geomWorld(b.id, geom, out, gp, gq);
            worstPos = Math.max(worstPos, Math.hypot(gp[0] - eg.pos[0], gp[1] - eg.pos[1], gp[2] - eg.pos[2]));
            worstAng = Math.max(worstAng, quatAngle(gq, eg.quat));
            geomsChecked++;
          }
        }
      }
      expect(worstPos).toBeLessThan(1e-4);
      expect(worstAng).toBeLessThan(1e-3);
      if (file === 'synthetic_golden.json') expect(geomsChecked).toBeGreaterThan(30);
    });
  }
});
