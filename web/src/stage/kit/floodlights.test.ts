import { describe, expect, it } from 'vitest';
import { Color, type Mesh, type MeshBasicNodeMaterial, Vector3 } from 'three/webgpu';
import { type BeamSpec, buildBeamField, buildBeams } from './floodlights';
import { shaderShape } from '../shaderShape';

const beam = (x: number, intensity: number): BeamSpec => ({
  apex: new Vector3(x, 60, 28),
  dir: new Vector3(0, -0.9, -0.43).normalize(),
  length: 80,
  angle: 0.13,
  radius: 1.3,
  intensity,
  color: new Color('#fff0dc'),
});

describe('floodlight beam field', () => {
  const beams = [beam(-20, 0.06), beam(0, 0.05), beam(20, 0.09)];
  const mesh = buildBeamField(beams, { groundFade: 7, nearFade: 8, intensity: 1.5 });
  const geo = mesh.geometry;

  it('merges every cone into one draw', () => {
    expect(mesh.name).toBe('beams:field');
    expect(mesh.frustumCulled).toBe(false);
    const perCone = geo.getAttribute('position').count / beams.length;
    expect(Number.isInteger(perCone)).toBe(true);
  });

  it('carries each cone apex, shape and intensity on its own vertices', () => {
    const apex = geo.getAttribute('beamO');
    const shape = geo.getAttribute('beamS');
    const meta = geo.getAttribute('beamM');
    const perCone = geo.getAttribute('position').count / beams.length;
    beams.forEach((b, i) => {
      const k = i * perCone + 5;
      expect(apex.getX(k)).toBeCloseTo(b.apex.x, 5);
      expect(apex.getZ(k)).toBeCloseTo(b.apex.z, 5);
      expect(shape.getX(k)).toBeCloseTo(b.radius!, 5);
      expect(shape.getY(k)).toBeCloseTo(Math.tan(b.angle), 5);
      expect(shape.getZ(k)).toBeCloseTo(b.length, 5);
      expect(meta.getY(k)).toBeCloseTo(b.intensity, 5);
    });
  });

  it('places every vertex inside its cone, between the lamp and the far end', () => {
    const pos = geo.getAttribute('position');
    const t = geo.getAttribute('beamT');
    const perCone = pos.count / beams.length;
    const p = new Vector3();
    beams.forEach((b, i) => {
      for (let k = i * perCone; k < (i + 1) * perCone; k += 7) {
        p.fromBufferAttribute(pos, k).sub(b.apex);
        const along = p.dot(b.dir);
        expect(along).toBeGreaterThanOrEqual(-1e-3);
        expect(along).toBeLessThanOrEqual(b.length + 1e-3);
        expect(t.getX(k)).toBeCloseTo(along / b.length, 3);
        const off = p.addScaledVector(b.dir, -along).length();
        expect(off).toBeCloseTo(b.radius! + Math.tan(b.angle) * along, 3);
      }
    });
  });

  it('exposes its intensity for look-dev', () => {
    expect((mesh.userData.intensity as { value: number }).value).toBe(1.5);
  });
});

const spec = (i: number) => ({
  apex: new Vector3(i * 10, 40, -60),
  dir: new Vector3(0.1 * i, -1, 0.4).normalize(),
  length: 60 + i * 7,
  angle: 0.12 + i * 0.01,
  radius: i % 2 ? 1.4 : undefined,
  intensity: 0.4 + i * 0.1,
  color: i % 2 ? new Color('#ffe7c4') : undefined,
});

describe('floodlight beams', () => {
  const g = buildBeams([0, 1, 2, 3].map(spec));
  const mats = g.children.map((m) => (m as Mesh).material as MeshBasicNodeMaterial);

  it('builds one cone per beam', () => {
    expect(g.children.map((m) => m.name)).toEqual(['beam:0', 'beam:1', 'beam:2', 'beam:3']);
  });

  it('gives every beam the same shader, so all beams share one GPU pipeline', () => {
    const shapes = mats.map((m) => shaderShape(m.colorNode));
    expect(shapes[0].length).toBeGreaterThan(100);
    for (const s of shapes.slice(1)) expect(s).toBe(shapes[0]);
  });
});

describe('shaderShape', () => {
  it('tells apart graphs that bake different constants', async () => {
    const { float, uniform, positionLocal } = await import('three/tsl');
    expect(shaderShape(positionLocal.y.mul(float(2)))).not.toBe(shaderShape(positionLocal.y.mul(float(3))));
    expect(shaderShape(positionLocal.y.mul(uniform(2)))).toBe(shaderShape(positionLocal.y.mul(uniform(3))));
  });
});
