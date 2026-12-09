import { BufferGeometry, Float32BufferAttribute } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import type { OlyrBody, OlyrGeom } from '../core/types';
import { FACE_CENTER, FACE_RADII, actuatorAxes, bakeRobotGeometry, faceplateGeometry, partForMesh, principalAxis } from './regions';

const geom = (pos: [number, number, number] = [0, 0, 0]): OlyrGeom => ({
  name: 'g',
  type: 'mesh',
  size: [0, 0, 0],
  pos,
  quat: [1, 0, 0, 0],
  rgba: [1, 1, 1, 1],
  mesh: 'test',
});

describe('robot regions', () => {
  it('maps the upper-thigh cover and face plate parts', () => {
    expect(partForMesh('left_hip_roll_link')).toBe('hiproll');
    expect(partForMesh('right_hip_yaw_link')).toBe('thigh');
    expect(partForMesh('logo_link')).toBe('hidden');
  });

  it('finds the principal axis of a point cloud', () => {
    const p = new Float32Array([0, 0, -1, 0, 0, 1, 0.01, 0, 0, -0.01, 0, 0, 0, 0.02, 0.5]);
    const a = principalAxis(p);
    expect(Math.abs(a.z)).toBeGreaterThan(0.99);
  });

  it('bakes oAng as exact in-plane coordinates (|oAng| = ring radius) and unit tangents', () => {
    const body: OlyrBody = {
      id: 1,
      name: 'left_knee_link',
      parent: 0,
      pos: [0, 0, 0],
      quat: [1, 0, 0, 0],
      joints: [{ type: 'hinge', axis: [0, 1, 0], pos: [0, 0, 0], qposadr: 7 }],
      geoms: [],
      role: 'robot',
    };
    // a small fan cap on the y axis (hub + rim) plus a vertex down the link
    const pos = [0, 0.05, 0, 0.04, 0.05, 0, 0, 0.05, 0.04, -0.04, 0.05, 0, 0, 0.05, -0.04, 0.0, 0.0, -0.3];
    const nrm = [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0];
    const src = new BufferGeometry();
    src.setAttribute('position', new Float32BufferAttribute(pos, 3));
    src.setAttribute('normal', new Float32BufferAttribute(nrm, 3));
    src.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1, 1, 2, 5]);
    const geo = bakeRobotGeometry(src, 'unit_test_cap', geom(), actuatorAxes(body, []));
    const ang = geo.getAttribute('oAng');
    const ring = geo.getAttribute('oRing');
    const tan = geo.getAttribute('tangent');
    for (let i = 0; i < ang.count; i++) {
      expect(Math.hypot(ang.getX(i), ang.getY(i))).toBeCloseTo(ring.getX(i), 5);
      expect(Math.hypot(tan.getX(i), tan.getY(i), tan.getZ(i))).toBeCloseTo(1, 5);
    }
    // the hub sits on the axis: (0, 0), not an arbitrary unit direction
    expect(Math.hypot(ang.getX(0), ang.getY(0))).toBeLessThan(1e-6);
  });

  it('builds a face plate with the shader attributes, inside the head volume', () => {
    const geo = faceplateGeometry(geom([0.0077, 0, 0.385]));
    for (const name of ['oPos', 'oNrm', 'oRing', 'oAng', 'oCurv', 'tangent', 'position', 'normal']) expect(geo.getAttribute(name)).toBeTruthy();
    const p = geo.getAttribute('oPos');
    let maxX = -Infinity;
    let minZ = Infinity;
    for (let i = 0; i < p.count; i++) {
      maxX = Math.max(maxX, p.getX(i));
      minZ = Math.min(minZ, p.getZ(i));
    }
    expect(maxX).toBeCloseTo(FACE_CENTER[0] + FACE_RADII[0], 3);
    expect(minZ).toBeCloseTo(FACE_CENTER[2] - FACE_RADII[2], 3);
  });
});
