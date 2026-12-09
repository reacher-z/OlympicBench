import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import type { Entrant } from '../../entrants/entrant';
import { CYCLING_RIGS, cyclingRigId, packAt, placeCyclingCamera, smoothPack, type RigContext } from './cameras';
import { ovalForCourse, type Course } from './layout';

const course: Course = {
  laneHalfWidth: 1.5,
  pitch: 3,
  startX: 0,
  finishX: 60,
  deckMinX: -4,
  deckMaxX: 72,
  lines: [],
  marks: [],
  posts: [],
  gantry: null,
  checker: null,
};

/** Riders at constant speeds v (m/s) in lanes at y. */
function ctx(v: number[], y: number[]): RigContext {
  const entrants = v.map((speed, i) => ({ rootPosAt: (T: number, out: Vector3) => out.set(Math.max(0, T) * speed, y[i], 0.8) }) as unknown as Entrant);
  return { entrants, course, oval: ovalForCourse(course), laneY: y };
}

describe('cycling camera rigs', () => {
  it('maps aliases onto rig ids and rejects foreign rigs', () => {
    expect(cyclingRigId('start_gate')).toBe('low_start');
    expect(cyclingRigId('low_trackside')).toBe('trackside');
    expect(cyclingRigId('replay')).toBe('finish_replay');
    expect(cyclingRigId('follow')).toBeNull();
    expect(placeCyclingCamera('follow', 1, new PerspectiveCamera(), ctx([10], [0]))).toBe(false);
  });

  it('frames the leading group, ignoring a rider far behind', () => {
    const c = ctx([12, 12, 6], [4.5, 1.5, -1.5]);
    const p = packAt(c, 4, new Vector3());
    expect(p.x).toBeCloseTo(48, 9);
    // a centred window does not lag a constant-speed pack
    expect(smoothPack(c, 4, 0.4, new Vector3()).x).toBeCloseTo(48, 9);
  });

  it('places every rig as a pure function of T, above the boards and clear of the banked track', () => {
    const c = ctx([12, 11.5, 11, 9], [4.5, 1.5, -1.5, -4.5]);
    for (const rig of CYCLING_RIGS) {
      const a = new PerspectiveCamera();
      const b = new PerspectiveCamera();
      for (const T of [0, 2.5, 5.9]) {
        expect(placeCyclingCamera(rig, T, a, c)).toBe(true);
        placeCyclingCamera(rig, T, b, c);
        expect(a.position.distanceTo(b.position)).toBe(0);
        expect(a.position.z).toBeGreaterThan(0.2);
        if (a.position.y < -9) {
          // only the TV platform sits on the stand side: behind the outer edge, above the banking
          const o = c.oval.p;
          expect(rig).toBe('wide');
          expect(a.position.y).toBeLessThan(o.yIn - o.width - o.outer - 2);
          expect(a.position.z).toBeGreaterThan(6);
        }
      }
    }
  });

  it('keeps the rail camera just ahead of the riders on the infield rail', () => {
    const c = ctx([12, 12, 12, 12], [4.5, 1.5, -1.5, -4.5]);
    const cam = new PerspectiveCamera();
    placeCyclingCamera('rail', 3, cam, c);
    expect(cam.position.x).toBeGreaterThan(36);
    expect(cam.position.x).toBeLessThan(42);
    expect(cam.position.y).toBeGreaterThan(9); // infield of the inner edge
  });

  it('rail: the leader sits right of centre, the group trailing behind it stays in frame', () => {
    const c = ctx([12, 11.8, 11.5, 9, 6], [4.5, 1.5, -1.5, -4.5, -7.5]);
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 500);
    placeCyclingCamera('rail', 4, cam, c);
    cam.updateMatrixWorld(true);
    const ndc = (x: number, y: number, z: number) => new Vector3(x, y, z).project(cam);
    const lead = ndc(48, 4.5, 0.95);
    expect(lead.x).toBeGreaterThan(0.1);
    expect(lead.x).toBeLessThan(0.3);
    // the riders within 6 m of the leader are inside the frame, low and high
    for (const [x, y] of [[47.2, 1.5], [46, -1.5]]) {
      for (const z of [0.15, 1.55]) {
        const p = ndc(x, y, z);
        expect(Math.abs(p.x)).toBeLessThan(1);
        expect(Math.abs(p.y)).toBeLessThan(1);
      }
    }
  });

  it('wide keeps every moving rider in frame after the finish, coasting ones included', () => {
    const c = ctx([12, 12, 6], [4.5, 1.5, -1.5]);
    c.moving = () => true;
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 500);
    placeCyclingCamera('wide', 6.2, cam, c);
    cam.updateMatrixWorld(true);
    for (const [x, y] of [[74.4, 4.5], [74.4, 1.5], [37.2, -1.5]]) {
      const p = new Vector3(x, y, 0.8).project(cam);
      expect(Math.abs(p.x)).toBeLessThan(1);
      expect(Math.abs(p.y)).toBeLessThan(1);
    }
  });

  it('portrait screens keep a share of the landscape horizontal coverage on single-subject angles', () => {
    const c = ctx([12, 12, 12], [4.5, 1.5, -1.5]);
    const h = (cam: PerspectiveCamera) => Math.tan((cam.fov * Math.PI) / 360) * cam.aspect;
    const land = new PerspectiveCamera(40, 16 / 9, 0.1, 500);
    const port = new PerspectiveCamera(40, 390 / 844, 0.1, 500);
    placeCyclingCamera('trackside', 3, land, c);
    placeCyclingCamera('trackside', 3, port, c);
    expect(h(port)).toBeCloseTo(0.65 * h(land), 5);
  });

  it('the finish-replay angle stays on the winner after it crosses (the others are ghosts)', () => {
    const c = ctx([12, 10, 9], [4.5, 1.5, -1.5]);
    c.finishT = [5, 6, 60 / 9];
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 500);
    for (const T of [4.6, 7.5]) {
      placeCyclingCamera('finish_replay', T, cam, c);
      cam.updateMatrixWorld(true);
      const p = new Vector3(12 * T, 4.5, 0.8).project(cam);
      expect(p.z).toBeLessThan(1);
      expect(Math.abs(p.x)).toBeLessThan(0.5);
      expect(Math.abs(p.y)).toBeLessThan(0.6);
    }
  });

  it('overhead hangs low over the leading group, every leading rider in frame', () => {
    const c = ctx([12, 11.9, 11.8], [4.5, 1.5, -1.5]);
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 500);
    placeCyclingCamera('overhead', 4, cam, c);
    cam.updateMatrixWorld(true);
    expect(cam.position.z).toBeCloseTo(7.5, 5);
    for (const [x, y] of [[48, 4.5], [47.6, 1.5], [47.2, -1.5]]) {
      const p = new Vector3(x, y, 0.8).project(cam);
      expect(Math.abs(p.x)).toBeLessThan(0.95);
      expect(Math.abs(p.y)).toBeLessThan(0.95);
    }
  });

  it('low_start turns into the finish-line angle once the leader is past half distance', () => {
    const c = ctx([12, 12], [4.5, 1.5]);
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 500);
    placeCyclingCamera('low_start', 0.5, cam, c);
    expect(cam.position.x).toBeLessThan(10);
    placeCyclingCamera('low_start', 4.8, cam, c);
    expect(cam.position.x).toBeGreaterThan(c.course.finishX);
  });

  it('low_start holds the whole line-up in frame at the gun, wheels to helmets', () => {
    const y = [7.5, 4.5, 1.5, -1.5, -4.5, -7.5];
    const c = ctx([0, 0, 0, 0, 0, 0], y);
    for (const aspect of [16 / 9, 390 / 844]) {
      const cam = new PerspectiveCamera(40, aspect, 0.1, 500);
      placeCyclingCamera('low_start', 0, cam, c);
      cam.updateMatrixWorld(true);
      for (const yy of y)
        for (const [dx, z] of [[-1, 0.05], [1, 0.05], [-1, 1.55], [1, 1.55]]) {
          const v = new Vector3(dx, yy, z).project(cam);
          expect(Math.abs(v.x)).toBeLessThan(0.97);
          expect(Math.abs(v.y)).toBeLessThan(0.97);
        }
    }
  });
});
