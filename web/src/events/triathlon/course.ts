// Course surfaces across every lane: T1 and T2 carpets, the race road (fresh wet asphalt
// with the recorded corridor lines, centre dashes, distance marks and pylons), the run track
// (recorded lane lines and marks), the finish line, timing mats, and rows of LED edge lights
// set into the ground along every corridor line, like runway lights on a wet night.
import {
  Color,
  CylinderGeometry,
  Group,
  InstancedMesh,
  type Material,
  Matrix4,
  type Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Vector3,
} from 'three/webgpu';
import { emissiveMaterial } from '../../stage/kit/materials';
import { Batch, boxGeo } from './geo';
import type { Course } from './layout';
import { asphaltMaterial, carpetMaterial, trackMaterial } from './materials';

/** Surfaces sit at z = 0 (the recorded ground); paint just above with a depth offset. */
const PAINT_Z = 0.0035;

function paint(color: string, rough = 0.55): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ color: new Color(color), roughness: rough, metalness: 0 });
  m.polygonOffset = true;
  m.polygonOffsetFactor = -2;
  m.polygonOffsetUnits = -2;
  return m;
}

export class CourseSurfaces {
  readonly group = new Group();
  private readonly materials: Material[] = [];

  constructor(
    private readonly c: Course,
    private readonly ys: number[],
    private readonly tier: string,
  ) {
    this.group.name = 'tri:course';
  }

  build(): void {
    const { c, ys } = this;
    const keep = <M extends Material>(m: M): M => (this.materials.push(m), m);
    const yLo = Math.min(...ys);
    const yHi = Math.max(...ys);
    const b = new Batch();
    const surf = (x0: number, x1: number, half: number) => new PlaneGeometry(x1 - x0, yHi - yLo + 2 * half).translate((x0 + x1) / 2, (yLo + yHi) / 2, 0);

    // surfaces
    const road = keep(asphaltMaterial({ color: '#26282d', wet: 0.55, grain: 52, puddles: 0.6 }));
    const t1c = keep(carpetMaterial('#1660b4'));
    const t2c = keep(carpetMaterial('#d8641a'));
    const track = keep(trackMaterial('#7a2519', { laneYs: ys, wet: 0.35 }));
    b.add('road', road, surf(c.road.x0, c.road.x1, c.road.halfW), false);
    b.add('t1carpet', t1c, surf(c.t1.carpetX0, c.t1.carpetX1, 2.45).translate(0, 0, 0.004), false);
    b.add('t2carpet', t2c, surf(c.t2.carpetX0, c.t2.carpetX1, 2.45).translate(0, 0, 0.004), false);
    b.add('track', track, surf(c.run.x0, c.run.x1, c.run.halfW), false);

    // paint (recorded markings, per lane)
    const white = keep(paint('#d9dcdf'));
    const yellow = keep(paint('#f2c72a', 0.5));
    const cyan = keep(paint('#18d6f0', 0.45));
    const orange = keep(paint('#fa8c1f', 0.45));
    const z = PAINT_Z;
    for (const ly of ys) {
      for (const s of [-1, 1]) b.add('white', white, boxGeo(c.road.x0, c.road.x1, ly + s * c.road.lineY - 0.04, ly + s * c.road.lineY + 0.04, 0, z), false);
      for (const x of c.road.dashes) b.add('yellow', yellow, boxGeo(x - c.road.dashHalf, x + c.road.dashHalf, ly - 0.028, ly + 0.028, 0, z), false);
      for (const m of c.road.marks) {
        const mat = m.x <= c.bikeStartX + 0.01 ? cyan : m.x >= c.bikeEndX - 0.01 ? orange : white;
        const hw = m.major ? 0.06 : 0.03;
        b.add(mat === cyan ? 'cyan' : mat === orange ? 'orange' : 'white', mat, boxGeo(m.x - hw, m.x + hw, ly - c.corridorHalf, ly + c.corridorHalf, 0, z), false);
      }
      for (const yl of c.run.lineYs) {
        const hw = Math.abs(Math.abs(yl) - c.corridorHalf) < 0.05 ? 0.032 : 0.02;
        b.add('white', white, boxGeo(c.run.x0, c.run.x1, ly + yl - hw, ly + yl + hw, 0, z), false);
      }
      for (const x of c.run.marks) {
        if (Math.abs(x - c.finishX) < 0.05) continue;
        const mat = Math.abs(x - (c.runStartX + c.finishX) / 2) < 0.6 ? yellow : white;
        b.add(mat === yellow ? 'yellow' : 'white', mat, boxGeo(x - 0.03, x + 0.03, ly - c.corridorHalf, ly + c.corridorHalf, 0, z), false);
      }
    }
    // finish line: one wide band across every lane, with a checker strip before it
    b.add('white', white, boxGeo(c.finishX - 0.05, c.finishX + 0.05, yLo - c.run.halfW, yHi + c.run.halfW, 0, z + 0.0005), false);
    const dark = keep(paint('#101114'));
    const sq = 0.16;
    for (let y = yLo - c.run.halfW, k = 0; y < yHi + c.run.halfW - 1e-6; y += sq, k++) {
      for (let r = 0; r < 2; r++) {
        if ((k + r) % 2) b.add('dark', dark, boxGeo(c.finishX + 0.06 + r * sq, c.finishX + 0.06 + (r + 1) * sq, y, Math.min(y + sq, yHi + c.run.halfW), 0, z), false);
        else b.add('white', white, boxGeo(c.finishX + 0.06 + r * sq, c.finishX + 0.06 + (r + 1) * sq, y, Math.min(y + sq, yHi + c.run.halfW), 0, z), false);
      }
    }
    // timing mats at the T1 exit, T2 entry and finish
    const mat = keep(new MeshStandardNodeMaterial({ color: new Color('#121316'), roughness: 0.7 }));
    for (const x of [c.bikeStartX - 0.35, c.bikeEndX + 0.3, c.finishX - 0.5]) {
      b.add('mat', mat, boxGeo(x - 0.25, x + 0.25, yLo - 2.1, yHi + 2.1, 0, 0.012), false);
    }

    // pylons (recorded positions): reflective bollards with amber LED caps
    const post = keep(new MeshStandardNodeMaterial({ color: new Color('#f0c22c'), roughness: 0.4 }));
    const band = keep(new MeshStandardNodeMaterial({ color: new Color('#f4f5f7'), roughness: 0.2, metalness: 0.3 }));
    const cap = keep(emissiveMaterial('#ffae3a', 22));
    for (const ly of ys) {
      for (const x of c.road.pylons) {
        for (const s of [-1, 1]) {
          const y = ly + s * c.road.pylonY;
          b.add('pylon', post, new CylinderGeometry(0.035, 0.05, 0.46, 10).rotateX(Math.PI / 2).translate(x, y, 0.23));
          b.add('band', band, new CylinderGeometry(0.037, 0.04, 0.05, 10).rotateX(Math.PI / 2).translate(x, y, 0.3), false);
          b.add('cap', cap, new CylinderGeometry(0.03, 0.035, 0.03, 10).rotateX(Math.PI / 2).translate(x, y, 0.475), false);
        }
      }
    }
    this.group.add(...b.build('tri:course'));
    for (const m of this.group.children as Mesh[]) if (m.name.endsWith(':road') || m.name.endsWith(':track')) m.receiveShadow = true;

    // LED edge lights along the corridor lines (road: cool white, run: gold, T zones: team-neutral)
    const step = this.tier === 'low' ? 2 : 1;
    const spots: { p: Vector3; c: Color }[] = [];
    const cool = new Color('#cfe6ff');
    const gold = new Color('#ffc45a');
    for (const ly of ys) {
      for (const s of [-1, 1]) {
        const y = ly + s * (c.road.halfW - 0.04);
        for (let x = c.road.x0 + 0.5; x < c.road.x1; x += step) spots.push({ p: new Vector3(x, y, 0.006), c: cool });
        const yr = ly + s * (c.run.halfW - 0.04);
        for (let x = c.run.x0 + 0.5; x < c.finishX + 0.2; x += step) spots.push({ p: new Vector3(x, yr, 0.006), c: gold });
      }
    }
    const geo = new CylinderGeometry(0.028, 0.028, 0.012, 10).rotateX(Math.PI / 2);
    const lm = keep(emissiveMaterial('#ffffff', 9));
    const inst = new InstancedMesh(geo, lm, spots.length);
    const m4 = new Matrix4();
    spots.forEach((s, i) => {
      inst.setMatrixAt(i, m4.makeTranslation(s.p.x, s.p.y, s.p.z));
      inst.setColorAt(i, s.c);
    });
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    inst.computeBoundingSphere();
    inst.castShadow = false;
    inst.name = 'tri:edge-lights';
    this.group.add(inst);
  }

  dispose(): void {
    this.group.traverse((o) => {
      const m = o as Mesh;
      if (m.isMesh) m.geometry?.dispose();
    });
    for (const m of this.materials) m.dispose();
    this.group.removeFromParent();
  }
}
