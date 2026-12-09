// Starting blocks: toothed aluminium rail, two 45° pedals with blue anodised face plates
// and ribbed rubber pads, side cheeks, struts, rear handle, false-start sensor and
// an LED lane-number plate. Placed exactly on the header's block geoms
// (lane-local) and instanced into every occupied lane.
import {
  BoxGeometry,
  type BufferGeometry,
  CylinderGeometry,
  ExtrudeGeometry,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  Shape,
  SphereGeometry,
  Vector3,
} from 'three/webgpu';
import { float, mix, texture, uv, vec3 } from 'three/tsl';
import type { OlyrGeom } from '../../../core/types';
import { GeoBatch, tube } from './geo';
import { type KitMaterialId, kitMaterial } from './materials';
import { LANE_ATLAS_CELLS, laneNumberAtlas } from './textures';

type Part = 'alu' | 'aluDark' | 'anodBlue' | 'rubber' | 'steel' | 'plastic' | 'ledGreen';

/** Sprint header block geoms, used when a track event records none (hurdles). */
export const DEFAULT_BLOCK_GEOMS: OlyrGeom[] = [
  { name: 'starting_block_spine', type: 'box', size: [0.22, 0.025, 0.015], pos: [-0.34, 0, 0.016], quat: [1, 0, 0, 0], rgba: [0.22, 0.25, 0.3, 1] },
  { name: 'starting_block_left', type: 'box', size: [0.045, 0.055, 0.045], pos: [-0.24, 0.12, 0.045], quat: [0.924, 0, -0.383, 0], rgba: [0.15, 0.38, 0.72, 1] },
  { name: 'starting_block_right', type: 'box', size: [0.045, 0.055, 0.045], pos: [-0.38, -0.12, 0.045], quat: [0.924, 0, -0.383, 0], rgba: [0.15, 0.38, 0.72, 1] },
];

const mjQuat = (q: number[]) => new Quaternion(q[1], q[2], q[3], q[0]);

function pedal(batch: GeoBatch<Part>, g: OlyrGeom, railTop: number, railX: [number, number]): void {
  const [hx, hy, hz] = g.size;
  const c = new Vector3(...g.pos);
  const q = mjQuat(g.quat);
  const M = new Matrix4().compose(c, q, new Vector3(1, 1, 1));
  const add = (key: Part, geo: BufferGeometry, p: [number, number, number]) => {
    geo.translate(p[0], p[1], p[2]);
    batch.addMatrix(key, geo, M);
  };
  // face plate (+z face of the header box) and ribbed rubber pad
  add('anodBlue', new BoxGeometry(2 * hx + 0.012, 2 * hy + 0.004, 0.012), [0, 0, hz - 0.006]);
  add('rubber', new BoxGeometry(2 * hx - 0.004, 2 * hy - 0.01, 0.005), [0, 0, hz + 0.0025]);
  for (let i = 0; i < 6; i++) {
    add('rubber', new BoxGeometry(0.0055, 2 * hy - 0.016, 0.004), [-hx + 0.009 + (i * (2 * hx - 0.018)) / 5, 0, hz + 0.006]);
  }
  // hinge barrel along the bottom edge of the plate
  const hinge = new CylinderGeometry(0.007, 0.007, 2 * hy + 0.02, 12);
  hinge.rotateX(Math.PI / 2);
  add('steel', hinge, [-hx, 0, hz - 0.012]);

  // side cheeks in the lane frame: triangle from the rail up the back of the plate
  const n = new Vector3(0, 0, 1).applyQuaternion(q); // plate normal (points back-up)
  const u = new Vector3(1, 0, 0).applyQuaternion(q); // up the slope
  const face = c.clone().addScaledVector(n, hz - 0.012);
  const bottom = face.clone().addScaledVector(u, -hx);
  const top = face.clone().addScaledVector(u, hx);
  const front = Math.min(railX[1] - 0.005, top.x + 0.035);
  const back = Math.max(railX[0] + 0.005, bottom.x - 0.004);
  const shape = new Shape();
  shape.moveTo(back, railTop);
  shape.lineTo(bottom.x, Math.max(railTop + 0.004, bottom.z));
  shape.lineTo(top.x, top.z);
  shape.lineTo(front, railTop);
  shape.closePath();
  for (const side of [-1, 1]) {
    const cheek = new ExtrudeGeometry(shape, { depth: 0.005, bevelEnabled: false });
    cheek.rotateX(Math.PI / 2); // shape y -> z, extrusion -> -y
    cheek.translate(0, c.y + side * (hy + 0.004) + 0.0025, 0);
    batch.add('alu', cheek);
  }
  // strut from the plate back to the rail
  const strutA = face.clone().addScaledVector(n, -0.01).addScaledVector(u, 0.012);
  const t = tube([strutA.x, c.y, strutA.z], [front - 0.01, c.y, railTop + 0.004], 0.0065);
  batch.add('aluDark', t.geo, t.pos, t.rot);
  // adjustment knob on the outer side
  const knob = new CylinderGeometry(0.012, 0.012, 0.014, 16);
  batch.add('plastic', knob, [front - 0.012, c.y + Math.sign(c.y || 1) * (hy + 0.016), railTop + 0.012]);
}

export interface BlocksBuild {
  group: Group;
  dispose(): void;
}

/**
 * Builds one block set per lane offset in `laneYs` (lane-centre y values) at the header's
 * lane-local placement, and the LED lane number for each (`laneNumbers`).
 */
export function buildStartingBlocks(geoms: readonly OlyrGeom[], laneYs: number[], laneNumbers: number[], startX: number): BlocksBuild {
  const src = geoms.length ? geoms : DEFAULT_BLOCK_GEOMS;
  const spine = src.find((g) => /spine/.test(g.name)) ?? DEFAULT_BLOCK_GEOMS[0];
  const pedals = src.filter((g) => g !== spine);
  const batch = new GeoBatch<Part>();
  const [sx, , sz] = spine.pos;
  const [hx, hy, hz] = spine.size;
  const railTop = sz + hz;
  const railX: [number, number] = [sx - hx, sx + hx];

  // rail: body, side flanges, toothed rack
  batch.add('alu', new BoxGeometry(2 * hx, 2 * hy, 2 * hz * 0.72), [sx, 0, sz - hz * 0.28]);
  for (const s of [-1, 1]) batch.add('aluDark', new BoxGeometry(2 * hx, 0.006, 2 * hz), [sx, s * (hy + 0.003), sz]);
  const teeth = Math.floor((2 * hx - 0.02) / 0.016);
  for (let i = 0; i < teeth; i++) {
    batch.add('steel', new BoxGeometry(0.007, 2 * hy * 0.7, 0.007), [sx - hx + 0.012 + i * 0.016, 0, railTop - 0.001]);
  }
  // front spike plate, rear handle
  batch.add('steel', new BoxGeometry(0.03, 2 * hy + 0.03, 0.004), [sx + hx - 0.01, 0, 0.002]);
  const hxr = sx - hx - 0.02;
  for (const s of [-1, 1]) {
    const post = tube([sx - hx + 0.01, s * 0.032, railTop - 0.004], [hxr, s * 0.032, railTop + 0.03], 0.005);
    batch.add('steel', post.geo, post.pos, post.rot);
  }
  const grip = tube([hxr, -0.034, railTop + 0.03], [hxr, 0.034, railTop + 0.03], 0.0075);
  batch.add('rubber', grip.geo, grip.pos, grip.rot);
  // false-start sensor box + status LED
  batch.add('plastic', new BoxGeometry(0.05, 2 * hy + 0.012, 0.026), [sx - hx + 0.05, 0, railTop + 0.012]);
  batch.add('ledGreen', new SphereGeometry(0.004, 8, 6), [sx - hx + 0.03, 0, railTop + 0.026]);
  for (const p of pedals) pedal(batch, p, railTop, railX);

  const geos = batch.build();
  const group = new Group();
  group.name = 'track:blocks';
  const n = laneYs.length;
  const m = new Matrix4();
  for (const [key, geo] of geos) {
    const mesh = new InstancedMesh(geo, kitMaterial(key as KitMaterialId), n);
    laneYs.forEach((y, i) => mesh.setMatrixAt(i, m.makeTranslation(startX, y, 0)));
    mesh.instanceMatrix.needsUpdate = true;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.name = `blocks:${key}`;
    group.add(mesh);
  }
  // LED lane number plate at the back of the rail (faces the athlete, -x)
  const plateGeo = new BoxGeometry(0.006, 0.085, 0.062);
  const plate = new InstancedMesh(plateGeo, kitMaterial('plastic'), n);
  laneYs.forEach((y, i) => plate.setMatrixAt(i, m.makeTranslation(startX + hxr - 0.012, y, railTop + 0.062)));
  plate.castShadow = true;
  group.add(plate);
  const atlas = laneNumberAtlas();
  const ledMat = new MeshStandardNodeMaterial({ color: 0x000000, roughness: 0.4 });
  const glyph = texture(atlas, uv()).r;
  ledMat.colorNode = vec3(0.02, 0.02, 0.02);
  ledMat.emissiveNode = mix(vec3(0.0, 0.0, 0.0), vec3(1.0, 0.22, 0.05).mul(6), glyph).mul(float(1));
  const numberGeos: BufferGeometry[] = [];
  laneYs.forEach((y, i) => {
    const k = Math.max(1, Math.min(LANE_ATLAS_CELLS, laneNumbers[i])) - 1;
    const g = new PlaneGeometry(0.06, 0.05);
    const uvs = g.getAttribute('uv');
    for (let j = 0; j < uvs.count; j++) uvs.setX(j, (k + uvs.getX(j)) / LANE_ATLAS_CELLS);
    // face -x (toward a camera behind the line) with the digit upright: plane x -> world -y,
    // plane y -> world +z, plane normal -> world -x
    g.applyMatrix4(new Matrix4().makeBasis(new Vector3(0, -1, 0), new Vector3(0, 0, 1), new Vector3(-1, 0, 0)));
    g.translate(startX + hxr - 0.0155, y, railTop + 0.062);
    numberGeos.push(g);
    const mesh = new Mesh(g, ledMat);
    mesh.name = `blocks:lane${laneNumbers[i]}`;
    group.add(mesh);
  });
  group.traverse((o) => {
    o.userData.sharedMaterial = true;
  });
  return {
    group,
    dispose() {
      geos.forEach((g) => g.dispose());
      plateGeo.dispose();
      numberGeos.forEach((g) => g.dispose());
      ledMat.dispose();
      group.removeFromParent();
    },
  };
}
