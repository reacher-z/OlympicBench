// Ten-metre platform tower for the diving pool beside the competition pool: two tapered
// board-formed concrete pylons and a stair core, four cantilevered platforms (3, 5, 7.5 and
// 10 m) with non-slip tops and stainless railings, LED strips along every platform edge and
// downlights under the lips, so the tower reads as lit architecture behind the race.
import {
  BoxGeometry,
  type BufferGeometry,
  Color,
  CylinderGeometry,
  Group,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
} from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { abs, bumpMap, float, fract, fwidth, max, mix, mx_noise_float, positionWorld, smoothstep, vec3 } from 'three/tsl';

/** Where the tower stands: its back face, centre line and base, and how far the top platform reaches. */
export interface TowerSpec {
  /** x of the back of the tower (away from the pool) */
  backX: number;
  /** x of the tip of the 10 m platform (over the water) */
  tipX: number;
  /** y of the tower's centre line */
  y: number;
  /** deck height (base of the tower) */
  z: number;
}

export interface DiveTower {
  group: Group;
  dispose(): void;
}

/** Platform heights above the deck, their reach from the back face, width and y offset. */
export const PLATFORMS: { h: number; reach: number; w: number; dy: number }[] = [
  { h: 3, reach: 0.66, w: 2.2, dy: 1.75 },
  { h: 5, reach: 0.74, w: 2.2, dy: -1.75 },
  { h: 7.5, reach: 0.85, w: 2.4, dy: 1.3 },
  { h: 10, reach: 1.0, w: 3.0, dy: 0 },
];

/** Tapered box (frustum) from z0 to z1, centred on (x, y): bottom sx0 x sy0, top sx1 x sy1. */
function taperedBox(x: number, y: number, z0: number, z1: number, sx0: number, sy0: number, sx1: number, sy1: number): BufferGeometry {
  const g = new BoxGeometry(1, 1, 1, 1, 1, 1);
  const p = g.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const top = p.getZ(i) > 0;
    p.setXYZ(i, x + p.getX(i) * (top ? sx1 : sx0), y + p.getY(i) * (top ? sy1 : sy0), top ? z1 : z0);
  }
  g.computeVertexNormals();
  return g;
}

function box(sx: number, sy: number, sz: number, x: number, y: number, z: number): BufferGeometry {
  return new BoxGeometry(sx, sy, sz).translate(x, y, z);
}

/** Board-formed concrete: 0.3 m horizontal boards, tie holes, soft staining. */
function concrete(z0: number): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ roughness: 0.82, metalness: 0 });
  m.name = 'swim:tower-concrete';
  const wp = positionWorld;
  const board = fract(wp.z.div(0.3));
  const w = max(fwidth(wp.z).div(0.3), 0.002).mul(1.5);
  const seam = smoothstep(w.add(0.03), float(0.0), abs(board.sub(0.5)).sub(0.5).abs());
  const ties = smoothstep(0.06, 0.03, abs(fract(wp.z.div(0.6)).sub(0.5)).max(abs(fract(wp.x.add(wp.y).div(0.9)).sub(0.5))).sub(0.44));
  const stain = mx_noise_float(vec3(wp.x.mul(0.4), wp.y.mul(0.4), wp.z.mul(0.9))).mul(0.5).add(0.5);
  const grainN = mx_noise_float(vec3(wp.xy.mul(9), wp.z.mul(14)));
  const base = mix(vec3(0.3, 0.31, 0.33), vec3(0.42, 0.43, 0.45), stain).add(grainN.mul(0.02));
  const col = base.mul(float(1).sub(seam.mul(0.25))).mul(float(1).sub(ties.mul(0.4)));
  m.colorNode = col;
  // warm uplight wash from deck-level floods, fading up the pylons, plus a faint cool spill
  const h = max(wp.z.sub(z0), float(0));
  const wash = float(1).div(h.mul(0.28).add(1).mul(h.mul(0.28).add(1)));
  m.emissiveNode = col.mul(vec3(1.0, 0.78, 0.55).mul(wash.mul(0.42)).add(vec3(0.5, 0.65, 0.9).mul(0.06)));
  m.normalNode = bumpMap(seam.mul(-0.002).add(grainN.mul(0.0004)));
  return m;
}

export function buildDiveTower(s: TowerSpec): DiveTower {
  const group = new Group();
  group.name = 'swim:dive-tower';
  const disposables: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);
  const span = s.backX - s.tipX;
  const z0 = s.z;

  // ---- pylons and stair core --------------------------------------------------------------
  const conc = keep(concrete(z0));
  const coreX = s.backX - 1.0;
  const structure = keep(
    mergeGeometries([
      taperedBox(coreX - 0.4, s.y - 1.65, z0, z0 + 11.2, 1.3, 0.9, 0.9, 0.62),
      taperedBox(coreX - 0.4, s.y + 1.65, z0, z0 + 11.2, 1.3, 0.9, 0.9, 0.62),
      // stair core behind, its back face flush with the tower's
      box(1.5, 2.3, 10.6, s.backX - 0.75, s.y, z0 + 5.3),
      // cap beam tying the pylons under the top platform
      box(1.1, 4.2, 0.5, coreX - 0.4, s.y, z0 + 9.6),
    ]),
  );
  const struct = new Mesh(structure, conc);
  struct.castShadow = true;
  struct.receiveShadow = true;
  group.add(struct);

  // ---- platforms ----------------------------------------------------------------------------
  const slabMat = keep(new MeshStandardNodeMaterial({ roughness: 0.78, metalness: 0 }));
  slabMat.name = 'swim:tower-slab';
  {
    const grit = mx_noise_float(vec3(positionWorld.xy.mul(60), 1.0)).mul(0.5).add(0.5);
    const slabCol = mix(vec3(0.33, 0.34, 0.36), vec3(0.37, 0.38, 0.4), grit);
    slabMat.colorNode = slabCol;
    slabMat.emissiveNode = slabCol.mul(vec3(0.5, 0.65, 0.9).mul(0.08));
  }
  const topMat = keep(new MeshStandardNodeMaterial({ roughness: 0.9, metalness: 0 }));
  topMat.name = 'swim:tower-top';
  topMat.colorNode = mix(vec3(0.03, 0.12, 0.3), vec3(0.05, 0.16, 0.36), mx_noise_float(vec3(positionWorld.xy.mul(40), 2.0)).mul(0.5).add(0.5));
  const steel = keep(new MeshStandardNodeMaterial({ color: new Color(0.78, 0.8, 0.83), roughness: 0.22, metalness: 0.95 }));
  steel.name = 'swim:tower-rail';
  const led = keep(new MeshBasicNodeMaterial());
  led.name = 'swim:tower-led';
  led.colorNode = vec3(0.75, 1.15, 1.6).mul(1.1);
  const down = keep(new MeshBasicNodeMaterial());
  down.name = 'swim:tower-downlight';
  down.colorNode = vec3(1.0, 0.97, 0.92).mul(7);

  const slabs: BufferGeometry[] = [];
  const tops: BufferGeometry[] = [];
  const rails: BufferGeometry[] = [];
  const leds: BufferGeometry[] = [];
  const downs: BufferGeometry[] = [];
  const T = 0.3;
  for (const p of PLATFORMS) {
    const len = span * p.reach;
    const x1 = s.backX - 0.2;
    const x0 = x1 - len;
    const cx = (x0 + x1) / 2;
    const y = s.y + p.dy;
    const z = z0 + p.h;
    // slab, thicker at the root: a main plate and a haunch under the back half
    slabs.push(box(len, p.w, T, cx, y, z - T / 2));
    slabs.push(taperedBox(x1 - len * 0.3, y, z - T - 0.35, z - T, len * 0.6, p.w * 0.6, len * 0.6, p.w * 0.94));
    tops.push(box(len - 0.04, p.w - 0.08, 0.02, cx - 0.02, y, z + 0.01));
    // LED strips: under the front lip and along both side edges
    leds.push(box(0.05, p.w - 0.1, 0.04, x0 + 0.03, y, z - T - 0.02));
    for (const sy of [-1, 1]) leds.push(box(len * 0.92, 0.04, 0.035, cx - len * 0.04, y + sy * (p.w / 2 - 0.02), z - T - 0.018));
    // downlights under the front
    for (const sy of [-0.3, 0.3]) downs.push(new CylinderGeometry(0.09, 0.09, 0.012, 16).rotateX(Math.PI / 2).translate(x0 + 0.45, y + sy * p.w, z - T - 0.007));
    // railings: both sides over the rear 70% and across the back
    const railLen = len * 0.7;
    const rx1 = x1 - 0.05;
    const rx0 = rx1 - railLen;
    for (const sy of [-1, 1]) {
      const ry = y + sy * (p.w / 2 - 0.05);
      const n = Math.max(2, Math.round(railLen / 1.1));
      for (let k = 0; k <= n; k++) {
        const x = rx0 + (railLen * k) / n;
        rails.push(new CylinderGeometry(0.022, 0.022, 1.05, 6).rotateX(Math.PI / 2).translate(x, ry, z + 0.525));
      }
      for (const hz of [0.52, 1.05]) rails.push(new CylinderGeometry(0.024, 0.024, railLen, 6).rotateZ(Math.PI / 2).translate(rx0 + railLen / 2, ry, z + hz));
      // the front end of the rail curves down to the slab
      rails.push(new CylinderGeometry(0.024, 0.024, 1.1, 6).rotateY(0.45).translate(rx0 - 0.22, ry, z + 0.55));
    }
  }
  const slabMesh = new Mesh(keep(mergeGeometries(slabs)), slabMat);
  slabMesh.castShadow = true;
  slabMesh.receiveShadow = true;
  const topMesh = new Mesh(keep(mergeGeometries(tops)), topMat);
  topMesh.receiveShadow = true;
  const railMesh = new Mesh(keep(mergeGeometries(rails)), steel);
  railMesh.castShadow = true;
  const ledMesh = new Mesh(keep(mergeGeometries(leds)), led);
  ledMesh.name = 'swim:tower-leds';
  const downMesh = new Mesh(keep(mergeGeometries(downs)), down);
  group.add(slabMesh, topMesh, railMesh, ledMesh, downMesh);
  for (const g of [...slabs, ...tops, ...rails, ...leds, ...downs]) g.dispose();

  // ---- stair core: a lit glazed slot up the front of the core -------------------------------
  const slotMat = keep(new MeshBasicNodeMaterial());
  slotMat.name = 'swim:tower-slot';
  slotMat.colorNode = vec3(0.55, 0.8, 1.0).mul(0.55);
  const slot = new Mesh(keep(new BoxGeometry(0.02, 0.16, 9.2)), slotMat);
  slot.position.set(s.backX - 1.52, s.y, z0 + 5.2);
  group.add(slot);

  return {
    group,
    dispose() {
      disposables.forEach((d) => d.dispose());
      group.removeFromParent();
    },
  };
}
