// Lane ropes: continuous chains of ribbed "wave eater" floats (instanced), FINA colours
// (outer ropes green, then blue, centre yellow) with red floats in the last 5 m at each
// end and white marker floats every metre. Floats ride the ripple field and bob gently.
import {
  Color,
  CylinderGeometry,
  Group,
  InstancedMesh,
  LatheGeometry,
  Matrix4,
  Mesh,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  Quaternion,
  Vector2,
  Vector3,
} from 'three/webgpu';
import { float, positionLocal, sin, uniform, vec2, vec3 } from 'three/tsl';
import type { Water } from '../../water';
import type { PoolLayout } from './layout';
import { ropeYs } from './layout';

const FLOAT_PITCH = 0.118;
const RED = new Color(0.78, 0.04, 0.04);
const WHITE = new Color(0.92, 0.93, 0.95);
const ROPE_COLORS = [new Color(0.02, 0.5, 0.12), new Color(0.02, 0.18, 0.72), new Color(0.95, 0.72, 0.02)];

function floatGeometry(radius: number): LatheGeometry {
  // smooth ribbed profile (r, along-axis): a rounded disc with a soft waist between two ribs,
  // sampled finely so the silhouette never shows facets or saw teeth; revolved about +y,
  // then laid along +x
  const L = FLOAT_PITCH * 0.5;
  const n = 22;
  const pts: Vector2[] = [];
  for (let i = 0; i <= n; i++) {
    const s = -1 + (2 * i) / n;
    const end = Math.pow(Math.max(0, 1 - Math.pow(Math.abs(s), 6)), 0.5);
    const rib = 0.9 + 0.1 * Math.cos(s * Math.PI * 2);
    pts.push(new Vector2(Math.max(0.012, radius * end * rib), s * L * 0.98));
  }
  const g = new LatheGeometry(pts, 28);
  g.rotateZ(-Math.PI / 2);
  return g;
}

export function ropeColorIndex(rope: number, ropes: number): number {
  const fromEdge = Math.min(rope, ropes - 1 - rope);
  return fromEdge === 0 ? 0 : fromEdge <= 2 ? 1 : 2;
}

export interface LaneRopes {
  group: Group;
  time: ReturnType<typeof uniform>;
  dispose(): void;
}

export function buildLaneRopes(L: PoolLayout, water: Water | null): LaneRopes {
  const group = new Group();
  group.name = 'swim:ropes';
  const ys = ropeYs(L.laneWidth);
  const x0 = L.startX + 0.06;
  const x1 = L.padX - 0.06;
  const perRope = Math.floor((x1 - x0) / FLOAT_PITCH);
  const count = perRope * ys.length;
  const radius = 0.055;
  const geo = floatGeometry(radius);
  const time = uniform(0);

  // moulded polyethylene: a satin sheen, not a lacquer (a hard clear coat turned every float
  // into a lattice of specular dots)
  const mat = new MeshPhysicalNodeMaterial({ roughness: 0.42, metalness: 0, clearcoat: 0.25, clearcoatRoughness: 0.3 });
  mat.name = 'swim:rope-floats';
  const p = positionLocal;
  const bob = sin(time.mul(1.6).add(p.x.mul(1.7)).add(p.y.mul(2.3))).mul(0.004);
  const ride = water ? water.heightNode(vec2(p.x, p.y)).mul(0.85) : float(0);
  mat.positionNode = p.add(vec3(0, 0, ride.add(bob)));

  const mesh = new InstancedMesh(geo, mat, count);
  mesh.name = 'swim:floats';
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  const m = new Matrix4();
  const q = new Quaternion();
  const s = new Vector3(1, 1, 1);
  const pos = new Vector3();
  let i = 0;
  ys.forEach((y, r) => {
    const base = ROPE_COLORS[ropeColorIndex(r, ys.length)];
    for (let k = 0; k < perRope; k++) {
      const x = x0 + (k + 0.5) * FLOAT_PITCH;
      const fromWall = Math.min(x - L.startX, L.padX - x);
      const marker = Math.abs(((x - L.startX) % 1) - 0.5) < FLOAT_PITCH / 2;
      const c = fromWall < 5 ? (marker ? WHITE : RED) : marker ? WHITE : base;
      q.setFromAxisAngle(new Vector3(1, 0, 0), (k * 0.61 + r) % (Math.PI * 2));
      pos.set(x, y, L.waterZ + 0.004);
      mesh.setMatrixAt(i, m.compose(pos, q, s));
      mesh.setColorAt(i, c);
      i++;
    }
  });
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  group.add(mesh);

  // steel cable and wall anchors
  const cableMat = new MeshStandardNodeMaterial({ color: new Color(0.6, 0.62, 0.65), roughness: 0.3, metalness: 0.9 });
  const cableGeo = new CylinderGeometry(0.008, 0.008, x1 - x0, 6).rotateZ(Math.PI / 2);
  const anchorGeo = new CylinderGeometry(0.03, 0.03, 0.06, 10).rotateZ(Math.PI / 2);
  for (const y of ys) {
    const cable = new Mesh(cableGeo, cableMat);
    cable.position.set((x0 + x1) / 2, y, L.waterZ + 0.004);
    cable.userData.sharedGeometry = true;
    group.add(cable);
    for (const ax of [L.startX + 0.03, L.padX - 0.03]) {
      const a = new Mesh(anchorGeo, cableMat);
      a.position.set(ax, y, L.waterZ + 0.02);
      group.add(a);
    }
  }

  return {
    group,
    time,
    dispose() {
      geo.dispose();
      mat.dispose();
      cableGeo.dispose();
      anchorGeo.dispose();
      cableMat.dispose();
      mesh.dispose();
      group.removeFromParent();
    },
  };
}
