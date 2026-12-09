// Pool shell: tiled basin (floor z = 0, walls to the deck at the physics wall height),
// recessed overflow gutters along both sides just above the waterline, blue coping,
// wet deck, and underwater wall lamps.
import {
  AddEquation,
  BoxGeometry,
  BufferGeometry,
  CircleGeometry,
  CustomBlending,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  OneFactor,
  PlaneGeometry,
  Quaternion,
  Sprite,
  SpriteNodeMaterial,
  InstancedBufferAttribute,
  Vector3,
} from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { clamp, float, instancedBufferAttribute, length, uv, vec3, vec4 } from 'three/tsl';
import { copingMaterial, deckMaterial, gratingMaterial, poolTileMaterial } from './materials';
import type { PoolLayout } from './layout';

const GUTTER_DEPTH = 0.26;

/** Axis-aligned plane from (x0,y0,z0) to (x1,y1,z1) with one zero extent, facing `normal`. */
function quad(x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, normal: Vector3): BufferGeometry {
  const sx = x1 - x0;
  const sy = y1 - y0;
  const sz = z1 - z0;
  let g: PlaneGeometry;
  if (Math.abs(normal.z) > 0.5) {
    g = new PlaneGeometry(sx, sy);
    if (normal.z < 0) g.rotateX(Math.PI);
  } else if (Math.abs(normal.x) > 0.5) {
    g = new PlaneGeometry(sy, sz);
    g.rotateX(Math.PI / 2);
    g.rotateZ(normal.x > 0 ? Math.PI / 2 : -Math.PI / 2);
  } else {
    g = new PlaneGeometry(sx, sz);
    g.rotateX(Math.PI / 2);
    if (normal.y > 0) g.rotateZ(Math.PI);
  }
  g.translate((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
  return g;
}

function box(x0: number, x1: number, y0: number, y1: number, z0: number, z1: number): BufferGeometry {
  return new BoxGeometry(x1 - x0, y1 - y0, z1 - z0).translate((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
}

export interface PoolShell {
  group: Group;
  dispose(): void;
}

export function buildPoolShell(L: PoolLayout, deckExtent: { x0: number; x1: number; y: number }): PoolShell {
  const group = new Group();
  group.name = 'swim:pool';
  const hw = L.halfWidth;
  const x0 = L.startX;
  const x1 = L.endX;
  const lip = L.waterZ + 0.03; // gutter grating, 3 cm above the still water
  const overhang = L.waterZ + 0.15;
  const D = L.deckZ;
  const ex = new Vector3(1, 0, 0);
  const ey = new Vector3(0, 1, 0);
  const ez = new Vector3(0, 0, 1);

  // basin (floor + walls) in one draw
  const basin = mergeGeometries([
    quad(x0, x1, -hw, hw, L.floorZ, L.floorZ, ez),
    quad(x0, x1, hw, hw, L.floorZ, lip, ey.clone().negate()),
    quad(x0, x1, -hw, -hw, L.floorZ, lip, ey),
    quad(x0, x0, -hw - GUTTER_DEPTH, hw + GUTTER_DEPTH, L.floorZ, D, ex),
    quad(x1, x1, -hw - GUTTER_DEPTH, hw + GUTTER_DEPTH, L.floorZ, D, ex.clone().negate()),
    // gutter back walls and the lip above the overhang
    quad(x0, x1, hw + GUTTER_DEPTH, hw + GUTTER_DEPTH, lip, overhang, ey.clone().negate()),
    quad(x0, x1, -hw - GUTTER_DEPTH, -hw - GUTTER_DEPTH, lip, overhang, ey),
    quad(x0, x1, hw, hw, overhang, D, ey.clone().negate()),
    quad(x0, x1, -hw, -hw, overhang, D, ey),
    quad(x0, x1, hw, hw + GUTTER_DEPTH, overhang, overhang, ez.clone().negate()),
    quad(x0, x1, -hw - GUTTER_DEPTH, -hw, overhang, overhang, ez.clone().negate()),
  ]);
  const tileMat = poolTileMaterial(L);
  const basinMesh = new Mesh(basin, tileMat);
  basinMesh.name = 'swim:basin';
  basinMesh.receiveShadow = true;
  group.add(basinMesh);

  // gutter gratings
  const grate = new Mesh(
    mergeGeometries([quad(x0, x1, hw, hw + GUTTER_DEPTH, lip, lip, ez), quad(x0, x1, -hw - GUTTER_DEPTH, -hw, lip, lip, ez)]),
    gratingMaterial(),
  );
  grate.name = 'swim:gutters';
  grate.receiveShadow = true;
  group.add(grate);

  // deck slabs around the pool
  const T = 0.4;
  const deck = mergeGeometries([
    box(deckExtent.x0, deckExtent.x1, hw, deckExtent.y, D - T, D),
    box(deckExtent.x0, deckExtent.x1, -deckExtent.y, -hw, D - T, D),
    box(deckExtent.x0, x0, -hw, hw, D - T, D),
    box(x1, deckExtent.x1, -hw, hw, D - T, D),
  ]);
  const deckMesh = new Mesh(deck, deckMaterial(L));
  deckMesh.name = 'swim:deck';
  deckMesh.receiveShadow = true;
  group.add(deckMesh);

  // raised blue coping along the edge (physics: 1.62..1.70)
  const cw = 0.28;
  const coping = mergeGeometries([
    box(x0 - cw, x1 + cw, hw - 0.02, hw + cw - 0.02, D - 0.02, D + 0.06),
    box(x0 - cw, x1 + cw, -hw - cw + 0.02, -hw + 0.02, D - 0.02, D + 0.06),
    box(x0 - cw, x0, -hw, hw, D - 0.02, D + 0.06),
    box(x1, x1 + cw, -hw, hw, D - 0.02, D + 0.06),
  ]);
  const copingMesh = new Mesh(coping, copingMaterial());
  copingMesh.name = 'swim:coping';
  copingMesh.receiveShadow = true;
  copingMesh.castShadow = true;
  group.add(copingMesh);

  // underwater lamps: sides every 2.5 m, ends between lanes
  const lampMat = new MeshBasicNodeMaterial();
  lampMat.colorNode = vec3(1.6, 2.6, 3.0);
  lampMat.name = 'swim:lamp';
  const lampGeo = new CircleGeometry(0.075, 20);
  const placements: { p: Vector3; n: Vector3 }[] = [];
  const lampZ = L.floorZ + (L.waterZ - L.floorZ) * 0.55;
  for (let x = x0 + 1.25; x < x1 - 0.5; x += 2.5) {
    placements.push({ p: new Vector3(x, hw - 0.004, lampZ), n: new Vector3(0, -1, 0) });
    placements.push({ p: new Vector3(x, -hw + 0.004, lampZ), n: new Vector3(0, 1, 0) });
  }
  const lamps = new InstancedMesh(lampGeo, lampMat, placements.length);
  const m = new Matrix4();
  const q = new Quaternion();
  placements.forEach(({ p, n }, i) => {
    q.setFromUnitVectors(new Vector3(0, 0, 1), n);
    lamps.setMatrixAt(i, m.compose(p, q, new Vector3(1, 1, 1)));
  });
  lamps.name = 'swim:lamps';
  group.add(lamps);

  // soft glow around each lamp (drawn before the water so it refracts)
  const glowPos = new Float32Array(placements.length * 3);
  placements.forEach(({ p, n }, i) => glowPos.set([p.x + n.x * 0.04, p.y + n.y * 0.04, p.z + n.z * 0.04], i * 3));
  // One/One colour with alpha 0, so the glow leaves the post G-buffers alone
  const glowMat = new SpriteNodeMaterial({ transparent: true, depthWrite: false, blending: CustomBlending, fog: false });
  glowMat.blendSrc = OneFactor;
  glowMat.blendDst = OneFactor;
  glowMat.blendEquation = AddEquation;
  glowMat.opacity = 0;
  glowMat.name = 'swim:lamp-glow';
  glowMat.positionNode = instancedBufferAttribute<'vec3'>(new InstancedBufferAttribute(glowPos, 3), 'vec3');
  glowMat.scaleNode = float(0.6);
  const r = length(uv().sub(0.5)).mul(2);
  const glow = clamp(float(1).sub(r), 0, 1).pow(2.5);
  glowMat.colorNode = vec4(vec3(0.3, 0.7, 0.95).mul(glow).mul(0.9), 1);
  const glows = new Sprite(glowMat);
  glows.count = placements.length;
  glows.frustumCulled = false;
  glows.renderOrder = 5;
  glows.name = 'swim:lamp-glow';
  group.add(glows);

  return {
    group,
    dispose() {
      group.traverse((o) => {
        const mesh = o as Mesh;
        if (mesh.isMesh || (o as Sprite).isSprite) {
          mesh.geometry.dispose();
          (mesh.material as MeshBasicNodeMaterial).dispose();
        }
      });
      group.removeFromParent();
    },
  };
}
