// Pool-deck dressing for a broadcast final: the timekeepers' table behind the touch pads
// with seated robot officials and their monitors, TV camera platforms with broadcast
// cameras on tripods, a tracking-camera rail along the far side whose dolly keeps pace
// with the race leader, and the swimmers' kit baskets behind the blocks.
import {
  BoxGeometry,
  type BufferGeometry,
  type CanvasTexture,
  Color,
  CylinderGeometry,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  Vector3,
} from 'three/webgpu';
import type { Node } from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { floor, fract, mix, sin, smoothstep, texture, uniform, uv, vec2, vec3 } from 'three/tsl';
import { buildCrowd, type CrowdSeat } from './crowd';
import { POOL_LANES, slotY, type PoolLayout } from './layout';
import type { VenueBounds } from './venue';

function box(sx: number, sy: number, sz: number, x: number, y: number, z: number): BufferGeometry {
  return new BoxGeometry(sx, sy, sz).translate(x, y, z);
}

/** Chair facing +x with its seat at z 0.46 (origin on the floor). */
function chairGeometry(): BufferGeometry {
  const parts = [box(0.44, 0.44, 0.05, 0, 0, 0.46), box(0.05, 0.44, 0.48, -0.2, 0, 0.72)];
  for (const [x, y] of [
    [0.18, 0.18],
    [0.18, -0.18],
    [-0.18, 0.18],
    [-0.18, -0.18],
  ]) {
    parts.push(new CylinderGeometry(0.015, 0.015, 0.44, 5).rotateX(Math.PI / 2).translate(x, y, 0.22));
  }
  const g = mergeGeometries(parts);
  parts.forEach((p) => p.dispose());
  return g;
}

/** Broadcast camera: tripod legs (floor to z = TRIPOD_H) and a head (fluid head, body, lens) at z = 0. */
const TRIPOD_H = 1.45;
function tvCameraGeometry(): { legs: BufferGeometry; body: BufferGeometry; lens: BufferGeometry } {
  const h = TRIPOD_H;
  const parts = [0, 1, 2].map((k) => {
    const a = (k / 3) * Math.PI * 2;
    const g = new CylinderGeometry(0.018, 0.022, h * 1.02, 6).rotateX(Math.PI / 2);
    g.rotateX(Math.sin(a) * 0.32).rotateY(-Math.cos(a) * 0.32);
    return g.translate(Math.cos(a) * 0.22, Math.sin(a) * 0.22, h / 2);
  });
  const legs = mergeGeometries(parts);
  parts.forEach((g) => g.dispose());
  const body = mergeGeometries([
    box(0.18, 0.18, 0.1, 0, 0, 0.03), // fluid head
    box(0.5, 0.2, 0.28, 0.02, 0, 0.22), // camera body
    box(0.16, 0.12, 0.1, -0.1, 0.12, 0.36), // viewfinder
    new CylinderGeometry(0.012, 0.012, 0.6, 5).rotateZ(Math.PI / 2).rotateZ(0.5).translate(-0.48, -0.12, 0.1), // pan bar
  ]);
  const lens = mergeGeometries([
    new CylinderGeometry(0.085, 0.075, 0.46, 16).rotateZ(Math.PI / 2).translate(0.5, 0, 0.22),
    new CylinderGeometry(0.1, 0.1, 0.06, 16).rotateZ(Math.PI / 2).translate(0.76, 0, 0.22),
  ]);
  return { legs, body, lens };
}

export interface DeckDressing {
  group: Group;
  time: ReturnType<typeof uniform>;
  /** x of the tracking-camera dolly (set from the race leader) */
  setDollyX(x: number): void;
  dispose(): void;
}

/** Canvas art for the deck's LED surfaces (absent without a DOM). */
export interface DeckArt {
  /** scrolling LED ribbon text */
  ribbon?: CanvasTexture | null;
  /** results board */
  board?: CanvasTexture | null;
}

/** LED-wall look over a canvas: pixel grid, HDR so the bloom lifts it. */
function ledMaterial(tex: CanvasTexture, gain: number, px: [number, number], scroll?: { scale: number; speed: Node<'float'> }): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial();
  const u = uv();
  const st = scroll ? vec2(u.x.mul(scroll.scale).add(scroll.speed), u.y) : u;
  const cell = u.mul(vec2(px[0], px[1]));
  const grid = smoothstep(0.0, 0.22, fract(cell.x)).mul(smoothstep(1.0, 0.78, fract(cell.x))).mul(smoothstep(0.0, 0.22, fract(cell.y))).mul(smoothstep(1.0, 0.78, fract(cell.y)));
  m.colorNode = texture(tex, st).rgb.mul(gain).mul(grid.mul(0.45).add(0.55));
  return m;
}

export function buildDeck(L: PoolLayout, _V: VenueBounds, tier: string, art: DeckArt = {}): DeckDressing {
  const group = new Group();
  group.name = 'swim:deck-dressing';
  const time = uniform(0);
  const D = L.deckZ;
  const disposables: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);
  const m = new Matrix4();
  const q = new Quaternion();
  const one = new Vector3(1, 1, 1);
  const Z = new Vector3(0, 0, 1);

  const darkMetal = keep(new MeshStandardNodeMaterial({ color: new Color(0.035, 0.037, 0.042), roughness: 0.35, metalness: 0.7 }));
  const tableTop = keep(new MeshStandardNodeMaterial({ color: new Color(0.02, 0.05, 0.12), roughness: 0.3, metalness: 0.1 }));
  const chairMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.05, 0.16, 0.42), roughness: 0.45 }));
  const black = keep(new MeshStandardNodeMaterial({ color: new Color(0.012, 0.012, 0.014), roughness: 0.25, metalness: 0.3 }));

  // ---- timekeepers' table behind the touch pads ---------------------------------------------
  const tx = L.endX + 3.0;
  const span = POOL_LANES * L.laneWidth;
  const tableGeo = keep(
    mergeGeometries([
      box(0.75, span + 0.6, 0.05, 0, 0, 0.74),
      box(0.04, span + 0.6, 0.7, -0.35, 0, 0.37), // front panel toward the pool
      box(0.6, 0.05, 0.7, 0, (span + 0.5) / 2, 0.36),
      box(0.6, 0.05, 0.7, 0, -(span + 0.5) / 2, 0.36),
    ]),
  );
  const table = new Mesh(tableGeo, tableTop);
  table.position.set(tx, 0, D);
  table.receiveShadow = true;
  group.add(table);
  // LED strip along the top of the front panel (faces the pool, -x)
  const stripMat = keep(new MeshBasicNodeMaterial());
  {
    const u = uv();
    const seg = fract(u.x.mul(span * 2.2).add(time.mul(0.6)));
    stripMat.colorNode = mix(vec3(0.1, 0.45, 1.2), vec3(0.6, 1.4, 2.4), smoothstep(0.85, 1.0, seg)).mul(1.2);
  }
  const strip = new Mesh(keep(new BoxGeometry(0.01, span + 0.5, 0.05)), stripMat);
  strip.position.set(tx - 0.375, 0, D + 0.7);
  group.add(strip);
  // the panel itself is an LED ribbon board: scrolling titles right behind the touch pads
  if (art.ribbon) {
    const scroll = { scale: (span + 0.4) / 9, speed: (time as unknown as Node<'float'>).mul(0.045) };
    const rmat = keep(ledMaterial(art.ribbon, 2.6, [Math.round((span + 0.4) * 40), 20], scroll));
    rmat.name = 'swim:finish-ribbon';
    const ribbonMesh = new Mesh(keep(new PlaneGeometry(span + 0.4, 0.5)), rmat);
    ribbonMesh.rotation.set(Math.PI / 2, -Math.PI / 2, 0);
    ribbonMesh.position.set(tx - 0.378, 0, D + 0.38);
    ribbonMesh.name = 'swim:finish-ribbon';
    group.add(ribbonMesh);
  }
  // freestanding results screen between the pools, facing the finish
  if (art.board) {
    const W = 7.6;
    const H = 3.6;
    const sx = L.endX + 5.6;
    const smat = keep(ledMaterial(art.board, 1.9, [320, 152]));
    smat.name = 'swim:results-screen';
    const screen = new Mesh(keep(new PlaneGeometry(W, H)), smat);
    screen.rotation.set(Math.PI / 2, -Math.PI / 2, 0);
    screen.position.set(sx - 0.13, 0, D + 1.5 + H / 2);
    screen.name = 'swim:results-screen';
    const frameMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.02, 0.022, 0.028), roughness: 0.4, metalness: 0.7 }));
    const frame = new Mesh(
      keep(
        mergeGeometries([
          box(0.24, W + 0.3, H + 0.3, sx, 0, D + 1.5 + H / 2),
          box(0.3, 0.2, 1.5, sx + 0.05, -W / 2 + 0.6, D + 0.75),
          box(0.3, 0.2, 1.5, sx + 0.05, W / 2 - 0.6, D + 0.75),
          box(1.4, 0.5, 0.08, sx + 0.05, -W / 2 + 0.6, D + 0.04),
          box(1.4, 0.5, 0.08, sx + 0.05, W / 2 - 0.6, D + 0.04),
        ]),
      ),
      frameMat,
    );
    frame.castShadow = true;
    group.add(frame, screen);
  }
  // monitors facing the officials (+x), with their glow spilling on the table
  const monGeo = keep(mergeGeometries([box(0.03, 0.42, 0.27, 0, 0, 0.18), box(0.08, 0.12, 0.02, 0.02, 0, 0.01)]));
  const screenGeo = keep(new BoxGeometry(0.004, 0.39, 0.24));
  const screenMat = keep(new MeshBasicNodeMaterial());
  {
    const u = uv();
    const rows = fract(u.y.mul(9));
    const bar = smoothstep(0.15, 0.25, rows).mul(smoothstep(0.85, 0.75, rows));
    const len = fract(sin(floor(u.y.mul(9)).mul(12.9898)).mul(43758.5)).mul(0.6).add(0.3);
    const on = bar.mul(smoothstep(len.add(0.02), len, u.x));
    screenMat.colorNode = mix(vec3(0.02, 0.06, 0.14), vec3(0.5, 0.85, 1.4), on).mul(1.1);
  }
  const lanesY = Array.from({ length: POOL_LANES }, (_, s) => slotY(s, L.laneWidth));
  const mons = new InstancedMesh(monGeo, black, lanesY.length);
  const screens = new InstancedMesh(screenGeo, screenMat, lanesY.length);
  lanesY.forEach((y, i) => {
    mons.setMatrixAt(i, m.compose(new Vector3(tx - 0.12, y, D + 0.77), q.identity(), one));
    screens.setMatrixAt(i, m.compose(new Vector3(tx - 0.12 + 0.018, y, D + 0.77 + 0.18), q.identity(), one));
  });
  group.add(mons, screens);
  // officials' chairs (facing the pool, -x)
  const chairGeo = keep(chairGeometry());
  const chairs: Vector3[] = [];
  const chairYaw: number[] = [];
  lanesY.forEach((y) => {
    chairs.push(new Vector3(tx + 0.75, y, D));
    chairYaw.push(Math.PI);
  });

  // ---- swimmers' kit baskets behind the blocks ---------------------------------------------
  const basketGeo = keep(
    mergeGeometries([
      box(0.42, 0.3, 0.02, 0, 0, 0.01),
      box(0.42, 0.02, 0.2, 0, 0.14, 0.1),
      box(0.42, 0.02, 0.2, 0, -0.14, 0.1),
      box(0.02, 0.3, 0.2, 0.2, 0, 0.1),
      box(0.02, 0.3, 0.2, -0.2, 0, 0.1),
      box(0.3, 0.22, 0.08, 0.02, 0, 0.06), // folded towel
    ]),
  );
  const basketMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.08, 0.2, 0.45), roughness: 0.45 }));
  const baskets = new InstancedMesh(basketGeo, basketMat, lanesY.length);
  lanesY.forEach((y, i) => baskets.setMatrixAt(i, m.compose(new Vector3(L.startX - 1.55, y + 0.6, D), q.identity(), one)));
  baskets.castShadow = true;
  group.add(baskets);

  // ---- referee / starter table at the start end ---------------------------------------------
  const refY = -(L.halfWidth + 3.4);
  const ref = new Mesh(keep(mergeGeometries([box(1.8, 0.7, 0.05, 0, 0, 0.74), box(1.7, 0.04, 0.62, 0, 0.33, 0.41)])), tableTop);
  ref.position.set(L.startX + 1.6, refY, D);
  group.add(ref);
  for (const dx of [-0.5, 0.5]) {
    chairs.push(new Vector3(L.startX + 1.6 + dx, refY - 0.7, D));
    chairYaw.push(Math.PI / 2);
  }
  const chairMesh = new InstancedMesh(chairGeo, chairMat, chairs.length);
  chairs.forEach((p, i) => chairMesh.setMatrixAt(i, m.compose(p, q.setFromAxisAngle(Z, chairYaw[i]), one)));
  chairMesh.castShadow = true;
  chairMesh.receiveShadow = true;
  group.add(chairMesh);

  // seated robot officials (white shells)
  const seats: CrowdSeat[] = chairs.map((p, i) => ({ pos: new Vector3(p.x, p.y, p.z + 0.46), yaw: chairYaw[i] }));
  const officials = buildCrowd(seats, 'low', [new Color(0.85, 0.87, 0.9)], 7);
  officials.excitement.value = 0;
  group.add(officials.group);

  // ---- TV camera platforms ------------------------------------------------------------------
  const cam = tvCameraGeometry();
  keep(cam.legs);
  keep(cam.body);
  keep(cam.lens);
  const lensMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.02, 0.02, 0.022), roughness: 0.2, metalness: 0.6 }));
  const riserGeo = keep(box(1.8, 1.8, 0.42, 0, 0, 0.21));
  const riserMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.04, 0.042, 0.05), roughness: 0.6 }));
  const tallyMat = keep(new MeshBasicNodeMaterial());
  tallyMat.colorNode = vec3(3.5, 0.15, 0.1).mul(sin(time.mul(1.5)).mul(0.15).add(0.85));
  const tallyGeo = keep(box(0.03, 0.05, 0.03, -0.22, 0, 0.4));
  const placements: { p: Vector3; aim: Vector3; riser: boolean }[] = [
    { p: new Vector3(L.endX + 2.0, -(L.halfWidth + 2.8), D), aim: new Vector3(L.padX, -2, L.waterZ), riser: true },
    { p: new Vector3(L.endX + 2.0, L.halfWidth + 2.8, D), aim: new Vector3(L.padX, 2, L.waterZ), riser: true },
    { p: new Vector3(12.5, L.halfWidth + 3.7, D), aim: new Vector3(12.5, 0, L.waterZ), riser: true },
    { p: new Vector3(L.startX - 2.6, L.halfWidth + 2.2, D), aim: new Vector3(8, 0, L.waterZ), riser: false },
  ];
  for (const pl of placements) {
    const g = new Group();
    g.position.copy(pl.p);
    const yaw = Math.atan2(pl.aim.y - pl.p.y, pl.aim.x - pl.p.x);
    const rz = pl.riser ? 0.42 : 0;
    if (pl.riser) {
      const r = new Mesh(riserGeo, riserMat);
      r.receiveShadow = true;
      g.add(r);
    }
    const legs = new Mesh(cam.legs, darkMetal);
    legs.position.z = rz;
    legs.castShadow = true;
    const head = new Group();
    head.position.z = rz + TRIPOD_H;
    head.rotation.z = yaw;
    const b = new Mesh(cam.body, darkMetal);
    const l = new Mesh(cam.lens, lensMat);
    const t = new Mesh(tallyGeo, tallyMat);
    for (const o of [b, l]) o.castShadow = true;
    head.add(b, l, t);
    g.add(legs, head);
    group.add(g);
  }

  // ---- tracking-camera rail along the far side ----------------------------------------------
  const railY = L.halfWidth + 1.35;
  const railLen = L.endX - L.startX + 1.0;
  const railCx = (L.startX + L.endX) / 2;
  const railGeo = keep(
    mergeGeometries([
      new CylinderGeometry(0.025, 0.025, railLen, 8).rotateZ(Math.PI / 2).translate(0, 0.22, 0.1),
      new CylinderGeometry(0.025, 0.025, railLen, 8).rotateZ(Math.PI / 2).translate(0, -0.22, 0.1),
      ...Array.from({ length: Math.round(railLen / 1.2) + 1 }, (_, k) => box(0.08, 0.6, 0.06, -railLen / 2 + k * 1.2, 0, 0.03)),
    ]),
  );
  const steel = keep(new MeshStandardNodeMaterial({ color: new Color(0.55, 0.57, 0.6), roughness: 0.25, metalness: 0.95 }));
  const rail = new Mesh(railGeo, steel);
  rail.position.set(railCx, railY, D);
  rail.receiveShadow = true;
  group.add(rail);
  const dolly = new Group();
  dolly.name = 'swim:rail-dolly';
  const cart = new Mesh(keep(mergeGeometries([box(0.7, 0.6, 0.14, 0, 0, 0.2), new CylinderGeometry(0.04, 0.05, 0.75, 8).rotateX(Math.PI / 2).translate(0, 0, 0.6)])), darkMetal);
  cart.castShadow = true;
  const dcam = new Group();
  dcam.position.z = 0.98;
  dcam.rotation.z = -Math.PI / 2 + 0.25;
  const db = new Mesh(cam.body, darkMetal);
  const dl = new Mesh(cam.lens, lensMat);
  const dt = new Mesh(tallyGeo, tallyMat);
  dcam.add(db, dl, dt);
  dolly.add(cart, dcam);
  dolly.position.set(L.startX + 2, railY, D);
  group.add(dolly);

  void tier;
  return {
    group,
    time,
    setDollyX(x: number) {
      dolly.position.x = Math.max(L.startX, Math.min(L.endX, x));
    },
    dispose() {
      disposables.forEach((x) => x.dispose());
      officials.dispose();
      mons.dispose();
      screens.dispose();
      baskets.dispose();
      chairMesh.dispose();
      group.removeFromParent();
    },
  };
}
