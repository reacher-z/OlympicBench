// The bowl: a continuous two-tier grandstand swept round the oval (stepped concrete risers
// with stair aisles and vomitories, glass balustrades on steel rails, an LED fascia ribbon
// between the tiers), a packed crowd of seated spectators drawn on per-row cards (so every
// terrace row occludes the one behind it), a cantilevered roof with a lamp ring under its
// front edge, and a giant video screen above the far bend. Stand materials are unlit
// (spill lighting is modelled in the shader); seen from a camera inside the stand, whatever
// would hide the field is dithered away and the spectators nearest the lens fall to dark
// foreground silhouettes.
import {
  BoxGeometry,
  type BufferGeometry,
  type Node,
  DoubleSide,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  type Texture,
  Vector3,
} from 'three/webgpu';
import {
  abs,
  cameraPosition,
  float,
  floor,
  fract,
  fwidth,
  hash,
  length,
  max,
  min,
  mix,
  normalWorld,
  positionWorld,
  pow,
  sin,
  smoothstep,
  step,
  texture,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { type OvalSpec, ovalPerimeter, ovalPoint, sweepOval } from '../oval';
import { type F1, type V3, type VenueUniforms, lin, tunnelMask } from './common';

export interface BowlLayout {
  oval: OvalSpec;
  /** outward offsets from the kerb: track outer edge, LED boards, stand front wall */
  trackEdge: number;
  boards: number;
  standFront: number;
}

const LOWER_ROWS = 22;
const UPPER_ROWS = 20;
const ROW_DEPTH = 0.8;
const LOWER_RISE = 0.42;
const UPPER_RISE = 0.55;
const WALL_H = 1.4;
const CARD_H = 1.7;
const SEAT_PITCH = 0.52;

export interface StandProfile {
  /** (d, z) of each row's tread front, lower tier then upper tier */
  rows: { d: number; z: number }[];
  upperWall: { d: number; z0: number; z1: number };
  back: { d: number; z: number };
  roof: { front: number; zUnder: number; zTop: number };
}

export function standProfile(front: number): StandProfile {
  const rows: { d: number; z: number }[] = [];
  let d = front + 1.5;
  let z = WALL_H;
  for (let i = 0; i < LOWER_ROWS; i++) {
    z += LOWER_RISE;
    rows.push({ d, z });
    d += ROW_DEPTH;
  }
  const dU = d + 1.6;
  const z0 = z;
  const z1 = z + 2.8;
  d = dU + 0.4;
  z = z1;
  for (let i = 0; i < UPPER_ROWS; i++) {
    z += UPPER_RISE;
    rows.push({ d, z });
    d += ROW_DEPTH;
  }
  return { rows, upperWall: { d: dU, z0, z1 }, back: { d, z: z + 3.4 }, roof: { front: front - 3.2, zUnder: z + 6.2, zTop: z + 8.6 } };
}

/** Stepped concrete profile (corners duplicated so treads and risers keep flat normals). */
function concreteProfile(front: number, P: StandProfile): [number, number][] {
  const out: [number, number][] = [];
  const seg = (a: [number, number], b: [number, number]) => out.push(a, b);
  seg([front, 0], [front, WALL_H]);
  seg([front, WALL_H], [front + 1.5, WALL_H]);
  let prevZ = WALL_H;
  for (let i = 0; i < LOWER_ROWS; i++) {
    const r = P.rows[i];
    seg([r.d, prevZ], [r.d, r.z]);
    seg([r.d, r.z], [r.d + ROW_DEPTH, r.z]);
    prevZ = r.z;
  }
  const w = P.upperWall;
  seg([P.rows[LOWER_ROWS - 1].d + ROW_DEPTH, prevZ], [w.d, prevZ]);
  seg([w.d, w.z0], [w.d, w.z1]);
  seg([w.d, w.z1], [w.d + 0.4, w.z1]);
  prevZ = w.z1;
  for (let i = LOWER_ROWS; i < P.rows.length; i++) {
    const r = P.rows[i];
    seg([r.d, prevZ], [r.d, r.z]);
    seg([r.d, r.z], [r.d + ROW_DEPTH, r.z]);
    prevZ = r.z;
  }
  seg([P.back.d, prevZ], [P.back.d, P.back.z]);
  return out;
}

export interface StandsBuild {
  group: Group;
  profile: StandProfile;
  /** lamp-ring lamp positions (world) and their aim, for glow sources */
  lamps: Vector3[];
  dispose(): void;
}

export interface StandsOptions {
  ribbon: Texture;
  screen: Texture;
  /** ribbon texture length in metres (scroll period) */
  ribbonLength: number;
  lowDetail: boolean;
}

/** Arc parameters (kerb) of the stand sections: aisles every AISLE metres of kerb arc. */
const AISLE = 7.2;
const VOM = 28.8;

export function buildStands(L: BowlLayout, u: VenueUniforms, opts: StandsOptions): StandsBuild {
  const o = L.oval;
  const group = new Group();
  group.name = 'venue:stands';
  const disposables: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T): T => (disposables.push(x), x);
  const P = standProfile(L.standFront);
  const zTop = P.back.z;
  const keepMask = tunnelMask(u, o, L.trackEdge);

  // spill light: the field's floodlit glow reaches the front rows, the roof shades the back
  const s = uv(1).x;
  const pool = mix(float(0.72), float(1.18), sin(s.mul(0.11).add(1.3)).mul(0.5).add(0.5).mul(sin(s.mul(0.047).add(0.4)).mul(0.4).add(0.6)));
  const spillAt = (z: F1): F1 => {
    const f = z.sub(WALL_H).div(zTop - WALL_H).clamp(0, 1);
    return mix(float(0.62), float(0.13), pow(f, float(0.75))).mul(pool) as F1;
  };
  const aisleU = fract(s.div(AISLE));
  const aisle = step(aisleU, 0.075);
  const vomSlot = fract(s.div(VOM).add(0.125));
  const vom = step(vomSlot, 0.11).mul(step(0.012, vomSlot));

  // ---- concrete terraces -------------------------------------------------------------
  const concreteGeo = keep(sweepOval(o, concreteProfile(L.standFront, P), { straightSteps: 6, arcSteps: 72 }));
  const concrete = keep(new MeshBasicNodeMaterial());
  concrete.name = 'stand:concrete';
  const z = positionWorld.z;
  const tread = step(0.5, normalWorld.z);
  const lowerVomRows = step(P.rows[7].z - 0.05, z).mul(step(z, P.rows[12].z + 0.05)).mul(step(z, P.upperWall.z0));
  const isVom = vom.mul(lowerVomRows);
  // painted step nosings on the stair aisles; vomitory mouths are dark tunnels with a warm glow
  const nosing = aisle.mul(tread).mul(step(0.8, fract(uv().y.mul(1.0))));
  let cc: V3 = lin('#62666d').mul(mix(float(0.55), float(1.0), tread));
  cc = mix(cc, lin('#c9b25a'), nosing.mul(0.6));
  cc = mix(cc, lin('#3d2a1a').mul(0.4), isVom);
  concrete.colorNode = cc.mul(spillAt(z)).mul(0.25);
  concrete.maskNode = keepMask.greaterThan(0.5);
  concrete.side = DoubleSide;
  const concreteMesh = new Mesh(concreteGeo, concrete);
  concreteMesh.name = 'stand:terraces';
  group.add(concreteMesh);

  // ---- crowd cards (one strip per row) ----------------------------------------------------
  const cardGeos: BufferGeometry[] = [];
  const rowsUsed = opts.lowDetail ? P.rows.filter((_, i) => i % 2 === 0) : P.rows;
  rowsUsed.forEach((r) => {
    const g = sweepOval(o, [
      [r.d + 0.28, r.z],
      [r.d + 0.28, r.z + CARD_H],
    ], { straightSteps: 6, arcSteps: 72, uv1y: P.rows.indexOf(r) });
    cardGeos.push(g);
  });
  const cardGeo = keep(mergeGeometries(cardGeos, false)!);
  cardGeos.forEach((g) => g.dispose());
  const crowd = keep(new MeshBasicNodeMaterial());
  crowd.name = 'stand:crowd';
  const row = uv(1).y;
  const vm = uv().y; // metres above the tread
  const cu = uv().x.div(SEAT_PITCH).add(hash(row.mul(17.3)).mul(3.0));
  const seatIdx = floor(cu);
  const lx = fract(cu).sub(0.5);
  const seed = hash(seatIdx.add(row.mul(1013.0)));
  const section = hash(floor(s.div(AISLE)).add(floor(row.div(7)).mul(131)));
  const occupied = step(mix(float(0.04), float(0.3), section.mul(section)), seed);
  const rowVom = step(float(7.5), row).mul(step(row, 12.5));
  const free = aisle.oneMinus().mul(vom.mul(rowVom).oneMinus());
  // a seated spectator: shoulders and torso, head, the odd one standing or waving
  const standing = step(0.965, hash(seed.mul(91.7)));
  const lean = hash(seed.mul(41.0)).sub(0.5).mul(0.12);
  const sx = abs(lx.sub(lean));
  const tall = hash(seed.mul(53.0)).mul(0.1).add(standing.mul(0.42));
  const shoulder = float(0.86).add(tall);
  const torsoW = mix(float(0.3), float(0.38), hash(seed.mul(7.7)));
  const torso = step(sx, torsoW.mul(smoothstep(shoulder.add(0.02), shoulder.sub(0.12), vm).mul(0.25).add(0.75)))
    .mul(step(0.3, vm))
    .mul(step(vm, shoulder));
  const headY = shoulder.add(0.17);
  const head = step(length(vec2(sx.mul(1.05), vm.sub(headY))), 0.12);
  const arm = standing.mul(step(0.5, hash(seed.mul(13.0)))).mul(step(abs(lx.sub(0.3)), 0.05)).mul(step(shoulder, vm)).mul(step(vm, shoulder.add(0.5)));
  const body = max(max(torso, head), arm).mul(occupied).mul(free);
  // empty seat: backrest and the front edge of the seat pan
  const seatBack = step(abs(lx), 0.4).mul(step(0.22, vm)).mul(step(vm, 0.62)).mul(free);
  const pal = ['#b8463c', '#3b62a8', '#d9cfb8', '#4f8f5a', '#d8a83a', '#2a2f3a', '#e8e8e6', '#7a4f9a', '#c46a2b', '#4a7f96'];
  const pick = hash(seed.mul(17.0)).mul(pal.length);
  let shirt: V3 = lin(pal[0]);
  for (let i = 1; i < pal.length; i++) shirt = mix(shirt, lin(pal[i]), step(i, pick));
  shirt = mix(shirt, vec3(0.12, 0.12, 0.13), 0.35).mul(mix(float(0.45), float(1.0), hash(seed.mul(29.0))));
  const skin = mix(lin('#8d5a3c'), lin('#2b1b12'), hash(seed.mul(23.0)));
  const hair = mix(lin('#1a1410'), lin('#6b5236'), step(0.8, hash(seed.mul(31.0))));
  const headCol = mix(skin, hair, step(headY.add(0.04), vm));
  const seatCol = mix(lin('#1d4fa0'), lin('#c5cad2'), step(0.82, section));
  let cardCol: V3 = mix(seatCol.mul(0.6), mix(shirt, headCol, head.mul(torso.oneMinus())), body);
  const spill = spillAt(positionWorld.z.add(0.0));
  // the row in front and the seat shade the lower body; heads and shoulders catch the light
  const ao = mix(float(0.35), float(1.0), smoothstep(0.25, 0.95, vm));
  cardCol = cardCol.mul(spill).mul(0.45).mul(ao).mul(mix(float(0.65), float(1.15), hash(seed.mul(3.1))));
  // phone screens and camera flashes (deterministic in broadcast time)
  const phone = step(0.982, hash(seed.mul(5.3))).mul(step(abs(lx.sub(lean).sub(0.1)), 0.045)).mul(step(abs(vm.sub(shoulder.sub(0.05))), 0.05)).mul(occupied).mul(free);
  const slot = floor(u.T.mul(7.0));
  const flash = step(0.9975, hash(seed.mul(11.0).add(slot.mul(0.618)))).mul(step(abs(lx.sub(lean)), 0.08)).mul(step(abs(vm.sub(shoulder)), 0.08)).mul(occupied).mul(free);
  cardCol = cardCol.add(vec3(0.55, 0.65, 0.95).mul(phone.mul(1.6))).add(vec3(1.0, 0.98, 0.95).mul(flash.mul(60)));
  // spectators right in front of a camera placed in the stand read as dark, out-of-focus
  // foreground heads (as on a real camera platform), not as lit cut-outs
  const camDist = length(positionWorld.sub(cameraPosition));
  cardCol = mix(cardCol.mul(0.05), cardCol, smoothstep(5.0, 16.0, camDist));
  crowd.colorNode = cardCol;
  const cover = max(max(body, seatBack), max(phone, flash));
  crowd.maskNode = cover.mul(keepMask).greaterThan(0.5);
  crowd.side = DoubleSide;
  const crowdMesh = new Mesh(cardGeo, crowd);
  crowdMesh.name = 'stand:crowd';
  group.add(crowdMesh);

  // ---- balustrades: glass on a steel rail at both tier fronts --------------------------------
  const glassMat = keep(new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide }));
  glassMat.colorNode = lin('#9fb4cc').mul(0.08);
  glassMat.opacityNode = float(0.22).mul(keepMask);
  const glassGeo = keep(
    mergeGeometries([
      sweepOval(o, [
        [L.standFront + 0.05, WALL_H],
        [L.standFront + 0.05, WALL_H + 1.05],
      ], { straightSteps: 6, arcSteps: 72 }),
      sweepOval(o, [
        [P.upperWall.d + 0.05, P.upperWall.z1],
        [P.upperWall.d + 0.05, P.upperWall.z1 + 1.05],
      ], { straightSteps: 6, arcSteps: 72 }),
    ])!,
  );
  const glass = new Mesh(glassGeo, glassMat);
  glass.renderOrder = 3;
  group.add(glass);
  const railMat = keep(new MeshStandardNodeMaterial({ color: 0xc8ccd2, metalness: 0.85, roughness: 0.28 }));
  railMat.maskNode = keepMask.greaterThan(0.5);
  const railProfile = (d: number, zz: number): [number, number][] => [
    [d - 0.03, zz],
    [d - 0.03, zz + 0.05],
    [d + 0.03, zz + 0.05],
    [d + 0.03, zz],
  ];
  const railGeo = keep(
    mergeGeometries([
      sweepOval(o, railProfile(L.standFront + 0.05, WALL_H + 1.05), { straightSteps: 6, arcSteps: 72 }),
      sweepOval(o, railProfile(P.upperWall.d + 0.05, P.upperWall.z1 + 1.05), { straightSteps: 6, arcSteps: 72 }),
    ])!,
  );
  group.add(new Mesh(railGeo, railMat));

  // ---- LED fascia ribbon on the upper tier's front wall ------------------------------------
  const fasciaGeo = keep(
    sweepOval(o, [
      [P.upperWall.d - 0.02, P.upperWall.z0 + 0.7],
      [P.upperWall.d - 0.02, P.upperWall.z1 - 0.35],
    ], { straightSteps: 6, arcSteps: 72 }),
  );
  const fascia = keep(new MeshBasicNodeMaterial());
  const fasciaH = P.upperWall.z1 - 0.35 - (P.upperWall.z0 + 0.7);
  fascia.colorNode = ledFace(opts.ribbon, vec2(uv().x.negate().add(u.T.mul(1.1)).div(opts.ribbonLength), uv().y.div(fasciaH)), uv(), 1.15);
  fascia.maskNode = keepMask.greaterThan(0.5);
  fascia.side = DoubleSide;
  const fasciaMesh = new Mesh(fasciaGeo, fascia);
  fasciaMesh.name = 'stand:fascia';
  group.add(fasciaMesh);

  // ---- roof: soffit with trusses, front fascia, top ------------------------------------------
  const R = P.roof;
  const roofGeo = keep(
    sweepOval(o, [
      [P.back.d, P.back.z],
      [R.front, R.zUnder],
      [R.front, R.zUnder],
      [R.front, R.zTop],
      [R.front, R.zTop],
      [P.back.d + 0.5, P.back.z + 1.6],
    ], { straightSteps: 6, arcSteps: 72 }),
  );
  const roofMat = keep(new MeshBasicNodeMaterial({ side: DoubleSide }));
  const truss = step(0.93, fract(uv(1).x.div(3.6))).mul(step(normalWorld.z, -0.2));
  const under = step(normalWorld.z, -0.2);
  const roofCol = mix(lin('#15181d'), lin('#2a2e35'), truss).mul(mix(float(0.35), float(0.8), under));
  // the front fascia catches a little light from the lamp row
  const fasciaGlow = step(abs(normalWorld.z), 0.3).mul(0.25);
  roofMat.colorNode = roofCol.mul(float(0.55).add(fasciaGlow));
  roofMat.maskNode = keepMask.greaterThan(0.5);
  const roof = new Mesh(roofGeo, roofMat);
  roof.name = 'stand:roof';
  group.add(roof);

  // ---- lamp ring under the roof's front edge ----------------------------------------------
  const per = ovalPerimeter(o);
  const nLamps = Math.floor(per / 3.2);
  const lampGeo = keep(new BoxGeometry(0.9, 0.45, 0.32));
  const lampMat = keep(new MeshBasicNodeMaterial());
  lampMat.colorNode = vec3(1.0, 0.96, 0.88).mul(9);
  lampMat.fog = false;
  const lampMesh = new InstancedMesh(lampGeo, lampMat, nLamps);
  const housingGeo = keep(new BoxGeometry(1.05, 0.62, 0.5));
  const housingMat = keep(new MeshStandardNodeMaterial({ color: 0x23262c, metalness: 0.6, roughness: 0.45 }));
  const housing = new InstancedMesh(housingGeo, housingMat, nLamps);
  const lamps: Vector3[] = [];
  const m = new Matrix4();
  const q = new Quaternion();
  const one = new Vector3(1, 1, 1);
  for (let i = 0; i < nLamps; i++) {
    const p = ovalPoint(o, (i + 0.5) * (per / nLamps), R.front + 0.6);
    const pos = new Vector3(p.x, p.y, R.zUnder - 0.35);
    // face the field (inward) and tilt down
    const yaw = Math.atan2(-p.ny, -p.nx);
    q.setFromAxisAngle(new Vector3(0, 0, 1), yaw);
    q.multiply(new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), 0.55));
    m.compose(pos, q, one);
    lampMesh.setMatrixAt(i, m);
    m.compose(pos.clone().addScaledVector(new Vector3(p.nx, p.ny, 0), 0.12).setZ(pos.z + 0.05), q, one);
    housing.setMatrixAt(i, m);
    lamps.push(pos);
  }
  lampMesh.instanceMatrix.needsUpdate = true;
  housing.instanceMatrix.needsUpdate = true;
  lampMesh.computeBoundingSphere();
  housing.computeBoundingSphere();
  housing.name = 'stand:lampHousing';
  lampMesh.name = 'stand:lamps';
  group.add(lampMesh, housing);

  // ---- giant video screen above the far bend -------------------------------------------------
  const sApex = 2 * o.a + (Math.PI * o.r) / 2;
  const sp = ovalPoint(o, sApex, P.rows[LOWER_ROWS + 6].d);
  const scrW = 26;
  const scrH = 11;
  const scrGeo = keep(new PlaneGeometry(scrW, scrH));
  const scrMat = keep(new MeshBasicNodeMaterial());
  scrMat.colorNode = ledFace(opts.screen, uv(), uv().mul(vec2(scrW, scrH)), 1.25, 0.05);
  const screen = new Mesh(scrGeo, scrMat);
  // plane faces +z; stand it up facing the field (-normal)
  screen.quaternion.setFromRotationMatrix(new Matrix4().makeBasis(new Vector3(sp.ny, -sp.nx, 0), new Vector3(0, 0, 1), new Vector3(-sp.nx, -sp.ny, 0)));
  const zScr = P.rows[LOWER_ROWS + 6].z + scrH / 2 + 1.2;
  screen.position.set(sp.x, sp.y, zScr);
  screen.name = 'venue:screen';
  const frameGeo = keep(new BoxGeometry(scrW + 0.8, scrH + 0.8, 0.6));
  const frame = new Mesh(frameGeo, housingMat);
  frame.quaternion.copy(screen.quaternion);
  frame.position.set(sp.x + sp.nx * 0.35, sp.y + sp.ny * 0.35, zScr);
  group.add(screen, frame);

  return {
    group,
    profile: P,
    lamps,
    dispose() {
      disposables.forEach((d) => d.dispose());
      group.removeFromParent();
    },
  };
}

/**
 * LED face: content texture (at `tuv`) through a pixel grid laid out in metres (`grid`),
 * emissive capped so white panels do not clip, grid faded to its mean at distance (no moire).
 */
export function ledFace(tex: Texture, tuv: Node<'vec2'>, grid: Node<'vec2'>, gain: number, pitch = 0.03): V3 {
  const c = texture(tex, tuv).rgb;
  const pg = grid.div(pitch);
  const cell = fract(pg).sub(0.5);
  const dot = smoothstep(0.5, 0.25, length(cell));
  const fw = max(fwidth(pg.x), fwidth(pg.y));
  const mask = mix(dot.mul(1.45).add(0.12), float(0.7), smoothstep(0.3, 0.7, fw));
  return min(c.mul(mask).mul(gain), vec3(2.0, 2.0, 2.0)) as V3;
}
