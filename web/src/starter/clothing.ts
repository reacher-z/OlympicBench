// The official's tailored kit, modelled as cloth meshes fitted to the G1 at runtime:
// single-breasted red wool blazer (body shell with V opening and cutaway fronts, notched
// lapels and collar, set-in sleeves with shoulder and elbow caps, gilt buttons, pocket flaps,
// breast-pocket welt with square), white shirt with collar and cuffs, striped silk tie, and a
// six-panel white cap with peak. Each piece is parented to the body it moves with.
import {
  Color,
  CylinderGeometry,
  DoubleSide,
  MeshPhysicalNodeMaterial,
  type Material,
  Mesh,
  type Object3D,
  PropertyBinding,
  SphereGeometry,
  Vector3,
} from 'three/webgpu';
import { uniform } from 'three/tsl';
import { isVisibleGeom } from '../core/geoms';
import type { RobotAssets } from '../robot/rig';
import { Cloud, type P2, angleForY, geomMatrix, hull2d, loft, polarRing, resampleArc, ringPoint3, smoothRing } from './fit';
import { type FloatUniform, cottonMaterial, fabricMaterial, goldMaterial, tieMaterial } from './materials';
import type { OfficialRig } from './rig';

export interface Garment {
  body: string;
  object: Object3D;
}

export interface KitMaterials {
  wool: Material;
  /** lapels, collar, flaps: the same cloth without the body's seam lines */
  woolTrim: Material;
  /** sleeve cloth per side and segment (creases follow that side's elbow) */
  sleeve: Record<'left' | 'right', { upper: Material; fore: Material; bend: FloatUniform }>;
  shirt: Material;
  cap: Material;
  capBill: Material;
  capUnder: Material;
  capBand: Material;
  tie: Material;
  gold: Material;
  trousers: Material;
  belt: Material;
  dispose(): void;
}

const RED = '#8a1420';
const RED_SHEEN = '#ff6d5e';
const LINING = '#3c070d';

export function createKitMaterials(): KitMaterials {
  const wool = fabricMaterial({ color: RED, sheen: RED_SHEEN, lining: LINING, twill: 520, seams: [0.5, 0.26, 0.74] });
  const woolTrim = fabricMaterial({ color: RED, sheen: RED_SHEEN, lining: LINING, twill: 520, folds: 0.4 });
  const sleeveSide = () => {
    const bend = uniform(0) as unknown as FloatUniform;
    // upper sleeve runs along the shoulder-yaw z axis down to the elbow, the forearm along
    // the elbow x axis; the actual joint stations are set by buildKit (uniform-free consts)
    return { bend, upper: null as unknown as Material, fore: null as unknown as Material };
  };
  const sleeve = { left: sleeveSide(), right: sleeveSide() };
  const shirt = cottonMaterial('#f3f1ec');
  // navy officials' cap: reads as a cap (not a white dome) against the red blazer
  const cap = cottonMaterial('#1b2846', { panels: 6, seamDark: 0.35 });
  const capBill = cottonMaterial('#1b2846', { stitchRows: [0.35, 0.5, 0.65, 0.8], seamDark: 0.4 });
  // cotton sheen tinted to the dye: a white sheen lobe greys the navy out under the key
  for (const m of [cap, capBill]) {
    m.sheen = 0.25;
    m.sheenColor = new Color('#3a4a72');
  }
  const capUnder = cottonMaterial('#22302a');
  const capBand = cottonMaterial('#8d8a84', { side: DoubleSide });
  const tie = tieMaterial();
  const trousers = fabricMaterial({ color: '#171a22', sheen: '#5d6678', roughness: 0.82, twill: 600, seams: [0.25, 0.75], folds: 0.8 });
  const gold = goldMaterial();
  const belt = new MeshPhysicalNodeMaterial({ color: new Color('#0d0c0c'), roughness: 0.38, metalness: 0, clearcoat: 0.4, clearcoatRoughness: 0.3 });
  const fixed = [wool, woolTrim, shirt, cap, capBill, capUnder, capBand, tie, gold, trousers, belt];
  return {
    wool,
    woolTrim,
    sleeve,
    shirt,
    cap,
    capBill,
    capUnder,
    capBand,
    tie,
    gold,
    trousers,
    belt,
    dispose: () => {
      fixed.forEach((m) => m.dispose());
      for (const sd of [sleeve.left, sleeve.right]) {
        sd.upper?.dispose();
        sd.fore?.dispose();
      }
    },
  };
}

/** Sleeve cloth with elbow creases at `at` along the segment's axis. */
function sleeveMaterial(bend: FloatUniform, axis: 'x' | 'z', at: number, dir: 1 | -1): Material {
  return fabricMaterial({ color: RED, sheen: RED_SHEEN, lining: LINING, twill: 520, seams: [0.0], crease: { bend, axis, at, span: 0.055, dir } });
}

const meshKey = (name: string) => PropertyBinding.sanitizeNodeName(name);

/** Mesh vertices (or primitive boxes) of `bodies` expressed in the frame of body `frame`. */
function cloudOf(rig: OfficialRig, assets: RobotAssets | null, frame: string, bodies: string[], filter?: (meshName: string) => boolean): Cloud {
  const cloud = new Cloud();
  for (const name of bodies) {
    if (!rig.has(name)) continue;
    const rel = rig.relative(frame, name);
    const body = rig.entrant.kin.body(rig.bodyId(name));
    for (const g of body?.geoms ?? []) {
      if (!isVisibleGeom(g)) continue;
      if (filter && !filter(g.mesh ?? g.name)) continue;
      const m = rel.clone().multiply(geomMatrix(g));
      const geo = g.type === 'mesh' && g.mesh ? assets?.meshes.get(meshKey(g.mesh)) : undefined;
      if (geo) cloud.addGeometry(geo, m, 2);
      else cloud.addBox([g.size[0] || 0.03, g.size[1] || 0.03, g.size[2] || 0.03], m);
    }
  }
  return cloud;
}

const smooth01 = (x: number) => {
  const t = Math.min(1, Math.max(0, x));
  return t * t * (3 - 2 * t);
};

// ------------------------------------------------------------------------------- blazer

interface BodyShell {
  zs: number[];
  rings: number[][];
  c: P2;
  /** half-width of the front opening at height z */
  open(z: number): number;
  zButton: number;
  zNeck: number;
}

const M = 128; // polar samples per ring

function fitBodyShell(rig: OfficialRig, assets: RobotAssets | null): BodyShell {
  const torso = cloudOf(rig, assets, 'torso_link', ['torso_link'], (n) => n !== 'head_link');
  const head = cloudOf(rig, assets, 'torso_link', ['torso_link'], (n) => n === 'head_link');
  const hips = cloudOf(rig, assets, 'torso_link', ['pelvis', 'waist_yaw_link', 'waist_roll_link', 'left_hip_pitch_link', 'right_hip_pitch_link']);
  const shoulders = cloudOf(rig, assets, 'torso_link', ['left_shoulder_pitch_link', 'right_shoulder_pitch_link']);
  const c: P2 = [0.008, 0];
  const zHem = -0.172;
  const zTop = 0.262;
  const zNeck = 0.298;
  const zs: number[] = [];
  const rings: number[][] = [];
  const zButton = 0.1;
  for (let z = zHem; z <= zTop + 1e-9; z += 0.0105) {
    const pts = torso.slab(0, 1, 2, Math.max(z, 0.0), 0.016);
    if (z < 0.04) pts.push(...hips.slab(0, 1, 2, Math.max(-0.07, Math.min(z, 0.02)), 0.03));
    if (z > 0.236) pts.push(...shoulders.slab(0, 1, 2, z, 0.02));
    const clearance = z > 0.22 ? 0.011 : 0.013;
    zs.push(z);
    rings.push(smoothRing(polarRing(hull2d(pts), c, M, clearance), 3));
  }
  // drape: cloth falls from the chest; going down it narrows at most ~30% of the drop
  for (let k = rings.length - 2; k >= 0; k--) {
    const dz = zs[k + 1] - zs[k];
    for (let j = 0; j < M; j++) rings[k][j] = Math.max(rings[k][j], rings[k + 1][j] - 0.3 * dz);
  }
  // slight skirt flare over the hips (sides more than front and back)
  for (let k = 0; k < rings.length; k++) {
    const f = smooth01((-0.04 - zs[k]) / 0.1);
    for (let j = 0; j < M; j++) {
      const th = (2 * Math.PI * j) / M;
      rings[k][j] += 0.003 * f * Math.abs(Math.sin(th));
    }
  }
  // waist suppression: ~8% in at the button line, mostly at the side seams and back darts
  for (let k = 0; k < rings.length; k++) {
    const bell = Math.exp(-Math.pow((zs[k] - zButton + 0.01) / 0.065, 2));
    for (let j = 0; j < M; j++) {
      const th = (2 * Math.PI * j) / M;
      rings[k][j] *= 1 - 0.1 * bell * (0.3 + 0.7 * Math.abs(Math.sin(th)));
    }
  }
  // vertical smoothing
  for (let pass = 0; pass < 2; pass++) {
    const prev = rings.map((r) => r.slice());
    for (let k = 1; k < rings.length - 1; k++) {
      for (let j = 0; j < M; j++) rings[k][j] = 0.25 * prev[k - 1][j] + 0.5 * prev[k][j] + 0.25 * prev[k + 1][j];
    }
  }
  // yoke: from the shoulder line up to a neck ring fitted round the head base
  const neck = smoothRing(polarRing(hull2d(head.slab(0, 1, 2, 0.292, 0.012)), c, M, 0.008), 3);
  const top = rings[rings.length - 1];
  const yokeZ = [0.27, 0.278, 0.285, 0.2905, 0.295, zNeck];
  for (const z of yokeZ) {
    const f = smooth01((z - zTop) / (zNeck - zTop));
    const w = Math.pow(f, 0.8);
    zs.push(z);
    rings.push(top.map((r, j) => r * (1 - w) + Math.max(neck[j], 0.05) * w));
  }
  const open = (z: number) => {
    if (z >= zButton) return 0.003 + 0.05 * Math.pow((z - zButton) / (zNeck - zButton), 1.1);
    return 0.003 + 0.036 * Math.pow((zButton - z) / (zButton - zHem), 1.6);
  };
  return { zs, rings, c, open, zButton, zNeck };
}

function shellMesh(s: BodyShell, mat: Material): Mesh {
  const N = 96;
  const rows: Vector3[][] = [];
  s.zs.forEach((z, k) => {
    const r = s.rings[k];
    const y = s.open(z);
    const a0 = angleForY(r, s.c, y);
    const a1 = 2 * Math.PI + angleForY(r, s.c, -y);
    rows.push(resampleArc(r, s.c, a0, a1, N).map((th) => ringPoint3(r, s.c, th, z)));
  });
  // turned-up hem so the lining reads from below
  const hem = rows[0].map((p) => new Vector3(s.c[0] + (p.x - s.c[0]) * 0.965, p.y * 0.965, p.z + 0.012));
  rows.unshift(hem);
  const mesh = new Mesh(loft({ rows }), mat);
  mesh.name = 'blazer:body';
  return mesh;
}

/** Strip of cloth lying on the shell next to the front opening (lapel), one side. */
function lapelMesh(s: BodyShell, side: 1 | -1, mat: Material, z0: number, z1: number, width: (u: number) => number, lift: number): Mesh {
  const rows: Vector3[][] = [];
  const cols = 5;
  const steps = 14;
  for (let i = 0; i <= steps; i++) {
    const z = z0 + ((z1 - z0) * i) / steps;
    const k = Math.max(0, s.zs.findIndex((zz) => zz >= z));
    const r = s.rings[Math.min(k, s.rings.length - 1)];
    const yEdge = s.open(z) * side;
    const th0 = angleForY(r, s.c, yEdge);
    const w = width(i / steps);
    const row: Vector3[] = [];
    for (let j = 0; j < cols; j++) {
      const d = (w * j) / (cols - 1);
      // walk along the ring away from the opening: arc ~ radius * dTheta
      const rr = r[Math.round(((th0 / (2 * Math.PI)) * M + M) % M)] || 0.1;
      const th = th0 + (side * d) / rr;
      const roll = 0.0022 * Math.sin((Math.PI * j) / (cols - 1)) - 0.0018 * (j / (cols - 1));
      row.push(ringPoint3(r, s.c, th, z, lift + roll));
    }
    rows.push(side > 0 ? row : row.reverse());
  }
  const mesh = new Mesh(loft({ rows }), mat);
  mesh.name = `blazer:lapel:${side > 0 ? 'L' : 'R'}`;
  return mesh;
}

/** Collar band round the back of the neck: stand + fall, joining the lapel tops. */
function collarMesh(s: BodyShell, mat: Material): Mesh {
  const r = s.rings[s.rings.length - 1];
  const N = 64;
  const y = s.open(s.zNeck) + 0.004;
  const a0 = angleForY(r, s.c, y);
  const a1 = 2 * Math.PI + angleForY(r, s.c, -y);
  const ths = resampleArc(r, s.c, a0, a1, N);
  const prof: [number, number][] = [
    [-0.012, 0.004],
    [0.008, 0.002],
    [0.026, 0.004],
    [0.031, 0.01],
    [0.018, 0.017],
    [-0.004, 0.021],
  ];
  const rows = prof.map(([dz, off]) =>
    ths.map((th, i) => {
      // collar points drop toward the front so they meet the lapels
      const front = Math.pow(Math.abs(Math.cos((Math.PI * i) / (N - 1))), 6);
      return ringPoint3(r, s.c, th, s.zNeck + dz - 0.03 * front, off);
    }),
  );
  const mesh = new Mesh(loft({ rows }), mat);
  mesh.name = 'blazer:collar';
  return mesh;
}

function shirtFront(s: BodyShell, mat: Material): Mesh {
  const rows: Vector3[][] = [];
  for (let k = 0; k < s.zs.length; k++) {
    const z = s.zs[k];
    // the shirt fills the cutaway below the button down to the trousers' belt
    if (z < -0.012) continue;
    const r = s.rings[k];
    const y = Math.min(0.085, s.open(z) + 0.022);
    const a0 = angleForY(r, s.c, -y);
    const a1 = angleForY(r, s.c, y);
    rows.push(resampleArc(r, s.c, a0, a1, 12).map((th) => ringPoint3(r, s.c, th, z, -0.006)));
  }
  // stand collar of the shirt round the neck
  const r = s.rings[s.rings.length - 1];
  const a0 = angleForY(r, s.c, -0.07);
  const a1 = angleForY(r, s.c, 0.07);
  rows.push(resampleArc(r, s.c, a0, a1, 12).map((th) => ringPoint3(r, s.c, th, s.zNeck + 0.006, -0.002)));
  const mesh = new Mesh(loft({ rows }), mat);
  mesh.name = 'shirt:front';
  return mesh;
}

/**
 * Shirt collar standing round the neck inside the jacket collar (open a finger's width at
 * the front for the tie knot), and a yoke closing the gap down to the head's neck flange.
 */
function shirtCollar(s: BodyShell, mat: Material, neckFlange: number[] | null): Mesh[] {
  const r = s.rings[s.rings.length - 1];
  const N = 72;
  const y = 0.011;
  const a0 = angleForY(r, s.c, y);
  const a1 = 2 * Math.PI + angleForY(r, s.c, -y);
  const ths = resampleArc(r, s.c, a0, a1, N);
  const prof: [number, number, number][] = [
    [-0.008, 0.97, 0],
    [0.006, 0.93, 0],
    [0.019, 0.88, 0],
    [0.024, 0.885, 0.002],
  ];
  const rows = prof.map(([dz, k, off]) =>
    ths.map((th) => {
      const p = ringPoint3(r, s.c, th, s.zNeck + dz, off);
      return new Vector3(s.c[0] + (p.x - s.c[0]) * k, p.y * k, p.z);
    }),
  );
  const collar = new Mesh(loft({ rows }), mat);
  collar.name = 'shirt:collar';
  const out = [collar];
  if (neckFlange) {
    const M2 = r.length;
    const inner: Vector3[] = [];
    const outer: Vector3[] = [];
    for (let j = 0; j < M2; j += 2) {
      const th = (2 * Math.PI * j) / M2;
      const ro = r[j] * 0.96;
      const ri = Math.min(neckFlange[j], ro - 0.004);
      outer.push(new Vector3(s.c[0] + ro * Math.cos(th), ro * Math.sin(th), s.zNeck - 0.006));
      inner.push(new Vector3(s.c[0] + ri * Math.cos(th), ri * Math.sin(th), s.zNeck - 0.004));
    }
    const yoke = new Mesh(loft({ rows: [outer, inner], closed: true, flip: true }), mat);
    yoke.name = 'shirt:yoke';
    out.push(yoke);
  }
  return out;
}

function tieMesh(s: BodyShell, mat: Material): Mesh {
  const rows: Vector3[][] = [];
  const z0 = s.zButton + 0.012;
  const z1 = s.zNeck - 0.008;
  const steps = 12;
  for (let i = 0; i <= steps; i++) {
    const u = i / steps;
    const z = z0 + (z1 - z0) * u;
    const k = Math.max(0, s.zs.findIndex((zz) => zz >= z));
    const r = s.rings[Math.min(k, s.rings.length - 1)];
    const knot = smooth01((u - 0.82) / 0.1);
    const w = 0.011 + 0.006 * (1 - u) - 0.002 * u + 0.005 * knot;
    const off = -0.003 + 0.0025 * knot;
    const a = angleForY(r, s.c, -w);
    const b = angleForY(r, s.c, w);
    rows.push([a, (a + b) / 2, b].map((th, j) => ringPoint3(r, s.c, th, z, off + (j === 1 ? 0.0012 : 0))));
  }
  const mesh = new Mesh(loft({ rows }), mat);
  mesh.name = 'shirt:tie';
  return mesh;
}

/** Flap / welt lying on the shell: a little curved plate between y0..y1 at height z. */
function flapMesh(s: BodyShell, mat: Material, y0: number, y1: number, z: number, h: number, slant: number, lift: number): Mesh {
  const rows: Vector3[][] = [];
  for (let i = 0; i <= 3; i++) {
    const zz = z - (h * i) / 3;
    const k = Math.max(0, s.zs.findIndex((q) => q >= zz));
    const r = s.rings[Math.min(k, s.rings.length - 1)];
    const row: Vector3[] = [];
    for (let j = 0; j <= 6; j++) {
      const y = y0 + ((y1 - y0) * j) / 6;
      const th = angleForY(r, s.c, y);
      const p = ringPoint3(r, s.c, th, zz + slant * (y - y0), lift + 0.0008 * (3 - i));
      row.push(p);
    }
    rows.push(row);
  }
  return new Mesh(loft({ rows }), mat);
}

function frontPoint(s: BodyShell, y: number, z: number, lift: number): Vector3 {
  const k = Math.max(0, s.zs.findIndex((q) => q >= z));
  const r = s.rings[Math.min(k, s.rings.length - 1)];
  return ringPoint3(r, s.c, angleForY(r, s.c, y), z, lift);
}

function button(mat: Material, at: Vector3, normal: Vector3, radius = 0.0062): Mesh {
  const geo = new CylinderGeometry(radius, radius * 0.92, 0.0028, 20);
  geo.rotateX(Math.PI / 2); // axis along +z
  const mesh = new Mesh(geo, mat);
  mesh.position.copy(at);
  mesh.lookAt(at.clone().add(normal));
  return mesh;
}

// ------------------------------------------------------------------------------ sleeves

interface Tube {
  /** axis index of the tube's length (0 = x, 2 = z) */
  axis: 0 | 2;
  stations: number[];
  centers: P2[];
  /** semi-axes of the (super)elliptic section */
  rx: number[];
  ry: number[];
}

const TUBE_N = 2.6; // superellipse exponent of sleeve sections (a softened rectangle)

/**
 * Fits a sleeve along `axis` to a point cloud: per station a superelliptic section that
 * contains the convex-hull slice plus clearance. Stations with `round(s)` true get a circle
 * about the axis instead (where a joint spins inside the sleeve).
 */
function fitTube(cloud: Cloud, axis: 0 | 2, from: number, to: number, clearance: number, minR: number, round: (s: number) => boolean = () => false): Tube {
  const [a, b] = axis === 2 ? [0, 1] : [1, 2];
  const t: Tube = { axis, stations: [], centers: [], rx: [], ry: [] };
  const n = 10;
  for (let i = 0; i < n; i++) {
    const s = from + ((to - from) * i) / (n - 1);
    const h = hull2d(cloud.slab(a, b, axis, s, 0.012));
    let c: P2 = [0, 0];
    let rx = minR;
    let ry = minR;
    if (h.length >= 3) {
      if (round(s)) {
        let r = 0;
        for (const p of h) r = Math.max(r, Math.hypot(p[0], p[1]));
        rx = ry = Math.max(minR, r + clearance);
      } else {
        const xs = h.map((p) => p[0]);
        const ys = h.map((p) => p[1]);
        c = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
        const ha = Math.max(0.012, (Math.max(...xs) - Math.min(...xs)) / 2);
        const hb = Math.max(0.012, (Math.max(...ys) - Math.min(...ys)) / 2);
        let k = 1;
        for (const p of h) k = Math.max(k, Math.pow(Math.pow(Math.abs(p[0] - c[0]) / ha, TUBE_N) + Math.pow(Math.abs(p[1] - c[1]) / hb, TUBE_N), 1 / TUBE_N));
        rx = Math.max(minR, ha * k + clearance);
        ry = Math.max(minR, hb * k + clearance);
      }
    }
    t.stations.push(s);
    t.centers.push(c);
    t.rx.push(rx);
    t.ry.push(ry);
  }
  // cloth does not hug: no section much smaller than its neighbours, then smooth
  for (let pass = 0; pass < 3; pass++) {
    for (let i = 1; i < n - 1; i++) {
      t.rx[i] = Math.max(t.rx[i], 0.5 * (t.rx[i - 1] + t.rx[i + 1]));
      t.ry[i] = Math.max(t.ry[i], 0.5 * (t.ry[i - 1] + t.ry[i + 1]));
      t.centers[i] = [0.5 * t.centers[i][0] + 0.25 * (t.centers[i - 1][0] + t.centers[i + 1][0]), 0.5 * t.centers[i][1] + 0.25 * (t.centers[i - 1][1] + t.centers[i + 1][1])];
    }
  }
  return t;
}

function tubeMesh(t: Tube, mat: Material, scale = 1, extra = 0): Mesh {
  const seg = 32;
  const e = 2 / TUBE_N;
  const rows = t.stations.map((s, i) => {
    const [cx, cy] = t.centers[i];
    const rx = t.rx[i] * scale + extra;
    const ry = t.ry[i] * scale + extra;
    return Array.from({ length: seg }, (_, j) => {
      const th = (2 * Math.PI * j) / seg;
      const c = Math.cos(th);
      const sn = Math.sin(th);
      const a = cx + rx * Math.sign(c) * Math.pow(Math.abs(c), e);
      const b = cy + ry * Math.sign(sn) * Math.pow(Math.abs(sn), e);
      return t.axis === 2 ? new Vector3(a, b, s) : new Vector3(s, a, b);
    });
  });
  return new Mesh(loft({ rows, closed: true, flip: t.axis === 2 }), mat);
}

const tubeR = (t: Tube, i: number) => Math.max(t.rx[i], t.ry[i]);

function ballMesh(mat: Material, r: number, at: Vector3, squash: [number, number, number] = [1, 1, 1]): Mesh {
  const geo = new SphereGeometry(r, 28, 18);
  geo.scale(...squash);
  const uv = geo.getAttribute('uv');
  geo.setAttribute('uv1', uv.clone());
  const mesh = new Mesh(geo, mat);
  mesh.position.copy(at);
  return mesh;
}

/** Superellipsoid pad (exponent n > 2 squares it off), scaled per axis. */
function padMesh(mat: Material, r: number, at: Vector3, scale: [number, number, number], n: number): Mesh {
  const geo = new SphereGeometry(r, 32, 20);
  const pos = geo.getAttribute('position');
  const v = new Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).divideScalar(r);
    const k = Math.pow(Math.pow(Math.abs(v.x), n) + Math.pow(Math.abs(v.y), n) + Math.pow(Math.abs(v.z), n), -1 / n);
    v.multiplyScalar(k * r);
    pos.setXYZ(i, v.x * scale[0], v.y * scale[1], v.z * scale[2]);
  }
  geo.computeVertexNormals();
  geo.setAttribute('uv1', geo.getAttribute('uv').clone());
  const mesh = new Mesh(geo, mat);
  mesh.position.copy(at);
  return mesh;
}

// ---------------------------------------------------------------------------------- cap

function capMeshes(rig: OfficialRig, assets: RobotAssets | null, mats: KitMaterials): Object3D[] {
  const head = cloudOf(rig, assets, 'torso_link', ['torso_link'], (n) => n === 'head_link');
  const c: P2 = [0.004, 0];
  const zs = head.pts.filter((_, i) => i % 3 === 2);
  const top = zs.length ? Math.max(...zs) : 0.487;
  // band line: level at the front, ~1 cm lower at the back (the way a cap sits)
  const zFront = top - 0.06;
  const tilt = 0.011;
  const zBand = (th: number) => zFront - tilt * 0.5 * (1 - Math.cos(th));
  const base = smoothRing(polarRing(hull2d(head.slab(0, 1, 2, zFront + 0.012, 0.016)), c, M, 0.007), 4);
  // head section radii every 4 mm up to the top, so the crown never cuts into the head
  const headRings: { z: number; r: number[] }[] = [];
  for (let z = zFront - 0.012; z <= top + 1e-6; z += 0.004) {
    const pts = head.slab(0, 1, 2, z, 0.0025);
    if (pts.length >= 3) headRings.push({ z, r: polarRing(hull2d(pts), c, M, 0.0045) });
  }
  const headR = (z: number, j: number) => {
    let best = 0;
    for (const h of headRings) if (Math.abs(h.z - z) <= 0.004) best = Math.max(best, h.r[j]);
    return best;
  };
  const apex = top + 0.007;
  const NU = 72;
  const NV = 18;
  const ringIdx = (j: number) => Math.round((j / NU) * M) % M;
  const crownRows: Vector3[][] = [];
  for (let i = 0; i <= NV; i++) {
    const v = i / NV;
    const row: Vector3[] = [];
    for (let j = 0; j < NU; j++) {
      const th = (2 * Math.PI * j) / NU;
      const zb = zBand(th);
      const H = apex - zb;
      // structured front panels stand fuller (squarer profile); the back rounds off
      const n = 2.05 + 0.55 * Math.max(0, Math.cos(th));
      const phi = v * (Math.PI / 2);
      const kr = Math.pow(Math.cos(phi), 2 / n);
      const kz = Math.pow(Math.sin(phi), 2 / n);
      const z = zb + H * kz;
      // the crown leans back a little: the button sits behind the band's centre
      const cx = c[0] - 0.01 * kz;
      let r = base[ringIdx(j)] * kr;
      r = Math.max(r, headR(z, ringIdx(j)));
      row.push(new Vector3(cx + r * Math.cos(th), r * Math.sin(th), z));
    }
    crownRows.push(row);
  }
  const crown = new Mesh(loft({ rows: crownRows, closed: true }), mats.cap);
  crown.name = 'cap:crown';
  const buttonTop = ballMesh(mats.cap, 0.0068, new Vector3(c[0] - 0.01, 0, apex + 0.0015), [1, 1, 0.45]);
  buttonTop.name = 'cap:button';
  // sweatband inside the band line
  const band = new Mesh(
    loft({
      rows: [0, 0.01].map((dz) =>
        Array.from({ length: NU }, (_, j) => {
          const th = (2 * Math.PI * j) / NU;
          const rr = base[ringIdx(j)] - 0.0015;
          return new Vector3(c[0] + rr * Math.cos(th), rr * Math.sin(th), zBand(th) + dz);
        }),
      ),
      closed: true,
    }),
    mats.capBand,
  );
  band.name = 'cap:sweatband';
  // bill: a D-shaped visor ~9 cm long off the front, cambered ~15 deg down and curved
  // across (edges lower), with a top, an underside and a stitched edge
  const L = 0.092;
  const reachAngle = 1.12;
  const camber = Math.tan((15 * Math.PI) / 180);
  const NS = 24;
  const NT = 8;
  const billPoint = (sv: number, t: number, dz: number): Vector3 => {
    const th = sv * reachAngle;
    const j = Math.round((((th / (2 * Math.PI)) * M) % M + M) % M);
    const rr = base[j] + 0.0012;
    const root = new Vector3(c[0] + rr * Math.cos(th), rr * Math.sin(th), zBand(th));
    const reach = L * Math.pow(Math.max(0, 1 - sv * sv), 0.5);
    const dir = new Vector3(Math.cos(th) * 0.3 + 0.7, Math.sin(th) * 0.28, 0).normalize();
    return root
      .addScaledVector(dir, reach * t)
      .add(new Vector3(0, 0, -0.0015 - reach * t * camber - 0.017 * sv * sv * t + dz));
  };
  const billRows = (dz: number) =>
    Array.from({ length: NT + 1 }, (_, i) => Array.from({ length: NS + 1 }, (_, j) => billPoint(-1 + (2 * j) / NS, i / NT, dz)));
  const billTop = new Mesh(loft({ rows: billRows(0), flip: true }), mats.capBill);
  billTop.name = 'cap:bill';
  const underGeo = loft({ rows: billRows(-0.0032) });
  const billUnder = new Mesh(underGeo, mats.capUnder);
  billUnder.name = 'cap:bill-under';
  const edge = new Mesh(
    loft({ rows: [0, -0.0032].map((dz) => Array.from({ length: NS + 1 }, (_, j) => billPoint(-1 + (2 * j) / NS, 1, dz))) }),
    mats.cap,
  );
  edge.name = 'cap:bill-edge';
  return [crown, buttonTop, band, billTop, billUnder, edge];
}

// ------------------------------------------------------------------------------ builder

/** Builds every garment, ready to attach to the rig bodies. */
export function buildKit(rig: OfficialRig, assets: RobotAssets | null, mats: KitMaterials): Garment[] {
  const out: Garment[] = [];
  const add = (body: string, object: Object3D, castShadow = true) => {
    if (!rig.has(body)) return;
    object.userData.garment = true;
    object.traverse((o) => {
      o.castShadow = castShadow;
      o.receiveShadow = true;
    });
    out.push({ body, object });
  };
  const detail = (body: string, object: Object3D) => add(body, object, false);
  if (!rig.has('torso_link')) return out;

  // body shell + front details (torso frame)
  const s = fitBodyShell(rig, assets);
  add('torso_link', shellMesh(s, mats.wool));
  const zNotch = 0.236;
  for (const side of [1, -1] as const) {
    detail('torso_link', lapelMesh(s, side, mats.woolTrim, s.zButton - 0.004, zNotch, (u) => 0.004 + 0.034 * Math.pow(u, 0.75), 0.005));
    detail('torso_link', lapelMesh(s, side, mats.woolTrim, zNotch + 0.008, s.zNeck - 0.004, (u) => 0.024 - 0.01 * u, 0.0058));
  }
  detail('torso_link', collarMesh(s, mats.woolTrim));
  add('torso_link', shirtFront(s, mats.shirt));
  const neckPts = cloudOf(rig, assets, 'torso_link', ['torso_link'], (n) => n === 'head_link').slab(0, 1, 2, s.zNeck - 0.002, 0.004);
  const flange = neckPts.length >= 3 ? polarRing(hull2d(neckPts), s.c, M, 0.002) : null;
  for (const m of shirtCollar(s, mats.shirt, flange)) detail('torso_link', m);
  detail('torso_link', tieMesh(s, mats.tie));
  // buttons on the closure, hip pocket flaps, breast-pocket welt + square, lapel pin
  for (const z of [s.zButton - 0.008, s.zButton - 0.062]) {
    const p = frontPoint(s, 0.002, z, 0.0035);
    detail('torso_link', button(mats.gold, p, new Vector3(1, 0, 0)));
  }
  for (const side of [1, -1]) {
    const f = flapMesh(s, mats.woolTrim, side * 0.03, side * 0.082, 0.012, 0.016, -0.06 * side, 0.0028);
    f.name = 'blazer:pocket-flap';
    detail('torso_link', f);
  }
  const welt = flapMesh(s, mats.woolTrim, 0.034, 0.07, 0.19, 0.008, 0.08, 0.0026);
  welt.name = 'blazer:breast-welt';
  detail('torso_link', welt);
  const square = flapMesh(s, mats.shirt, 0.04, 0.062, 0.2, 0.008, 0.14, 0.0018);
  square.name = 'blazer:pocket-square';
  detail('torso_link', square);
  const pin = frontPoint(s, 0.048, 0.215, 0.0055);
  detail('torso_link', button(mats.gold, pin, new Vector3(1, 0.35, 0.15).normalize(), 0.0055));

  // sleeves: upper (shoulder yaw frame, along z) with shoulder cap, forearm (elbow frame,
  // along x) with elbow cap and shirt cuff
  for (const side of ['left', 'right'] as const) {
    const roll = `${side}_shoulder_roll_link`;
    const yaw = `${side}_shoulder_yaw_link`;
    const elbow = `${side}_elbow_link`;
    const pitch = `${side}_shoulder_pitch_link`;
    if (!rig.has(yaw) || !rig.has(elbow)) continue;
    const upperCloud = cloudOf(rig, assets, yaw, [roll, yaw]);
    const elbowInYaw = new Vector3().setFromMatrixPosition(rig.relative(yaw, elbow));
    const rollInYaw = new Vector3().setFromMatrixPosition(rig.relative(yaw, roll));
    // the roll link spins about the yaw axis inside the top of the sleeve: round there. The
    // sleeve head reaches 15 mm further into the shoulder so the seam stays closed when the
    // arm is raised overhead.
    const upper = fitTube(upperCloud, 2, rollInYaw.z - 0.01, elbowInYaw.z, 0.006, 0.036, (z) => z > 0.035);
    // the arm underneath is hidden: a tailored sleeve, slimmer and tapering to the elbow
    const lastU = upper.rx.length - 1;
    upper.rx = upper.rx.map((r, i) => r * (0.94 - 0.08 * (i / lastU)));
    upper.ry = upper.ry.map((r, i) => r * (0.94 - 0.08 * (i / lastU)));
    const mat = mats.sleeve[side];
    mat.upper ??= sleeveMaterial(mat.bend, 'z', elbowInYaw.z, 1);
    const upperMesh = tubeMesh(upper, mat.upper);
    upperMesh.name = `blazer:sleeve-upper:${side}`;
    add(yaw, upperMesh);
    const foreCloud = cloudOf(rig, assets, elbow, [elbow, `${side}_wrist_roll_link`]);
    const wristInElbow = new Vector3().setFromMatrixPosition(rig.relative(elbow, `${side}_wrist_roll_link`));
    const fore = fitTube(foreCloud, 0, 0.0, wristInElbow.x + 0.03, 0.006, 0.03);
    // slimmer at the elbow, holding the cuff wide enough for the wrist motor
    const last = fore.rx.length - 1;
    fore.rx = fore.rx.map((r, i) => r * (0.9 + 0.04 * (i / last)));
    fore.ry = fore.ry.map((r, i) => r * (0.9 + 0.04 * (i / last)));
    mat.fore ??= sleeveMaterial(mat.bend, 'x', 0, 1);
    const foreMesh = tubeMesh(fore, mat.fore);
    foreMesh.name = `blazer:sleeve-fore:${side}`;
    add(elbow, foreMesh);
    // shirt cuff peeking out of the sleeve end
    const n = fore.stations.length;
    const cuff: Tube = {
      axis: 0,
      stations: [fore.stations[n - 1] - 0.012, fore.stations[n - 1] + 0.007],
      centers: [fore.centers[n - 1], fore.centers[n - 1]],
      rx: [fore.rx[n - 1] * 0.92, fore.rx[n - 1] * 0.88],
      ry: [fore.ry[n - 1] * 0.92, fore.ry[n - 1] * 0.88],
    };
    const cuffMesh = tubeMesh(cuff, mats.shirt);
    cuffMesh.name = `shirt:cuff:${side}`;
    add(elbow, cuffMesh);
    // cuff buttons
    for (let i = 0; i < 3; i++) {
      const st = fore.stations[n - 1] - 0.016 - i * 0.008;
      const cc = fore.centers[n - 1];
      const rr = fore.ry[n - 1];
      const p = new Vector3(st, cc[0] + (side === 'left' ? 1 : -1) * rr * 0.2, cc[1] - rr * 0.98);
      detail(elbow, button(mats.gold, p, new Vector3(0, (side === 'left' ? 1 : -1) * 0.2, -1).normalize(), 0.0032));
    }
    // elbow cap (rotation-invariant about the elbow pivot = elbow frame origin)
    const rElbow = Math.max(tubeR(upper, upper.stations.length - 1), tubeR(fore, 0)) * 0.98;
    const elbowBall = ballMesh(mat.fore, rElbow, new Vector3(0, fore.centers[0][0] * 0.5, fore.centers[0][1] * 0.5));
    elbowBall.name = `blazer:elbow:${side}`;
    add(elbow, elbowBall);
    // shoulder cap round the roll pivot, on the pitch link
    if (rig.has(pitch)) {
      const rollInPitch = new Vector3().setFromMatrixPosition(rig.relative(pitch, roll));
      // a tailored shoulder: squared-off and flatter at the side than a ball
      const rShoulder = Math.max(tubeR(upper, 0), 0.04) * 0.9;
      const cap = padMesh(mat.upper, rShoulder, rollInPitch.clone().add(new Vector3(0, side === 'left' ? -0.006 : 0.006, 0.0)), [0.96, 0.7, 0.86], 2.6);
      cap.name = `blazer:shoulder:${side}`;
      add(pitch, cap);
    }
  }

  // trousers: a seat over the pelvis and hip motors, thighs in the pelvis frame (the
  // official's stance barely moves the hips), lower legs on the knee links
  if (rig.has('pelvis')) {
    const hips = ['left', 'right'].map((sd) => `${sd}_hip_pitch_link`);
    const seatCloud = cloudOf(rig, assets, 'pelvis', ['pelvis', ...hips]);
    const zs = [-0.11, -0.085, -0.06, -0.035, -0.01, 0.015];
    const c: P2 = [0, 0];
    const rings = zs.map((z) => smoothRing(polarRing(hull2d(seatCloud.slab(0, 1, 2, z, 0.014)), c, M, 0.006), 4));
    for (let pass = 0; pass < 2; pass++)
      for (let i = 0; i < rings.length; i++) rings[i] = rings[i].map((r, j) => Math.max(r, ...rings.slice(i).map((q) => q[j] * 0.97)));
    // waistband up over the hidden waist motors, to a belt line under the jacket button
    const waistTop = rings[rings.length - 1];
    zs.push(0.04, 0.062);
    rings.push(waistTop.map((r) => r * 0.985), waistTop.map((r) => r * 0.97));
    const beltRows = [0.042, 0.06].map((z) => Array.from({ length: 96 }, (_, j) => ringPoint3(waistTop.map((r) => r * 0.98), c, (2 * Math.PI * j) / 96, z, 0.0025)));
    const belt = new Mesh(loft({ rows: beltRows, closed: true }), mats.belt);
    belt.name = 'trousers:belt';
    add('pelvis', belt);
    // close the seat under the crotch, between the thighs
    const bottom = rings[0];
    const z0 = zs[0];
    zs.unshift(z0 - 0.046, z0 - 0.04, z0 - 0.022);
    rings.unshift(...[0.04, 0.45, 0.82].map((k) => bottom.map((r) => r * k)));
    const seat = new Mesh(
      loft({ rows: rings.map((r, i) => Array.from({ length: 96 }, (_, j) => ringPoint3(r, c, (2 * Math.PI * j) / 96, zs[i], 0))), closed: true }),
      mats.trousers,
    );
    seat.name = 'trousers:seat';
    add('pelvis', seat);
  }
  for (const side of ['left', 'right'] as const) {
    const hp = `${side}_hip_pitch_link`;
    const hr = `${side}_hip_roll_link`;
    const hy = `${side}_hip_yaw_link`;
    const knee = `${side}_knee_link`;
    const ankle = `${side}_ankle_pitch_link`;
    if (!rig.has('pelvis') || !rig.has(hy) || !rig.has(knee) || !rig.has(ankle)) continue;
    const kneeInPelvis = new Vector3().setFromMatrixPosition(rig.relative('pelvis', knee));
    // stations run top to bottom (the loft's outward winding)
    const thigh = fitTube(cloudOf(rig, assets, 'pelvis', [hp, hr, hy]), 2, -0.01, kneeInPelvis.z + 0.012, 0.008, 0.05);
    // the leg underneath is hidden: cut a straight trouser leg, not a sleeve over the motors.
    // One radius (the thigh's median section) narrowing a little to the knee, its axis a
    // straight line from hip to knee
    const med = (xs: number[]) => [...xs].sort((p, q) => p - q)[Math.floor(xs.length / 2)];
    const rThigh = Math.min(0.074, Math.max(0.056, med(thigh.rx.map((r, i) => Math.min(r, thigh.ry[i])))));
    const lastT = thigh.rx.length - 1;
    const cTop = thigh.centers[1];
    const cBot = thigh.centers[lastT - 1];
    thigh.centers = thigh.centers.map((_, i) => {
      const k = i / lastT;
      return [cTop[0] + (cBot[0] - cTop[0]) * k, cTop[1] + (cBot[1] - cTop[1]) * k] as P2;
    });
    thigh.rx = thigh.rx.map((_, i) => rThigh * (1.0 - 0.12 * (i / lastT)));
    thigh.ry = thigh.ry.map((_, i) => rThigh * 0.96 * (1.0 - 0.12 * (i / lastT)));
    const thighMesh = tubeMesh(thigh, mats.trousers);
    thighMesh.name = `trousers:thigh:${side}`;
    add('pelvis', thighMesh);
    const ankleInKnee = new Vector3().setFromMatrixPosition(rig.relative(knee, ankle));
    const shin = fitTube(cloudOf(rig, assets, knee, [knee]), 2, 0.025, ankleInKnee.z + 0.05, 0.009, 0.044);
    // hang straight from the knee to a slightly wider hem, on the lower leg's own axis
    const hem = shin.rx.length - 1;
    const rKneeCloth = rThigh * 0.88;
    const sc = shin.centers.slice(Math.floor(hem / 2)).reduce((acc, p) => [acc[0] + p[0], acc[1] + p[1]] as P2, [0, 0] as P2);
    const nLow = hem + 1 - Math.floor(hem / 2);
    const axisC: P2 = [sc[0] / nLow, sc[1] / nLow];
    shin.centers = shin.centers.map(() => [axisC[0], axisC[1]] as P2);
    shin.rx = shin.rx.map((_, i) => rKneeCloth * (0.97 + 0.06 * (i / hem)));
    shin.ry = shin.ry.map((_, i) => rKneeCloth * 0.95 * (0.97 + 0.06 * (i / hem)));
    const shinMesh = tubeMesh(shin, mats.trousers);
    shinMesh.name = `trousers:leg:${side}`;
    add(knee, shinMesh);
    const rKnee = rKneeCloth * 0.99;
    const kneeBall = ballMesh(mats.trousers, rKnee, new Vector3(axisC[0], axisC[1], 0), [1, 0.96, 1.25]);
    kneeBall.name = `trousers:knee:${side}`;
    add(knee, kneeBall);
  }

  for (const o of capMeshes(rig, assets, mats)) add('torso_link', o);
  return out;
}

/**
 * Robot links fully inside the clothes: blazer body and sleeves, trousers. Their meshes are
 * hidden on the official (never on the athletes) so no shell pokes through the cloth and the
 * fitted cloth can sit closer than the robot's motor housings.
 */
export const COVERED_LINKS: readonly string[] = [
  'pelvis',
  'waist_yaw_link',
  'waist_roll_link',
  'torso_link',
  ...(['left', 'right'] as const).flatMap((s) => [
    `${s}_hip_pitch_link`,
    `${s}_hip_roll_link`,
    `${s}_hip_yaw_link`,
    `${s}_knee_link`,
    `${s}_shoulder_pitch_link`,
    `${s}_shoulder_roll_link`,
    `${s}_shoulder_yaw_link`,
    `${s}_elbow_link`,
    `${s}_wrist_roll_link`,
  ]),
];

/** Hides the robot's own meshes on the covered links (garments and the head stay). */
export function hideCoveredRobot(rig: OfficialRig): number {
  let hidden = 0;
  for (const name of COVERED_LINKS) {
    if (!rig.has(name)) continue;
    for (const child of rig.body(name).children) {
      if (child.userData.garment) continue;
      if (name === 'torso_link' && /head/.test(child.name)) continue;
      if (!(child as Mesh).isMesh) continue;
      child.visible = false;
      hidden++;
    }
  }
  return hidden;
}

/** Disposes geometries created for the kit. */
export function disposeKit(kit: Garment[]): void {
  for (const g of kit) {
    g.object.traverse((o) => (o as Mesh).geometry?.dispose());
    g.object.removeFromParent();
  }
}

