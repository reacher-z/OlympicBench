// Detailed track bike for the cycling (and triathlon) bike bodies. Every part is built in
// its MuJoCo body frame from the header geoms (tube end points, wheel radius, crank length,
// pedal and grip positions), so the same FK that drives the header primitives drives this
// bike: wheels spin with their hinge joints, the crankset with `crank_joint`, the fork and
// bars with `steer_joint`. The chain lives on the frame and is advanced from the crank
// angle; wheel graphics and spokes blur with the joint rates read from the replay.
import {
  BufferGeometry,
  CanvasTexture,
  CapsuleGeometry,
  CatmullRomCurve3,
  Color,
  CylinderGeometry,
  DoubleSide,
  ExtrudeGeometry,
  Float32BufferAttribute,
  Group,
  InstancedMesh,
  LatheGeometry,
  RingGeometry,
  type Material,
  Matrix4,
  Mesh,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  type Object3D,
  Quaternion,
  SRGBColorSpace,
  Shape,
  SphereGeometry,
  TorusGeometry,
  TubeGeometry,
  Vector2,
  Vector3,
} from 'three/webgpu';
import { abs, atan, cos, float, fract, max, min, mix, positionLocal, sin, smoothstep, texture, uniform, uv, vec2, vec3 } from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { OlyrBody, OlyrGeom, Replay, TeamStyle } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import { frameAt } from '../kinematics/interp';

/** MuJoCo body names of the articulated bike (cycling + triathlon). */
export const BIKE_BODIES = ['bike_frame', 'rear_wheel', 'bike_crank', 'bike_fork', 'front_wheel'] as const;
export type BikeBodyName = (typeof BIKE_BODIES)[number];

export function isBikeBody(name: string): name is BikeBodyName {
  return (BIKE_BODIES as readonly string[]).includes(name);
}

/** Material slots a bike mesh can carry; team slots are filled by applyBikeLivery. */
export type BikeSlot =
  | 'paint'
  | 'paint2'
  | 'carbon'
  | 'black'
  | 'rubber'
  | 'alu'
  | 'disc'
  | 'rim'
  | 'spokes'
  | 'blur'
  | 'chain';

const TEAM_SLOTS: readonly BikeSlot[] = ['paint', 'paint2', 'disc', 'rim'];

// Drivetrain: 42T ring / 15T cog at 1/2" pitch (ratio 2.8, the model's GEAR_RATIO).
const CHAIN_PITCH = 0.0127;
const RING_TEETH = 42;
const COG_TEETH = 15;
const RING_R = (RING_TEETH * CHAIN_PITCH) / (2 * Math.PI);
const COG_R = (COG_TEETH * CHAIN_PITCH) / (2 * Math.PI);
/** broadcast shutter used for rotational blur (s) */
const SHUTTER = 1 / 100;

const Y = new Vector3(0, 1, 0);

// ---------------------------------------------------------------------------------------
// header geometry helpers

/** End points (body frame) and radius of a MuJoCo capsule/cylinder geom. */
export function capsuleEnds(g: Pick<OlyrGeom, 'pos' | 'quat' | 'size'>): { a: Vector3; b: Vector3; r: number } {
  const q = new Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
  const axis = new Vector3(0, 0, 1).applyQuaternion(q);
  const c = new Vector3(g.pos[0], g.pos[1], g.pos[2]);
  const h = g.size[1] ?? 0;
  return { a: c.clone().addScaledVector(axis, -h), b: c.clone().addScaledVector(axis, h), r: g.size[0] };
}

function geomByName(body: OlyrBody, name: string): OlyrGeom | undefined {
  return body.geoms.find((g) => g.name === name);
}

/**
 * Tube with an elliptical (aero) cross-section between a and b: `depth` lies in the bike
 * plane (x-z), `width` across it (y). Rounded ends. Built in body coordinates.
 */
export function aeroTube(a: Vector3, b: Vector3, width: number, depth: number, radial = 18): BufferGeometry {
  const dir = b.clone().sub(a);
  const len = dir.length();
  dir.normalize();
  const r = width / 2;
  const geo = new CapsuleGeometry(r, Math.max(0.0001, len), 4, radial);
  geo.scale(depth / width, 1, 1);
  let n = new Vector3().crossVectors(dir, Y);
  if (n.lengthSq() < 1e-6) n = new Vector3(1, 0, 0);
  n.normalize();
  const side = new Vector3().crossVectors(n, dir).normalize();
  const m = new Matrix4().makeBasis(n, dir, side);
  m.setPosition(a.clone().add(b).multiplyScalar(0.5));
  geo.applyMatrix4(m);
  return geo;
}

function ellipsoid(center: Vector3, rx: number, ry: number, rz: number, seg = 16): BufferGeometry {
  const g = new SphereGeometry(1, seg, Math.max(8, seg >> 1));
  g.scale(rx, ry, rz);
  g.translate(center.x, center.y, center.z);
  return g;
}

/** Cylinder along body y centred at c. */
function axleCylinder(c: Vector3, r: number, len: number, seg = 20, r2 = r): BufferGeometry {
  const g = new CylinderGeometry(r, r2, len, seg);
  g.translate(c.x, c.y, c.z);
  return g;
}

function merge(list: BufferGeometry[]): BufferGeometry {
  const clean = list.map((g) => (g.index ? g.toNonIndexed() : g));
  for (const g of clean) {
    for (const name of Object.keys(g.attributes)) if (!['position', 'normal', 'uv'].includes(name)) g.deleteAttribute(name);
    if (!g.getAttribute('uv')) g.setAttribute('uv', new Float32BufferAttribute(new Float32Array((g.getAttribute('position').count) * 2), 2));
  }
  const out = mergeGeometries(clean, false);
  if (!out) throw new Error('bike: merge failed');
  return out;
}

// ---------------------------------------------------------------------------------------
// materials

function hexColor(hex: string): Color {
  return new Color().setStyle(hex, SRGBColorSpace);
}

/** Twill carbon weave as a roughness/colour modulation on body-frame position. */
function carbonWeave(scale: number) {
  const p = positionLocal.mul(scale);
  const a = fract(p.x.add(p.z).add(p.y.mul(0.5)));
  const b = fract(p.x.sub(p.z).sub(p.y.mul(0.5)));
  const ta = smoothstep(0.1, 0.4, a).mul(smoothstep(0.9, 0.6, a));
  const tb = smoothstep(0.1, 0.4, b).mul(smoothstep(0.9, 0.6, b));
  return max(ta, tb);
}

function carbonMaterial(): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ name: 'bike:carbon', metalness: 0.15, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.08 });
  const w = carbonWeave(380);
  m.colorNode = mix(vec3(0.012, 0.013, 0.016), vec3(0.05, 0.052, 0.06), w);
  m.roughnessNode = mix(float(0.42), float(0.22), w);
  return m;
}

/** per-object rotational blur angle (rad), written to mesh.userData.blur by BikeDrive */
const blurUniform = () => uniform(0).onObjectUpdate(({ object }) => (object?.userData.blur as number | undefined) ?? 0);

/**
 * Disc wheel: carbon lens with the team graphic (canvas), sampled with an angular box
 * filter whose width is the wheel's rotation during the shutter.
 */
function discMaterial(tex: CanvasTexture): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ name: 'bike:disc', metalness: 0.2, roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.05 });
  const blur = blurUniform();
  const taps = 10;
  const c = uv().sub(0.5);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let acc: any = vec3(0, 0, 0);
  for (let i = 0; i < taps; i++) {
    const a = blur.mul((i + 0.5) / taps - 0.5);
    const ca = cos(a);
    const sa = sin(a);
    const r = vec2(c.x.mul(ca).sub(c.y.mul(sa)), c.x.mul(sa).add(c.y.mul(ca))).add(0.5);
    acc = acc.add(texture(tex, r).rgb);
  }
  const col = acc.div(taps);
  const w = carbonWeave(300);
  const lum = col.dot(vec3(0.299, 0.587, 0.114));
  const isBase = smoothstep(0.12, 0.05, lum);
  m.colorNode = mix(col, col.add(vec3(0.02, 0.02, 0.025).mul(w)), isBase);
  m.roughnessNode = mix(float(0.34), float(0.2), w.mul(isBase));
  return m;
}

/** Deep carbon rim with two team-colour decals that smear into a ring at speed. */
function rimMaterial(team: TeamStyle): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ name: 'bike:rim', metalness: 0.1, roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.06 });
  const blur = blurUniform();
  const p = positionLocal;
  const ang = atan(p.z, p.x); // wheel-local angle about y
  const rad = vec2(p.x, p.z).length();
  // two decals (half-width hw) centred at angles 0 and pi, box-filtered over the blur angle
  const hw = 0.42;
  const d = abs(fract(ang.div(Math.PI).add(0.5)).sub(0.5)).mul(Math.PI); // distance to nearest centre
  const b = max(blur, 0.01);
  const overlap = max(float(0), min(float(hw), d.add(b.mul(0.5))).sub(max(float(-hw), d.sub(b.mul(0.5)))));
  const decal = overlap.div(b).min(1).mul(smoothstep(0.214, 0.222, rad)).mul(smoothstep(0.252, 0.246, rad));
  const stripe = smoothstep(0.0025, 0.0, abs(rad.sub(0.236))).mul(0.85);
  const base = mix(vec3(0.015, 0.016, 0.02), vec3(0.05, 0.05, 0.056), carbonWeave(300));
  const tc = hexColor(team.primary);
  m.colorNode = mix(mix(base, vec3(tc.r, tc.g, tc.b), decal), vec3(0.85, 0.86, 0.88), stripe.mul(decal.oneMinus()));
  return m;
}

/** Spokes fade as they blur into a disc. */
function spokeMaterial(): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ name: 'bike:spokes', color: 0x1a1c22, metalness: 0.6, roughness: 0.35, transparent: true });
  const blur = blurUniform();
  const spacing = (2 * Math.PI) / 20;
  m.opacityNode = smoothstep(spacing * 1.2, spacing * 0.25, blur).mul(0.95).add(0.05);
  return m;
}

/** Translucent disc standing in for spokes at speed. */
function blurDiscMaterial(): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({
    name: 'bike:spokeblur',
    color: 0x3a3e48,
    metalness: 0.5,
    roughness: 0.45,
    transparent: true,
    depthWrite: false,
    side: DoubleSide,
  });
  const blur = blurUniform();
  const spacing = (2 * Math.PI) / 20;
  const r = uv().sub(0.5).length().mul(2);
  m.opacityNode = smoothstep(spacing * 0.2, spacing * 1.2, blur).mul(0.42).mul(smoothstep(0.1, 0.25, r));
  return m;
}

export interface TeamBikeMaterials {
  paint: Material;
  paint2: Material;
  disc: Material;
  rim: Material;
}

/** Body-frame gradient paint: primary at the front fading to the secondary toward the rear. */
function paintMaterial(primary: string, secondary: string, name: string): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ name, metalness: 0.35, roughness: 0.26, clearcoat: 1, clearcoatRoughness: 0.04 });
  const a = hexColor(primary);
  const b = hexColor(secondary);
  const t = smoothstep(-0.05, -0.32, positionLocal.x);
  m.colorNode = mix(vec3(a.r, a.g, a.b), vec3(b.r, b.g, b.b), t.mul(0.85));
  return m;
}

function discTexture(team: TeamStyle): CanvasTexture {
  const S = 512;
  const cv = document.createElement('canvas');
  cv.width = cv.height = S;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('bike: no 2d context');
  const c = S / 2;
  ctx.fillStyle = '#0a0b0e';
  ctx.fillRect(0, 0, S, S);
  // team arc bands
  ctx.lineCap = 'butt';
  for (const start of [-0.35, Math.PI - 0.35]) {
    ctx.strokeStyle = team.primary;
    ctx.lineWidth = S * 0.11;
    ctx.beginPath();
    ctx.arc(c, c, S * 0.36, start, start + 1.9);
    ctx.stroke();
    ctx.strokeStyle = '#f2f3f5';
    ctx.lineWidth = S * 0.012;
    ctx.beginPath();
    ctx.arc(c, c, S * 0.43, start - 0.2, start + 2.2);
    ctx.stroke();
  }
  // name around the arc
  const name = (team.id === 'baseline' ? 'OLYMPICBENCH' : team.name).toUpperCase();
  ctx.fillStyle = '#ffffff';
  ctx.font = `800 ${Math.round(S * 0.062)}px "Inter", "Helvetica Neue", Arial, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  // top arc reads left-to-right with letters upright; bottom arc likewise (reversed order)
  for (const [base, dir, turn] of [
    [Math.PI * 1.5, 1, Math.PI / 2],
    [Math.PI * 0.5, -1, -Math.PI / 2],
  ] as const) {
    const step = 0.13;
    const chars = [...name];
    chars.forEach((ch, i) => {
      const a = base + dir * (i - (chars.length - 1) / 2) * step;
      ctx.save();
      ctx.translate(c + Math.cos(a) * S * 0.36, c + Math.sin(a) * S * 0.36);
      ctx.rotate(a + turn);
      ctx.fillText(ch, 0, 0);
      ctx.restore();
    });
  }
  // hub ring
  ctx.strokeStyle = '#2a2d34';
  ctx.lineWidth = S * 0.02;
  ctx.beginPath();
  ctx.arc(c, c, S * 0.11, 0, Math.PI * 2);
  ctx.stroke();
  const tex = new CanvasTexture(cv);
  tex.colorSpace = SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

// ---------------------------------------------------------------------------------------
// part builders (all in the MuJoCo body frame)

interface PartMesh {
  geo: BufferGeometry;
  slot: BikeSlot;
  name: string;
  castShadow?: boolean;
  renderOrder?: number;
}

function frameParts(body: OlyrBody): PartMesh[] {
  const paint: BufferGeometry[] = [];
  const paint2: BufferGeometry[] = [];
  const carbon: BufferGeometry[] = [];
  const black: BufferGeometry[] = [];
  const alu: BufferGeometry[] = [];
  const tube = (name: string, w: number, d: number, out: BufferGeometry[]) => {
    const g = geomByName(body, name);
    if (!g) return null;
    const e = capsuleEnds(g);
    out.push(aeroTube(e.a, e.b, Math.max(0.012, e.r * w), Math.max(0.016, e.r * d)));
    return e;
  };
  const top = tube('top_tube', 1.5, 2.3, paint);
  const down = tube('down_tube', 1.6, 2.9, paint);
  const seat = tube('seat_tube', 1.5, 2.6, paint);
  tube('chainstay_l', 1.6, 2.2, carbon);
  tube('chainstay_r', 1.6, 2.2, carbon);
  tube('seatstay_l', 1.5, 1.9, paint2);
  tube('seatstay_r', 1.5, 1.9, paint2);
  // tapered head tube
  const head = geomByName(body, 'head_tube');
  if (head) {
    const e = capsuleEnds(head);
    const lo = e.a.z < e.b.z ? e.a : e.b;
    const hi = e.a.z < e.b.z ? e.b : e.a;
    const len = lo.distanceTo(hi) + 0.03;
    const g = new CylinderGeometry(e.r * 1.15, e.r * 1.45, len, 24);
    const dir = hi.clone().sub(lo).normalize();
    g.applyQuaternion(new Quaternion().setFromUnitVectors(Y, dir));
    const mid = lo.clone().add(hi).multiplyScalar(0.5);
    g.translate(mid.x, mid.y, mid.z);
    paint.push(g);
    // head badge band
    const band = new CylinderGeometry(e.r * 1.2, e.r * 1.25, 0.012, 24);
    band.applyQuaternion(new Quaternion().setFromUnitVectors(Y, dir));
    const bp = lo.clone().lerp(hi, 0.62);
    band.translate(bp.x, bp.y, bp.z);
    alu.push(band);
    // headset caps
    for (const p of [lo, hi]) {
      const cap = new CylinderGeometry(e.r * 1.3, e.r * 1.3, 0.008, 24);
      cap.applyQuaternion(new Quaternion().setFromUnitVectors(Y, dir));
      cap.translate(p.x, p.y, p.z);
      black.push(cap);
    }
  }
  // junction blends
  if (down && seat) {
    const bb = down.a.z < down.b.z ? down.a : down.b;
    paint.push(ellipsoid(bb, 0.036, 0.045, 0.034));
    carbon.push(axleCylinder(bb, 0.022, 0.09, 20));
  }
  if (top && seat) {
    const cl = top.a.x < top.b.x ? top.a : top.b;
    paint.push(ellipsoid(cl, 0.03, 0.022, 0.03));
  }
  if (top && down) {
    const ht = top.a.x > top.b.x ? top.a : top.b;
    paint.push(ellipsoid(ht.clone().add(new Vector3(0.01, 0, -0.01)), 0.03, 0.022, 0.026));
  }
  // rear dropouts at the axle
  const cs = geomByName(body, 'chainstay_r');
  if (cs) {
    const e = capsuleEnds(cs);
    const axle = e.a.x < e.b.x ? e.a : e.b;
    for (const s of [-1, 1]) {
      const d = ellipsoid(new Vector3(axle.x, s * 0.05, axle.z), 0.024, 0.006, 0.02, 12);
      carbon.push(d);
    }
  }
  // aero seatpost + saddle
  const post = geomByName(body, 'seatpost');
  const saddle = geomByName(body, 'bike_saddle');
  if (post && seat) {
    const cl = seat.a.z > seat.b.z ? seat.a : seat.b;
    const top2 = new Vector3(post.pos[0], 0, post.pos[2] + (post.size[1] ?? 0) + 0.01);
    black.push(aeroTube(cl.clone().addScaledVector(new Vector3(0.34, 0, -0.94), 0.03), top2, 0.022, 0.034));
    const clamp = axleCylinder(cl.clone().add(new Vector3(0, 0, 0.004)), 0.025, 0.03, 18);
    alu.push(clamp);
  }
  if (saddle) {
    const [hx, hy, hz] = saddle.size;
    const sh = new Shape();
    const L = hx;
    const W = hy;
    sh.moveTo(L, 0);
    sh.bezierCurveTo(L, W * 0.35, L * 0.4, W * 0.32, 0, W * 0.45);
    sh.bezierCurveTo(-L * 0.45, W * 0.6, -L * 0.75, W * 1.0, -L * 0.95, W * 0.95);
    sh.bezierCurveTo(-L * 1.05, W * 0.6, -L * 1.05, -W * 0.6, -L * 0.95, -W * 0.95);
    sh.bezierCurveTo(-L * 0.75, -W * 1.0, -L * 0.45, -W * 0.6, 0, -W * 0.45);
    sh.bezierCurveTo(L * 0.4, -W * 0.32, L, -W * 0.35, L, 0);
    const g = new ExtrudeGeometry(sh, { depth: hz * 0.9, bevelEnabled: true, bevelThickness: hz * 0.55, bevelSize: hz * 0.5, bevelSegments: 4, curveSegments: 18 });
    const pos = g.getAttribute('position');
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      pos.setZ(i, pos.getZ(i) + 0.9 * (x / L) * (x / L) * hz * (x > 0 ? 0.6 : 1.4));
    }
    g.computeVertexNormals();
    g.translate(saddle.pos[0], saddle.pos[1], saddle.pos[2] - hz * 0.7);
    black.push(g);
    // saddle rails
    for (const s of [-1, 1]) {
      const rail = aeroTube(
        new Vector3(saddle.pos[0] + L * 0.55, s * W * 0.3, saddle.pos[2] - hz * 1.1),
        new Vector3(saddle.pos[0] - L * 0.6, s * W * 0.3, saddle.pos[2] - hz * 1.1),
        0.006,
        0.006,
        8,
      );
      alu.push(rail);
    }
  }
  const out: PartMesh[] = [];
  if (paint.length) out.push({ geo: merge(paint), slot: 'paint', name: 'bike:frame' });
  if (paint2.length) out.push({ geo: merge(paint2), slot: 'paint2', name: 'bike:stays' });
  if (carbon.length) out.push({ geo: merge(carbon), slot: 'carbon', name: 'bike:carbon' });
  if (black.length) out.push({ geo: merge(black), slot: 'black', name: 'bike:cockpit' });
  if (alu.length) out.push({ geo: merge(alu), slot: 'alu', name: 'bike:alu' });
  return out;
}

function forkParts(body: OlyrBody): PartMesh[] {
  const paint: BufferGeometry[] = [];
  const black: BufferGeometry[] = [];
  const bladeL = geomByName(body, 'fork_blade_l');
  const bladeR = geomByName(body, 'fork_blade_r');
  // steer axis from the fork joint; the crown sits where the head tube ends (0.158 m down)
  const axis = body.joints[0]?.axis ? new Vector3(...body.joints[0].axis).normalize() : new Vector3(-0.309, 0, 0.951);
  const crown = axis.clone().multiplyScalar(-0.158);
  for (const blade of [bladeL, bladeR]) {
    if (!blade) continue;
    const e = capsuleEnds(blade);
    const tip = e.a.z < e.b.z ? e.a : e.b;
    const start = crown.clone().add(new Vector3(0, Math.sign(tip.y) * 0.032, -0.005));
    const curve = new CatmullRomCurve3([start, start.clone().lerp(tip, 0.5).add(new Vector3(0.008, 0, 0)), tip]);
    const g = new TubeGeometry(curve, 16, 1, 12, false);
    // flatten into an aero blade: scale the tube profile in y by rebuilding radii
    const pos = g.getAttribute('position');
    const tmp = new Vector3();
    for (let i = 0; i < pos.count; i++) {
      const t = Math.floor(i / 13) / 16;
      const c = curve.getPointAt(Math.min(1, t));
      tmp.fromBufferAttribute(pos, i).sub(c);
      const r = 0.0125 - 0.004 * t;
      tmp.set(tmp.x * r * 1.9, tmp.y * r * 0.85, tmp.z * r * 1.9);
      pos.setXYZ(i, c.x + tmp.x, c.y + tmp.y, c.z + tmp.z);
    }
    g.computeVertexNormals();
    paint.push(g);
    black.push(ellipsoid(tip, 0.012, 0.006, 0.012, 10));
  }
  paint.push(ellipsoid(crown.clone().add(new Vector3(0.004, 0, -0.012)), 0.032, 0.05, 0.022));
  // stem + spacers + bars
  const stem = geomByName(body, 'stem');
  const bar = geomByName(body, 'handlebar');
  if (stem) {
    const e = capsuleEnds(stem);
    black.push(aeroTube(e.a, e.b, 0.026, 0.036));
    for (let k = 0; k < 3; k++) {
      const p = e.a.clone().lerp(e.b, 0.08 + k * 0.06);
      black.push(axleCylinder(p, 0.019, 0.006, 16).rotateX(0));
    }
  }
  if (bar) {
    const e = capsuleEnds(bar);
    const gy = Math.abs(e.a.y);
    const gx = (e.a.x + e.b.x) / 2;
    const gz = (e.a.z + e.b.z) / 2;
    const pts: Vector3[] = [];
    for (const s of [-1, 1]) {
      const side = [
        new Vector3(gx + 0.1, s * (gy + 0.012), gz - 0.075),
        new Vector3(gx + 0.095, s * (gy + 0.014), gz - 0.03),
        new Vector3(gx + 0.06, s * (gy + 0.01), gz + 0.002),
        new Vector3(gx + 0.01, s * gy, gz),
      ];
      if (s === -1) pts.push(...side);
      else pts.push(new Vector3(gx, 0, gz + 0.004), ...side.reverse());
    }
    const curve = new CatmullRomCurve3(pts, false, 'centripetal');
    black.push(new TubeGeometry(curve, 64, 0.0115, 10, false));
    for (const s of [-1, 1]) black.push(ellipsoid(new Vector3(gx + 0.1, s * (gy + 0.012), gz - 0.075), 0.0118, 0.0118, 0.0118, 8));
  }
  const out: PartMesh[] = [];
  if (paint.length) out.push({ geo: merge(paint), slot: 'paint', name: 'bike:fork' });
  if (black.length) out.push({ geo: merge(black), slot: 'black', name: 'bike:bars' });
  return out;
}

function wheelRadius(body: OlyrBody): number {
  const tire = body.geoms.find((g) => /tire/.test(g.name));
  return tire ? Math.max(tire.size[0], tire.size[2] ?? 0) : 0.27;
}

function tire(R: number): BufferGeometry {
  const g = new TorusGeometry(R - 0.0125, 0.0125, 14, 96);
  g.rotateX(Math.PI / 2);
  return g;
}

function hub(len: number, flange: number): BufferGeometry[] {
  return [
    axleCylinder(new Vector3(), 0.0105, len, 20),
    axleCylinder(new Vector3(0, len / 2 - 0.004, 0), 0.006, 0.012, 12),
    axleCylinder(new Vector3(0, -len / 2 + 0.004, 0), 0.006, 0.012, 12),
    axleCylinder(new Vector3(0, flange, 0), 0.024, 0.004, 24),
    axleCylinder(new Vector3(0, -flange, 0), 0.024, 0.004, 24),
  ];
}

/** Planar wheel uv (u mirrored on the -y face so graphics read from both sides). */
function wheelPlanarUV(g: BufferGeometry, R: number): void {
  const pos = g.getAttribute('position');
  const uvs = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    uvs[i * 2] = 0.5 + (y >= 0 ? -x : x) / (2 * R);
    uvs[i * 2 + 1] = 0.5 + z / (2 * R);
  }
  g.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
}

function rearWheelParts(body: OlyrBody): PartMesh[] {
  const R = wheelRadius(body);
  const bedR = R - 0.016;
  // lens profile (lathe about +y = wheel axle): hub -> rim on +y, back on -y
  const prof: Vector2[] = [];
  const half = (r: number) => 0.0105 + 0.017 * Math.pow(1 - (r - 0.02) / (bedR - 0.02), 1.4);
  const radii = [0.02, 0.05, 0.09, 0.13, 0.17, 0.2, 0.225, bedR - 0.006, bedR];
  // lathe normals follow the profile direction: walk the -y face outward, then +y inward
  for (const r of radii) prof.push(new Vector2(r, -half(r)));
  for (const r of [...radii].reverse()) prof.push(new Vector2(r, half(r)));
  const lens = new LatheGeometry(prof, 96);
  // lathe revolves about +y with x/z in the wheel plane: exactly the wheel frame
  wheelPlanarUV(lens, R);
  const alu = merge([...hub(0.13, 0.03), cogGeometry(COG_TEETH, COG_R, new Vector3(0, -0.055, 0)), axleCylinder(new Vector3(0, -0.05, 0), 0.016, 0.004, 20)]);
  return [
    { geo: lens, slot: 'disc', name: 'bike:disc' },
    { geo: tire(R), slot: 'rubber', name: 'bike:tire' },
    { geo: alu, slot: 'alu', name: 'bike:hub' },
  ];
}

function frontWheelParts(body: OlyrBody): PartMesh[] {
  const R = wheelRadius(body);
  const bedR = R - 0.016;
  const inner = 0.205;
  const rimProf: Vector2[] = [
    new Vector2(inner, 0.0),
    new Vector2(inner + 0.004, -0.0075),
    new Vector2(inner + 0.02, -0.0105),
    new Vector2(bedR - 0.008, -0.0112),
    new Vector2(bedR, -0.0095),
    new Vector2(bedR, 0.0095),
    new Vector2(bedR - 0.008, 0.0112),
    new Vector2(inner + 0.02, 0.0105),
    new Vector2(inner + 0.004, 0.0075),
    new Vector2(inner, 0.0),
  ];
  const rim = new LatheGeometry(rimProf, 96);
  // bladed radial spokes, alternating flanges
  const spokes: BufferGeometry[] = [];
  const N = 20;
  for (let i = 0; i < N; i++) {
    const a = (i / N) * Math.PI * 2;
    const side = i % 2 === 0 ? 1 : -1;
    const p0 = new Vector3(Math.cos(a) * 0.024, side * 0.026, Math.sin(a) * 0.024);
    const p1 = new Vector3(Math.cos(a) * (inner + 0.002), side * 0.003, Math.sin(a) * (inner + 0.002));
    spokes.push(aeroTube(p0, p1, 0.0012, 0.0032, 4));
  }
  const blurFaces = [-1, 1].map((s) => {
    const g = new RingGeometry(0.026, inner, 48, 1);
    g.rotateX(s * Math.PI / 2); // x-y ring -> x-z plane, facing +-y
    g.translate(0, s * 0.012, 0);
    return g;
  });
  const blurGeo = merge(blurFaces);
  wheelPlanarUV(blurGeo, inner);
  return [
    { geo: rim, slot: 'rim', name: 'bike:rim' },
    { geo: tire(R), slot: 'rubber', name: 'bike:tire' },
    { geo: merge(spokes), slot: 'spokes', name: 'bike:spokes', renderOrder: 1 },
    { geo: blurGeo, slot: 'blur', name: 'bike:spokeblur', castShadow: false, renderOrder: 2 },
    { geo: merge(hub(0.1, 0.026)), slot: 'alu', name: 'bike:hub' },
  ];
}

/** Toothed sprocket in the x-z plane (axis y) at centre c. */
function cogGeometry(teeth: number, R: number, c: Vector3, windows = 0): BufferGeometry {
  const sh = new Shape();
  const tip = R + CHAIN_PITCH * 0.32;
  const root = R - CHAIN_PITCH * 0.3;
  const n = teeth * 4;
  for (let i = 0; i <= n; i++) {
    const a = (i / n) * Math.PI * 2;
    const phase = i % 4;
    const r = phase === 0 || phase === 3 ? root : tip;
    const x = Math.cos(a) * r;
    const y = Math.sin(a) * r;
    if (i === 0) sh.moveTo(x, y);
    else sh.lineTo(x, y);
  }
  if (windows > 0) {
    for (let w = 0; w < windows; w++) {
      const a0 = (w / windows) * Math.PI * 2 + 0.22;
      const a1 = a0 + (Math.PI * 2) / windows - 0.44;
      const ri = R * 0.42;
      const ro = R * 0.78;
      const hole = new Shape();
      hole.moveTo(Math.cos(a0) * ri, Math.sin(a0) * ri);
      hole.absarc(0, 0, ro, a0, a1, false);
      hole.lineTo(Math.cos(a1) * ri, Math.sin(a1) * ri);
      hole.absarc(0, 0, ri, a1, a0, true);
      sh.holes.push(hole);
    }
  }
  const depth = 0.003;
  const g = new ExtrudeGeometry(sh, { depth, bevelEnabled: true, bevelThickness: 0.0006, bevelSize: 0.0005, bevelSegments: 1, curveSegments: 6 });
  g.translate(0, 0, -depth / 2);
  g.rotateX(Math.PI / 2); // shape x-y -> x-z, extrusion along -y
  g.translate(c.x, c.y, c.z);
  return g;
}

function crankParts(body: OlyrBody): PartMesh[] {
  const alu: BufferGeometry[] = [];
  const carbon: BufferGeometry[] = [];
  const black: BufferGeometry[] = [];
  const ring = geomByName(body, 'chainring');
  const ringY = ring ? ring.pos[1] : -0.055;
  alu.push(cogGeometry(RING_TEETH, RING_R, new Vector3(0, ringY, 0), 5));
  // spider + chainring bolts
  carbon.push(axleCylinder(new Vector3(0, ringY + 0.005, 0), 0.03, 0.008, 24));
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2;
    alu.push(axleCylinder(new Vector3(Math.cos(a) * RING_R * 0.62, ringY - 0.002, Math.sin(a) * RING_R * 0.62), 0.004, 0.008, 8));
  }
  const spindle = geomByName(body, 'crank_spindle');
  if (spindle) {
    const e = capsuleEnds(spindle);
    const len = Math.abs(e.a.y - e.b.y) * 0.85;
    alu.push(axleCylinder(new Vector3(), 0.011, len, 16));
  }
  for (const name of ['crank_arm_l', 'crank_arm_r']) {
    const g = geomByName(body, name);
    if (!g) continue;
    const e = capsuleEnds(g);
    const inner = Math.abs(e.a.x) < Math.abs(e.b.x) ? e.a : e.b;
    const outer = inner === e.a ? e.b : e.a;
    carbon.push(aeroTube(inner, outer, 0.014, 0.024, 12));
    alu.push(axleCylinder(outer.clone().add(new Vector3(0, Math.sign(outer.y) * 0.008, 0)), 0.005, 0.03, 10));
  }
  for (const name of ['left_pedal_pad', 'right_pedal_pad']) {
    const g = geomByName(body, name);
    if (!g) continue;
    const [hx, hy, hz] = g.size;
    const p = new Vector3(g.pos[0], g.pos[1], g.pos[2]);
    black.push(ellipsoid(p, hx * 0.9, hy * 0.9, hz * 1.6, 14));
    alu.push(ellipsoid(p.clone().add(new Vector3(hx * 0.55, 0, hz * 0.4)), hx * 0.3, hy * 0.75, hz * 0.8, 10));
  }
  return [
    { geo: merge(alu), slot: 'alu', name: 'bike:chainring' },
    { geo: merge(carbon), slot: 'carbon', name: 'bike:cranks' },
    { geo: merge(black), slot: 'black', name: 'bike:pedals' },
  ];
}

// ---------------------------------------------------------------------------------------
// chain path (belt around ring and cog) in the frame's x-z plane

export interface ChainPath {
  length: number;
  /** position (x, z) and tangent angle at arc length s (wraps) */
  at(s: number, out: { x: number; z: number; a: number }): void;
}

/**
 * Open-belt path around the chainring (centre c1, radius r1) and cog (c2, r2), oriented so
 * that the top run travels forward (+x) when the crank turns positively about +y.
 */
export function chainPath(c1: [number, number], r1: number, c2: [number, number], r2: number): ChainPath {
  const dx = c2[0] - c1[0];
  const dz = c2[1] - c1[1];
  const d = Math.hypot(dx, dz);
  const base = Math.atan2(dz, dx); // direction ring -> cog
  const phi = Math.acos((r1 - r2) / d); // tangent normal angle relative to base
  // tangent points: normal angles (from each centre) at base +- phi
  // with the cog behind the ring (base ~ pi), base - phi points up: the top run
  const nTop = base - phi;
  const nBot = base + phi;
  const straight = Math.sqrt(Math.max(0, d * d - (r1 - r2) * (r1 - r2)));
  const arcRing = r1 * (2 * Math.PI - 2 * phi); // wraps the far side of the ring
  const arcCog = r2 * (2 * phi);
  const length = 2 * straight + arcRing + arcCog;
  const pt = (c: [number, number], r: number, a: number) => [c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)];
  // run order: top run from cog to ring (moving +x), around the ring front, bottom run
  // from ring to cog, around the back of the cog.
  const topCog = pt(c2, r2, nTop);
  const topRing = pt(c1, r1, nTop);
  const botRing = pt(c1, r1, nBot);
  const botCog = pt(c2, r2, nBot);
  return {
    length,
    at(sIn, out) {
      let s = ((sIn % length) + length) % length;
      if (s < straight) {
        const u = s / straight;
        out.x = topCog[0] + (topRing[0] - topCog[0]) * u;
        out.z = topCog[1] + (topRing[1] - topCog[1]) * u;
        out.a = Math.atan2(topRing[1] - topCog[1], topRing[0] - topCog[0]);
        return;
      }
      s -= straight;
      if (s < arcRing) {
        const a = nTop - s / r1; // clockwise in x-z (down the front of the ring)
        out.x = c1[0] + r1 * Math.cos(a);
        out.z = c1[1] + r1 * Math.sin(a);
        out.a = a - Math.PI / 2;
        return;
      }
      s -= arcRing;
      if (s < straight) {
        const u = s / straight;
        out.x = botRing[0] + (botCog[0] - botRing[0]) * u;
        out.z = botRing[1] + (botCog[1] - botRing[1]) * u;
        out.a = Math.atan2(botCog[1] - botRing[1], botCog[0] - botRing[0]);
        return;
      }
      s -= straight;
      const a = nBot - s / r2;
      out.x = c2[0] + r2 * Math.cos(a);
      out.z = c2[1] + r2 * Math.sin(a);
      out.a = a - Math.PI / 2;
    },
  };
}

function chainLinkGeometry(): BufferGeometry {
  const parts: BufferGeometry[] = [];
  for (const s of [-1, 1]) {
    const plate = new CapsuleGeometry(0.0026, CHAIN_PITCH * 0.62, 2, 8);
    plate.rotateZ(Math.PI / 2);
    plate.scale(1, 0.25, 1);
    plate.translate(0, s * 0.0034, 0);
    parts.push(plate);
  }
  const roller = new CylinderGeometry(0.0021, 0.0021, 0.0068, 8);
  roller.translate(CHAIN_PITCH / 2, 0, 0);
  parts.push(roller);
  return merge(parts);
}

// ---------------------------------------------------------------------------------------

/**
 * Builds and caches bike geometry and materials for every entrant of a scene (geometry is
 * identical across replays of the same event; team materials are cached per team).
 */
export class BikeKit {
  private readonly geos = new Map<string, PartMesh[]>();
  private readonly shared: Record<'carbon' | 'black' | 'rubber' | 'alu' | 'spokes' | 'blur' | 'chain', Material>;
  private readonly teams = new Map<string, TeamBikeMaterials>();
  private readonly textures: CanvasTexture[] = [];
  private linkGeo: BufferGeometry | null = null;

  constructor() {
    const rubber = new MeshStandardNodeMaterial({ name: 'bike:rubber', color: 0x0b0b0c, roughness: 0.82, metalness: 0 });
    const alu = new MeshStandardNodeMaterial({ name: 'bike:alu', color: 0xc8ccd2, roughness: 0.22, metalness: 1 });
    const black = new MeshPhysicalNodeMaterial({ name: 'bike:black', color: 0x0d0e11, roughness: 0.45, metalness: 0.1, clearcoat: 0.6, clearcoatRoughness: 0.2 });
    const chain = new MeshStandardNodeMaterial({ name: 'bike:chain', color: 0x8d9198, roughness: 0.32, metalness: 1 });
    this.shared = { carbon: carbonMaterial(), black, rubber, alu, spokes: spokeMaterial(), blur: blurDiscMaterial(), chain };
  }

  /** Detailed visual for a bike body, or null for any other body. */
  part(body: OlyrBody): Object3D | null {
    if (!isBikeBody(body.name)) return null;
    const key = `${body.name}:${body.geoms.map((g) => `${g.name}${g.pos.join()}${g.size.join()}`).join('|')}`;
    let parts = this.geos.get(key);
    if (!parts) {
      parts = this.build(body);
      this.geos.set(key, parts);
    }
    const group = new Group();
    group.name = `bike:${body.name}`;
    group.userData.bikeBody = body.name;
    for (const p of parts) {
      const slotMat = (this.shared as Record<string, Material | undefined>)[p.slot] ?? this.neutral(p.slot);
      const mesh = new Mesh(p.geo, slotMat);
      mesh.name = p.name;
      mesh.castShadow = p.castShadow ?? true;
      mesh.receiveShadow = true;
      mesh.renderOrder = p.renderOrder ?? 0;
      mesh.userData.bikeSlot = p.slot;
      mesh.userData.blur = 0;
      mesh.userData.sharedGeometry = true;
      mesh.userData.sharedMaterial = true;
      group.add(mesh);
    }
    return group;
  }

  private build(body: OlyrBody): PartMesh[] {
    switch (body.name as BikeBodyName) {
      case 'bike_frame':
        return frameParts(body);
      case 'bike_fork':
        return forkParts(body);
      case 'rear_wheel':
        return rearWheelParts(body);
      case 'front_wheel':
        return frontWheelParts(body);
      case 'bike_crank':
        return crankParts(body);
    }
  }

  private neutral(slot: BikeSlot): Material {
    return this.teamMaterials({ id: 'baseline', name: 'OlympicBench', primary: '#c9ced6', secondary: '#1b2029', logo: null })[
      slot as keyof TeamBikeMaterials
    ];
  }

  teamMaterials(team: TeamStyle): TeamBikeMaterials {
    let m = this.teams.get(team.id + team.primary);
    if (!m) {
      const tex = discTexture(team);
      this.textures.push(tex);
      m = {
        paint: paintMaterial(team.primary, team.secondary, `bike:paint:${team.id}`),
        paint2: paintMaterial(team.secondary, '#0b0c10', `bike:paint2:${team.id}`),
        disc: discMaterial(tex),
        rim: rimMaterial(team),
      };
      this.teams.set(team.id + team.primary, m);
    }
    return m;
  }

  /** Recolours an entrant's bike in its team livery. */
  applyLivery(root: Object3D, team: TeamStyle): void {
    const mats = this.teamMaterials(team);
    root.traverse((o) => {
      const slot = o.userData.bikeSlot as BikeSlot | undefined;
      if (slot && (TEAM_SLOTS as readonly string[]).includes(slot)) (o as Mesh).material = mats[slot as keyof TeamBikeMaterials];
    });
  }

  chainLink(): BufferGeometry {
    this.linkGeo ??= chainLinkGeometry();
    return this.linkGeo;
  }

  chainMaterial(): Material {
    return this.shared.chain;
  }

  dispose(): void {
    for (const parts of this.geos.values()) for (const p of parts) p.geo.dispose();
    this.geos.clear();
    for (const m of Object.values(this.shared)) m.dispose();
    for (const t of this.teams.values()) for (const m of Object.values(t)) m.dispose();
    this.teams.clear();
    for (const t of this.textures) t.dispose();
    this.linkGeo?.dispose();
  }
}

/** Joint rate (rad/s) of qpos[adr] at replay time t by central difference of the frames. */
export function jointRate(replay: Replay, adr: number, t: number): number {
  const { frames, nq, nFrames, dt } = replay;
  if (nFrames < 2) return 0;
  const f = frameAt(replay, t);
  const i = Math.min(nFrames - 2, Math.max(0, Math.floor(f)));
  if (f >= nFrames - 1) return 0; // held last frame: the bike is frozen
  return (frames[(i + 1) * nq + adr] - frames[i * nq + adr]) / dt;
}

/** Gear ratio (rear wheel turns per crank turn) measured from the replay, default 2.8. */
export function measuredGearRatio(replay: Replay, crankAdr: number, rearAdr: number): number {
  const { frames, nq, nFrames } = replay;
  const dc = frames[(nFrames - 1) * nq + crankAdr] - frames[crankAdr];
  const dr = frames[(nFrames - 1) * nq + rearAdr] - frames[rearAdr];
  if (Math.abs(dc) < 1) return COG_TEETH ? RING_TEETH / COG_TEETH : 2.8;
  const g = dr / dc;
  return Number.isFinite(g) && g > 1 && g < 6 ? g : RING_TEETH / COG_TEETH;
}

/**
 * Per-entrant drivetrain animation: chain links advance with the crank angle (s = theta *
 * R_ring, the fixed-gear coupling), wheels get a rotational blur from their joint rates.
 */
export class BikeDrive {
  readonly chain: InstancedMesh | null = null;
  private readonly path: ChainPath | null = null;
  private readonly links: number = 0;
  private readonly crankAdr: number = -1;
  private readonly rearAdr: number = -1;
  private readonly frontAdr: number = -1;
  private readonly rearMeshes: Object3D[] = [];
  private readonly frontMeshes: Object3D[] = [];
  private readonly m = new Matrix4();
  private readonly q = new Quaternion();
  private readonly v = new Vector3();
  private readonly s = new Vector3(1, 1, 1);
  private readonly tmp = { x: 0, z: 0, a: 0 };
  readonly ringY: number = -0.055;
  /** ground speed (m/s) of the bike at the last update */
  speed = 0;
  /**
   * Wheel rate (rad/s) to use instead of the recorded one, for a rider re-posed past the end
   * of its recording (coasting or crashed); null = read the replay.
   */
  wheelRate: number | null = null;

  constructor(
    readonly entrant: Entrant,
    kit: BikeKit,
  ) {
    const bodies = entrant.modelBodies;
    const frame = bodies.find((b) => b.name === 'bike_frame');
    const crank = bodies.find((b) => b.name === 'bike_crank');
    const rear = bodies.find((b) => b.name === 'rear_wheel');
    const front = bodies.find((b) => b.name === 'front_wheel');
    if (!frame || !crank || !rear) return;
    const hingeAdr = (b: OlyrBody | undefined) => (b?.joints[0]?.type === 'hinge' ? b.joints[0].qposadr : -1);
    this.crankAdr = hingeAdr(crank);
    this.rearAdr = hingeAdr(rear);
    this.frontAdr = hingeAdr(front);
    const ring = crank.geoms.find((g) => g.name === 'chainring');
    this.ringY = ring ? ring.pos[1] : -0.055;
    this.path = chainPath([crank.pos[0], crank.pos[2]], RING_R + 0.0012, [rear.pos[0], rear.pos[2]], COG_R + 0.0012);
    this.links = Math.round(this.path.length / CHAIN_PITCH);
    const chain = new InstancedMesh(kit.chainLink(), kit.chainMaterial(), this.links);
    chain.name = 'bike:chain';
    chain.castShadow = true;
    chain.frustumCulled = false;
    chain.userData.sharedGeometry = true;
    chain.userData.sharedMaterial = true;
    this.chain = chain;
    entrant.attach(frame.id, chain);
    const collect = (b: OlyrBody | undefined, out: Object3D[]) => {
      if (!b) return;
      entrant.bodies[b.id]?.traverse((o) => {
        if (o.userData.bikeSlot) out.push(o);
      });
    };
    collect(rear, this.rearMeshes);
    collect(front, this.frontMeshes);
    this.update();
  }

  /** Call after entrant.update(T). */
  update(): void {
    const e = this.entrant;
    const replay = e.replay;
    const t = e.t;
    if (this.path && this.chain && this.crankAdr >= 0) {
      const crank = e.qpos[this.crankAdr];
      const off = crank * (RING_R + 0.0012);
      const step = this.path.length / this.links;
      for (let i = 0; i < this.links; i++) {
        this.path.at(i * step + off, this.tmp);
        this.v.set(this.tmp.x, this.ringY, this.tmp.z);
        // link x axis along the travel direction in the x-z plane (rotation about -y)
        this.q.setFromAxisAngle(Y, -this.tmp.a);
        this.m.compose(this.v, this.q, this.s);
        this.chain.setMatrixAt(i, this.m);
      }
      this.chain.instanceMatrix.needsUpdate = true;
    }
    if (Number.isFinite(t)) {
      const over = this.wheelRate;
      const wr = over ?? (this.rearAdr >= 0 ? jointRate(replay, this.rearAdr, t) : 0);
      const wf = over ?? (this.frontAdr >= 0 ? jointRate(replay, this.frontAdr, t) : wr);
      this.speed = Math.abs(wr) * 0.27;
      const br = Math.min(Math.PI, Math.abs(wr) * SHUTTER);
      const bf = Math.min(Math.PI, Math.abs(wf) * SHUTTER);
      for (const o of this.rearMeshes) o.userData.blur = br;
      for (const o of this.frontMeshes) o.userData.blur = bf;
    }
  }
}
