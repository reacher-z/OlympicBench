// Velodrome crowd: instanced robot fans in five silhouettes (seated, seated leaning on the
// knees, standing, one arm up, both arms up) with scale and yaw jitter, a third of them in the
// line-up's team colours and the rest in dark neutral clothes, on instanced stadium seats
// (every seat, filled or not), plus phone-camera flashes. One InstancedMesh per stand
// section and silhouette, so frustum culling stays effective.
import {
  BoxGeometry,
  type BufferGeometry,
  CapsuleGeometry,
  Color,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  type Mesh,
  MeshStandardNodeMaterial,
  Quaternion,
  SphereGeometry,
  Sprite,
  SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import {
  attribute,
  cos,
  float,
  fract,
  hash,
  instanceIndex,
  instancedBufferAttribute,
  length,
  max,
  mix,
  positionLocal,
  sin,
  smoothstep,
  step,
  time,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { glowMaterial } from './glow';

/** A seat on a tread: floor point under the seat, the yaw facing the track, its section. */
export interface FanSpot {
  x: number;
  y: number;
  z: number;
  yaw: number;
  section: number;
  /** most energetic silhouette allowed here (index into FAN_POSES; seats under the fascia) */
  maxPose?: number;
}

export type FanPose = 'sit' | 'lean' | 'stand' | 'wave' | 'cheer';
export const FAN_POSES: readonly FanPose[] = ['sit', 'lean', 'stand', 'wave', 'cheer'];
/** share of each silhouette in a full house */
const POSE_SHARE = [0.6, 0.13, 0.14, 0.08, 0.05];

const PART_BODY = 0;
const PART_SHIRT = 1;
const PART_VISOR = 2;
const PART_ARM = 3;

function tag(g: BufferGeometry, id: number): BufferGeometry {
  const ng = g.index ? g.toNonIndexed() : g;
  if (ng !== g) g.dispose();
  ng.deleteAttribute('uv');
  ng.setAttribute('part', new Float32BufferAttribute(new Float32Array(ng.getAttribute('position').count).fill(id), 1));
  return ng;
}

const _a = new Vector3();
const _b = new Vector3();
const _q = new Quaternion();
const _m = new Matrix4();
const UP = new Vector3(0, 1, 0);

/** Capsule (radius r) from a to b. */
function limb(a: [number, number, number], b: [number, number, number], r: number, id: number): BufferGeometry {
  _a.set(...a);
  _b.set(...b);
  const len = _a.distanceTo(_b);
  const g = new CapsuleGeometry(r, Math.max(0.001, len), 1, 6);
  _q.setFromUnitVectors(UP, _b.clone().sub(_a).normalize());
  _m.compose(_a.clone().add(_b).multiplyScalar(0.5), _q, new Vector3(1, 1, 1));
  g.applyMatrix4(_m);
  return tag(g, id);
}

function ball(c: [number, number, number], r: number, id: number, sx = 1, sy = 1, sz = 1): BufferGeometry {
  const g = new SphereGeometry(r, 7, 5).scale(sx, sy, sz).translate(...c);
  return tag(g, id);
}

function box(c: [number, number, number], s: [number, number, number], id: number): BufferGeometry {
  return tag(new BoxGeometry(...s).translate(...c), id);
}

/**
 * A G1-like fan facing +x, feet (or the seat front) at the origin. Seated poses sit on a seat
 * pan 0.45 m high whose back edge is 0.22 m behind the origin.
 */
export function fanGeometry(pose: FanPose): BufferGeometry {
  const parts: BufferGeometry[] = [];
  const seated = pose === 'sit' || pose === 'lean';
  // hips, knees, feet
  const hz = seated ? 0.5 : 0.82;
  const hx = seated ? -0.08 : 0;
  for (const s of [-1, 1]) {
    const hip: [number, number, number] = [hx, s * 0.085, hz];
    const knee: [number, number, number] = seated ? [0.28, s * 0.1, 0.5] : [0.02, s * 0.09, 0.44];
    const foot: [number, number, number] = seated ? [0.3, s * 0.1, 0.06] : [0.0, s * 0.09, 0.06];
    parts.push(limb(hip, knee, 0.058, PART_BODY), limb(knee, foot, 0.048, PART_BODY));
    parts.push(box([foot[0] + 0.05, foot[1], 0.03], [0.17, 0.08, 0.06], PART_BODY));
  }
  // trunk: pelvis, jersey torso, shoulders, neck, head with a visor band
  const lean = pose === 'lean' ? 0.42 : pose === 'sit' ? -0.08 : 0;
  const base: [number, number, number] = [hx, 0, hz + 0.04];
  const dir = new Vector3(Math.sin(lean), 0, Math.cos(lean));
  const at = (d: number, side = 0, fwd = 0): [number, number, number] => [base[0] + dir.x * d + fwd * Math.cos(lean), side, base[2] + dir.z * d - fwd * Math.sin(lean)];
  parts.push(ball(at(0.04), 0.12, PART_BODY, 0.85, 1.05, 0.7));
  parts.push(limb(at(0.14), at(0.34), 0.135, PART_SHIRT));
  parts.push(ball(at(0.4, 0.17), 0.075, PART_SHIRT), ball(at(0.4, -0.17), 0.075, PART_SHIRT));
  parts.push(limb(at(0.45), at(0.52), 0.04, PART_BODY));
  const head = at(0.62, 0, 0.01);
  parts.push(ball(head, 0.105, PART_BODY, 1, 0.93, 1.08));
  parts.push(tag(new SphereGeometry(0.112, 8, 2, Math.PI - 1.15, 2.3, Math.PI * 0.38, Math.PI * 0.16).rotateX(Math.PI / 2).translate(...head), PART_VISOR));
  // arms: shoulder -> elbow -> hand
  for (const s of [-1, 1]) {
    const sh = at(0.38, s * 0.2);
    let el: [number, number, number];
    let ha: [number, number, number];
    const up = pose === 'cheer' || (pose === 'wave' && s > 0);
    if (up) {
      el = [sh[0] + 0.04, s * 0.27, sh[2] + 0.26];
      ha = [sh[0] + 0.07, s * 0.3, sh[2] + 0.52];
    } else if (pose === 'lean') {
      el = [0.26, s * 0.14, 0.58];
      ha = [0.3, s * 0.04, 0.72];
    } else if (pose === 'sit') {
      el = [sh[0] + 0.06, s * 0.22, sh[2] - 0.26];
      ha = [0.22, s * 0.12, 0.56];
    } else {
      el = [sh[0] + 0.02, s * 0.23, sh[2] - 0.27];
      ha = [sh[0] + 0.08, s * 0.21, sh[2] - 0.52];
    }
    parts.push(limb(sh, el, 0.042, up ? PART_ARM : PART_BODY), limb(el, ha, 0.036, up ? PART_ARM : PART_BODY));
  }
  const g = mergeGeometries(parts, false)!;
  parts.forEach((p) => p.dispose());
  return g;
}

/** Stadium seat: pan and back, the back's rear edge 0.24 m behind the seat front. */
function seatGeometry(): BufferGeometry {
  const pan = new BoxGeometry(0.42, 0.44, 0.05).translate(-0.02, 0, 0.43).toNonIndexed();
  const back = new BoxGeometry(0.05, 0.44, 0.4).rotateY(-0.14).translate(-0.22, 0, 0.66).toNonIndexed();
  const post = new BoxGeometry(0.06, 0.06, 0.4).translate(-0.06, 0, 0.2).toNonIndexed();
  const g = mergeGeometries([pan, back, post], false)!;
  pan.dispose();
  back.dispose();
  post.dispose();
  return g;
}

function mulberry(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** dark neutral clothes (sRGB), luma ~0.06-0.13 */
const NEUTRAL = ['#1b1e25', '#23272f', '#15181d', '#2b2321', '#1c2533', '#29292b', '#30343c', '#1f2a24', '#3a2b2b', '#202c3c'].map((c) => new Color(c));
const LIGHT = [new Color('#b9bcc2'), new Color('#d8d2c4')];
/** robot shells: gunmetal to brushed grey */
const SHELL = ['#2c3036', '#3b3f46', '#23262b', '#4a4f57', '#5c616a'].map((c) => new Color(c));

export interface FanCrowdOptions {
  spots: FanSpot[];
  /** fraction of seats taken */
  occupancy: number;
  maxCount: number;
  /** team colours (shirts, visor LEDs) */
  palette: Color[];
  /** seat colour */
  seat: Color;
  flashes: number;
  seed?: number;
}

/** Multiplies a node into every colour this crowd shades (spill / pools from the venue). */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Node = any;

export class FanCrowd {
  readonly group = new Group();
  count = 0;
  /** materials, for venue light modulation */
  readonly fanMaterial: MeshStandardNodeMaterial;
  readonly seatMaterial: MeshStandardNodeMaterial;
  private readonly disposables: { dispose(): void }[] = [];

  constructor(o: FanCrowdOptions, light: Node) {
    this.group.name = 'crowd';
    const rnd = mulberry(o.seed ?? 23);
    const geos = FAN_POSES.map((p) => fanGeometry(p));
    const seatGeo = seatGeometry();
    this.disposables.push(...geos, seatGeo);
    this.fanMaterial = this.makeFanMaterial(light);
    this.seatMaterial = new MeshStandardNodeMaterial({ name: 'velodrome:seats', roughness: 0.5, metalness: 0 });
    this.seatMaterial.colorNode = attribute('iColor', 'vec3').mul(light);
    this.disposables.push(this.fanMaterial, this.seatMaterial);

    const filled: FanSpot[] = [];
    for (const s of o.spots) if (rnd() < o.occupancy && filled.length < o.maxCount) filled.push(s);
    this.count = filled.length;
    const bySection = new Map<number, FanSpot[]>();
    for (const s of o.spots) {
      const l = bySection.get(s.section) ?? [];
      l.push(s);
      bySection.set(s.section, l);
    }
    const taken = new Set(filled);
    const q = new Quaternion();
    const zUp = new Vector3(0, 0, 1);
    const pos = new Vector3();
    const scl = new Vector3();
    const heads: Vector3[] = [];
    const team = o.palette.length ? o.palette : [new Color('#2a5bd7')];
    const sectionTeam = new Map<number, Color>();
    for (const [section, list] of bySection) {
      // seats: every spot in the section
      const sg = seatGeo.clone();
      const sm = new InstancedMesh(sg, this.seatMaterial, list.length);
      const sc = new Float32Array(list.length * 3);
      list.forEach((s, i) => {
        q.setFromAxisAngle(zUp, s.yaw);
        _m.compose(pos.set(s.x, s.y, s.z), q, scl.set(1, 1, 1));
        sm.setMatrixAt(i, _m);
        const v = 0.88 + rnd() * 0.2;
        sc.set([o.seat.r * v, o.seat.g * v, o.seat.b * v], i * 3);
      });
      sg.setAttribute('iColor', new InstancedBufferAttribute(sc, 3));
      this.disposables.push(sg);
      this.finish(sm, `seats:${section}`);
      // fans by silhouette
      const byPose: FanSpot[][] = FAN_POSES.map(() => []);
      for (const s of list) {
        if (!taken.has(s)) continue;
        let r = rnd();
        let k = 0;
        while (k < POSE_SHARE.length - 1 && r > POSE_SHARE[k]) r -= POSE_SHARE[k++];
        if (s.maxPose !== undefined) k = Math.min(k, s.maxPose);
        byPose[k].push(s);
        if (rnd() < 0.25) heads.push(new Vector3(s.x, s.y, s.z + (k < 2 ? 1.05 : 1.35)));
      }
      byPose.forEach((spots, pi) => {
        if (!spots.length) return;
        const geo = geos[pi].clone();
        const shirt = new Float32Array(spots.length * 3);
        const body = new Float32Array(spots.length * 3);
        const meta = new Float32Array(spots.length * 3);
        const mesh = new InstancedMesh(geo, this.fanMaterial, spots.length);
        spots.forEach((s, i) => {
          const k = 0.92 + rnd() * 0.16;
          q.setFromAxisAngle(zUp, s.yaw + (rnd() - 0.5) * 0.35);
          _m.compose(pos.set(s.x, s.y, s.z), q, scl.set(k, k * (0.97 + rnd() * 0.06), k));
          mesh.setMatrixAt(i, _m);
          let tc = sectionTeam.get(section);
          if (!tc) {
            tc = team[Math.floor(rnd() * team.length)];
            sectionTeam.set(section, tc);
          }
          const r = rnd();
          const c = r < 0.22 ? tc : r < 0.35 ? team[Math.floor(rnd() * team.length)] : r < 0.38 ? LIGHT[Math.floor(rnd() * LIGHT.length)] : NEUTRAL[Math.floor(rnd() * NEUTRAL.length)];
          const vv = 0.85 + rnd() * 0.3;
          shirt.set([c.r * vv, c.g * vv, c.b * vv], i * 3);
          const b = SHELL[Math.floor(rnd() * SHELL.length)];
          body.set([b.r, b.g, b.b], i * 3);
          meta.set([rnd(), rnd(), rnd() < 0.22 ? 1 : 0], i * 3);
        });
        geo.setAttribute('iShirt', new InstancedBufferAttribute(shirt, 3));
        geo.setAttribute('iBody', new InstancedBufferAttribute(body, 3));
        geo.setAttribute('iMeta', new InstancedBufferAttribute(meta, 3));
        this.disposables.push(geo);
        this.finish(mesh, `crowd:${section}:${FAN_POSES[pi]}`);
      });
    }
    if (o.flashes > 0 && heads.length) this.group.add(this.buildFlashes(Math.min(o.flashes, heads.length), heads, rnd));
  }

  private finish(mesh: InstancedMesh, name: string): void {
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.name = name;
    // spectators sit on the bowl the ray tests already see
    (mesh as Mesh).raycast = () => {};
    this.group.add(mesh);
  }

  private makeFanMaterial(light: Node): MeshStandardNodeMaterial {
    const m = new MeshStandardNodeMaterial({ name: 'velodrome:fans', roughness: 0.6, metalness: 0.3 });
    const p = attribute('part', 'float');
    const shirt = attribute('iShirt', 'vec3');
    const body = attribute('iBody', 'vec3');
    const meta = attribute('iMeta', 'vec3');
    const isShirt = step(0.5, p).mul(step(p, 1.5));
    const isVisor = step(1.5, p).mul(step(p, 2.5));
    const isArm = step(2.5, p);
    // fabric under arena light: slightly desaturated
    const lum = shirt.dot(vec3(0.2126, 0.7152, 0.0722));
    const cloth = mix(vec3(lum), shirt, 0.8);
    m.colorNode = mix(mix(body, cloth, isShirt), vec3(0.015, 0.018, 0.022), isVisor).mul(light);
    m.roughnessNode = mix(float(0.38), float(0.85), isShirt).sub(isVisor.mul(0.25));
    m.metalnessNode = mix(float(0.6), float(0), isShirt.add(isVisor).min(1));
    // a fifth of the visors glow faintly in the section's team colour
    m.emissiveNode = shirt.mul(isVisor).mul(meta.z).mul(0.45);
    // life: a slow sway for everyone, a bounce for the energetic, waving raised arms
    const phase = meta.x.mul(6.283);
    const energy = meta.y;
    const bounce = max(sin(time.mul(mix(float(3.5), float(6.5), energy)).add(phase)), 0).mul(energy.mul(energy).mul(0.05));
    const sway = sin(time.mul(1.3).add(phase)).mul(0.012).add(sin(time.mul(3.4).add(phase)).mul(0.08).mul(isArm));
    const h = positionLocal.z.mul(0.9);
    m.positionNode = positionLocal.add(vec3(sway.mul(h).mul(cos(phase)), sway.mul(h).mul(sin(phase)), bounce));
    return m;
  }

  /** Phone-camera flashes among the fans (additive sprites, deterministic in time). */
  private buildFlashes(n: number, heads: Vector3[], rnd: () => number): Sprite {
    const data = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      const h = heads[Math.floor(rnd() * heads.length)];
      data.set([h.x + (rnd() - 0.5) * 0.3, h.y + (rnd() - 0.5) * 0.3, h.z + 0.08, rnd()], i * 4);
    }
    const attr = new InstancedBufferAttribute(data, 4);
    const p = instancedBufferAttribute(attr) as unknown as ReturnType<typeof vec4>;
    const mat = new SpriteNodeMaterial();
    const g = glowMaterial('velodrome:flash');
    mat.transparent = g.transparent;
    mat.blending = g.blending;
    mat.blendSrc = g.blendSrc;
    mat.blendDst = g.blendDst;
    mat.blendEquation = g.blendEquation;
    mat.opacity = 0;
    mat.depthWrite = false;
    mat.fog = false;
    g.dispose();
    const period = float(2.2).add(hash(instanceIndex).mul(7));
    const local = fract(time.add(p.w.mul(97)).div(period)).mul(period);
    const on = smoothstep(0.1, 0.0, local);
    const soft = smoothstep(0.5, 0.0, length(uv().sub(0.5)));
    mat.colorNode = vec4(vec3(0.85, 0.92, 1.0).mul(40).mul(on).mul(soft.mul(soft).mul(soft)), 1);
    mat.positionNode = p.xyz;
    mat.scaleNode = on.mul(0.45).add(0.0001);
    const s = new Sprite(mat);
    s.count = n;
    s.frustumCulled = false;
    s.name = 'crowd:flashes';
    this.disposables.push(mat);
    return s;
  }

  dispose(): void {
    this.group.removeFromParent();
    for (const d of this.disposables) d.dispose();
    this.disposables.length = 0;
  }
}
