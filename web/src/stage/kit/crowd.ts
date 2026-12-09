// Crowd as lit impostors: every spectator (and every empty chair) is one camera-facing quad
// whose silhouette — head with hair or a hat (cap, beanie, bucket hat, long hair; a few robot
// fans in G1 helmets), neck, jacket with shoulders, scarf, two-segment arms with hands in four
// poses (down, phone up, both up, clapping), trousers and shoes — is a signed-distance field
// evaluated in the fragment shader. A normal reconstructed from the SDF lets the floodlights,
// the roof shadow and the haze light them like geometry, and the silhouette edge is
// anti-aliased by its own screen-space footprint (alpha-hashed against TRAA on WebGPU) so
// distant tiers resolve to soft texture instead of moire. 2 triangles per spectator: a 30k
// bowl costs less than one hero robot. Skin tone, hair, hat, girth, lean and trousers vary per
// spectator by hash, so no two neighbours repeat. The floodlights across the bowl light the
// stands through an analytic spill term. A few phone torches (clustered in sections),
// waving flags and sparse camera flashes on top.
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  Sphere,
  Sprite,
  SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import {
  Fn,
  abs,
  attribute,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  cos,
  dot,
  float,
  fract,
  frameId,
  fwidth,
  hash,
  instanceIndex,
  instancedBufferAttribute,
  interleavedGradientNoise,
  length,
  max,
  min,
  mix,
  normalize,
  positionLocal,
  positionPrevious,
  screenCoordinate,
  sin,
  smoothstep,
  sqrt,
  step,
  time,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { type SpillOptions, kitFlags, makeAdditive, standSpill } from './materials';

/** One spectator spot: feet position and the yaw the spectator faces (radians about +Z). */
export interface SeatSpot {
  x: number;
  y: number;
  z: number;
  yaw: number;
  /** stand section id (team blocks are chosen per section) */
  section: number;
}

export interface CrowdOptions {
  seats: SeatSpot[];
  /** fraction of seats filled */
  occupancy: number;
  /** hard cap on spectators */
  maxCount: number;
  /** shirt colours; sections pick clustered team blocks from these */
  palette: Color[];
  /** number of camera-flash emitters */
  flashes: number;
  /** fraction of spectators holding a flag */
  flagFraction: number;
  /** spectator scale (G1 is ~1.32 m) */
  scale?: number;
  seed?: number;
  /** colours of the chairs left empty: drawn as impostors too (then `empty` stays empty) */
  seatColors?: Color[];
  /** cap on drawn empty chairs */
  maxEmpty?: number;
  /** 0..1 overall fraction of spectators holding up a lit phone torch (clustered by section) */
  phones?: number;
  /** fraction of spectators who are robot fans (G1 helmet with a lit visor) */
  robotFans?: number;
  /** floodlight spill lighting the stands from across the bowl */
  spill?: SpillOptions;
}

// TSL node handles (the r187 typings are too narrow for generic SDF helpers)
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;
type V2 = N;
type V3 = N;
type V4 = N;
type F = N;

/** impostor quad (m, before the per-instance scale) */
const QW = 0.84;
const QH = 1.64;

const KIND_DOWN = 0;
const KIND_PHONE = 1;
const KIND_UP = 2;
const KIND_CLAP = 3;
const KIND_SEAT = 4;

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

const NEUTRAL_SHIRTS = ['#d8d8d8', '#161b26', '#4d5562', '#9c1426', '#202838', '#0f1218', '#e3c23a', '#1d6b4a'].map((c) => new Color(c));

// --- signed distances (metres, quad space: x right, y up from the feet) -------------------------

const sdCapsule = (p: V2, a: V2, b: V2, r: F | number): F => {
  const pa = p.sub(a);
  const ba = b.sub(a);
  const h = clamp(dot(pa, ba).div(dot(ba, ba)), 0, 1);
  return length(pa.sub(ba.mul(h))).sub(r) as F;
};

/** rounded box centred at c with half size hs and corner radius r */
const sdRoundBox = (p: V2, c: V2, hs: V2, r: number): F => {
  const q: N = abs(p.sub(c)).sub(hs.sub(r));
  return length(max(q, vec2(0))).add(min(max(q.x, q.y), 0)).sub(r) as F;
};

/** ellipse (approximate distance) centred at c with radii rr */
const sdEllipse = (p: V2, c: V2, rr: V2): F => length(p.sub(c).div(rr)).sub(1).mul(min(rr.x, rr.y)) as F;

const isKindOf = (kind: F, k: number): F => step(k - 0.5, kind).mul(step(kind, k + 0.5));

/** shoulder, elbow and hand of one arm (side -1 left, +1 right) for the pose */
const armPoints = (side: number, kind: F, wave: F, clap: F) => {
  const up = isKindOf(kind, KIND_UP);
  const clapK = isKindOf(kind, KIND_CLAP);
  const raised = side > 0 ? max(up, isKindOf(kind, KIND_PHONE)) : up;
  const sh = vec2(0.17 * side, 0.985);
  const downE = vec2(0.205 * side, 0.79);
  const downH = vec2(0.212 * side, 0.6);
  const upE = vec2(0.255 * side, 1.24);
  const upH = vec2(float(0.235 * side).add(wave.mul(0.07)), 1.52);
  const clE = vec2(0.22 * side, 0.83);
  const clH = vec2(float(0.035 * side).add(clap.mul(0.05 * side)), 1.03);
  const e = mix(mix(downE, upE, raised), clE, clapK);
  const h = mix(mix(downH, upH, raised), clH, clapK);
  return { sh, e, h };
};

/** hat / hair silhouette ids (per spectator, from a hash) */
// 0 = short hair (the default silhouette)
const HAT_CAP = 1;
const HAT_BEANIE = 2;
const HAT_LONG = 3;
const HAT_BUCKET = 4;
const HAT_BALD = 5;
const HAT_KINDS = 6;

/**
 * The spectator SDF. `kind` picks the pose, `wave` (-1..1) swings raised arms, `clap` (0..1)
 * opens/closes clapping hands, `hat` the head silhouette, `robot` (0/1) a G1 helmet.
 * Returns vec4(distance, dCloth (torso + sleeves), dHead (head + hair/hat), dLegs).
 */
const spectatorSdf = Fn(([p, kind, wave, clap, hat, robot]: [V2, F, F, F, F, F]) => {
  const isSeat = step(3.5, kind);
  // legs + pelvis (trousers), shoes at the bottom
  const legL = sdCapsule(p, vec2(-0.072, 0.06), vec2(-0.08, 0.6), 0.058);
  const legR = sdCapsule(p, vec2(0.072, 0.06), vec2(0.08, 0.6), 0.058);
  const pelvis = sdCapsule(p, vec2(-0.06, 0.64), vec2(0.06, 0.64), 0.085);
  const legs = min(min(legL, legR), pelvis);
  // torso: waist to sloping shoulders (rounded trapezoid), jacket hem a little wider
  const t = clamp(p.y.sub(0.66).div(0.32), 0, 1);
  const halfW = mix(float(0.135), float(0.17), t);
  const torso = sdRoundBox(vec2(abs(p.x).sub(halfW).add(0.17), p.y), vec2(0, 0.83), vec2(0.17, 0.17), 0.085);
  const shoulders = sdCapsule(p, vec2(-0.12, 0.965), vec2(0.12, 0.965), 0.055);
  const neck = sdCapsule(p, vec2(0, 1.0), vec2(0, 1.1), 0.042);
  // head + hair / hat silhouettes (disabled shapes pushed far away)
  const off = (on: F) => float(1).sub(on).mul(10);
  const head = sdEllipse(p, vec2(0, 1.195), vec2(0.084, 0.104));
  const beanie = sdEllipse(p, vec2(0, 1.255), vec2(0.092, 0.084)).add(off(isKindOf(hat, HAT_BEANIE)));
  const brim = sdRoundBox(p, vec2(0.012, 1.247), vec2(0.108, 0.013), 0.01).add(off(isKindOf(hat, HAT_CAP)));
  const crown = sdEllipse(p, vec2(0, 1.258), vec2(0.09, 0.06)).add(off(isKindOf(hat, HAT_CAP).add(isKindOf(hat, HAT_BUCKET))));
  const bucket = sdRoundBox(p, vec2(0, 1.252), vec2(0.128, 0.016), 0.012).add(off(isKindOf(hat, HAT_BUCKET)));
  const longHair = sdRoundBox(p, vec2(0, 1.13), vec2(0.096, 0.11), 0.06).add(off(isKindOf(hat, HAT_LONG)));
  const human = min(min(head, beanie), min(min(brim, crown), min(bucket, longHair)));
  const helmet = sdEllipse(p, vec2(0, 1.205), vec2(0.1, 0.118));
  const headD = mix(human, helmet, robot);
  // arms (shoulder -> elbow -> hand), mirrored; per pose
  const arm = (side: number) => {
    const a = armPoints(side, kind, wave, clap);
    return min(sdCapsule(p, a.sh, a.e, 0.046), sdCapsule(p, a.e, a.h, 0.04));
  };
  const arms = min(arm(-1), arm(1));
  const cloth = min(min(torso, shoulders), arms);
  const body = min(min(legs, cloth), min(neck, headD));
  // empty chair: back panel + pan edge
  const seat = min(sdRoundBox(p, vec2(0, 0.62), vec2(0.21, 0.23), 0.05), sdRoundBox(p, vec2(0, 0.42), vec2(0.22, 0.045), 0.02));
  const d = mix(body, seat, isSeat);
  return vec4(d, cloth, headD, legs);
});

// skin tones (linear), hair colours, trousers (linear)
const SKIN = [
  [0.62, 0.42, 0.31],
  [0.5, 0.32, 0.22],
  [0.36, 0.22, 0.14],
  [0.24, 0.14, 0.09],
  [0.14, 0.08, 0.05],
  [0.7, 0.5, 0.38],
];
const HAIR = [
  [0.012, 0.01, 0.009],
  [0.05, 0.03, 0.018],
  [0.16, 0.1, 0.05],
  [0.38, 0.28, 0.14],
  [0.3, 0.29, 0.28],
];
const TROUSERS = [
  [0.03, 0.05, 0.1],
  [0.012, 0.012, 0.014],
  [0.14, 0.12, 0.08],
  [0.07, 0.07, 0.075],
  [0.02, 0.03, 0.06],
];

/** picks one of `list` (rgb triples) by a 0..1 hash */
const pick = (list: number[][], h: F): V3 => {
  let out: V3 = vec3(...(list[0] as [number, number, number]));
  for (let i = 1; i < list.length; i++) out = mix(out, vec3(...(list[i] as [number, number, number])), step(i / list.length, h));
  return out;
};

export class Crowd {
  readonly group = new Group();
  count = 0;
  private readonly materials: { dispose(): void }[] = [];
  private readonly disposables: { dispose(): void }[] = [];
  /** world positions of spectator heads (sampled) — used by flashes */
  readonly heads: Vector3[] = [];
  /** seats left empty (venues put chairs there unless `seatColors` was given) */
  readonly empty: SeatSpot[] = [];
  /** global scale on the visor/phone glow (venue look) */
  readonly glow = uniform(1);

  constructor(o: CrowdOptions) {
    this.group.name = 'crowd';
    const rnd = mulberry(o.seed ?? 7);
    const scale = o.scale ?? 1;

    // choose filled seats
    const filled: SeatSpot[] = [];
    const fill = Math.min(1, o.occupancy);
    const empties: SeatSpot[] = [];
    for (const s of o.seats) {
      if (rnd() < fill && filled.length < o.maxCount) filled.push(s);
      else empties.push(s);
    }
    this.count = filled.length;
    const headP = Math.min(1, 6000 / Math.max(1, filled.length));

    // team blocks: each section leans toward one palette colour
    const sectionTeam = new Map<number, Color>();
    const pickShirt = (section: number) => {
      let team = sectionTeam.get(section);
      if (!team) {
        team = o.palette.length ? o.palette[Math.floor(rnd() * o.palette.length)] : NEUTRAL_SHIRTS[0];
        sectionTeam.set(section, team);
      }
      const r = rnd();
      if (r < 0.46) return team;
      if (r < 0.64 && o.palette.length) return o.palette[Math.floor(rnd() * o.palette.length)];
      return NEUTRAL_SHIRTS[Math.floor(rnd() * NEUTRAL_SHIRTS.length)];
    };

    const items: { s: SeatSpot; kind: number; color: Color; sc: number }[] = [];
    const flagSpots: SeatSpot[] = [];
    for (const s of filled) {
      const r = rnd();
      const kind = r < 0.6 ? KIND_DOWN : r < 0.74 ? KIND_CLAP : r < 0.88 ? KIND_PHONE : KIND_UP;
      items.push({ s, kind, color: pickShirt(s.section), sc: scale * (0.9 + rnd() * 0.16) });
      if (rnd() < o.flagFraction) flagSpots.push(s);
      if (rnd() < headP) this.heads.push(new Vector3(s.x, s.y, s.z + 1.15 * scale));
    }
    if (o.seatColors?.length) {
      const cap = o.maxEmpty ?? Infinity;
      const keep = Math.max(1, Math.ceil(empties.length / Math.max(1, cap)));
      empties.forEach((s, i) => {
        if (i % keep) return;
        const base = o.seatColors![s.section % o.seatColors!.length];
        items.push({ s, kind: KIND_SEAT, color: base.clone().multiplyScalar(0.85 + rnd() * 0.2), sc: scale });
      });
    } else this.empty.push(...empties);

    if (items.length) this.buildImpostors(items, rnd, o.phones ?? 0.02, o.robotFans ?? 0.04, o.spill);
    if (flagSpots.length) this.group.add(this.buildFlags(flagSpots, o.palette, rnd, scale));
    if (o.flashes > 0 && this.heads.length) this.group.add(this.buildFlashes(o.flashes, rnd));
  }

  private buildImpostors(
    items: { s: SeatSpot; kind: number; color: Color; sc: number }[],
    rnd: () => number,
    phones: number,
    robotFans: number,
    spill?: SpillOptions,
  ): void {
    // phone torches cluster: a few sections light up, most stay dark
    const sectionTorch = new Map<number, number>();
    const torchRate = (section: number) => {
      let r = sectionTorch.get(section);
      if (r === undefined) {
        r = rnd() < 0.22 ? phones * 3.2 : phones * 0.35;
        sectionTorch.set(section, r);
      }
      return r;
    };
    // chunk by bearing around the centroid so frustum culling drops the stands behind the camera
    let cx = 0;
    let cy = 0;
    for (const it of items) {
      cx += it.s.x;
      cy += it.s.y;
    }
    cx /= items.length;
    cy /= items.length;
    const CHUNKS = Math.min(16, Math.max(1, Math.ceil(items.length / 600)));
    const chunks: (typeof items)[] = Array.from({ length: CHUNKS }, () => []);
    for (const it of items) {
      const a = (Math.atan2(it.s.y - cy, it.s.x - cx) + Math.PI) / (2 * Math.PI);
      chunks[Math.min(CHUNKS - 1, Math.floor(a * CHUNKS))].push(it);
    }
    const mat = this.makeMaterial(spill);
    const quad = new BufferGeometry();
    quad.setAttribute('position', new Float32BufferAttribute([-0.5, 0, 0, 0.5, 0, 0, 0.5, 1, 0, -0.5, 1, 0], 3));
    quad.setAttribute('uv', new Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
    quad.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
    quad.setIndex(new BufferAttribute(new Uint16Array([0, 1, 2, 0, 2, 3]), 1));
    this.disposables.push(quad);
    chunks.forEach((list, ci) => {
      if (!list.length) return;
      const pos = new Float32Array(list.length * 4);
      const look = new Float32Array(list.length * 4);
      const extra = new Float32Array(list.length * 4);
      const box = { min: new Vector3(Infinity, Infinity, Infinity), max: new Vector3(-Infinity, -Infinity, -Infinity) };
      list.forEach((it, i) => {
        // small jitter breaks the seat grid (the source of tier moire)
        const jx = (rnd() - 0.5) * 0.12;
        const jy = (rnd() - 0.5) * 0.12;
        const x = it.s.x + jx;
        const y = it.s.y + jy;
        pos.set([x, y, it.s.z, rnd()], i * 4);
        look.set([it.color.r, it.color.g, it.color.b, it.kind], i * 4);
        const isPhone = it.kind === KIND_PHONE;
        const torch = isPhone && rnd() < Math.min(1, torchRate(it.s.section) / 0.14) ? 0.5 + rnd() * 0.6 : 0;
        // scale, energy (bounce), robot-fan visor brightness (0 = human), torch
        const robot = it.kind !== KIND_SEAT && rnd() < robotFans ? 0.25 + rnd() * 0.5 : 0;
        extra.set([it.sc, rnd(), robot, torch], i * 4);
        box.min.min(new Vector3(x, y, it.s.z));
        box.max.max(new Vector3(x, y, it.s.z + QH * it.sc));
      });
      const geo = new BufferGeometry();
      geo.setIndex(quad.getIndex());
      for (const k of ['position', 'uv', 'normal']) geo.setAttribute(k, quad.getAttribute(k));
      geo.setAttribute('iPos', new InstancedBufferAttribute(pos, 4));
      geo.setAttribute('iLook', new InstancedBufferAttribute(look, 4));
      geo.setAttribute('iExtra', new InstancedBufferAttribute(extra, 4));
      const c = box.min.clone().add(box.max).multiplyScalar(0.5);
      geo.boundingSphere = new Sphere(c, box.min.distanceTo(box.max) / 2 + QW);
      const mesh = new Mesh(geo, mat);
      mesh.count = list.length;
      mesh.castShadow = false;
      mesh.receiveShadow = true;
      mesh.name = `crowd:impostors:${ci}`;
      this.group.add(mesh);
      this.disposables.push(geo);
    });
  }

  private makeMaterial(spill?: SpillOptions): MeshStandardNodeMaterial {
    const m = new MeshStandardNodeMaterial({ roughness: 0.75, metalness: 0 });
    const iPos = attribute('iPos', 'vec4') as unknown as V4;
    const iLook = attribute('iLook', 'vec4') as unknown as V4;
    const iExtra = attribute('iExtra', 'vec4') as unknown as V4;
    const seed = iPos.w;
    const kind = iLook.w;
    const sc = iExtra.x;
    const energy = iExtra.y;
    const isSeat = step(3.5, kind);
    const robot = step(0.01, iExtra.z).mul(float(1).sub(isSeat));
    const phase = seed.mul(6.283);
    // per-spectator variation (hashes of the seed)
    const hHat = hash(seed.mul(7121.3));
    const hat = float(hHat.mul(HAT_KINDS).floor()).min(HAT_KINDS - 1);
    const girth = mix(float(0.9), float(1.14), hash(seed.mul(313.7)));
    const lean = hash(seed.mul(911.1)).sub(0.5).mul(0.12);
    // --- vertex: a vertical quad turned toward the camera about +Z, bouncing with the cheer
    const base = iPos.xyz;
    const toCamV = normalize(vec2(cameraPosition.x.sub(base.x), cameraPosition.y.sub(base.y)).add(vec2(1e-4, 0)));
    const rightV = vec3(toCamV.y.negate(), toCamV.x, 0);
    const bounce: N = max(sin(time.mul(mix(float(4.2), float(7.4), energy)).add(phase)), 0)
      .mul(energy.mul(energy).mul(0.07))
      .mul(float(1).sub(isSeat));
    const worldPos: N = base
      .add(rightV.mul(positionLocal.x.mul(QW).mul(sc)))
      .add(vec3(0, 0, (positionLocal.y as N).mul(QH).mul(sc)));
    // the velocity pass reprojects positionPrevious (the raw quad otherwise): spectators
    // are static in the world, so only the camera's motion shows up in the motion vectors
    m.positionNode = Fn(() => {
      positionPrevious.assign(worldPos);
      return worldPos.add(vec3(0, 0, bounce));
    })();

    // --- fragment: SDF silhouette (girth and lean vary the body under the same quad)
    const q = vec2(uv().x.sub(0.5).mul(QW), uv().y.mul(QH));
    const p = vec2(q.x.sub(lean.mul(max(q.y.sub(0.62), 0))).div(mix(float(1), girth, smoothstep(1.02, 0.95, q.y))), q.y);
    const wave = sin(time.mul(mix(float(2.6), float(4.4), energy)).add(phase.mul(3.1)));
    const clap = abs(sin(time.mul(7.5).add(phase)));
    const S = spectatorSdf(p, kind, wave, clap, hat, robot) as unknown as V4;
    const d = S.x;
    const aa = fwidth(d).max(1e-4);
    const cov = smoothstep(aa, aa.negate(), d);
    // far away the edge is hashed against the TRAA jitter (resolves to soft coverage)
    const far = smoothstep(0.012, 0.045, aa);
    const ign = interleavedGradientNoise(screenCoordinate.xy.add(vec2(float(frameId).mod(64).mul(5.588238), 0)));
    const thr = kitFlags.mrt ? mix(float(0.5), ign.mul(0.9).add(0.05), far) : float(0.5);

    // normal: SDF gradient bulged into a rounded body (view space)
    const e = 0.012;
    const dx = (spectatorSdf(p.add(vec2(e, 0)), kind, wave, clap, hat, robot) as unknown as V4).x.sub(d);
    const dy = (spectatorSdf(p.add(vec2(0, e)), kind, wave, clap, hat, robot) as unknown as V4).x.sub(d);
    const g = normalize(vec2(dx, dy).add(vec2(1e-5, 0)));
    // rounded bodies: the bulge reaches ~13 cm in from the silhouette (heads are near spheres,
    // torsos and limbs read as cylinders instead of flat cut-outs)
    const rim = smoothstep(0.13, 0.0, d.negate());
    const inPlane = g.mul(rim.mul(0.94));
    const nf = sqrt(float(1).sub(dot(inPlane, inPlane)).max(0.02));
    const toCamF = normalize(vec2(cameraPosition.x.sub(base.x), cameraPosition.y.sub(base.y)).add(vec2(1e-4, 0)));
    const rightF = vec3(toCamF.y.negate(), toCamF.x, 0);
    const fwdF = vec3(toCamF.x, toCamF.y, 0);
    // leaning back slightly (tiered seating looks down at the field)
    const nW = normalize(rightF.mul(inPlane.x).add(vec3(0, 0, inPlane.y.add(0.12))).add(fwdF.mul(nf)));
    m.normalNode = normalize(cameraViewMatrix.mul(vec4(nW, 0)).xyz);

    // --- colours (linear albedo)
    const shirtIn = iLook.xyz;
    const lum = dot(shirtIn, vec3(0.2126, 0.7152, 0.0722));
    const jacket = mix(vec3(lum), shirtIn, 0.85).mul(0.7);
    const skin = pick(SKIN, hash(seed.mul(53.1)));
    const hair = pick(HAIR, hash(seed.mul(97.7)));
    const trousers = pick(TROUSERS, hash(seed.mul(211.3)));
    const hatCol = mix(shirtIn.mul(0.75), mix(vec3(0.02, 0.025, 0.035), vec3(0.55, 0.52, 0.46), hash(seed.mul(17.9))), step(0.55, hash(seed.mul(41.3))));
    const dCloth = S.y;
    const dHead = S.z;
    const dLegs = S.w;
    const onCloth = step(dCloth, d.add(1e-3));
    const onHead = step(dHead, d.add(1e-3));
    const onLegs = step(dLegs, d.add(1e-3)).mul(float(1).sub(onCloth));
    // jacket details: open front over a light tee, a team scarf, darker cuffs
    const openFront = step(0.72, hash(seed.mul(77.7))).mul(smoothstep(0.04, 0.03, abs(p.x))).mul(step(0.72, p.y)).mul(step(p.y, 0.99));
    const tee = mix(vec3(0.62, 0.62, 0.6), shirtIn.mul(0.9), step(0.5, hash(seed.mul(5.3))));
    const scarfOn = step(0.66, hash(seed.mul(131.9)));
    const scarf = scarfOn.mul(smoothstep(0.03, 0.02, abs(p.y.sub(1.0)))).mul(step(abs(p.x), 0.12));
    const scarfCol = mix(shirtIn, vec3(0.75, 0.75, 0.72), step(0.5, fract(p.x.mul(18))));
    let cloth: V3 = mix(jacket, tee, openFront);
    cloth = mix(cloth, scarfCol, scarf);
    // hands: skin at the end of each arm
    const handR = armPoints(1, kind, wave, clap).h;
    const handL = armPoints(-1, kind, wave, clap).h;
    const onHand = step(min(length(p.sub(handR)), length(p.sub(handL))), 0.05).mul(onCloth);
    // head: skin face, hair / hat on top (hairline varies per hat)
    const hp = p.sub(vec2(0, 1.195));
    const hairline = float(0.035).sub(hp.x.mul(hp.x).mul(4.5));
    const isHat = (k: number) => isKindOf(hat, k);
    const hairTop = step(hairline, hp.y).mul(float(1).sub(isHat(HAT_BALD)));
    const longSides = isHat(HAT_LONG).mul(step(0.062, abs(hp.x)).add(step(0.05, hp.y)).min(1));
    const hatTop = isHat(HAT_CAP).add(isHat(HAT_BEANIE)).add(isHat(HAT_BUCKET)).mul(step(0.032, hp.y));
    const brimBand = isHat(HAT_CAP).mul(step(abs(hp.y.sub(0.052)), 0.014));
    let headCol: V3 = skin;
    headCol = mix(headCol, hair, max(hairTop, longSides));
    headCol = mix(headCol, hatCol, hatTop);
    headCol = mix(headCol, hatCol.mul(0.55), brimBand);
    // face (resolves only up close): eye sockets and brows, a shadow under a cap's peak,
    // a hint of nose and mouth
    const eyeD = length(vec2(abs(hp.x).sub(0.03), hp.y.sub(0.004)).mul(vec2(1, 1.5)));
    const eyes = smoothstep(0.016, 0.008, eyeD).mul(0.55);
    const brows = step(abs(hp.y.sub(0.024)), 0.005).mul(step(abs(hp.x), 0.052)).mul(step(0.01, abs(hp.x))).mul(0.3);
    const mouth = step(abs(hp.y.add(0.045)), 0.004).mul(step(abs(hp.x), 0.018)).mul(0.3);
    const peakShade = isHat(HAT_CAP).add(isHat(HAT_BUCKET)).mul(smoothstep(0.0, 0.035, hp.y)).mul(0.4);
    const face = float(1).sub(max(max(eyes, brows), max(mouth, peakShade)).mul(float(1).sub(max(hairTop, longSides))));
    headCol = headCol.mul(face.max(0.35));
    // robot fan: G1 helmet (dark or satin metal) with a team-tinted visor band
    const tone = hash(seed.mul(7919));
    const metal = mix(vec3(0.05, 0.055, 0.065), vec3(0.4, 0.42, 0.45), tone.mul(tone));
    headCol = mix(headCol, metal, robot);
    const neckSkin = step(p.y, 1.1).mul(step(0.98, p.y)).mul(onHead.oneMinus()).mul(onCloth.oneMinus()).mul(onLegs.oneMinus());
    let col: V3 = mix(trousers, cloth, onCloth);
    col = mix(col, skin, max(onHand, neckSkin));
    col = mix(col, vec3(0.02, 0.02, 0.022), step(p.y, 0.075).mul(onLegs));
    col = mix(col, headCol, onHead);
    col = mix(col, shirtIn.mul(0.55), isSeat);
    m.colorNode = col;
    m.roughnessNode = mix(mix(float(0.85), float(0.62), onHead), float(0.3), robot.mul(onHead)).add(isSeat.mul(-0.2));
    m.metalnessNode = robot.mul(onHead).mul(0.6);

    // emissive: robot-fan visor, phone torches, floodlight spill from across the bowl
    const vp = p.sub(vec2(0, 1.215));
    const visor: N = smoothstep(0.022, 0.012, abs(vp.y)).mul(smoothstep(0.088, 0.07, abs(vp.x))).mul(onHead).mul(robot);
    const detail = smoothstep(0.03, 0.008, aa);
    const visorCol = mix(shirtIn, vec3(0.6, 0.9, 1.0), 0.35).mul(iExtra.z.mul(3.2));
    // torch: a warm-white dot above the raised right hand, kept >= ~1.3 px so it never sparkles
    const tr = max(float(0.026), aa.mul(1.3));
    const tp = p.sub(handR.add(vec2(0, 0.055)));
    const sway = sin(time.mul(0.9).add(phase.mul(2.0))).mul(0.15).add(0.85);
    const torch: N = smoothstep(tr, tr.mul(0.4), length(tp)).mul(iExtra.w).mul(float(0.026).div(tr).pow(2)).mul(30).mul(sway);
    const glowE: N = visorCol.mul(visor).mul(detail).add(vec3(1.0, 0.93, 0.8).mul(torch)).mul(this.glow).mul(float(1).sub(isSeat));
    m.emissiveNode = spill ? glowE.add(col.mul(standSpill(spill, base as N, nW as N))) : glowE;
    // the torch dot sits outside the silhouette: let it through the mask
    m.maskNode = cov.greaterThan(thr).or(torch.greaterThan(0.5));
    this.materials.push(m);
    return m;
  }

  private buildFlags(spots: SeatSpot[], palette: Color[], rnd: () => number, scale: number): InstancedMesh {
    const pole = new PlaneGeometry(0.02, 1.1).rotateX(Math.PI / 2).translate(0, 0, 0.55).toNonIndexed();
    pole.setAttribute('part', new Float32BufferAttribute(new Float32Array(pole.getAttribute('position').count).fill(0), 1));
    const cloth = new PlaneGeometry(0.62, 0.4, 8, 1).rotateX(Math.PI / 2).translate(0.31, 0, 0.88).toNonIndexed();
    cloth.setAttribute('part', new Float32BufferAttribute(new Float32Array(cloth.getAttribute('position').count).fill(1), 1));
    const geo = new BufferGeometry();
    for (const k of ['position', 'normal', 'uv', 'part']) {
      const a = pole.getAttribute(k);
      const b = cloth.getAttribute(k);
      const arr = new Float32Array(a.array.length + b.array.length);
      arr.set(a.array as Float32Array, 0);
      arr.set(b.array as Float32Array, a.array.length);
      geo.setAttribute(k, new Float32BufferAttribute(arr, a.itemSize));
    }
    pole.dispose();
    cloth.dispose();
    const n = spots.length;
    const colA = new Float32Array(n * 3);
    const colB = new Float32Array(n * 3);
    const meta = new Float32Array(n * 2);
    const mat = new MeshStandardNodeMaterial({ roughness: 0.8, metalness: 0, side: 2 });
    const mesh = new InstancedMesh(geo, mat, n);
    const m4 = new Matrix4();
    const q = new Quaternion();
    const up = new Vector3(0, 0, 1);
    const pal = palette.length ? palette : NEUTRAL_SHIRTS;
    spots.forEach((s, i) => {
      const yaw = s.yaw + Math.PI / 2 + (rnd() - 0.5) * 0.8;
      q.setFromAxisAngle(up, yaw);
      m4.compose(new Vector3(s.x, s.y, s.z + 0.55 * scale), q, new Vector3(scale, scale, scale));
      mesh.setMatrixAt(i, m4);
      const a = pal[Math.floor(rnd() * pal.length)];
      const b = rnd() < 0.5 ? new Color('#f4f4f4') : pal[Math.floor(rnd() * pal.length)];
      colA.set([a.r, a.g, a.b], i * 3);
      colB.set([b.r, b.g, b.b], i * 3);
      meta.set([rnd() * 6.283, yaw], i * 2);
    });
    geo.setAttribute('iColA', new InstancedBufferAttribute(colA, 3));
    geo.setAttribute('iColB', new InstancedBufferAttribute(colB, 3));
    geo.setAttribute('iMeta', new InstancedBufferAttribute(meta, 2));
    const p = attribute('part', 'float');
    const a = attribute('iColA', 'vec3');
    const b = attribute('iColB', 'vec3');
    const meta2 = attribute('iMeta', 'vec2');
    const u = uv().x;
    const band = step(0.5, fract(uv().y.mul(1.5)));
    mat.colorNode = mix(vec3(0.6, 0.62, 0.65), mix(a, b, band).mul(0.8), p);
    const wave = sin(u.mul(9).sub(time.mul(7)).add(meta2.x)).mul(0.09).mul(u).mul(p);
    const lift = sin(time.mul(2.2).add(meta2.x)).mul(0.05).mul(p);
    const yaw = meta2.y;
    mat.positionNode = positionLocal.add(vec3(cos(yaw.add(1.5708)).mul(wave), sin(yaw.add(1.5708)).mul(wave), lift.mul(u)));
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    mesh.name = 'crowd:flags';
    this.disposables.push(geo, mat);
    return mesh;
  }

  private buildFlashes(count: number, rnd: () => number): Sprite {
    const n = Math.min(count, this.heads.length * 4);
    const data = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      const h = this.heads[Math.floor(rnd() * this.heads.length)];
      data.set([h.x + (rnd() - 0.5) * 0.3, h.y + (rnd() - 0.5) * 0.3, h.z + 0.1, rnd()], i * 4);
    }
    const attr = new InstancedBufferAttribute(data, 4);
    const p = instancedBufferAttribute(attr) as unknown as V4;
    const mat = new SpriteNodeMaterial();
    makeAdditive(mat);
    const period = float(5).add(hash(instanceIndex).mul(12));
    const local = fract(time.add(p.w.mul(97)).div(period)).mul(period);
    const on = smoothstep(0.11, 0.0, local);
    const soft = smoothstep(0.5, 0.0, length(uv().sub(0.5)));
    const k = uniform(60);
    mat.colorNode = vec4(vec3(0.85, 0.92, 1.0).mul(k).mul(on).mul(soft.mul(soft).mul(soft)), 1);
    mat.positionNode = p.xyz;
    mat.scaleNode = on.mul(0.55).add(0.0001);
    const s = new Sprite(mat);
    s.count = n;
    s.frustumCulled = false;
    s.name = 'crowd:flashes';
    this.disposables.push(mat);
    return s;
  }

  dispose(): void {
    this.group.removeFromParent();
    this.materials.forEach((m) => m.dispose());
    this.disposables.forEach((d) => d.dispose());
  }
}
