// Velodrome interior around the oval: LED barrier and glass, a two-tier bowl (lower tier,
// concourse, LED fascia, upper tier) filled with the shared instanced robot crowd and lit by
// spill falling off away from the track, aisle step lights, a dark roof with LED-lit
// trusses, catwalk floodlights with light shafts and dust, and a hanging video cube.
// Everything follows the Oval parameterisation so it hugs the banking.
import {
  BackSide,
  BoxGeometry,
  BufferGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  Quaternion,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  type Object3D,
  PMREMGenerator,
  PlaneGeometry,
  type PerspectiveCamera,
  SRGBColorSpace,
  Scene,
  Sprite,
  SpriteNodeMaterial,
  InstancedBufferAttribute,
  type Texture,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  abs,
  billboarding,
  cameraPosition,
  float,
  fract,
  max,
  mix,
  mx_noise_float,
  positionWorld,
  pow,
  smoothstep,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  instancedBufferAttribute,
  hash,
  instanceIndex,
  sin,
  time,
  length,
} from 'three/tsl';
import type { QualityTier } from '../../core/types';
import { type LampSpec, buildLamps } from '../../stage/kit/floodlights';
import { Struts } from '../../stage/kit/struts';
import { CROWD_BUDGET } from '../../stage/venue/types';
import { FanCrowd, type FanSpot, fanGeometry } from './crowd';
import { glowMaterial } from './glow';
import { type ShaftSpec, buildAirDust, buildShafts } from './shafts';
import type { Oval } from './layout';
import { adBoardTexture, ringBoardTexture } from './textures';
import { coarseRaycast, lin } from './track';

const Z = new Vector3(0, 0, 1);

/** Point at (s, u) on the oval offset outward by dh (horizontal, along the edge normal) and up by dz. */
function off(oval: Oval, s: number, u: number, dh: number, dz: number, out = new Vector3()): Vector3 {
  const e = oval.edge(s);
  const p = oval.at(s, u);
  return out.set(p.x + e.nx * dh, p.y + e.ny * dh, p.z + dz);
}

/**
 * Extrudes a profile [(dh, dz)...] (relative to the oval point at u = base) along s. uv.x = s,
 * uv.y = cumulative profile length.
 */
export function extrudeAlong(oval: Oval, s0: number, s1: number, ds: number, base: number, profile: [number, number][]): BufferGeometry {
  const ns = Math.max(1, Math.ceil((s1 - s0) / ds));
  const np = profile.length;
  const pos = new Float32Array((ns + 1) * np * 3);
  const uvs = new Float32Array((ns + 1) * np * 2);
  const v = new Vector3();
  const acc: number[] = [0];
  for (let j = 1; j < np; j++) acc.push(acc[j - 1] + Math.hypot(profile[j][0] - profile[j - 1][0], profile[j][1] - profile[j - 1][1]));
  let k = 0;
  for (let i = 0; i <= ns; i++) {
    const s = s0 + ((s1 - s0) * i) / ns;
    for (let j = 0; j < np; j++) {
      off(oval, s, base, profile[j][0], profile[j][1], v);
      pos.set([v.x, v.y, v.z], k * 3);
      uvs.set([s, acc[j]], k * 2);
      k++;
    }
  }
  const index: number[] = [];
  for (let i = 0; i < ns; i++) {
    for (let j = 0; j < np - 1; j++) {
      const a = i * np + j;
      const b = (i + 1) * np + j;
      // front faces toward the track and up (profile runs outward/upward, s along the riding direction)
      index.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  g.setIndex(index);
  g.computeVertexNormals();
  return g;
}

export interface LightRig {
  /** fixture positions (world) */
  fixtures: Vector3[];
  /** aim point on the track for each fixture */
  aims: Vector3[];
  /** indices of fixtures that draw a visible beam */
  beams: number[];
  /** indices of the stand-side lamps that light pools on the main stand's front rows */
  crowd: number[];
  catwalks: { x0: number; x1: number; y: number; z: number }[];
}

/** Where the crowd lamps' pools sit on the main stand (dh from the barrier, row height). */
export const CROWD_POOL = { dh: 3.6, period: 9.75 };

/**
 * Floodlight rig: two catwalks over the home straight aiming at the lanes (these draw the
 * beams and light pools) plus fixtures over the turns and the back straight.
 */
export function lightRig(oval: Oval): LightRig {
  const fixtures: Vector3[] = [];
  const aims: Vector3[] = [];
  const beams: number[] = [];
  const W = oval.p.width;
  const yIn = oval.p.yIn;
  const zC = 17.5;
  const catwalks = [
    { x0: oval.p.x0 - 2, x1: oval.p.x1 + 2, y: yIn - W - 9, z: zC },
    { x0: oval.p.x0 - 2, x1: oval.p.x1 + 2, y: yIn + 9, z: zC },
  ];
  let k = 0;
  for (const cw of catwalks) {
    for (let x = oval.p.x0 + 1; x <= oval.p.x1 - 1; x += 6.5) {
      const outer = cw.y < 0;
      const lane = (k % 3) - 1; // -1, 0, 1: spread the aim points across the lanes
      fixtures.push(new Vector3(x, cw.y, cw.z));
      // both catwalks light the same cross-track band at x: one pool every 6.5 m, dark between
      aims.push(new Vector3(x, yIn - W / 2 + lane * W * 0.3 + (outer ? -1 : 1), 0));
      beams.push(fixtures.length - 1);
      k++;
    }
  }
  for (let s = oval.straight + 4; s < oval.length - 4; s += 9) {
    const p = oval.at(s, W / 2);
    const a = oval.at(s, W * 0.4);
    fixtures.push(new Vector3(p.x, p.y, 22));
    aims.push(new Vector3(a.x, a.y, a.z));
  }
  // crowd lamps: from the stand-side catwalk, steeply down onto the front rows of the main
  // stand (the shafts cross the upper frame of every low infield camera)
  const crowd: number[] = [];
  const yPool = yIn - W - oval.p.outer - CROWD_POOL.dh;
  const zPool = 0.94 + 1.55 + 3 * 0.42;
  for (let x = oval.p.x0 + 4.25; x <= oval.p.x1 - 2; x += CROWD_POOL.period) {
    fixtures.push(new Vector3(x, catwalks[0].y - 0.4, catwalks[0].z - 0.2));
    aims.push(new Vector3(x + 0.8, yPool, zPool));
    crowd.push(fixtures.length - 1);
  }
  return { fixtures, aims, beams, crowd, catwalks };
}

export interface VenueOptions {
  rig: LightRig;
  tier: QualityTier;
  /** team colours present in the line-up (crowd shirts / chairs) */
  teamColors: string[];
}

/** Stand cross-section (metres, relative to the top of the outer banking at the barrier). */
export interface StandSpec {
  /** lower tier */
  rows: number;
  tread: number;
  rise: number;
  /** front of the first lower row (dh) and its height above the barrier foot */
  h0: number;
  z0: number;
  /** concourse depth between the tiers and height of the upper fascia */
  concourse: number;
  fascia: number;
  /** upper tier */
  rows2: number;
  tread2: number;
  rise2: number;
}

export function standSpec(tier: QualityTier): StandSpec {
  const low = tier === 'low';
  return { rows: low ? 7 : 12, tread: 0.85, rise: 0.42, h0: 0.6, z0: 1.55, concourse: 2.4, fascia: 3.3, rows2: low ? 5 : tier === 'ultra' ? 12 : 10, tread2: 0.82, rise2: 0.5 };
}

/** Front edge (dh, dz) of the upper tier's first tread. */
function upperStart(d: StandSpec): [number, number] {
  const dh1 = d.h0 + d.rows * d.tread;
  const zTop = d.z0 + (d.rows - 1) * d.rise;
  return [dh1 + d.concourse, zTop + d.fascia];
}

/**
 * Light spill from the floodlit track: ~0.6 at the barrier, falling to ~0.14 at the back of the
 * upper tier (distance from the track's outer edge, as a stadium-shaped SDF in world xy).
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function spillNode(oval: Oval, near = 0.6, far = 0.14, reach = 18): any {
  const R = oval.p.radius;
  const xa = oval.p.x0;
  const xb = oval.p.x1;
  const yc = oval.p.yIn + R;
  const rOut = R + oval.p.width + oval.p.outer * 0.9;
  const p = positionWorld;
  const dx = max(max(float(xa).sub(p.x), p.x.sub(xb)), 0);
  const d = vec2(dx, p.y.sub(yc)).length().sub(rOut);
  return mix(float(near), float(far), smoothstep(0, reach, d));
}

/**
 * The crowd lamps' light pools on the main stand (1 at a pool centre, 0 away from the pools),
 * a world-space ellipse every CROWD_POOL.period metres along the home straight.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function poolNode(oval: Oval): any {
  const W = oval.p.width;
  const yBar = oval.p.yIn - W - oval.p.outer;
  const yc = yBar - CROWD_POOL.dh;
  const per = CROWD_POOL.period;
  const x0 = oval.p.x0 + 4.25 + 0.8;
  const p = positionWorld;
  const dx = fract(p.x.sub(x0).div(per).add(0.5)).sub(0.5).mul(per);
  const dy = p.y.sub(yc);
  const f = smoothstep(3.4, 0.4, vec2(dx, dy.mul(0.8)).length());
  const inside = step(oval.p.x0 - 1, p.x).mul(step(p.x, oval.p.x1 + 1)).mul(step(p.y, yBar - 0.2));
  return f.mul(f).mul(inside);
}

export class Venue {
  readonly group = new Group();
  private readonly disposables: { dispose(): void }[] = [];
  private readonly boardOffset = uniform(0);
  envTexture: Texture | null = null;
  /** spectators in the stands */
  crowdCount = 0;
  private crowd: FanCrowd | null = null;
  /** screen-size cap of the dust motes: metres per 3 px at 1 m from the lens */
  private readonly motePx = uniform(0.004);

  constructor(
    readonly oval: Oval,
    readonly opts: VenueOptions,
  ) {
    this.group.name = 'velodrome:venue';
  }

  private keep<T extends { dispose(): void }>(x: T): T {
    this.disposables.push(x);
    return x;
  }

  private mesh(geo: BufferGeometry, mat: MeshStandardNodeMaterial | MeshBasicNodeMaterial, name: string, shadow = false): Mesh {
    this.keep(geo);
    const m = new Mesh(geo, mat);
    m.name = name;
    m.receiveShadow = shadow;
    m.castShadow = false;
    this.group.add(m);
    return m;
  }

  build(): void {
    const { oval } = this;
    const uEnd = oval.p.width + oval.p.outer;
    const L = oval.length;
    const ds = 0.8;
    const d = standSpec(this.opts.tier);
    const spill = spillNode(oval, 0.56, 0.17);

    // --- barrier: LED ad boards facing the track, rail, glass ---------------------------
    const adTex = this.keep(adBoardTexture());
    const adMat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:ads' }));
    // metres per texture repeat, chosen so a whole number of repeats closes the oval (no
    // board or slogan is cut where the ribbon meets itself)
    const reps = adTex.image.width / 1024;
    const adPeriod = L / Math.max(1, Math.round(L / (7.5 * reps)));
    const adUV = vec2(uv().x.div(-adPeriod).add(this.boardOffset), uv().y.div(0.85));
    // LED pixel lattice up close
    const lattice = float(0.84).add(abs(fract(uv().y.mul(110)).sub(0.5)).mul(0.32));
    adMat.colorNode = texture(adTex, adUV).rgb.mul(1.45).mul(lattice);
    this.mesh(extrudeAlong(oval, 0, L, ds, uEnd, [[0, 0], [0, 0.85]]), adMat, 'barrier:ads');
    const frameMat = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:barrier', color: 0x1a1f28, roughness: 0.35, metalness: 0.7 }));
    this.mesh(extrudeAlong(oval, 0, L, ds, uEnd, [[0.0, 0.85], [0.0, 0.92], [0.08, 0.95], [0.12, 0.95], [0.12, 0.0]]), frameMat, 'barrier:frame');
    // LED light strip under the rail
    const ledMat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:led' }));
    const ledPeriod = L / Math.max(1, Math.round(L / 28));
    const ledPhase = fract(uv().x.div(ledPeriod).sub(this.boardOffset.mul(4)));
    ledMat.colorNode = mix(vec3(0.25, 0.75, 1.6), vec3(1.7, 1.35, 0.35), smoothstep(0.45, 0.55, ledPhase).mul(smoothstep(1.0, 0.9, ledPhase))).mul(1.3);
    this.mesh(extrudeAlong(oval, 0, L, ds, uEnd, [[-0.005, 0.86], [-0.005, 0.89]]), ledMat, 'barrier:led');
    const glassMat = this.keep(
      new MeshStandardNodeMaterial({ name: 'velodrome:glass', color: 0x9fc3e6, roughness: 0.05, metalness: 0.0, transparent: true, opacity: 0.1, side: DoubleSide, depthWrite: false }),
    );
    this.mesh(extrudeAlong(oval, 0, L, ds, uEnd, [[0.06, 0.95], [0.06, 1.85]]), glassMat, 'barrier:glass');
    this.mesh(extrudeAlong(oval, 0, L, ds, uEnd, [[0.03, 1.85], [0.03, 1.9], [0.09, 1.9], [0.09, 1.85]]), frameMat, 'barrier:toprail');

    // --- stands: lower tier, concourse, LED fascia, upper tier ----------------------------
    const standMat = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:stands', roughness: 0.82, metalness: 0.05 }));
    // treads dark blue-grey concrete with a lighter nosing on every step
    const nosing = step(0.9, fract(uv().y.div(d.tread + d.rise)));
    standMat.colorNode = mix(vec3(...lin(0x161c28)), vec3(...lin(0x2a3446)), nosing).mul(spill).mul(poolNode(oval).mul(1.6).add(1));
    const lower: [number, number][] = [[0.12, 0.0], [0.12, d.z0 - 0.45], [d.h0, d.z0 - 0.45]];
    for (let r = 0; r < d.rows; r++) lower.push([d.h0 + r * d.tread, d.z0 + r * d.rise], [d.h0 + (r + 1) * d.tread, d.z0 + r * d.rise]);
    const [u0, uz] = upperStart(d);
    const concourseZ = d.z0 + (d.rows - 1) * d.rise;
    lower.push([u0 - 0.1, concourseZ]); // concourse floor
    lower.push([u0 - 0.1, uz - 0.4], [u0, uz - 0.4]); // fascia wall (LED band on its face)
    for (let r = 0; r < d.rows2; r++) lower.push([u0 + r * d.tread2, uz + r * d.rise2], [u0 + (r + 1) * d.tread2, uz + r * d.rise2]);
    const back = lower[lower.length - 1];
    lower.push([back[0], back[1] + 3.2], [back[0] + 0.4, back[1] + 3.2], [back[0] + 0.4, back[1] + 16]);
    const stands = this.mesh(extrudeAlong(oval, 0, L, 0.9, uEnd, lower), standMat, 'stands', true);
    // ray tests see the bowl's envelope (every other row nosing), 4 m apart along the oval
    const envelope = lower.filter((_, i) => i % 4 === 0 || i >= lower.length - 3);
    this.keep(coarseRaycast(stands, extrudeAlong(oval, 0, L, 4, uEnd, envelope)));

    // LED fascia between the tiers: one continuous ribbon all round (FrontSide only, so its
    // text never shows mirrored from behind)
    const ringTex = this.keep(ringBoardTexture());
    const ringMat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:ring' }));
    const ringPeriod = L / Math.max(1, Math.round(L / 36));
    ringMat.colorNode = texture(ringTex, vec2(uv().x.div(-ringPeriod).sub(this.boardOffset.mul(0.5)), uv().y.div(1.1))).rgb.mul(1.25).mul(lattice);
    this.mesh(extrudeAlong(oval, 0, L, 0.9, uEnd, [[u0 - 0.12, uz - 1.45], [u0 - 0.12, uz - 0.35]]), ringMat, 'stands:ring');
    // warm concourse light line under the fascia lip, and cool step lights on every aisle
    const lineMat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:concourse' }));
    lineMat.colorNode = vec3(1.6, 1.05, 0.55);
    this.mesh(extrudeAlong(oval, 0, L, 0.9, uEnd, [[u0 - 0.2, uz - 0.38], [u0 - 0.6, uz - 0.38]]), lineMat, 'stands:concourse');
    // upper tier rail light (top of the bowl)
    const topMat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:toplight' }));
    topMat.colorNode = vec3(0.35, 0.6, 1.4);
    this.mesh(extrudeAlong(oval, 0, L, 0.9, uEnd, [[back[0] + 0.05, back[1] + 3.0], [back[0] + 0.05, back[1] + 3.12]]), topMat, 'stands:toplight');

    // --- balustrades: a glass front with a thin lit top rail on the upper tier, a warm LED
    // line under the first row's nosing behind the barrier glass ------------------------------
    const railLed = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:railled' }));
    railLed.colorNode = vec3(0.85, 0.95, 1.25).mul(1.6);
    this.mesh(extrudeAlong(oval, 0, L, 0.9, uEnd, [[u0 - 0.12, uz - 0.35], [u0 - 0.12, uz + 0.62]]), glassMat, 'stands:upperglass');
    this.mesh(extrudeAlong(oval, 0, L, 0.9, uEnd, [[u0 - 0.15, uz + 0.62], [u0 - 0.15, uz + 0.68], [u0 - 0.07, uz + 0.68], [u0 - 0.07, uz + 0.62]]), frameMat, 'stands:upperrail');
    this.mesh(extrudeAlong(oval, 0, L, 0.9, uEnd, [[u0 - 0.155, uz + 0.585], [u0 - 0.155, uz + 0.615]]), railLed, 'stands:upperled');
    this.mesh(extrudeAlong(oval, 0, L, ds, uEnd, [[0.025, 1.83], [0.025, 1.85]]), railLed, 'barrier:railled');
    const nosingLed = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:nosingled' }));
    nosingLed.colorNode = vec3(1.5, 0.95, 0.5).mul(0.9);
    this.mesh(extrudeAlong(oval, 0, L, 0.9, uEnd, [[d.h0 - 0.005, d.z0 - 0.06], [d.h0 - 0.005, d.z0 - 0.02]]), nosingLed, 'stands:nosingled');

    // --- crowd on lit seats, vomitories, camera platforms, aisle lights ---------------------
    // spill from the track, and the crowd lamps' pools on the main stand's front rows
    const light = spill.mul(poolNode(oval).mul(2.4).add(1));
    this.buildCrowd(uEnd, d, light);
    this.buildStandFeatures(uEnd, d, light);

    // --- roof -----------------------------------------------------------------------------
    this.buildRoof();
  }

  /** Stand features that take seats away: vomitories and TV camera platforms (s on the inner edge). */
  standGaps(d: StandSpec): { vom: number[]; vomRows: [number, number]; plat: number[]; platRows: [number, number] } {
    const { oval } = this;
    const S = oval.straight;
    const C = oval.turn;
    const plat = [S - 18, S - 50, S + C / 2, 2 * S + C + 30];
    const vom: number[] = [];
    for (let v = 8; v < oval.length - 4; v += 16) if (plat.every((p) => Math.abs(p - v) > 5)) vom.push(v);
    const r0 = d.rows >= 9 ? 3 : 2;
    return { vom, vomRows: [r0, Math.min(d.rows - 2, r0 + 4)], plat, platRows: [0, 2] };
  }

  /** Seat spots on both tiers; aisles every ~9 m of the inner edge; vomitories and platforms keep clear. */
  seatSpots(uEnd: number, d: StandSpec): { spots: FanSpot[]; aisles: Vector3[] } {
    const { oval } = this;
    const L = oval.length;
    const pitch = 0.56;
    const aisleEvery = 9;
    const aisleW = 1.1;
    const spots: FanSpot[] = [];
    const aisles: Vector3[] = [];
    const [u0, uz] = upperStart(d);
    const gaps = this.standGaps(d);
    const rows: [number, number][] = [];
    for (let r = 0; r < d.rows; r++) rows.push([d.h0 + r * d.tread + 0.48, d.z0 + r * d.rise]);
    for (let r = 0; r < d.rows2; r++) rows.push([u0 + r * d.tread2 + 0.46, uz + r * d.rise2]);
    const a = new Vector3();
    const b = new Vector3();
    rows.forEach(([dh, dz], ri) => {
      let s = 0;
      const inVom = ri >= gaps.vomRows[0] && ri <= gaps.vomRows[1];
      const inPlat = ri >= gaps.platRows[0] && ri <= gaps.platRows[1] + 1;
      while (s < L) {
        // world spacing of one unit of s at this offset (turns spread the rows out)
        off(oval, s, uEnd, dh, dz, a);
        off(oval, s + 0.05, uEnd, dh, dz, b);
        const scale = Math.max(1e-3, a.distanceTo(b) / 0.05);
        const inAisle = s % aisleEvery < aisleW / scale;
        const blocked = (inVom && gaps.vom.some((v) => Math.abs(v - s) * scale < 1.45)) || (inPlat && gaps.plat.some((v) => Math.abs(v - s) * scale < 2.1));
        if (!inAisle && !blocked) {
          const e = oval.edge(s);
          // the back rows of the lower tier sit under the LED fascia: no raised arms in the last
          // four (they would cut the lettering for a low infield lens), seated in the last two
          const fromBack = d.rows - 1 - ri;
          const maxPose = fromBack < 0 ? undefined : fromBack < 2 ? 1 : fromBack < 4 ? 2 : undefined;
          spots.push({ x: a.x, y: a.y, z: a.z, yaw: Math.atan2(-e.ny, -e.nx), section: Math.floor(s / 40) + (ri >= d.rows ? 1000 : 0), maxPose });
        } else if (inAisle && s % aisleEvery < 0.5 * (pitch / scale)) {
          // one step light per aisle per row, on the step nosing
          aisles.push(off(oval, s + aisleW / (2 * scale), uEnd, dh - 0.46, dz + 0.02));
        }
        s += pitch / scale;
      }
    });
    return { spots, aisles };
  }

  private buildCrowd(uEnd: number, d: StandSpec, light: ReturnType<typeof spillNode>): void {
    const tier = this.opts.tier;
    const { spots, aisles } = this.seatSpots(uEnd, d);
    const budget = CROWD_BUDGET[tier];
    const palette = [...new Set(this.opts.teamColors)].map((c) => new Color().setStyle(c, SRGBColorSpace));
    const crowd = new FanCrowd(
      {
        spots,
        occupancy: Math.min(0.92, budget / Math.max(1, spots.length)),
        maxCount: budget,
        palette,
        seat: new Color('#1a3358'),
        flashes: tier === 'low' ? 0 : 700,
        seed: 23,
      },
      light,
    );
    this.crowd = crowd;
    this.crowdCount = crowd.count;
    this.group.add(crowd.group);
    // aisle step lights: small amber LEDs, hundreds of tiny points around the bowl
    if (aisles.length) {
      const lgeo = this.keep(new BoxGeometry(0.16, 0.16, 0.03));
      const lmat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:steplight' }));
      lmat.colorNode = vec3(2.6, 1.5, 0.6);
      const lim = new InstancedMesh(lgeo, lmat, aisles.length);
      const m = new Matrix4();
      aisles.forEach((p, i) => lim.setMatrixAt(i, m.makeTranslation(p.x, p.y, p.z)));
      lim.instanceMatrix.needsUpdate = true;
      lim.computeBoundingSphere();
      lim.name = 'stands:steplights';
      lim.raycast = () => {};
      this.group.add(lim);
    }
  }

  /**
   * Vomitories through the lower tier (dark tunnels glowing warm from the concourse) and TV
   * camera platforms with their operators on the front rows.
   */
  private buildStandFeatures(uEnd: number, d: StandSpec, light: ReturnType<typeof spillNode>): void {
    const { oval } = this;
    const gaps = this.standGaps(d);
    const [rA, rB] = gaps.vomRows;
    const concrete = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:vomwall', roughness: 0.8, metalness: 0.05 }));
    concrete.colorNode = vec3(...lin(0x2a3140)).mul(light);
    const rail = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:vomrail', color: 0x8a919c, roughness: 0.3, metalness: 0.9 }));
    const tunnel = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:vomglow' }));
    // a warm (2700 K) concourse seen down a dark tunnel: bright floor and far wall, black frame
    const tu = uv();
    const depth = smoothstep(0.0, 0.42, abs(tu.x.sub(0.5))).oneMinus().mul(smoothstep(0.98, 0.55, tu.y));
    const floor = smoothstep(0.35, 0.0, tu.y);
    tunnel.colorNode = vec3(1.0, 0.56, 0.24).mul(depth.mul(0.9).add(floor.mul(0.8)).mul(depth)).mul(1.6);
    const box = this.keep(new BoxGeometry(1, 1, 1));
    const plane = this.keep(new PlaneGeometry(1, 1));
    const p = new Vector3();
    const place = (m: Mesh, s: number, dh: number, dz: number, w: number, depthM: number, h: number) => {
      const e = oval.edge(s);
      off(oval, s, uEnd, dh, dz, p);
      m.position.copy(p);
      m.quaternion.setFromRotationMatrix(new Matrix4().makeBasis(new Vector3(-e.ny, e.nx, 0), new Vector3(e.nx, e.ny, 0), Z));
      m.scale.set(w, depthM, h);
      m.castShadow = false;
      m.receiveShadow = false;
      m.raycast = () => {};
      this.group.add(m);
      return m;
    };
    const dhF = d.h0 + rA * d.tread;
    const dhB = d.h0 + (rB + 1) * d.tread;
    const zF = d.z0 + rA * d.rise - d.rise;
    const zT = d.z0 + rB * d.rise + 0.06;
    for (const v of gaps.vom) {
      const w = 2.3;
      // landing slab over the tunnel, side parapets with handrails
      place(new Mesh(box, concrete), v, (dhF + dhB) / 2, zT - 0.08, w + 0.5, dhB - dhF, 0.16);
      for (const side of [-1, 1]) {
        const e = oval.edge(v);
        const t = new Vector3(-e.ny, e.nx, 0);
        const wall = place(new Mesh(box, concrete), v, (dhF + dhB) / 2, (zF + zT) / 2 + 0.45, 0.16, dhB - dhF, zT - zF + 0.9);
        wall.position.addScaledVector(t, (side * (w + 0.16)) / 2);
        const hr = place(new Mesh(box, rail), v, (dhF + dhB) / 2, zT + 0.95, 0.06, dhB - dhF, 0.05);
        hr.position.addScaledVector(t, (side * (w + 0.16)) / 2);
      }
      // the opening (a vertical face toward the track) and its lintel
      const face = place(new Mesh(plane, tunnel), v, dhF - 0.01, (zF + zT) / 2 - 0.1, w, 1, zT - zF - 0.2);
      face.quaternion.multiply(new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 2));
      face.scale.set(w, zT - zF - 0.2, 1);
      place(new Mesh(box, concrete), v, dhF + 0.05, zT - 0.15, w + 0.3, 0.12, 0.3);
    }

    // TV camera platforms: deck, rails, a broadcast camera on a head and its operator
    const deckMat = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:platform', color: 0x1c2029, roughness: 0.6, metalness: 0.4 }));
    const camBody = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:tvcam', color: 0x2b2e34, roughness: 0.35, metalness: 0.6 }));
    const lensMat = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:tvlens', color: 0x0d0e10, roughness: 0.15, metalness: 0.8 }));
    const tally = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:tally' }));
    tally.colorNode = vec3(4.0, 0.25, 0.15);
    const opMat = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:operator', roughness: 0.6, metalness: 0.3 }));
    opMat.colorNode = vec3(0.05, 0.055, 0.065).mul(light.mul(1.5));
    const opGeo = this.keep(fanGeometry('stand'));
    const cyl = this.keep(new CylinderGeometry(1, 1, 1, 14).rotateX(Math.PI / 2));
    const cylX = this.keep(new CylinderGeometry(1, 1, 1, 14).rotateZ(Math.PI / 2));
    for (const v of gaps.plat) {
      const dh0 = d.h0;
      const dh1 = d.h0 + 3 * d.tread;
      const zTop = d.z0 + 2 * d.rise + 0.12;
      const e = oval.edge(v);
      const t = new Vector3(-e.ny, e.nx, 0);
      const n = new Vector3(e.nx, e.ny, 0);
      place(new Mesh(box, deckMat), v, (dh0 + dh1) / 2, zTop - 0.1, 3.6, dh1 - dh0, 0.2);
      for (const side of [-1, 1]) {
        const r = place(new Mesh(box, rail), v, (dh0 + dh1) / 2, zTop + 1.0, 0.05, dh1 - dh0, 0.05);
        r.position.addScaledVector(t, side * 1.78);
      }
      place(new Mesh(box, rail), v, dh0 + 0.03, zTop + 1.0, 3.6, 0.05, 0.05);
      // camera on a fluid head, lens toward the track, tally light on top
      const head = off(oval, v, uEnd, dh0 + 0.9, zTop + 1.25, new Vector3());
      const yaw = Math.atan2(-e.ny, -e.nx);
      const q = new Quaternion().setFromAxisAngle(Z, yaw);
      const add = (geo: BufferGeometry, mat: MeshStandardNodeMaterial | MeshBasicNodeMaterial, local: [number, number, number], sc: [number, number, number]) => {
        const m = new Mesh(geo, mat);
        m.position.copy(head).add(new Vector3(...local).applyQuaternion(q));
        m.quaternion.copy(q);
        m.scale.set(...sc);
        m.raycast = () => {};
        this.group.add(m);
      };
      add(box, camBody, [0, 0, 0], [0.62, 0.26, 0.32]);
      add(cylX, lensMat, [0.48, 0, 0.02], [0.42, 0.1, 0.1]);
      add(box, camBody, [-0.2, 0.18, 0.12], [0.18, 0.1, 0.14]);
      add(box, tally, [0.05, 0, 0.18], [0.06, 0.06, 0.03]);
      add(cyl, rail, [0, 0, -0.62], [0.03, 0.03, 1.0]);
      const op = new Mesh(opGeo, opMat);
      op.position.copy(off(oval, v, uEnd, dh0 + 1.55, zTop, new Vector3())).addScaledVector(t, 0.15);
      op.quaternion.copy(q);
      op.raycast = () => {};
      this.group.add(op);
      void n;
    }
  }

  private keepGroup(g: Group): void {
    g.traverse((o) => {
      const m = o as Mesh;
      if (m.isMesh) {
        this.disposables.push(m.geometry);
        if (Array.isArray(m.material)) m.material.forEach((x) => this.disposables.push(x));
        else this.disposables.push(m.material);
      }
    });
  }

  private buildRoof(): void {
    const { oval } = this;
    const tier = this.opts.tier;
    const W = oval.p.width;
    const R = oval.p.radius;
    const x0 = oval.p.x0 - R - W - 22;
    const x1 = oval.p.x1 + R + W + 22;
    const y0 = oval.p.yIn - W - 30;
    const y1 = oval.p.yIn + 2 * R + W + 30;
    const zRoof = 34;
    const cx = (x0 + x1) / 2;
    const cy = (y0 + y1) / 2;
    // ceiling + outer walls as one inward-facing box: near black, faint panel seams
    const shell = new BoxGeometry(x1 - x0, y1 - y0, zRoof + 2);
    shell.translate(cx, cy, zRoof / 2 - 1);
    // unlit (the lamps all face down) and drawn after every other opaque surface, so the
    // enclosing box only shades the pixels nothing else covers
    const shellMat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:shell', side: BackSide }));
    const pw = positionWorld;
    const panel = step(0.95, fract(pw.x.div(6))).add(step(0.95, fract(pw.y.div(6)))).min(1);
    shellMat.colorNode = mix(vec3(...lin(0x07090e)), vec3(...lin(0x10151f)), panel.mul(0.6)).mul(mx_noise_float(pw.xy.mul(0.05)).mul(0.12).add(0.42));
    this.mesh(shell, shellMat, 'roof:shell').renderOrder = 5;
    // trusses spanning y every 9 m, lit from below by a cool LED strip on every bottom chord
    const beamMat = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:truss', color: 0x39414f, roughness: 0.45, metalness: 0.75 }));
    const st = new Struts();
    const zLo = 26.5;
    const zHi = 31.5;
    const strips: [Vector3, Vector3][] = [];
    for (let x = x0 + 6; x < x1 - 3; x += 9) {
      st.add(new Vector3(x, y0, zLo), new Vector3(x, y1, zLo), 0.3);
      st.add(new Vector3(x, y0, zHi), new Vector3(x, y1, zHi), 0.3);
      strips.push([new Vector3(x, y0 + 4, zLo - 0.2), new Vector3(x, y1 - 4, zLo - 0.2)]);
      const n = Math.ceil((y1 - y0) / 4.5);
      for (let i = 0; i < n; i++) {
        const ya = y0 + ((y1 - y0) * i) / n;
        const yb = y0 + ((y1 - y0) * (i + 1)) / n;
        st.add(new Vector3(x, ya, zLo), new Vector3(x, yb, zHi), 0.1);
        st.add(new Vector3(x, ya, zLo), new Vector3(x, ya, zHi), 0.09);
      }
    }
    for (let y = y0 + 4; y < y1; y += 12) st.add(new Vector3(x0, y, zLo - 0.1), new Vector3(x1, y, zLo - 0.1), 0.16);
    const truss = st.build(beamMat);
    truss.castShadow = false;
    truss.name = 'roof:truss';
    this.keep(truss.geometry);
    this.group.add(truss);
    const stripMat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:trussled' }));
    stripMat.colorNode = vec3(0.55, 0.75, 1.25).mul(1.6);
    const ss = new Struts();
    for (const [a, b] of strips) ss.add(a, b, 0.07, 0.04);
    const sm = ss.build(stripMat);
    sm.castShadow = false;
    sm.receiveShadow = false;
    sm.name = 'roof:strips';
    this.keep(sm.geometry);
    this.group.add(sm);

    // catwalks along both sides of the home straight carrying the floodlights aimed at the
    // track, and a ring of fixtures over the turns and the back straight
    const rig = this.opts.rig;
    const lampColor = new Color('#fff2dc');
    const lamps: LampSpec[] = rig.fixtures.map((p, i) => ({ pos: p.clone(), dir: rig.aims[i].clone().sub(p).normalize() }));
    const lampGroup = buildLamps(lamps, { color: lampColor, intensity: 55, radius: 0.34 });
    this.group.add(lampGroup);
    this.keepGroup(lampGroup);
    const railMat = this.keep(new MeshStandardNodeMaterial({ name: 'velodrome:catwalk', color: 0x1b1f27, roughness: 0.5, metalness: 0.6 }));
    const cw = new Struts();
    for (const side of rig.catwalks) {
      for (const dy of [-0.6, 0.6]) cw.add(new Vector3(side.x0, side.y + dy, side.z + 0.6), new Vector3(side.x1, side.y + dy, side.z + 0.6), 0.12, 0.35);
      for (let x = side.x0; x <= side.x1; x += 4) cw.add(new Vector3(x, side.y, side.z + 0.6), new Vector3(x, side.y, zLo), 0.05);
    }
    const cwm = cw.build(railMat);
    cwm.castShadow = false;
    cwm.name = 'roof:catwalks';
    this.keep(cwm.geometry);
    this.group.add(cwm);

    // glow halos (soft bloom core around each lens), billboarded in the shader
    const haloGeo = this.keep(new PlaneGeometry(2.6, 2.6));
    const haloMat = this.keep(glowMaterial('velodrome:halo'));
    const hr = uv().sub(0.5).length().mul(2);
    haloMat.colorNode = vec3(1.0, 0.9, 0.75).mul(pow(smoothstep(1, 0, hr), 5)).mul(0.9);
    haloMat.vertexNode = billboarding();
    const hm = new InstancedMesh(haloGeo, haloMat, rig.fixtures.length);
    hm.name = 'roof:halos';
    const m = new Matrix4();
    rig.fixtures.forEach((p, i) => hm.setMatrixAt(i, m.makeTranslation(p.x, p.y, p.z)));
    hm.frustumCulled = false;
    hm.renderOrder = 7;
    this.group.add(hm);
    // anamorphic glint across each lamp head in frame: a thin horizontal streak (the cameras
    // never roll, so a camera-facing quad stays level on screen), brightest at the lens
    const glintGeo = this.keep(new PlaneGeometry(4.2, 0.12));
    const glintMat = this.keep(glowMaterial('velodrome:glint'));
    const gu = uv().x.sub(0.5).abs().mul(2);
    const gv = uv().y.sub(0.5).abs().mul(2);
    glintMat.colorNode = vec3(0.85, 0.92, 1.0).mul(pow(smoothstep(1, 0, gu), 3).mul(smoothstep(1, 0, gv).pow(2))).mul(0.55);
    glintMat.vertexNode = billboarding();
    const gm = new InstancedMesh(glintGeo, glintMat, rig.fixtures.length);
    gm.name = 'roof:glints';
    rig.fixtures.forEach((p, i) => gm.setMatrixAt(i, m.makeTranslation(p.x, p.y, p.z)));
    gm.frustumCulled = false;
    gm.renderOrder = 7;
    gm.raycast = () => {};
    this.group.add(gm);

    // light shafts from each catwalk fixture down to its pool on the boards, the crowd lamps'
    // steeper shafts onto the main stand, and dust drifting inside the shafts
    if (tier !== 'low') {
      // reach: cone length past the aim point (the shaft fades out over its last half, so a
      // longer cone keeps it visible down to the seats it lands on)
      const spec = (i: number, angle: number, radius: number, intensity: number, reach = 1, fade = 0.72): ShaftSpec => {
        const p = rig.fixtures[i];
        const a = rig.aims[i];
        const dir = a.clone().sub(p);
        const len = dir.length() * reach;
        return { apex: p.clone().addScaledVector(dir.normalize(), 0.3), dir, length: len - 0.3, angle, radius, intensity, color: lampColor, fade };
      };
      const k = tier === 'ultra' ? 1.1 : 1;
      // track floods: columns from both catwalks down to their pools (the stand-side ones stand
      // in front of the crowd in every infield shot); crowd lamps: down onto the front rows
      const beams: ShaftSpec[] = [
        ...rig.beams.map((i) => spec(i, 0.075, 0.3, 0.042 * k, 1, 0.7)),
        ...rig.crowd.map((i) => spec(i, 0.11, 0.34, 0.07 * k, 1.12, 0.62)),
      ];
      const bg = buildShafts(beams);
      this.group.add(bg);
      this.keepGroup(bg);
      const motes = this.beamMotes(beams, tier === 'ultra' ? 3200 : 2200);
      this.group.add(motes);
      // dust in the lit air around the lens (track level up to the catwalks)
      const air = buildAirDust({ count: tier === 'ultra' ? 1400 : 900, box: 24, zMin: 0.3, zMax: 9, px: this.motePx });
      this.keep(air.material);
      this.group.add(air);
    }

    // hanging video cube over the infield
    const cube = new Group();
    cube.name = 'roof:videocube';
    const ccx = (oval.p.x0 + oval.p.x1) / 2;
    const ccy = oval.p.yIn + R;
    const faceTex = this.keep(videoFaceTexture());
    const faceMat = this.keep(new MeshBasicNodeMaterial({ name: 'velodrome:cube' }));
    faceMat.colorNode = texture(faceTex, uv()).rgb.mul(1.5);
    const cubeFrame = this.keep(new MeshStandardNodeMaterial({ color: 0x15181f, roughness: 0.5, metalness: 0.6 }));
    const box = new Mesh(this.keep(new BoxGeometry(8.4, 8.4, 4.6)), cubeFrame);
    cube.add(box);
    for (let i = 0; i < 4; i++) {
      const f = new Mesh(this.keep(new PlaneGeometry(8, 4.2)), faceMat);
      const a = (i * Math.PI) / 2;
      f.position.set(Math.cos(a) * 4.21, Math.sin(a) * 4.21, 0);
      f.quaternion.setFromRotationMatrix(new Matrix4().makeBasis(new Vector3(-Math.sin(a), Math.cos(a), 0), Z, new Vector3(Math.cos(a), Math.sin(a), 0)));
      cube.add(f);
    }
    const under = new Mesh(this.keep(new PlaneGeometry(7.6, 7.6)), stripMat);
    under.position.z = -2.31;
    under.rotation.x = Math.PI;
    cube.add(under);
    cube.position.set(ccx, ccy, 19);
    this.group.add(cube);
  }

  /**
   * Dust motes inside the light shafts (the only place dust catches light): additive sprites
   * spawned along each beam within its cone, fading out within 4.5-7 m of the lens and capped at
   * ~3 px on screen so none blooms into a disc on the lens.
   */
  private beamMotes(beams: ShaftSpec[], count: number): Sprite {
    const rnd = mulberry32(91);
    const data = new Float32Array(count * 4);
    const u = new Vector3();
    const v = new Vector3();
    const p = new Vector3();
    for (let i = 0; i < count; i++) {
      const b = beams[Math.floor(rnd() * beams.length)];
      const dir = b.dir.clone().normalize();
      u.set(1, 0, 0).cross(dir);
      if (u.lengthSq() < 1e-4) u.set(0, 1, 0).cross(dir);
      u.normalize();
      v.copy(dir).cross(u);
      const t = 0.12 + 0.85 * rnd();
      const r = ((b.radius ?? 0.3) + Math.tan(b.angle) * b.length * t) * Math.sqrt(rnd()) * 0.9;
      const a = rnd() * Math.PI * 2;
      p.copy(b.apex).addScaledVector(dir, b.length * t).addScaledVector(u, r * Math.cos(a)).addScaledVector(v, r * Math.sin(a));
      data.set([p.x, p.y, p.z, rnd()], i * 4);
    }
    const attr = new InstancedBufferAttribute(data, 4);
    const q = instancedBufferAttribute(attr) as unknown as ReturnType<typeof vec4>;
    const mat = this.keep(new SpriteNodeMaterial());
    const g = glowMaterial('velodrome:motes');
    mat.transparent = true;
    mat.blending = g.blending;
    mat.blendSrc = g.blendSrc;
    mat.blendDst = g.blendDst;
    mat.blendEquation = g.blendEquation;
    mat.opacity = 0;
    mat.depthWrite = false;
    mat.fog = false;
    g.dispose();
    const seed = q.w;
    const tt = time.mul(0.05);
    const drift = vec3(sin(tt.mul(1.3).add(seed.mul(40))).mul(0.5), sin(tt.mul(0.9).add(seed.mul(17))).mul(0.5), fract(tt.mul(0.1).add(seed)).mul(1.2).sub(0.6));
    const pos = q.xyz.add(drift);
    mat.positionNode = pos;
    const dist = length(pos.sub(cameraPosition));
    const near = smoothstep(4.5, 7.0, dist);
    const tw = sin(time.mul(hash(instanceIndex).mul(2).add(0.6)).add(seed.mul(60))).mul(0.5).add(0.5);
    const soft = smoothstep(0.5, 0.0, length(uv().sub(0.5)));
    mat.colorNode = vec4(vec3(1.0, 0.93, 0.82).mul(2.2).mul(tw.mul(tw).add(0.15)).mul(near).mul(soft.mul(soft)), 1);
    const size = float(0.03).mul(mix(float(0.5), float(1.3), hash(instanceIndex.add(7))));
    mat.scaleNode = size.min(dist.mul(this.motePx));
    const sprite = new Sprite(mat);
    sprite.count = count;
    sprite.frustumCulled = false;
    sprite.name = 'motes';
    return sprite;
  }

  /** Procedural environment map: dark hall, bright light rows, warm wood floor. */
  buildEnvironment(renderer: WebGPURenderer): Texture | null {
    try {
      const env = new Scene();
      const room = new Mesh(new BoxGeometry(200, 140, 34), new MeshBasicNodeMaterial({ color: 0x0c1018, side: BackSide }));
      room.position.set(34, 20, 15);
      env.add(room);
      const floor = new Mesh(new PlaneGeometry(110, 50), new MeshBasicNodeMaterial({ color: new Color(0.35, 0.2, 0.09) }));
      floor.position.set(34, 0, 0.01);
      env.add(floor);
      const stands = new Mesh(new PlaneGeometry(120, 14), new MeshBasicNodeMaterial({ color: new Color(0.05, 0.06, 0.09) }));
      stands.position.set(34, -24, 7);
      stands.rotation.x = Math.PI / 2;
      env.add(stands);
      const lightMat = new MeshBasicNodeMaterial({ color: new Color(5.2, 5.0, 4.7) });
      for (let x = -20; x <= 90; x += 11) {
        for (const y of [-8, 0, 8, 30, 50]) {
          const l = new Mesh(new PlaneGeometry(2.4, 1.2), lightMat);
          l.position.set(x, y, 22);
          l.rotation.x = Math.PI;
          env.add(l);
        }
      }
      const boardMat = new MeshBasicNodeMaterial({ color: new Color(0.25, 0.45, 0.9) });
      const board = new Mesh(new PlaneGeometry(140, 0.9), boardMat);
      board.position.set(34, -12.5, 1.4);
      board.rotation.x = Math.PI / 2;
      env.add(board);
      const pmrem = new PMREMGenerator(renderer);
      const rt = pmrem.fromScene(env, 0.05, 0.1, 400, { position: new Vector3(34, 0, 3) } as never);
      pmrem.dispose();
      env.traverse((o) => {
        const mm = o as Mesh;
        mm.geometry?.dispose();
        (mm.material as { dispose?: () => void } | undefined)?.dispose?.();
      });
      this.envTexture = rt.texture;
      this.keep(rt);
      return rt.texture;
    } catch (err) {
      console.warn('[cycling] environment map unavailable', err);
      return null;
    }
  }

  /** LED boards scroll with broadcast time (deterministic for screenshots); motes keep ~3 px. */
  update(T: number, camera?: PerspectiveCamera, viewportH = 1080): void {
    this.boardOffset.value = T * 0.012;
    if (camera) this.motePx.value = (3 * 2 * Math.tan((camera.fov * Math.PI) / 360)) / Math.max(200, viewportH);
  }

  dispose(): void {
    this.group.removeFromParent();
    this.crowd?.dispose();
    this.crowd = null;
    for (const d of this.disposables) d.dispose();
    this.disposables.length = 0;
  }
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function videoFaceTexture(): CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 1024;
  c.height = 540;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('cycling: 2d canvas unavailable');
  const g = ctx.createLinearGradient(0, 0, 0, 540);
  g.addColorStop(0, '#0c2450');
  g.addColorStop(1, '#050b18');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 1024, 540);
  ctx.fillStyle = '#f2c230';
  ctx.fillRect(0, 0, 1024, 14);
  ctx.fillRect(0, 526, 1024, 14);
  ctx.textAlign = 'center';
  ctx.fillStyle = '#ffffff';
  ctx.font = '900 120px "Inter", "Helvetica Neue", Arial, sans-serif';
  ctx.fillText('OLYMPICBENCH', 512, 290, 960);
  ctx.fillStyle = '#9ec9ff';
  ctx.font = '700 56px "Inter", "Helvetica Neue", Arial, sans-serif';
  ctx.fillText('TRACK CYCLING · 60 m', 512, 450);
  const t = new CanvasTexture(c);
  t.colorSpace = SRGBColorSpace;
  return t;
}

export type { Object3D };
