// Atmosphere: an analytic height-fog + light-glow node installed as `scene.fogNode`, so every
// lit or emissive surface (on both backends) is seen through the same haze:
//   - exponential height fog integrated exactly along the view ray (dense near the ground,
//     thinning with height), tinted by the venue's ambient haze colour;
//   - in-scattering from up to MAX_GLOW point sources (floodlight banks, roof rings), using the
//     closed-form airlight integral ∫ dt / ((t-b)² + h²) so lamps bloom into the haze and
//     anything seen past a lamp picks up its veil.
// Plus floating dust motes (instanced additive sprites) that sparkle in the light.
import { Color, InstancedBufferAttribute, Sprite, SpriteNodeMaterial, Vector3, Vector4 } from 'three/webgpu';
import {
  Fn,
  abs,
  atan,
  cameraPosition,
  dot,
  exp,
  float,
  fract,
  hash,
  instanceIndex,
  instancedBufferAttribute,
  normalize,
  length,
  max,
  mix,
  output,
  positionWorld,
  pow,
  select,
  sin,
  smoothstep,
  sqrt,
  time,
  uniform,
  uniformArray,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { makeAdditive } from './materials';

export const MAX_GLOW = 16;
/** HG asymmetry of stadium haze (strong forward scattering) */
const G = 0.72;
/** normalises the HG phase to 1 at 90 degrees */
const PHASE_NORM = Math.pow(1 + G * G, 1.5) / (1 - G * G);

type V4 = ReturnType<typeof vec4>;

export interface GlowSource {
  pos: Vector3;
  color: Color;
  /** radiant intensity (arbitrary units, ~1 per lamp) */
  intensity: number;
  /** effective emitter radius (m); larger = softer core */
  radius?: number;
}

export interface HazeParams {
  color: Color;
  /** extinction at baseZ (1/m) */
  density: number;
  /** height falloff (m) */
  falloff: number;
  baseZ: number;
  /** overall glow multiplier */
  glow: number;
}

export class Atmosphere {
  readonly color = uniform(new Color('#1b2333'));
  readonly density = uniform(0.006);
  readonly falloff = uniform(30);
  readonly baseZ = uniform(0);
  readonly glow = uniform(1);
  private readonly glowPos = uniformArray(Array.from({ length: MAX_GLOW }, () => new Vector4(0, 0, -1000, 0)), 'vec4');
  private readonly glowCol = uniformArray(Array.from({ length: MAX_GLOW }, () => new Vector4(0, 0, 0, 1)), 'vec4');
  readonly fogNode;

  constructor() {
    this.fogNode = this.build();
  }

  set(p: Partial<HazeParams>): void {
    if (p.color) this.color.value.copy(p.color);
    if (p.density !== undefined) this.density.value = p.density;
    if (p.falloff !== undefined) this.falloff.value = p.falloff;
    if (p.baseZ !== undefined) this.baseZ.value = p.baseZ;
    if (p.glow !== undefined) this.glow.value = p.glow;
  }

  setGlowSources(list: GlowSource[]): void {
    const pos = this.glowPos.array as Vector4[];
    const colr = this.glowCol.array as Vector4[];
    for (let i = 0; i < MAX_GLOW; i++) {
      const s = list[i];
      if (s) {
        pos[i].set(s.pos.x, s.pos.y, s.pos.z, s.intensity);
        colr[i].set(s.color.r, s.color.g, s.color.b, s.radius ?? 2);
      } else {
        pos[i].set(0, 0, -1000, 0);
        colr[i].set(0, 0, 0, 1);
      }
    }
  }

  private build() {
    const { color, density, falloff, baseZ, glow, glowPos, glowCol } = this;
    return Fn(() => {
      const cam = cameraPosition;
      const P = positionWorld;
      const V = P.sub(cam);
      const L = length(V).max(1e-3);
      const dir = V.div(L);
      // exponential height fog: average density along the segment, exact
      const fc = exp(cam.z.sub(baseZ).negate().div(falloff)).min(4);
      const fp = exp(P.z.sub(baseZ).negate().div(falloff)).min(4);
      const dz = P.z.sub(cam.z);
      const avg = select(abs(dz).greaterThan(0.05), fc.sub(fp).div(dz.div(falloff)), fc.add(fp).mul(0.5));
      const tau = density.mul(L).mul(avg.max(0));
      const T = exp(tau.negate());
      const inscatter = color.mul(T.oneMinus());
      // airlight from point sources
      const g = vec3(0).toVar();
      for (let i = 0; i < MAX_GLOW; i++) {
        const s = glowPos.element(i) as unknown as V4;
        const c = glowCol.element(i) as unknown as V4;
        const D = s.xyz.sub(cam);
        const b = dot(D, dir);
        const r = c.w;
        const h2 = max(dot(D, D).sub(b.mul(b)), r.mul(r));
        const h = sqrt(h2);
        const I = atan(L.sub(b).div(h)).add(atan(b.div(h))).div(h);
        // Henyey-Greenstein forward scattering toward the lamp (tight halos, dark elsewhere)
        const cosT = b.div(length(D).max(1e-3));
        const pg = float(G);
        const phase = float(1 - G * G).div(pow(float(1 + G * G).sub(pg.mul(2).mul(cosT)), 1.5)).mul(PHASE_NORM);
        // haze density at the lamp height scales its veil
        const local = exp(s.z.sub(baseZ).negate().div(falloff)).max(0.08);
        g.addAssign(c.xyz.mul(s.w.mul(I).mul(local).mul(phase)));
      }
      const lit = output.rgb.mul(T).add(inscatter).add(g.mul(glow).mul(density).mul(40));
      return vec4(lit, output.a);
    })();
  }
}

export interface MotesOptions {
  count: number;
  /** box the motes fill (world) */
  min: Vector3;
  max: Vector3;
  color?: Color;
  size?: number;
  intensity?: number;
}

/** Slowly drifting, twinkling dust motes (additive sprites) — Evensong's floating particles. */
export function createMotes(o: MotesOptions): Sprite {
  const n = Math.max(1, o.count);
  const data = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    data[i * 4] = o.min.x + Math.random() * (o.max.x - o.min.x);
    data[i * 4 + 1] = o.min.y + Math.random() * (o.max.y - o.min.y);
    data[i * 4 + 2] = o.min.z + Math.pow(Math.random(), 1.6) * (o.max.z - o.min.z);
    data[i * 4 + 3] = Math.random();
  }
  const attr = new InstancedBufferAttribute(data, 4);
  const p = instancedBufferAttribute(attr) as unknown as V4;
  const mat = new SpriteNodeMaterial();
  makeAdditive(mat);
  const seed = p.w;
  const t = time.mul(0.06);
  const drift = vec3(sin(t.mul(1.3).add(seed.mul(40))).mul(1.6), sin(t.mul(0.9).add(seed.mul(17))).mul(1.6), fract(t.mul(0.08).add(seed)).mul(3).sub(1.5));
  mat.positionNode = p.xyz.add(drift);
  const tw = sin(time.mul(hash(instanceIndex).mul(2).add(0.6)).add(seed.mul(60))).mul(0.5).add(0.5);
  const c = uniform(o.color ?? new Color('#ffe7c4'));
  // soft round sprite
  const soft = smoothstep(0.5, 0.0, length(uv().sub(0.5)));
  mat.colorNode = vec4(c.mul(float(o.intensity ?? 2.5)).mul(tw.mul(tw)).mul(soft.mul(soft)), 1);
  mat.scaleNode = float(o.size ?? 0.05).mul(mix(float(0.5), float(1.4), hash(instanceIndex.add(7))));
  const sprite = new Sprite(mat);
  sprite.count = n;
  sprite.frustumCulled = false;
  sprite.name = 'motes';
  return sprite;
}

export interface CameraMotesOptions {
  count: number;
  /** edge (m) of the cube of air that travels with the camera */
  box: number;
  /** world direction toward the key floodlights (motes forward-scatter toward it) */
  lightDir: Vector3;
  color?: Color;
  /** apparent size in pixels at 1080p (min, max) */
  px?: [number, number];
  intensity?: number;
  /** motes stay above this height (m) */
  floorZ?: number;
}

/**
 * Airborne dust that always surrounds the camera: positions drift through world space and
 * wrap inside a cube centred on the camera, so the density never thins out however far the
 * director flies. Sized in pixels (1-3 px at 1080p), lit by forward scattering toward the
 * key floodlights (bright when the lens looks toward the banks, faint with them behind).
 */
export function createCameraMotes(o: CameraMotesOptions): Sprite {
  const n = Math.max(1, o.count);
  const data = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    data[i * 4] = Math.random() * o.box;
    data[i * 4 + 1] = Math.random() * o.box;
    data[i * 4 + 2] = Math.random() * o.box;
    data[i * 4 + 3] = Math.random();
  }
  const attr = new InstancedBufferAttribute(data, 4);
  const p = instancedBufferAttribute(attr) as unknown as V4;
  const mat = new SpriteNodeMaterial();
  makeAdditive(mat);
  const seed = p.w;
  const t = time.mul(0.05);
  const drift = vec3(t.mul(0.9).add(sin(t.mul(2.1).add(seed.mul(40))).mul(0.8)), sin(t.mul(1.3).add(seed.mul(17))).mul(0.8).add(t.mul(0.4)), sin(t.mul(0.7).add(seed.mul(9))).mul(0.6).add(t.mul(0.15)));
  const B = float(o.box);
  const cam = cameraPosition;
  // wrap into [-B/2, B/2) around the camera
  const rel = fract(p.xyz.add(drift).sub(cam).div(B).add(0.5)).sub(0.5).mul(B);
  const world = cam.add(rel);
  mat.positionNode = vec3(world.x, world.y, world.z.max(o.floorZ ?? 0.2));
  const dist = length(rel).max(0.3);
  // fade at the cube's faces (no popping) and right at the lens
  const edge = smoothstep(0.5, 0.36, abs(rel.div(B)).max(abs(rel.div(B)).yzx).max(abs(rel.div(B)).zxy).x);
  const nearK = smoothstep(0.4, 1.4, dist);
  const L = uniform(o.lightDir.clone().normalize());
  const viewDir = normalize(rel);
  const cosT = dot(viewDir, L);
  const phase = pow(cosT.mul(0.5).add(0.5), float(5)).mul(1.6).add(0.12);
  const tw = sin(time.mul(hash(instanceIndex).mul(1.5).add(0.4)).add(seed.mul(60))).mul(0.35).add(0.65);
  const c = uniform(o.color ?? new Color('#ffe9cc'));
  const soft = smoothstep(0.5, 0.0, length(uv().sub(0.5)));
  const [pMin, pMax] = o.px ?? [1.2, 2.8];
  mat.colorNode = vec4(c.mul(float(o.intensity ?? 1.2)).mul(phase).mul(tw).mul(edge).mul(nearK).mul(soft.mul(soft)), 1);
  // ~1 px at 1080p and fov 40 deg is 0.00065 m per metre of distance
  mat.scaleNode = dist.mul(0.00068).mul(mix(float(pMin), float(pMax), hash(instanceIndex.add(7))));
  const sprite = new Sprite(mat);
  sprite.count = n;
  sprite.frustumCulled = false;
  sprite.name = 'motes';
  return sprite;
}
