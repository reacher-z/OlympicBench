// Atmosphere of the preview venue:
//  - exponential height haze integrated exactly along each view ray (thick over the field,
//    thinning with height), so the far stands sink into a floodlit blue-grey veil;
//  - airlight: in-scattering from the floodlight banks and the roof lamp ring, using the
//    closed form of the inverse-square integral along the ray with a forward-scattering phase
//    function, so every lamp blooms into the haze and anything seen past it picks up its veil;
//  - floating dust motes that wrap round the camera, drifting deterministically in broadcast
//    time (paused frames and scrubbing show the same motes).
import { Color, InstancedBufferAttribute, type Node, Sprite, SpriteNodeMaterial, Vector3, Vector4 } from 'three/webgpu';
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
  uniform,
  uniformArray,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { type VenueUniforms, makeAdditive } from './common';

export const MAX_GLOW = 12;
const G = 0.6;
const PHASE_NORM = Math.pow(1 + G * G, 1.5) / (1 - G * G);

export interface GlowSource {
  pos: Vector3;
  color: Color;
  intensity: number;
  /** emitter radius (m) */
  radius: number;
}

type V4 = Node<'vec4'>;

export class Haze {
  readonly color = uniform(new Color('#1e2229'));
  /** extinction at the ground (1/m) */
  readonly density = uniform(0.007);
  /** height falloff (m) */
  readonly falloff = uniform(11);
  /** airlight gain */
  readonly glow = uniform(1);
  private readonly glowPos = uniformArray(Array.from({ length: MAX_GLOW }, () => new Vector4(0, 0, -1000, 0)), 'vec4');
  private readonly glowCol = uniformArray(Array.from({ length: MAX_GLOW }, () => new Vector4(0, 0, 0, 1)), 'vec4');
  readonly fogNode: Node<'vec4'>;
  /** number of airlight sources evaluated per fragment (<= MAX_GLOW) */
  readonly sources: number;

  constructor(sources = MAX_GLOW) {
    this.sources = Math.max(0, Math.min(MAX_GLOW, sources));
    this.fogNode = this.build();
  }

  setSources(list: GlowSource[]): void {
    const pos = this.glowPos.array as Vector4[];
    const col = this.glowCol.array as Vector4[];
    for (let i = 0; i < MAX_GLOW; i++) {
      const s = list[i];
      if (s) {
        pos[i].set(s.pos.x, s.pos.y, s.pos.z, s.intensity);
        col[i].set(s.color.r, s.color.g, s.color.b, s.radius);
      } else {
        pos[i].set(0, 0, -1000, 0);
        col[i].set(0, 0, 0, 1);
      }
    }
  }

  private build(): Node<'vec4'> {
    const { color, density, falloff, glow, glowPos, glowCol } = this;
    return Fn(() => {
      const cam = cameraPosition;
      const P = positionWorld;
      const V = P.sub(cam);
      const L = max(length(V), 1e-3);
      const dir = V.div(L);
      const fc = exp(cam.z.max(0).negate().div(falloff)).min(2);
      const fp = exp(P.z.max(0).negate().div(falloff)).min(2);
      const dz = P.z.max(0).sub(cam.z.max(0));
      const avg = select(abs(dz).greaterThan(0.05), fc.sub(fp).div(dz.div(falloff)), fc.add(fp).mul(0.5));
      const tau = density.mul(L).mul(avg.max(0));
      const T = exp(tau.negate());
      const inscatter = color.mul(T.oneMinus());
      const g = vec3(0).toVar();
      for (let i = 0; i < this.sources; i++) {
        const s = glowPos.element(i) as unknown as V4;
        const c = glowCol.element(i) as unknown as V4;
        const D = s.xyz.sub(cam);
        const b = dot(D, dir);
        const r = c.w;
        const h2 = max(dot(D, D).sub(b.mul(b)), r.mul(r));
        const h = sqrt(h2);
        const I = atan(L.sub(b).div(h)).add(atan(b.div(h))).div(h);
        const cosT = b.div(max(length(D), 1e-3));
        const phase = float(1 - G * G).div(pow(float(1 + G * G).sub(float(2 * G).mul(cosT)), 1.5)).mul(PHASE_NORM);
        const local = exp(s.z.negate().div(falloff.mul(3.0))).max(0.12);
        // halo: most of the glow hangs round the lamp, the far tail fades into the dark
        const halo = exp(h.negate().div(30.0)).mul(1.5);
        g.addAssign(c.xyz.mul(s.w.mul(I).mul(local).mul(phase).mul(halo)));
      }
      // the planar-reflection pass (mirrored camera below the track) sees a dimmer veil, so
      // puddles mirror lamps and boards rather than a milky sky
      const reflPass = select(cam.z.lessThan(-0.01), float(0.3), float(1));
      const lit = output.rgb.mul(T).add(inscatter).add(g.mul(glow).mul(density).mul(30).mul(reflPass));
      return vec4(lit, output.a);
    })() as Node<'vec4'>;
  }
}

export interface MotesOptions {
  count: number;
  /** box (m) of motes kept round the camera */
  box: Vector3;
  zMax: number;
  size: number;
  intensity: number;
}

/** Dust motes, wrapped round the camera, drifting with broadcast time. */
export function createMotes(u: VenueUniforms, o: MotesOptions): Sprite {
  const n = Math.max(1, o.count);
  const data = new Float32Array(n * 4);
  let a = 0x2f6b9d1;
  const rnd = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < n; i++) {
    data[i * 4] = rnd();
    data[i * 4 + 1] = rnd();
    data[i * 4 + 2] = Math.pow(rnd(), 1.4);
    data[i * 4 + 3] = rnd();
  }
  const attr = new InstancedBufferAttribute(data, 4);
  const p = instancedBufferAttribute(attr) as unknown as V4;
  const mat = makeAdditive(new SpriteNodeMaterial());
  const seed = p.w;
  const T = u.T;
  const box = vec3(o.box.x, o.box.y, o.zMax);
  const drift = vec3(
    T.mul(0.0045).add(sin(T.mul(0.31).add(seed.mul(40))).mul(0.004)),
    T.mul(0.0021).add(sin(T.mul(0.23).add(seed.mul(17))).mul(0.004)),
    T.mul(0.006).add(seed.mul(0.3)),
  );
  const rel = fract(p.xyz.add(drift).sub(vec3(cameraPosition.xy, 0).div(box)));
  const world = vec3(cameraPosition.xy.add(rel.xy.sub(0.5).mul(box.xy)), rel.z.mul(o.zMax).add(0.15));
  mat.positionNode = world;
  const dist = length(world.sub(cameraPosition));
  const fade = smoothstep(0.8, 2.0, dist).mul(smoothstep(o.box.x * 0.5, o.box.x * 0.2, dist));
  const tw = sin(T.mul(hash(instanceIndex).mul(1.6).add(0.4)).add(seed.mul(60))).mul(0.5).add(0.5);
  const soft = smoothstep(0.5, 0.0, length(uv().sub(0.5)));
  const c = new Color('#ffe9cc');
  mat.colorNode = vec4(vec3(c.r, c.g, c.b).mul(o.intensity).mul(mix(float(0.25), float(1.0), tw.mul(tw))).mul(soft.mul(soft)).mul(fade), 1);
  mat.scaleNode = float(o.size).mul(mix(float(0.5), float(1.5), hash(instanceIndex.add(7))));
  const sprite = new Sprite(mat);
  sprite.count = n;
  sprite.frustumCulled = false;
  sprite.renderOrder = 11;
  sprite.name = 'venue:motes';
  return sprite;
}
