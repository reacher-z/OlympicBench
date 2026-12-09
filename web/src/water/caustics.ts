// Caustics: a tileable, animated caustic network rendered into a small texture each frame
// (two warped Worley-edge layers with a slight RGB dispersion), and a downward directional
// "caustics light" whose colour node samples it at every lit fragment below the surface.
// Because it is a light, every lit material (pool tiles, lane ropes, submerged robot
// parts) receives caustics without material changes. Wakes from the ripple sim bend the
// pattern (offset by the surface slope times the depth below the surface).
import {
  DirectionalLight,
  HalfFloatType,
  LinearFilter,
  LinearMipmapLinearFilter,
  NodeMaterial,
  QuadMesh,
  RGBAFormat,
  RenderTarget,
  RepeatWrapping,
  type WebGPURenderer,
} from 'three/webgpu';
import type { Node } from 'three/webgpu';
import {
  Fn,
  If,
  float,
  floor,
  fract,
  fwidth,
  length,
  max,
  min,
  mix,
  mod,
  positionWorld,
  pow,
  sin,
  cos,
  smoothstep,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  dot,
  select,
} from 'three/tsl';
import type { RippleSim } from './ripples';

type N = Node<'float'>;
type V2 = Node<'vec2'>;

const TAU = Math.PI * 2;

function hash2(p: V2): N {
  return fract(sin(dot(p, vec2(127.1, 311.7))).mul(43758.5453));
}

/** One tileable warped Worley-edge layer over uv in [0,1). */
function causticLayer(p0: V2, cells: number, t: N, seed: number, warp: number): N {
  const w = vec2(
    sin(p0.y.mul(TAU * 2).add(t.mul(0.7)).add(seed)).add(sin(p0.x.mul(TAU).sub(t.mul(0.45)))),
    cos(p0.x.mul(TAU * 2).sub(t.mul(0.6)).add(seed * 1.7)).add(cos(p0.y.mul(TAU).add(t.mul(0.5)))),
  ).mul(warp);
  const p = p0.mul(cells).add(w);
  const cell = floor(p);
  const f = fract(p);
  const f1 = float(8).toVar();
  const f2 = float(8).toVar();
  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      const o = vec2(ox, oy);
      const nc = mod(cell.add(o), cells);
      const h = hash2(nc.add(seed));
      const h2 = hash2(nc.add(seed + 17.3));
      const pt = o.add(0.5).add(
        vec2(sin(t.mul(h.mul(0.6).add(0.5)).add(h.mul(TAU))), cos(t.mul(h2.mul(0.6).add(0.45)).add(h2.mul(TAU)))).mul(0.4),
      );
      const d = length(pt.sub(f));
      f2.assign(select(d.lessThan(f1), f1, min(f2, d)));
      f1.assign(min(f1, d));
    }
  }
  const e = f2.sub(f1);
  return pow(float(1).sub(smoothstep(0.0, 0.3, e)), 3.2);
}

export class CausticsMap {
  readonly target: RenderTarget;
  readonly time = uniform(0);
  /** sample this (repeat-wrapped) to read the caustic pattern */
  readonly textureNode;
  private readonly quad: QuadMesh;
  private readonly material: NodeMaterial;
  private lastT = Number.NaN;

  constructor(size: number) {
    this.target = new RenderTarget(size, size, {
      type: HalfFloatType,
      format: RGBAFormat,
      depthBuffer: false,
      generateMipmaps: true,
      minFilter: LinearMipmapLinearFilter,
      magFilter: LinearFilter,
      wrapS: RepeatWrapping,
      wrapT: RepeatWrapping,
    });
    this.target.texture.name = 'water:caustics';
    this.textureNode = texture(this.target.texture);
    const t = this.time;
    this.material = new NodeMaterial();
    this.material.name = 'water:caustics-gen';
    this.material.fragmentNode = Fn(() => {
      const p = uv();
      const disp = 0.0035;
      const layer = (q: V2) => {
        const a = causticLayer(q, 5, t.mul(0.9), 3.1, 0.32);
        const b = causticLayer(q.add(vec2(0.37, 0.11)), 7, t.mul(1.15), 11.7, 0.26);
        return a.add(b).mul(0.55).add(a.mul(b).mul(2.2));
      };
      const r = layer(p.add(vec2(disp, disp * 0.5)));
      const g = layer(p);
      const b = layer(p.sub(vec2(disp, disp * 0.5)));
      return vec4(r, g, b, 1);
    })();
    this.quad = new QuadMesh(this.material);
  }

  /** Re-renders the pattern for broadcast time T (no-op when T is unchanged). */
  update(renderer: WebGPURenderer, T: number): void {
    if (T === this.lastT) return;
    this.lastT = T;
    this.time.value = T;
    const prev = renderer.getRenderTarget();
    renderer.setRenderTarget(this.target);
    this.quad.render(renderer);
    renderer.setRenderTarget(prev);
  }

  dispose(): void {
    this.target.dispose();
    this.material.dispose();
  }
}

export interface CausticsLightOptions {
  level: number;
  floorZ: number;
  /** world metres per caustic tile */
  tile?: number;
  intensity?: number;
  color?: [number, number, number];
}

/**
 * Directional light from above whose colour is the caustic pattern below `level` and
 * black above it. Add it (and its target) to the scene.
 */
export function createCausticsLight(map: CausticsMap, sim: RippleSim | null, opts: CausticsLightOptions) {
  const light = new DirectionalLight(0xffffff, 1);
  light.name = 'water:caustics-light';
  light.castShadow = false;
  light.position.set(1.2, 0.8, 10);
  light.target.position.set(0, 0, 0);
  const intensity = uniform(opts.intensity ?? 1.35);
  const color = uniform(vec3(...(opts.color ?? [0.75, 0.95, 1.0])));
  const tile = opts.tile ?? 2.6;
  const level = opts.level;
  const node = Fn(() => {
    const out = vec3(0).toVar();
    const below = float(level).sub(positionWorld.z);
    If(below.greaterThan(0.0), () => {
      const p = positionWorld.xy.div(tile).toVar();
      if (sim) {
        const r = sim.rect;
        const suv = vec2(positionWorld.x.sub(r.minX).div(r.maxX - r.minX), positionWorld.y.sub(r.minY).div(r.maxY - r.minY));
        const tx = 1 / sim.width;
        const ty = 1 / sim.height;
        const hx = sim.stateNode.sample(suv.add(vec2(tx, 0))).x.sub(sim.stateNode.sample(suv.sub(vec2(tx, 0))).x);
        const hy = sim.stateNode.sample(suv.add(vec2(0, ty))).x.sub(sim.stateNode.sample(suv.sub(vec2(0, ty))).x);
        const slope = vec2(hx, hy).div(2 * sim.cell);
        p.addAssign(slope.mul(below).mul(-0.9 / tile));
      }
      const c = map.textureNode.sample(p).rgb;
      // fade contrast to the mean where the pattern would alias
      const blur = smoothstep(0.02, 0.09, fwidth(p.x).add(fwidth(p.y)));
      const pattern = mix(c, vec3(0.32), blur);
      const entry = smoothstep(0.0, 0.08, below);
      const deep = float(1).sub(smoothstep(level - opts.floorZ + 0.6, level - opts.floorZ + 4.0, below).mul(0.7));
      out.assign(pattern.mul(color).mul(intensity).mul(entry).mul(deep));
    });
    return max(out, vec3(0));
  })();
  (light as DirectionalLight & { colorNode?: unknown }).colorNode = node;
  return { light, intensity };
}
