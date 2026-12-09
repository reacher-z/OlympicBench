// GPU ripple simulation: a damped 2-D wave equation on a height field covering the water
// rectangle, stepped by ping-ponging two half-float render targets through a full-screen
// quad (works on the WebGPU and WebGL2 backends). Texel = (height m, velocity, foam, 1).
// Bodies crossing the surface add smooth "drops"; lane ropes (wave eaters) and the
// overflow gutters along the walls absorb waves.
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  LinearFilter,
  NodeMaterial,
  QuadMesh,
  RGBAFormat,
  RenderTarget,
  type Texture,
  Vector4,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  Loop,
  PI,
  abs,
  clamp,
  cos,
  float,
  length,
  max,
  mix,
  min,
  texture,
  uniform,
  uniformArray,
  uv,
  vec2,
  vec4,
} from 'three/tsl';
import type { WaterRect } from './types';

export const MAX_DROPS = 96;
const MAX_DAMP_LINES = 12;

export interface RippleSimOptions {
  rect: WaterRect;
  /** cell size in metres (default 0.04) */
  cell?: number;
  /** y of rows that damp waves strongly (lane ropes) */
  dampLinesY?: number[];
  /** per-step velocity coupling, sets the wave speed (~sqrt(k) cells/step; 0.14 at 4 cm and 60 Hz is ~0.9 m/s, slower than a swimmer so wakes form a V) */
  coupling?: number;
  /** per-step velocity damping */
  damping?: number;
}

export interface Drop {
  x: number;
  y: number;
  radius: number;
  /** height added at the centre (m); negative for a depression */
  strength: number;
  /** foam added at the centre (0..1) */
  foam: number;
}

export class RippleSim {
  readonly width: number;
  readonly height: number;
  readonly rect: WaterRect;
  readonly cell: number;
  /** current state; `.value` is swapped every step, so sample it through this node */
  readonly stateNode;
  private readonly targets: [RenderTarget, RenderTarget];
  private current = 0;
  private readonly prevNode;
  private readonly quad: QuadMesh;
  private readonly material: NodeMaterial;
  private readonly clearMaterial: NodeMaterial;
  private readonly dropsA = Array.from({ length: MAX_DROPS }, () => new Vector4());
  private readonly dropsB = Array.from({ length: MAX_DROPS }, () => new Vector4());
  private readonly dropsANode;
  private readonly dropsBNode;
  private readonly dropCount = uniform(0, 'int');
  private pending: Drop[] = [];
  private needsClear = true;

  constructor(opts: RippleSimOptions) {
    const { rect } = opts;
    this.rect = rect;
    const cell = opts.cell ?? 0.04;
    this.width = Math.max(8, Math.round((rect.maxX - rect.minX) / cell));
    this.height = Math.max(8, Math.round((rect.maxY - rect.minY) / cell));
    this.cell = (rect.maxX - rect.minX) / this.width;
    const mk = () => {
      const rt = new RenderTarget(this.width, this.height, {
        type: HalfFloatType,
        format: RGBAFormat,
        depthBuffer: false,
        generateMipmaps: false,
        minFilter: LinearFilter,
        magFilter: LinearFilter,
        wrapS: ClampToEdgeWrapping,
        wrapT: ClampToEdgeWrapping,
      });
      rt.texture.name = 'water:ripples';
      return rt;
    };
    this.targets = [mk(), mk()];
    this.prevNode = texture(this.targets[0].texture);
    this.stateNode = texture(this.targets[0].texture);
    this.dropsANode = uniformArray<'vec4'>(this.dropsA, 'vec4');
    this.dropsBNode = uniformArray<'vec4'>(this.dropsB, 'vec4');

    const lines = (opts.dampLinesY ?? []).slice(0, MAX_DAMP_LINES);
    const lineNode = uniformArray(
      Array.from({ length: MAX_DAMP_LINES }, (_, i) => (i < lines.length ? lines[i] : 1e6)),
      'float' as const,
    );
    const k = float(opts.coupling ?? 0.14);
    const damping = float(opts.damping ?? 0.995);
    const texel = vec2(1 / this.width, 1 / this.height);
    const origin = vec2(rect.minX, rect.minY);
    const size = vec2(rect.maxX - rect.minX, rect.maxY - rect.minY);
    const prev = this.prevNode;
    const dropsA = this.dropsANode;
    const dropsB = this.dropsBNode;
    const dropCount = this.dropCount;

    this.material = new NodeMaterial();
    this.material.name = 'water:ripple-step';
    this.material.fragmentNode = Fn(() => {
      const p = uv();
      const c = prev.sample(p);
      const l = prev.sample(p.sub(vec2(texel.x, 0)));
      const r = prev.sample(p.add(vec2(texel.x, 0)));
      const d = prev.sample(p.sub(vec2(0, texel.y)));
      const u = prev.sample(p.add(vec2(0, texel.y)));
      const world = origin.add(p.mul(size)).toVar();
      // absorption: lane ropes and the gutters along the walls
      const damp = damping.toVar();
      Loop(MAX_DAMP_LINES, ({ i }) => {
        const dy = abs(world.y.sub(lineNode.element(i)));
        damp.mulAssign(mix(float(0.86), float(1), clamp(dy.div(0.09), 0, 1)));
      });
      const edge = min(min(world.x.sub(rect.minX), float(rect.maxX).sub(world.x)), min(world.y.sub(rect.minY), float(rect.maxY).sub(world.y)));
      damp.mulAssign(mix(float(0.9), float(1), clamp(edge.div(0.12), 0, 1)));

      const avg = l.x.add(r.x).add(d.x).add(u.x).mul(0.25);
      const vel = c.y.add(avg.sub(c.x).mul(k)).mul(damp).toVar();
      const h = c.x.add(vel).toVar();
      const avgFoam = l.z.add(r.z).add(d.z).add(u.z).mul(0.25);
      // foam spreads a little and halves in ~0.6 s (at 60 steps/s): a fresh churn tears into
      // patches and lace within a second instead of lingering as white discs
      const foam = mix(c.z, avgFoam, 0.12).mul(0.982).toVar();
      Loop(dropCount, ({ i }) => {
        const a = dropsA.element(i);
        const b = dropsB.element(i);
        const dist = length(world.sub(a.xy));
        const t = max(float(0), float(1).sub(dist.div(a.z)));
        const bump = float(0.5).sub(cos(t.mul(PI)).mul(0.5));
        h.addAssign(bump.mul(a.w));
        foam.addAssign(bump.mul(b.x));
      });
      return vec4(clamp(h, -0.25, 0.25), clamp(vel, -0.25, 0.25), clamp(foam, 0, 1.6), 1);
    })();

    this.clearMaterial = new NodeMaterial();
    this.clearMaterial.name = 'water:ripple-clear';
    this.clearMaterial.fragmentNode = vec4(0, 0, 0, 1);
    this.quad = new QuadMesh(this.material);
  }

  get texture(): Texture {
    return this.targets[this.current].texture;
  }

  /** world xy -> sim uv (for consumers that sample `stateNode`) */
  uvOf(x: number, y: number): [number, number] {
    const { rect } = this;
    return [(x - rect.minX) / (rect.maxX - rect.minX), (y - rect.minY) / (rect.maxY - rect.minY)];
  }

  contains(x: number, y: number, margin = 0): boolean {
    const { rect } = this;
    return x > rect.minX - margin && x < rect.maxX + margin && y > rect.minY - margin && y < rect.maxY + margin;
  }

  addDrop(drop: Drop): void {
    if (!this.contains(drop.x, drop.y, drop.radius)) return;
    this.pending.push(drop);
  }

  /** Resets the field to still water on the next step. */
  reset(): void {
    this.needsClear = true;
    this.pending = [];
  }

  /** Advances one step with the drops queued since the last step. */
  step(renderer: WebGPURenderer): void {
    const prevTarget = renderer.getRenderTarget();
    if (this.needsClear) {
      this.quad.material = this.clearMaterial;
      for (const rt of this.targets) {
        renderer.setRenderTarget(rt);
        this.quad.render(renderer);
      }
      this.quad.material = this.material;
      this.needsClear = false;
    }
    let drops = this.pending;
    if (drops.length > MAX_DROPS) {
      drops = drops.sort((a, b) => Math.abs(b.strength) + b.foam - (Math.abs(a.strength) + a.foam)).slice(0, MAX_DROPS);
    }
    drops.forEach((d, i) => {
      this.dropsA[i].set(d.x, d.y, Math.max(d.radius, this.cell * 1.5), d.strength);
      this.dropsB[i].set(d.foam, 0, 0, 0);
    });
    this.dropCount.value = drops.length;
    this.pending = [];
    const src = this.targets[this.current];
    const dst = this.targets[1 - this.current];
    this.prevNode.value = src.texture;
    renderer.setRenderTarget(dst);
    this.quad.render(renderer);
    renderer.setRenderTarget(prevTarget);
    this.current = 1 - this.current;
    this.stateNode.value = dst.texture;
  }

  dispose(): void {
    for (const rt of this.targets) rt.dispose();
    this.material.dispose();
    this.clearMaterial.dispose();
  }
}
