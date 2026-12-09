// Splash and bubble particles: CPU-simulated pools rendered as instanced sprites.
//   droplets - small bright beads stretched along their screen-space velocity
//   mist     - soft spray puffs that grow and fade
//   bubbles  - rim-lit air bubbles rising under the surface
// Simulation runs in fixed steps of broadcast time (driven by Water), so a paused frame
// or a scripted seek reproduces the same particles.
import {
  AddEquation,
  CustomBlending,
  DynamicDrawUsage,
  Group,
  InstancedBufferAttribute,
  OneFactor,
  Sprite,
  SpriteNodeMaterial,
} from 'three/webgpu';
import {
  atan,
  hash,
  instanceIndex,
  mix,
  step,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  exp,
  float,
  instancedBufferAttribute,
  length,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

const GRAVITY = 9.81;
/** fastest horizontal drop speed (m/s): a hard wall touch must not fling spray across the hall */
export const MAX_SPRAY_HSPEED = 2.4;
/** fastest upward drop speed (m/s): ~0.4 m apex, a crawl stroke's spray */
export const MAX_SPRAY_UP = 2.8;
/** longest droplet life (s) */
export const MAX_DROP_LIFE = 0.9;
/** drops and mist above this height over the water are culled (m) */
export const MAX_SPRAY_HEIGHT = 0.9;
/** spray never strays further than this from where it left the water (m) */
export const MAX_SPRAY_REACH = 1.0;
/** share of droplets that catch a lamp and flash (the rest stay dim) */
export const SPARKLE_SHARE = 0.2;

/**
 * Droplet diameter (m) from two uniform numbers: log-normal around 4.5 mm, 2..12 mm. Real
 * spray is mostly fine drops with a few large beads.
 */
export function dropSize(u1: number, u2: number): number {
  const g = Math.sqrt(-2 * Math.log(Math.max(1e-6, u1))) * Math.cos(2 * Math.PI * u2);
  return Math.min(0.012, Math.max(0.002, Math.exp(Math.log(0.0045) + 0.55 * g)));
}

/** Region particles may occupy: the water rectangle (plus a margin) up to a ceiling. */
export interface ParticleBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  /** highest z a droplet or mist puff may reach */
  maxZ: number;
}

/**
 * Light-like blending that leaves the post G-buffers alone: colour adds One/One while the
 * fragment alpha (opacity) is 0, so the MRT normal/material/velocity outputs, which the
 * pipeline scales by alpha, see nothing. (Blended sprite velocities smeared every drop into
 * a hollow ring under motion blur.) Works the same without MRT and in reflection passes.
 */
function additive(m: SpriteNodeMaterial): void {
  m.transparent = true;
  m.blending = CustomBlending;
  m.blendSrc = OneFactor;
  m.blendDst = OneFactor;
  m.blendEquation = AddEquation;
  m.opacity = 0;
  m.depthWrite = false;
  m.fog = false;
}

export type ParticleKind = 'droplet' | 'mist' | 'bubble';

interface PoolSpec {
  kind: ParticleKind;
  capacity: number;
}

class ParticlePool {
  readonly kind: ParticleKind;
  readonly capacity: number;
  readonly pos: Float32Array;
  readonly vel: Float32Array;
  readonly life: Float32Array;
  readonly maxLife: Float32Array;
  readonly size: Float32Array;
  readonly phase: Float32Array;
  /** where each particle left the water (x, y) */
  readonly origin: Float32Array;
  private head = 0;
  live = 0;
  readonly sprite: Sprite;
  private readonly posAttr: InstancedBufferAttribute;
  private readonly velAttr: InstancedBufferAttribute;
  private readonly dataAttr: InstancedBufferAttribute;
  private readonly material: SpriteNodeMaterial;
  /** brightness multiplier (the light falling on the spray) */
  readonly gain = uniform(1);

  constructor(spec: PoolSpec) {
    this.kind = spec.kind;
    const n = (this.capacity = Math.max(1, spec.capacity));
    this.pos = new Float32Array(n * 3);
    this.vel = new Float32Array(n * 3);
    this.life = new Float32Array(n);
    this.maxLife = new Float32Array(n);
    this.size = new Float32Array(n);
    this.phase = new Float32Array(n);
    this.origin = new Float32Array(n * 2);
    this.posAttr = new InstancedBufferAttribute(new Float32Array(n * 3), 3).setUsage(DynamicDrawUsage);
    this.velAttr = new InstancedBufferAttribute(new Float32Array(n * 3), 3).setUsage(DynamicDrawUsage);
    this.dataAttr = new InstancedBufferAttribute(new Float32Array(n * 2), 2).setUsage(DynamicDrawUsage);

    const mat = new SpriteNodeMaterial();
    additive(mat);
    mat.name = `water:${spec.kind}`;
    const p = instancedBufferAttribute<'vec3'>(this.posAttr, 'vec3');
    const v = instancedBufferAttribute<'vec3'>(this.velAttr, 'vec3');
    const d = instancedBufferAttribute<'vec2'>(this.dataAttr, 'vec2'); // size, alpha
    mat.positionNode = p;
    const r = length(uv().sub(0.5)).mul(2);
    // particles right in front of the lens would fill the frame as soft blobs
    const lensFade = smoothstep(0.6, 2.2, length(cameraPosition.sub(p)));
    const gain = this.gain;
    if (spec.kind === 'droplet') {
      // a drop as a 1/100 s exposure: a short streak along its screen-space velocity, as wide
      // as the drop. About one in five catches a lamp and flashes (HDR, the bloom takes it);
      // the rest are dim beads, so the spray reads as glittering water, not confetti.
      const vv = cameraViewMatrix.mul(vec4(v, 0)).xy;
      const sp = length(vv);
      mat.rotationNode = atan(vv.y, vv.x);
      mat.scaleNode = vec2(d.x.add(sp.mul(0.01).min(0.05)), d.x.mul(0.85));
      const ell = length(uv().sub(0.5).mul(vec2(2, 2)));
      const core = float(1).sub(smoothstep(0.1, 1.0, ell)).pow(1.8);
      const lucky = step(1 - SPARKLE_SHARE, hash(instanceIndex));
      // bigger drops carry more light; the flashing ones twinkle as they tumble
      const big = d.x.mul(1 / 0.0045).clamp(0.5, 2.2);
      const k = core.mul(d.y).mul(mix(float(0.22), float(5.5), lucky)).mul(big).mul(lensFade).mul(gain);
      mat.colorNode = vec4(vec3(0.82, 0.92, 1.0).mul(k), 1);
    } else if (spec.kind === 'mist') {
      mat.scaleNode = vec2(d.x, d.x);
      const soft = float(1).sub(smoothstep(0.0, 1.0, r)).pow(2.5);
      mat.colorNode = vec4(vec3(0.75, 0.85, 0.95).mul(soft.mul(d.y).mul(0.055).mul(lensFade).mul(gain)), 1);
    } else {
      mat.scaleNode = vec2(d.x, d.x);
      // an air bubble under water is a thin bright rim with a specular dot, hollow inside
      const rim = smoothstep(0.55, 0.85, r).mul(float(1).sub(smoothstep(0.88, 1.0, r)));
      const spec2 = float(1).sub(smoothstep(0.0, 0.22, length(uv().sub(vec2(0.36, 0.64)))));
      // additive sprites are not fogged: fade them with the water's extinction instead
      const murk = exp(length(cameraPosition.sub(p)).mul(-0.16));
      const k = clamp(rim.mul(0.6).add(spec2.mul(0.9)), 0, 1).mul(d.y).mul(gain).mul(murk);
      mat.colorNode = vec4(vec3(0.6, 0.85, 0.95).mul(k), 1);
    }
    this.material = mat;
    this.sprite = new Sprite(mat);
    this.sprite.count = n;
    this.sprite.frustumCulled = false;
    this.sprite.renderOrder = spec.kind === 'bubble' ? 12 : 20;
    this.sprite.name = `water:${spec.kind}s`;
  }

  clear(): void {
    this.life.fill(0);
    this.maxLife.fill(0);
    this.live = 0;
  }

  spawn(x: number, y: number, z: number, vx: number, vy: number, vz: number, life: number, size: number, phase = 0): void {
    if (this.kind !== 'bubble') {
      // spray is ballistic and short: clamp what a violent contact (a wall touch, a fall)
      // would otherwise throw into the stands
      const hs = Math.hypot(vx, vy);
      if (hs > MAX_SPRAY_HSPEED) {
        vx *= MAX_SPRAY_HSPEED / hs;
        vy *= MAX_SPRAY_HSPEED / hs;
      }
      vz = Math.min(vz, MAX_SPRAY_UP);
      if (this.kind === 'droplet') life = Math.min(life, MAX_DROP_LIFE);
    }
    const i = this.head;
    this.head = (this.head + 1) % this.capacity;
    this.pos[i * 3] = x;
    this.pos[i * 3 + 1] = y;
    this.pos[i * 3 + 2] = z;
    this.vel[i * 3] = vx;
    this.vel[i * 3 + 1] = vy;
    this.vel[i * 3 + 2] = vz;
    this.life[i] = life;
    this.maxLife[i] = life;
    this.size[i] = size;
    this.phase[i] = phase;
    this.origin[i * 2] = x;
    this.origin[i * 2 + 1] = y;
  }

  /**
   * Advances by h seconds; calls onImpact for droplets falling back into the water. Spray
   * leaving `bounds` (the pool, up to its ceiling) is killed.
   */
  step(h: number, level: number, onImpact?: (x: number, y: number, size: number) => void, bounds?: ParticleBounds): void {
    const { pos, vel, life } = this;
    const clip = this.kind !== 'bubble' ? bounds : undefined;
    let live = 0;
    for (let i = 0; i < this.capacity; i++) {
      if (life[i] <= 0) continue;
      life[i] -= h;
      const k = i * 3;
      if (this.kind === 'droplet') {
        vel[k + 2] -= GRAVITY * h;
        const drag = 1 - 0.35 * h;
        vel[k] *= drag;
        vel[k + 1] *= drag;
        pos[k] += vel[k] * h;
        pos[k + 1] += vel[k + 1] * h;
        pos[k + 2] += vel[k + 2] * h;
        if (pos[k + 2] < level && vel[k + 2] < 0) {
          onImpact?.(pos[k], pos[k + 1], this.size[i]);
          life[i] = 0;
        }
      } else if (this.kind === 'mist') {
        const drag = 1 - 2.2 * h;
        vel[k] *= drag;
        vel[k + 1] *= drag;
        vel[k + 2] = vel[k + 2] * drag - 0.4 * h;
        pos[k] += vel[k] * h;
        pos[k + 1] += vel[k + 1] * h;
        // a thin sheet hugging the water
        pos[k + 2] = Math.min(level + 0.3, Math.max(level + 0.02, pos[k + 2] + vel[k + 2] * h));
        this.size[i] = Math.min(0.4, this.size[i] * (1 + 0.9 * h));
      } else {
        // buoyant rise toward ~0.3 m/s, damped horizontal drift, slight wobble
        vel[k + 2] += (0.32 - vel[k + 2]) * Math.min(1, 3 * h);
        vel[k] *= 1 - 2.5 * h;
        vel[k + 1] *= 1 - 2.5 * h;
        const ph = (this.phase[i] += h * 14);
        pos[k] += (vel[k] + Math.sin(ph) * 0.05) * h;
        pos[k + 1] += (vel[k + 1] + Math.cos(ph * 1.3) * 0.05) * h;
        pos[k + 2] += vel[k + 2] * h;
        if (pos[k + 2] > level - 0.01) life[i] = 0;
      }
      if (clip && life[i] > 0) {
        const x = pos[k];
        const y = pos[k + 1];
        if (x < clip.minX || x > clip.maxX || y < clip.minY || y > clip.maxY || pos[k + 2] > clip.maxZ) life[i] = 0;
        else if (Math.hypot(x - this.origin[i * 2], y - this.origin[i * 2 + 1]) > MAX_SPRAY_REACH) life[i] = 0;
      }
      if (life[i] > 0) live++;
    }
    this.live = live;
  }

  /** Uploads the live particles (dead ones get size 0). */
  sync(): void {
    const P = this.posAttr.array as Float32Array;
    const V = this.velAttr.array as Float32Array;
    const D = this.dataAttr.array as Float32Array;
    for (let i = 0; i < this.capacity; i++) {
      const alive = this.life[i] > 0;
      const k = i * 3;
      P[k] = this.pos[k];
      P[k + 1] = this.pos[k + 1];
      P[k + 2] = this.pos[k + 2];
      V[k] = this.vel[k];
      V[k + 1] = this.vel[k + 1];
      V[k + 2] = this.vel[k + 2];
      const u = alive ? this.life[i] / Math.max(1e-6, this.maxLife[i]) : 0;
      let alpha = 0;
      if (alive) {
        if (this.kind === 'droplet') alpha = Math.min(1, u * 4) * 0.9;
        else if (this.kind === 'mist') alpha = Math.sin(Math.PI * Math.min(1, (1 - u) * 1.5 + 0.0)) * u * 0.5;
        else alpha = Math.min(1, (1 - u) * 6) * 0.8;
      }
      D[i * 2] = alive ? this.size[i] : 0;
      D[i * 2 + 1] = alpha;
    }
    this.posAttr.needsUpdate = true;
    this.velAttr.needsUpdate = true;
    this.dataAttr.needsUpdate = true;
  }

  dispose(): void {
    this.material.dispose();
    this.sprite.geometry.dispose();
  }
}

export interface SplashBudget {
  droplets: number;
  mist: number;
  bubbles: number;
}

export class SplashParticles {
  readonly group = new Group();
  readonly droplets: ParticlePool;
  readonly mist: ParticlePool;
  readonly bubbles: ParticlePool;

  constructor(budget: SplashBudget) {
    this.group.name = 'water:particles';
    this.droplets = new ParticlePool({ kind: 'droplet', capacity: budget.droplets });
    this.mist = new ParticlePool({ kind: 'mist', capacity: budget.mist });
    this.bubbles = new ParticlePool({ kind: 'bubble', capacity: budget.bubbles });
    this.group.add(this.droplets.sprite, this.mist.sprite, this.bubbles.sprite);
  }

  /** Scales spray and bubble brightness with the light falling on the water. */
  setLight(k: number): void {
    this.droplets.gain.value = k;
    this.mist.gain.value = k;
    this.bubbles.gain.value = k;
  }

  clear(): void {
    this.droplets.clear();
    this.mist.clear();
    this.bubbles.clear();
  }

  step(h: number, level: number, onImpact?: (x: number, y: number, size: number) => void, bounds?: ParticleBounds): void {
    this.droplets.step(h, level, onImpact, bounds);
    this.mist.step(h, level, undefined, bounds);
    this.bubbles.step(h, level);
  }

  sync(): void {
    this.droplets.sync();
    this.mist.sync();
    this.bubbles.sync();
  }

  dispose(): void {
    this.droplets.dispose();
    this.mist.dispose();
    this.bubbles.dispose();
    this.group.removeFromParent();
  }
}
