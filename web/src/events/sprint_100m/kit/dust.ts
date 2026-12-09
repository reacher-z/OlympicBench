// Rubber-dust puffs where feet (and knees/hands of falling robots) strike the track.
// Strikes come from FK over the recorded frames (strikes.ts); the particle field is a
// pure function of broadcast time T, so paused frames, scrubbing and slow motion all show
// the same dust. Rendered as one instanced Sprite (SpriteNodeMaterial).
import { DynamicDrawUsage, InstancedBufferAttribute, type Node, Sprite, SpriteNodeMaterial } from 'three/webgpu';
import { float, instancedBufferAttribute, length, mix, smoothstep, texture, uv, vec2, vec3 } from 'three/tsl';
import { makeAdditive } from './venue/common';
import type { Entrant } from '../../../entrants/entrant';
import { type GroundStrike, detectGroundStrikes } from './strikes';
import { grainTextures, mulberry32 } from './textures';

const MAX_LIFE = 0.75;

interface Puff {
  /** broadcast time of the strike */
  T: number;
  x: number;
  y: number;
  /** 0.2 .. 1.6 */
  power: number;
  seed: number;
  /** running direction (unit, xy) */
  dx: number;
  dy: number;
}

/** Puff power from a strike: faster, harder impacts kick up more. */
export function strikePower(s: GroundStrike): number {
  const base = s.kind === 'foot' ? 0.35 * s.hspeed + 0.3 * s.vspeed : 1.1 + 0.2 * s.vspeed;
  return Math.max(0.18, Math.min(1.6, base));
}

export class DustField {
  readonly sprite: Sprite;
  private readonly pos: InstancedBufferAttribute;
  private readonly look: InstancedBufferAttribute;
  private readonly capacity: number;
  private puffs: Puff[] = [];
  private readonly perPuff: number;
  private readonly material: SpriteNodeMaterial;

  constructor(opts: { capacity?: number; perPuff?: number; color?: [number, number, number] } = {}) {
    this.capacity = opts.capacity ?? 900;
    this.perPuff = opts.perPuff ?? 14;
    this.pos = new InstancedBufferAttribute(new Float32Array(this.capacity * 4), 4);
    this.look = new InstancedBufferAttribute(new Float32Array(this.capacity * 4), 4);
    this.pos.setUsage(DynamicDrawUsage);
    this.look.setUsage(DynamicDrawUsage);
    // additive: rubber crumbs catching the floodlights. Alpha stays 0 so the puffs never write
    // the post pipeline's G-buffers (billboarded instances carry no usable motion vectors, and
    // TRAA / motion blur would smear them across the track)
    const m = makeAdditive(new SpriteNodeMaterial());
    const P = instancedBufferAttribute(this.pos, 'vec4') as unknown as Node<'vec4'>;
    const L = instancedBufferAttribute(this.look, 'vec4') as unknown as Node<'vec4'>;
    m.positionNode = P.xyz;
    // flattened puffs that hug the track: wide along the ground, low in height
    m.scaleNode = vec2(P.w.mul(L.w), P.w);
    m.rotationNode = L.y;
    const c = opts.color ?? [0.2, 0.11, 0.08];
    const q = uv().sub(0.5).mul(2);
    const d = length(q);
    const grit = texture(grainTextures().detail, uv().mul(0.6).add(L.zz)).r;
    // soft edge, wispy grit, and the lower rim fades so the sprite never cuts into the track
    const ground = smoothstep(float(0.0), float(0.45), uv().y);
    const mask = smoothstep(float(1), float(0.1), d).mul(L.x).mul(mix(float(0.45), float(1.0), grit)).mul(ground);
    m.colorNode = vec3(c[0], c[1], c[2]).mul(L.z.mul(0.35).add(0.8)).mul(mask);
    this.material = m;
    this.sprite = new Sprite(m);
    this.sprite.count = 0;
    // hidden until the first update so the venue's environment capture never draws it
    this.sprite.visible = false;
    this.sprite.frustumCulled = false;
    this.sprite.renderOrder = 2;
    this.sprite.name = 'track:dust';
  }

  /** Precomputes every puff for these entrants (lane transforms must already be set). */
  setEntrants(entrants: readonly Entrant[]): void {
    const puffs: Puff[] = [];
    entrants.forEach((e, ei) => {
      const strikes = detectGroundStrikes(e.replay, e.kin);
      const off = e.root.position;
      strikes.forEach((s, si) => {
        puffs.push({
          T: s.t - e.anchor,
          x: s.x + off.x,
          y: s.y + off.y,
          power: strikePower(s),
          seed: (ei + 1) * 7919 + si * 104729,
          dx: 1,
          dy: 0,
        });
      });
    });
    puffs.sort((a, b) => a.T - b.T);
    this.puffs = puffs;
  }

  /** Adds puffs at world positions (broadcast time), e.g. a toppled hurdle hitting the track. */
  addPuffs(list: { T: number; x: number; y: number; power: number }[]): void {
    let seed = 99991 + this.puffs.length;
    for (const p of list) this.puffs.push({ ...p, seed: (seed += 7907), dx: 1, dy: 0 });
    this.puffs.sort((a, b) => a.T - b.T);
  }

  get puffCount(): number {
    return this.puffs.length;
  }

  update(T: number): void {
    const P = this.pos.array as Float32Array;
    const L = this.look.array as Float32Array;
    let n = 0;
    // first puff that can still be alive
    let lo = 0;
    let hi = this.puffs.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.puffs[mid].T < T - MAX_LIFE) lo = mid + 1;
      else hi = mid;
    }
    for (let i = lo; i < this.puffs.length && n < this.capacity; i++) {
      const pf = this.puffs[i];
      if (pf.T > T) break;
      const age0 = T - pf.T;
      const rnd = mulberry32(pf.seed);
      const count = Math.max(4, Math.round(this.perPuff * Math.min(1, 0.35 + pf.power * 0.6)));
      for (let k = 0; k < count && n < this.capacity; k++) {
        const life = 0.5 + rnd() * 0.2;
        const ang = rnd() * Math.PI * 2;
        const back = rnd();
        // fast radial burst along the ground, strongly damped
        const sp = (0.9 + rnd() * 1.6) * (0.45 + pf.power * 0.55);
        const up = (0.05 + rnd() * 0.18) * (0.5 + pf.power * 0.4);
        const s0 = 0.025 + rnd() * 0.02;
        const s1 = (0.1 + rnd() * 0.1) * (0.65 + pf.power * 0.4);
        const rot = (rnd() - 0.5) * 0.5;
        const shade = rnd();
        const delay = rnd() * 0.03;
        const age = age0 - delay;
        if (age < 0 || age > life) continue;
        const u = age / life;
        const drag = (1 - Math.exp(-9 * age)) / 9;
        const vx = Math.cos(ang) * sp - back * sp * 0.6 * pf.dx;
        const vy = Math.sin(ang) * sp * 0.7 - back * sp * 0.6 * pf.dy;
        const o = n * 4;
        const size = s0 + (s1 - s0) * Math.sqrt(u);
        P[o] = pf.x + vx * drag;
        P[o + 1] = pf.y + vy * drag;
        // centre stays low: half the sprite height plus a small rise, never above 0.25 m
        P[o + 2] = Math.min(0.25, size * 0.32 + up * drag * 2.2);
        P[o + 3] = size;
        L[o] = Math.min(1, pf.power) * 0.3 * (1 - u) * (1 - u) * Math.min(1, age / 0.03 + 0.25);
        L[o + 1] = rot;
        L[o + 2] = shade;
        // horizontal stretch: wider as the puff spreads
        L[o + 3] = 1.5 + u * 0.8;
        n++;
      }
    }
    this.sprite.count = n;
    this.pos.needsUpdate = true;
    this.look.needsUpdate = true;
    this.sprite.visible = n > 0;
  }

  dispose(): void {
    this.material.dispose();
    this.sprite.removeFromParent();
  }
}
