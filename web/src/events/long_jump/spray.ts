// Sand spray on landing: ballistic grains and short-lived dust puffs, all evaluated on the
// GPU from per-particle launch data and the broadcast time uniform (deterministic when
// seeking or scrubbing; nothing is simulated frame to frame). Impacts of one entrant that
// land within 0.1 s of each other share one dust burst, and each entrant's landing gets a
// fixed puff budget. Grains and dust use PBR lit materials (key, fill, environment and the
// key's shadow; nothing self-lit), and the dust fades softly where it meets the sand or a
// robot (soft particles against the scene depth).
import { type Camera, DoubleSide, IcosahedronGeometry, InstancedBufferAttribute, Mesh, MeshStandardNodeMaterial, NormalBlending, PlaneGeometry, Vector3 } from 'three/webgpu';
import { cameraViewMatrix, clamp, cos, exp, float, instancedBufferAttribute, length, min, mix, normalize, positionLocal, sin, smoothstep, step, uniform, uv, vec3, vec4 } from 'three/tsl';
import { softParticles } from 'three/examples/jsm/tsl/utils/SoftParticles.js';
import type { Impact } from './contacts';
import type { N } from './materials';
import { rng } from './textures';

const G = 9.81;

export interface Burst extends Impact {
  /** world offset of the lane (impact pos/vel are lane-local) */
  offset: Vector3;
  /** surface height at the impact */
  surface: number;
  seed: number;
}

export interface SprayOptions {
  /** multiplier on particle counts (tiers) */
  density?: number;
  /** dust puffs per entrant landing */
  puffBudget?: number;
}

/** Bursts of one entrant closer than `gap` seconds merge (first impact time, summed size). */
export function mergeBursts(bursts: Burst[], gap = 0.1): Burst[] {
  const out: Burst[] = [];
  const sorted = [...bursts].sort((a, b) => a.T - b.T);
  for (const b of sorted) {
    const prev = out.find((o) => o.offset.equals(b.offset) && b.T - o.T < gap);
    if (!prev) {
      out.push({ ...b, pos: b.pos.clone(), vel: b.vel.clone() });
      continue;
    }
    const w0 = prev.points;
    const w1 = b.points;
    prev.pos.multiplyScalar(w0).addScaledVector(b.pos, w1).divideScalar(w0 + w1);
    if (b.vel.length() > prev.vel.length()) prev.vel.copy(b.vel);
    prev.points = w0 + w1;
    prev.speed = Math.max(prev.speed, b.speed);
  }
  return out;
}

export class SandSpray {
  readonly T = uniform(0);
  /** world right/up of the camera (dust quads face it) */
  readonly camRight = uniform(new Vector3(1, 0, 0));
  readonly camUp = uniform(new Vector3(0, 0, 1));
  readonly grains: Mesh;
  readonly dust: Mesh;
  readonly count: { grains: number; dust: number };

  constructor(bursts: Burst[], opts: SprayOptions = {}) {
    const density = opts.density ?? 1;
    const budget = opts.puffBudget ?? 12;
    const spent = new Map<string, number>();
    const g0: number[] = [];
    const g1: number[] = [];
    const g2: number[] = [];
    const d0: number[] = [];
    const d1: number[] = [];
    const d2: number[] = [];
    for (const b of bursts) {
      const R = rng(b.seed);
      const horiz = Math.hypot(b.vel.x, b.vel.y);
      const down = Math.max(0, -b.vel.z);
      const energy = Math.min(1.6, (down + 0.5 * horiz) / 3);
      if (energy < 0.12) continue;
      const big = Math.min(2.2, Math.sqrt(b.points / 12));
      const n = Math.round(Math.min(420, 130 * energy * big) * density);
      const dirX = horiz > 1e-3 ? b.vel.x / horiz : 1;
      const dirY = horiz > 1e-3 ? b.vel.y / horiz : 0;
      for (let i = 0; i < n; i++) {
        // 60% clumps thrown up out of the crater, 40% a fast low sheet of fine sand
        const sheet = R() < 0.4;
        const ang = R() * Math.PI * 2;
        const rad = 0.02 + R() * 0.05 * big;
        const px = b.pos.x + Math.cos(ang) * rad + b.offset.x;
        const py = b.pos.y + Math.sin(ang) * rad + b.offset.y;
        const pz = b.surface + 0.004 + b.offset.z;
        const out = (sheet ? 0.7 + R() * 1.1 : 0.25 + R() * 0.9) * energy;
        const fwd = (0.15 + R() * 0.55) * horiz;
        const vx = Math.cos(ang) * out + dirX * fwd;
        const vy = Math.sin(ang) * out + dirY * fwd;
        const vz = (sheet ? 0.35 + R() * 0.8 : 0.55 + R() ** 1.5 * 2.1) * energy;
        const tLand = (vz + Math.sqrt(vz * vz + 2 * G * 0.004)) / G;
        const size = sheet ? 0.003 + R() * 0.003 : 0.004 + R() ** 2 * 0.007;
        const life = tLand + 1.6 + R() * 1.4;
        g0.push(px, py, pz, b.T + R() * 0.03);
        g1.push(vx, vy, vz, tLand);
        g2.push(size, life, R(), b.surface + b.offset.z);
      }
      // dust: shared per-entrant budget, most of it on the first (feet) burst
      const key = `${b.offset.x.toFixed(2)},${b.offset.y.toFixed(2)}`;
      const used = spent.get(key) ?? 0;
      const want = Math.round(Math.min(8, 2 + 6 * energy * big) * Math.min(1, density));
      const puffs = Math.max(0, Math.min(want, budget - used));
      spent.set(key, used + puffs);
      for (let i = 0; i < puffs; i++) {
        const ang = R() * Math.PI * 2;
        const sp = (0.2 + R() * 0.4) * energy;
        d0.push(b.pos.x + b.offset.x + Math.cos(ang) * 0.05, b.pos.y + b.offset.y + Math.sin(ang) * 0.05, b.surface + b.offset.z + 0.03, b.T + R() * 0.05);
        d1.push(Math.cos(ang) * sp + dirX * horiz * 0.2, Math.sin(ang) * sp + dirY * horiz * 0.2, (0.2 + R() * 0.35) * energy, 0);
        // size, life, rotation seed, peak alpha
        d2.push(0.1 + R() * 0.08 * big, 0.6 + R() * 0.6, R(), 0.12 + 0.08 * Math.min(1, energy));
      }
    }
    this.count = { grains: g0.length / 4, dust: d0.length / 4 };
    this.grains = this.buildGrains(g0, g1, g2);
    this.dust = this.buildDust(d0, d1, d2);
  }

  private buildGrains(a0: number[], a1: number[], a2: number[]): Mesh {
    const n = Math.max(1, a0.length / 4);
    const pad = (a: number[]) => new Float32Array(a.length ? a : [0, 0, -100, 1e9]);
    const A0: N = instancedBufferAttribute(new InstancedBufferAttribute(pad(a0), 4));
    const A1: N = instancedBufferAttribute(new InstancedBufferAttribute(pad(a1), 4));
    const A2: N = instancedBufferAttribute(new InstancedBufferAttribute(pad(a2), 4));
    // tiny faceted grains, PBR lit like the sand they came from (key, fill, IBL, shadows)
    const m = new MeshStandardNodeMaterial();
    const tau = this.T.sub(A0.w);
    const alive = step(0, tau).mul(step(tau, A2.y));
    const tf = clamp(tau, 0, A1.w);
    const fly = vec3(A1.xyz.mul(tf)).add(vec3(0, 0, tf.mul(tf).mul(-0.5 * G)));
    const settle = smoothstep(A1.w, A2.y, tau);
    const p = A0.xyz.add(fly);
    const centre = vec3(p.x, p.y, mix(p.z, A2.w.sub(0.006), settle.mul(step(A1.w, tau))));
    const s = A2.x.mul(alive).mul(float(1).sub(smoothstep(0.6, 1.0, settle)));
    // tumble about z by the seed so the facets catch the light differently
    const a = A2.z.mul(6.283).add(tf.mul(9));
    const ca = cos(a);
    const sa = sin(a);
    const pl: N = positionLocal;
    const rot = vec3(pl.x.mul(ca).sub(pl.y.mul(sa)), pl.x.mul(sa).add(pl.y.mul(ca)), pl.z);
    m.positionNode = rot.mul(s).add(centre);
    const tone = A2.z;
    const dry = vec3(0.56, 0.43, 0.27);
    const dark = vec3(0.3, 0.21, 0.12);
    m.colorNode = mix(dark, dry, tone.mul(0.7).add(0.3));
    m.roughnessNode = float(0.92);
    m.metalnessNode = float(0);
    m.name = 'jumps:spray-grains';
    const mesh = new Mesh(new IcosahedronGeometry(0.5, 0), m);
    mesh.count = n;
    mesh.frustumCulled = false;
    mesh.receiveShadow = true;
    mesh.name = 'spray:grains';
    mesh.renderOrder = 2;
    return mesh;
  }

  private buildDust(a0: number[], a1: number[], a2: number[]): Mesh {
    const n = Math.max(1, a0.length / 4);
    const pad = (a: number[]) => new Float32Array(a.length ? a : [0, 0, -100, 1e9]);
    const A0: N = instancedBufferAttribute(new InstancedBufferAttribute(pad(a0), 4));
    const A1: N = instancedBufferAttribute(new InstancedBufferAttribute(pad(a1), 4));
    const A2: N = instancedBufferAttribute(new InstancedBufferAttribute(pad(a2), 4));
    // camera-facing quads with a PBR lit material: the key, fill and environment light
    // them (and the key's shadow darkens them) exactly as the scene, on both backends
    const m = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false });
    const tau = this.T.sub(A0.w);
    const life = A2.y;
    const alive = step(0, tau).mul(step(tau, life));
    const k = 2.4;
    const drift = A1.xyz.mul(float(1).sub(exp(tau.mul(-k))).div(k)).add(vec3(0, 0, tau.mul(0.05)));
    const centre = A0.xyz.add(drift);
    const grow = float(1).sub(exp(tau.mul(-2.2)));
    const s = A2.x.mul(mix(float(1), float(2.5), grow)).mul(alive);
    const a = A2.z.mul(6.283).add(tau.mul(0.3));
    const ca = cos(a);
    const sa = sin(a);
    const pl: N = positionLocal;
    const rx: N = pl.x.mul(ca).sub(pl.y.mul(sa));
    const ry: N = pl.x.mul(sa).add(pl.y.mul(ca));
    m.positionNode = centre.add(this.camRight.mul(rx.mul(s))).add(this.camUp.mul(ry.mul(s)));
    // rounded puff normal in view space, biased up so the top catches the key
    const upView: N = cameraViewMatrix.mul(vec4(0, 0, 1, 0)).xyz;
    m.normalNode = normalize(vec3(rx.mul(1.6), ry.mul(1.6), 1).add(upView.mul(0.45)));
    const fade = smoothstep(0, 0.04, tau).mul(float(1).sub(smoothstep(life.mul(0.15), life, tau)));
    const r = length(uv().sub(0.5)).mul(2);
    const soft = clamp(float(1).sub(r), 0, 1);
    const lobe = soft.mul(soft).mul(min(float(1), uv().x.mul(1.3).add(0.4)));
    const alpha: N = lobe.mul(fade).mul(A2.w);
    m.colorNode = vec3(0.6, 0.5, 0.36);
    m.roughnessNode = float(1);
    m.metalnessNode = float(0);
    m.opacityNode = softParticles({ opacity: alpha, distance: 0.15, contrast: 1.5 });
    m.blending = NormalBlending;
    m.side = DoubleSide;
    m.name = 'jumps:spray-dust';
    const mesh = new Mesh(new PlaneGeometry(1, 1), m);
    mesh.count = n;
    mesh.frustumCulled = false;
    mesh.receiveShadow = true;
    mesh.name = 'spray:dust';
    mesh.renderOrder = 3;
    return mesh;
  }

  /** Broadcast time and the camera the dust quads face this frame. */
  update(T: number, camera?: Camera): void {
    this.T.value = T;
    if (camera) {
      camera.updateMatrixWorld();
      const e = camera.matrixWorld.elements;
      this.camRight.value.set(e[0], e[1], e[2]).normalize();
      this.camUp.value.set(e[4], e[5], e[6]).normalize();
    }
  }

  dispose(): void {
    for (const m of [this.grains, this.dust]) {
      m.geometry.dispose();
      (m.material as MeshStandardNodeMaterial).dispose();
      m.removeFromParent();
    }
  }
}

