// Start-signal effects, all pure functions of broadcast time (T = 0 is the signal) so paused
// and scripted frames are exact:
//   gun:  muzzle flash (short, bright point light + star sprite + forward flame), a burst of
//         burning-powder sparks under gravity, and a smoke puff of soft particles that drags
//         to a stop, rises, drifts with the wind, expands and dissipates.
//   horn / beep: strobe pulse (light + glow) from the start unit, on every beep for `beep`.
//   flag: no light; the flag itself is the signal.
// Particles are CPU-billboarded quads (a few hundred vertices), shaded with TSL; smoke uses
// soft-particle depth fading where the backend supports it.
import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  Color,
  type Camera,
  Group,
  Mesh,
  MeshBasicNodeMaterial,
  NormalBlending,
  PointLight,
  Vector3,
} from 'three/webgpu';
import {
  abs,
  atan,
  attribute,
  color,
  cos,
  float,
  length,
  mix,
  mx_fractal_noise_float,
  pow,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import { softParticles } from 'three/examples/jsm/tsl/utils/SoftParticles.js';
import type { StartSignal } from './signal';

/** Deterministic hash -> [0, 1). */
export function rand(i: number, k: number): number {
  let h = Math.imul(i ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(k + 0x632be5ab, 0xc2b2ae35);
  h ^= h >>> 15;
  h = Math.imul(h, 0x2c1b3c6d);
  h ^= h >>> 12;
  h = Math.imul(h, 0x297a2d39);
  h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

/** Muzzle-flash envelope: ~2 ms rise, ~30 ms decay. */
export function flashEnvelope(tau: number): number {
  if (tau < 0 || tau > 0.25) return 0;
  return (1 - Math.exp(-tau / 0.0025)) * Math.exp(-tau / 0.03);
}

/** Strobe envelope (start unit LED / pool strobe): hard on for ~90 ms, quick tail. */
export function strobeEnvelope(tau: number): number {
  if (tau < 0 || tau > 0.4) return 0;
  return tau < 0.09 ? 1 : Math.exp(-(tau - 0.09) / 0.04);
}

export interface SmokeState {
  pos: Vector3;
  size: number;
  alpha: number;
  rot: number;
}

const GRAV = 9.81;
/** seconds after the shot when the last of the smoke has gone */
export const SMOKE_LIFE = 2.5;

/** Closed-form smoke puff particle i at age tau after the shot. */
export function smokeParticle(i: number, tau: number, origin: Vector3 | ((te: number) => Vector3), dir: Vector3, wind: Vector3, out: SmokeState): SmokeState {
  // most of the puff leaves with the blast over the first ~80 ms; every fifth particle is a
  // slow wisp that keeps curling out of the barrel for a few tenths of a second
  const wisp = i % 5 === 0;
  // a quarter of the rest is the blast cloud itself, out of the barrel within ~15 ms
  const burst = !wisp && i % 4 === 1;
  const te = wisp ? 0.05 + rand(i, 1) * 0.3 : burst ? 0.003 + rand(i, 1) * 0.012 : 0.008 + rand(i, 1) * 0.07;
  const t = tau - te;
  if (t <= 0) {
    out.alpha = 0;
    out.size = 0;
    out.pos.copy(typeof origin === 'function' ? origin(0) : origin);
    return out;
  }
  // biased towards slow particles so a column joins the muzzle to the leading puff
  const speed = wisp ? 0.12 + 0.25 * rand(i, 2) : burst ? 0.25 + 1.1 * rand(i, 2) : 0.35 + 2.9 * Math.pow(rand(i, 2), 1.4);
  const spread = 0.42 * Math.sqrt(rand(i, 3));
  const phi = 2 * Math.PI * rand(i, 4);
  // cone around dir
  const ax = Math.abs(dir.z) < 0.9 ? new Vector3(0, 0, 1) : new Vector3(1, 0, 0);
  const u = new Vector3().crossVectors(dir, ax).normalize();
  const w = new Vector3().crossVectors(dir, u);
  const v0 = dir
    .clone()
    .multiplyScalar(Math.cos(spread))
    .addScaledVector(u, Math.sin(spread) * Math.cos(phi))
    .addScaledVector(w, Math.sin(spread) * Math.sin(phi))
    .multiplyScalar(speed);
  const k = 4.5 + 3 * rand(i, 5); // drag (1/s)
  const ex = (1 - Math.exp(-k * t)) / k;
  const rise = 0.09 + 0.08 * rand(i, 6);
  const swirl = 0.05 + 0.05 * rand(i, 7);
  const ph = 6.28 * rand(i, 8);
  out.pos
    .copy(typeof origin === 'function' ? origin(te) : origin)
    .addScaledVector(v0, ex)
    .addScaledVector(wind, t * (0.6 + 0.4 * rand(i, 9)))
    .add(new Vector3(swirl * Math.sin(1.7 * t + ph) * t, swirl * Math.cos(1.3 * t + ph) * t, rise * t + 0.015 * t * t));
  const r1 = (wisp ? 0.02 : 0.035) + (wisp ? 0.03 : 0.06) * rand(i, 10);
  // grows quickly to its puff size, then only slowly (capped: no ever-growing cloud)
  out.size = 0.01 + Math.min(0.22, r1 * (1 - Math.exp(-t / 0.3))) + 0.012 * t;
  // holds for ~0.8 s, thins out, gone by 2.5 s after the shot
  const fade = tau > 0.8 ? Math.exp(-(tau - 0.8) / 0.7) : 1;
  out.alpha = tau >= SMOKE_LIFE ? 0 : smooth(0, burst ? 0.025 : 0.05, t) * fade * (1 - smooth(SMOKE_LIFE - 0.5, SMOKE_LIFE, tau)) * (0.35 + 0.3 * rand(i, 12));
  out.rot = ph + (rand(i, 13) - 0.5) * 1.2 * t;
  return out;
}

function smooth(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

export interface SparkState {
  head: Vector3;
  vel: Vector3;
  heat: number;
  alpha: number;
}

/** Closed-form spark i: ballistic with light drag, cooling from white to deep red. */
export function sparkParticle(i: number, tau: number, origin: Vector3, dir: Vector3, out: SparkState): SparkState {
  const life = 0.12 + 0.38 * rand(i, 21);
  const t = tau;
  if (t <= 0 || t >= life) {
    out.alpha = 0;
    return out;
  }
  const speed = 3.5 + 6 * rand(i, 22);
  const spread = 0.34 * Math.sqrt(rand(i, 23));
  const phi = 2 * Math.PI * rand(i, 24);
  const ax = Math.abs(dir.z) < 0.9 ? new Vector3(0, 0, 1) : new Vector3(1, 0, 0);
  const u = new Vector3().crossVectors(dir, ax).normalize();
  const w = new Vector3().crossVectors(dir, u);
  const v0 = dir
    .clone()
    .multiplyScalar(Math.cos(spread))
    .addScaledVector(u, Math.sin(spread) * Math.cos(phi))
    .addScaledVector(w, Math.sin(spread) * Math.sin(phi))
    .multiplyScalar(speed);
  const k = 2.2;
  const ex = (1 - Math.exp(-k * t)) / k;
  out.head.copy(origin).addScaledVector(v0, ex);
  out.head.z -= 0.5 * GRAV * t * t * 0.7;
  out.vel.copy(v0).multiplyScalar(Math.exp(-k * t));
  out.vel.z -= GRAV * t * 0.7;
  out.heat = 1 - t / life;
  out.alpha = Math.min(1, t / 0.004) * (1 - smooth(life * 0.7, life, t));
  return out;
}

// -------------------------------------------------------------------------------- render

class QuadBatch {
  readonly mesh: Mesh;
  readonly pos: Float32Array;
  readonly alpha: Float32Array;
  readonly heat: Float32Array;
  readonly extra: Float32Array;
  readonly n: number;
  private readonly geo: BufferGeometry;

  constructor(n: number, material: MeshBasicNodeMaterial, name: string) {
    this.n = n;
    this.geo = new BufferGeometry();
    this.pos = new Float32Array(n * 4 * 3);
    this.alpha = new Float32Array(n * 4);
    this.heat = new Float32Array(n * 4);
    this.extra = new Float32Array(n * 4);
    const uvs = new Float32Array(n * 4 * 2);
    const seed = new Float32Array(n * 4);
    const idx: number[] = [];
    for (let i = 0; i < n; i++) {
      uvs.set([0, 0, 1, 0, 1, 1, 0, 1], i * 8);
      seed.fill(rand(i, 99) * 17.0, i * 4, i * 4 + 4);
      const b = i * 4;
      idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
    }
    this.geo.setAttribute('position', new BufferAttribute(this.pos, 3));
    this.geo.setAttribute('uv', new BufferAttribute(uvs, 2));
    this.geo.setAttribute('palpha', new BufferAttribute(this.alpha, 1));
    this.geo.setAttribute('pheat', new BufferAttribute(this.heat, 1));
    this.geo.setAttribute('pseed', new BufferAttribute(seed, 1));
    this.geo.setAttribute('pextra', new BufferAttribute(this.extra, 1));
    this.geo.setIndex(idx);
    this.mesh = new Mesh(this.geo, material);
    this.mesh.name = name;
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 10;
    this.mesh.matrixAutoUpdate = false;
  }

  setQuad(i: number, a: Vector3, b: Vector3, c: Vector3, d: Vector3, alpha: number, heat: number): void {
    const o = i * 12;
    this.pos[o] = a.x; this.pos[o + 1] = a.y; this.pos[o + 2] = a.z;
    this.pos[o + 3] = b.x; this.pos[o + 4] = b.y; this.pos[o + 5] = b.z;
    this.pos[o + 6] = c.x; this.pos[o + 7] = c.y; this.pos[o + 8] = c.z;
    this.pos[o + 9] = d.x; this.pos[o + 10] = d.y; this.pos[o + 11] = d.z;
    this.alpha.fill(alpha, i * 4, i * 4 + 4);
    this.heat.fill(heat, i * 4, i * 4 + 4);
  }

  setExtra(i: number, v: number): void {
    this.extra.fill(v, i * 4, i * 4 + 4);
  }

  hide(i: number): void {
    this.alpha.fill(0, i * 4, i * 4 + 4);
    this.pos.fill(0, i * 12, i * 12 + 12);
  }

  commit(): void {
    (this.geo.getAttribute('position') as BufferAttribute).needsUpdate = true;
    (this.geo.getAttribute('palpha') as BufferAttribute).needsUpdate = true;
    (this.geo.getAttribute('pheat') as BufferAttribute).needsUpdate = true;
    (this.geo.getAttribute('pextra') as BufferAttribute).needsUpdate = true;
    this.geo.computeBoundingSphere();
  }

  dispose(): void {
    this.geo.dispose();
    (this.mesh.material as MeshBasicNodeMaterial).dispose();
    this.mesh.removeFromParent();
  }
}

/** Ambient level of the smoke under the night floodlights (+ the flash, set per frame). */
export const smokeLight = uniform(0.5);
/** Key light direction in view space (toward the light), for the puff's own shading. */
const smokeKeyDir = uniform(new Vector3(0.3, 0.6, 0.5));
/** 0..1: how much the camera looks into the key light (edges glow when backlit). */
const smokeBacklit = uniform(0);

function smokeMaterial(soft: boolean): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: NormalBlending });
  const a = attribute('palpha', 'float');
  const heat = attribute('pheat', 'float');
  const seed = attribute('pseed', 'float');
  const age = attribute('pextra', 'float');
  const p = uv().sub(0.5);
  const r = length(p).mul(2);
  const n = mx_fractal_noise_float(vec3(uv().mul(2.6).add(vec2(seed, seed.mul(0.37))), seed.mul(0.21)), 4, 2.1, 0.5).mul(0.5).add(0.5);
  // tearing: a second, drifting noise eats the puff away as it ages
  const tear = mx_fractal_noise_float(vec3(uv().mul(3.4).add(vec2(seed.mul(0.7), age.mul(0.35))), age.mul(0.6).add(seed)), 2, 2, 0.5).mul(0.5).add(0.5);
  const erode = smoothstep(0.1, 1.0, age.div(SMOKE_LIFE)).mul(0.75);
  const body = smoothstep(1.0, 0.15, r.add(n.sub(0.5).mul(0.55))).mul(smoothstep(erode, erode.add(0.28), tear));
  // shading of a soft sphere: lit side toward the key, forward-scatter rim when backlit
  const nz = float(1).sub(r.mul(r).min(1)).sqrt();
  const sn = vec3(p.x.mul(2), p.y.mul(2), nz);
  const lambert = sn.dot(smokeKeyDir).mul(0.5).add(0.5);
  const rim = float(1).sub(nz).pow(2).mul(smokeBacklit).mul(1.6);
  const shade = mix(float(0.45), float(1.0), lambert).mul(mix(float(0.75), float(1.0), n)).add(rim);
  m.colorNode = color(new Color('#c9ccd2')).mul(shade).mul(smokeLight).add(color(new Color('#ff9a3c')).mul(heat.mul(6)));
  const alpha = a.mul(body).mul(float(0.6).add(n.mul(0.6)));
  m.opacityNode = soft ? softParticles({ opacity: alpha, distance: 0.22, contrast: 1.5 }) : alpha;
  return m;
}

/** Thin horizontal anamorphic streak through the flash (screen-aligned). */
function streakMaterial(): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: AdditiveBlending });
  const a = attribute('palpha', 'float');
  const p = uv().sub(0.5).mul(2);
  const along = float(1).sub(abs(p.x)).clamp(0, 1);
  const across = float(1).sub(abs(p.y)).clamp(0, 1);
  const prof = along.pow(3).mul(across.pow(2.5));
  m.colorNode = mix(color(new Color('#ff8a3a')), color(new Color('#fff1d8')), along.pow(8)).mul(10);
  m.opacityNode = a.mul(prof);
  return m;
}

function sparkMaterial(): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: AdditiveBlending });
  const a = attribute('palpha', 'float');
  const heat = attribute('pheat', 'float');
  const across = abs(uv().y.mul(2).sub(1));
  const prof = pow(float(1).sub(across), 2.2).mul(smoothstep(0.0, 0.35, uv().x));
  const hot = mix(color(new Color('#ff3c08')), color(new Color('#ffe7a8')), heat);
  m.colorNode = hot.mul(mix(float(2.5), float(14), heat.mul(heat)));
  m.opacityNode = a.mul(prof);
  return m;
}

function flashMaterial(gun: boolean): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: AdditiveBlending });
  const a = attribute('palpha', 'float');
  const seed = attribute('pseed', 'float');
  const p = uv().sub(0.5).mul(2);
  const r = length(p);
  const ang = atan(p.y, p.x);
  const star = pow(abs(cos(ang.mul(3).add(seed))), 24).mul(smoothstep(1.0, 0.0, r)).mul(0.8);
  const star2 = pow(abs(cos(ang.mul(5).add(seed.mul(1.7)))), 40).mul(smoothstep(0.8, 0.0, r)).mul(0.5);
  const core = smoothstep(0.55, 0.0, r);
  const halo = smoothstep(1.0, 0.0, r).pow(3).mul(0.35);
  // gun: hot orange star; horn/beep strobe: cold white-blue LED glow with faint spikes
  const k = gun ? core.add(star).add(star2).add(halo) : core.add(star2.mul(0.5)).add(halo.mul(1.6));
  m.colorNode = mix(color(new Color(gun ? '#ff7a1c' : '#5f9dff')), color(new Color(gun ? '#fff4d6' : '#f4f8ff')), core).mul(gun ? 16 : 4);
  m.opacityNode = a.mul(k).clamp(0, 1);
  return m;
}

export interface FxOptions {
  signal: StartSignal;
  /** world wind (m/s) for smoke drift */
  wind: Vector3;
  /** soft particles need a depth texture copy; off on low tier */
  soft: boolean;
  /** broadcast times of extra strobe pulses (countdown beeps) */
  pulses?: number[];
}

const N_SMOKE = 64;
const N_SPARK = 56;
const N_FLAME = 6;

export class StartFx {
  readonly group = new Group();
  readonly light: PointLight;
  private readonly smoke: QuadBatch | null;
  private readonly sparks: QuadBatch | null;
  private readonly flash: QuadBatch | null;
  private readonly streakQuad: QuadBatch | null;
  /** muzzle world position / bore direction at the moment of the signal */
  readonly origin = new Vector3();
  readonly dir = new Vector3(0, 0, 1);
  private track: Vector3[] = [];
  private trackDt = 0.01;
  private readonly trackTmp = new Vector3();
  private readonly sm: SmokeState = { pos: new Vector3(), size: 0, alpha: 0, rot: 0 };
  private readonly sp: SparkState = { head: new Vector3(), vel: new Vector3(), heat: 0, alpha: 0 };
  private readonly v = [new Vector3(), new Vector3(), new Vector3(), new Vector3()];
  private readonly right = new Vector3();
  private readonly up = new Vector3();
  private readonly fwd = new Vector3();
  /** current strobe level 0..1 (props read it for their LED) */
  strobe = 0;

  constructor(private readonly opts: FxOptions) {
    this.group.name = 'starter:fx';
    const gun = opts.signal === 'gun';
    this.light = new PointLight(gun ? 0xffb066 : 0xdfe8ff, 0, gun ? 9 : 3, 2);
    this.light.castShadow = false;
    this.group.add(this.light);
    this.smoke = gun ? new QuadBatch(N_SMOKE, smokeMaterial(opts.soft), 'starter:smoke') : null;
    this.sparks = gun ? new QuadBatch(N_SPARK, sparkMaterial(), 'starter:sparks') : null;
    this.flash = gun || opts.signal !== 'flag' ? new QuadBatch(1 + N_FLAME, flashMaterial(gun), 'starter:flash') : null;
    this.streakQuad = gun ? new QuadBatch(1, streakMaterial(), 'starter:streak') : null;
    for (const b of [this.smoke, this.sparks, this.flash, this.streakQuad]) if (b) this.group.add(b.mesh);
  }

  /** Records where the signal comes from (muzzle / strobe world pose at T = 0). */
  /** Muzzle positions sampled every `dt` s from T = 0, so smoke leaves where the barrel was. */
  setTrack(points: Vector3[], dt: number): void {
    this.track = points.map((p) => p.clone());
    this.trackDt = dt;
  }

  private originAt = (te: number): Vector3 => {
    const n = this.track.length;
    if (n === 0) return this.origin;
    const u = Math.max(0, te / this.trackDt);
    const k = Math.min(n - 1, Math.floor(u));
    const k2 = Math.min(n - 1, k + 1);
    return this.trackTmp.copy(this.track[k]).lerp(this.track[k2], Math.min(1, u - k));
  };

  setOrigin(origin: Vector3, dir: Vector3): void {
    this.origin.copy(origin);
    this.dir.copy(dir).normalize();
    this.light.position.copy(origin).addScaledVector(this.dir, 0.06);
  }

  update(T: number, camera: Camera, live?: { origin: Vector3; dir: Vector3 }, keyDir?: Vector3): void {
    camera.updateMatrixWorld();
    this.right.setFromMatrixColumn(camera.matrixWorld, 0);
    this.up.setFromMatrixColumn(camera.matrixWorld, 1);
    this.fwd.setFromMatrixColumn(camera.matrixWorld, 2);
    if (keyDir) {
      // view-space key direction for the smoke's shading; backlit when looking into it
      smokeKeyDir.value.copy(keyDir).transformDirection(camera.matrixWorldInverse);
      smokeBacklit.value = Math.max(0, -this.fwd.dot(keyDir));
    }
    if (this.opts.signal === 'gun') this.updateGun(T, live);
    else this.updateStrobe(T, live);
  }

  private billboard(b: QuadBatch, i: number, c: Vector3, size: number, rot: number, alpha: number, heat: number): void {
    const cs = Math.cos(rot) * size;
    const sn = Math.sin(rot) * size;
    const [a, bb, cc, d] = this.v;
    // corners (-1,-1) (1,-1) (1,1) (-1,1) rotated in the view plane
    const put = (o: Vector3, x: number, y: number) =>
      o.copy(c).addScaledVector(this.right, x * cs - y * sn).addScaledVector(this.up, x * sn + y * cs);
    put(a, -1, -1);
    put(bb, 1, -1);
    put(cc, 1, 1);
    put(d, -1, 1);
    b.setQuad(i, a, bb, cc, d, alpha, heat);
  }

  private streak(b: QuadBatch, i: number, head: Vector3, vel: Vector3, len: number, width: number, alpha: number, heat: number): void {
    const [a, bb, cc, d] = this.v;
    const sp = vel.length() || 1;
    const tail = a.copy(head).addScaledVector(vel, -len / sp);
    const side = bb.crossVectors(vel, this.fwd).normalize().multiplyScalar(width);
    // uv.x runs tail -> head, uv.y across
    const p0 = cc.copy(tail).sub(side);
    const p1 = d.copy(head).sub(side);
    const p2 = head.clone().add(side);
    const p3 = tail.clone().add(side);
    b.setQuad(i, p0, p1, p2, p3, alpha, heat);
  }

  private updateGun(T: number, live?: { origin: Vector3; dir: Vector3 }): void {
    const tau = T;
    const f = flashEnvelope(tau);
    this.light.intensity = 20 * f;
    smokeLight.value = 0.42 + 6 * f;
    // the flash rides the muzzle through the recoil; smoke and sparks keep their launch point
    const mo = live?.origin ?? this.origin;
    const md = live?.dir ?? this.dir;
    if (f > 1e-4) this.light.position.copy(mo).addScaledVector(md, 0.06);

    // flash sprite + forward flame tongues
    const fl = this.flash!;
    if (f > 1e-4) {
      const c = mo.clone().addScaledVector(md, 0.02);
      this.billboard(fl, 0, c, 0.035 + 0.03 * f, 0.4, Math.min(1, f * 1.4), 1);
      for (let k = 0; k < N_FLAME; k++) {
        const along = 0.035 + 0.035 * rand(k, 31);
        const off = new Vector3((rand(k, 32) - 0.5) * 0.4, (rand(k, 33) - 0.5) * 0.4, (rand(k, 34) - 0.5) * 0.4).multiplyScalar(0.25);
        const v = md.clone().add(off).normalize();
        const head = mo.clone().addScaledVector(v, along * (0.6 + 2.5 * Math.min(1, tau / 0.012)));
        this.streak(fl, 1 + k, head, v, along * 1.5, 0.011 * (0.5 + rand(k, 35)), f, 1);
      }
    } else {
      for (let k = 0; k <= N_FLAME; k++) fl.hide(k);
    }
    fl.commit();
    // anamorphic streak across the frame through the flash (2-3 frames)
    const st = this.streakQuad!;
    if (f > 0.02) {
      const c = mo.clone().addScaledVector(md, 0.02);
      const half = 0.55 * Math.min(1, f * 1.3);
      const [a, b, cc, d] = this.v;
      a.copy(c).addScaledVector(this.right, -half).addScaledVector(this.up, -0.007);
      b.copy(c).addScaledVector(this.right, half).addScaledVector(this.up, -0.007);
      cc.copy(c).addScaledVector(this.right, half).addScaledVector(this.up, 0.007);
      d.copy(c).addScaledVector(this.right, -half).addScaledVector(this.up, 0.007);
      st.setQuad(0, a, b, cc, d, Math.min(1, f * 1.2), 1);
    } else st.hide(0);
    st.commit();
    // sparks
    const sk = this.sparks!;
    for (let i = 0; i < N_SPARK; i++) {
      const s = sparkParticle(i, tau, this.origin, this.dir, this.sp);
      if (s.alpha <= 0.002) sk.hide(i);
      else this.streak(sk, i, s.head, s.vel, Math.min(0.09, s.vel.length() * 0.012), 0.0032, s.alpha, s.heat);
    }
    sk.commit();
    // smoke
    const smk = this.smoke!;
    const heat = f;
    for (let i = 0; i < N_SMOKE; i++) {
      const s = smokeParticle(i, tau, this.originAt, this.dir, this.opts.wind, this.sm);
      if (s.alpha <= 0.002) smk.hide(i);
      else {
        this.billboard(smk, i, s.pos, s.size, s.rot, s.alpha, heat * Math.exp(-s.pos.distanceTo(this.origin) / 0.08));
        smk.setExtra(i, tau);
      }
    }
    smk.commit();
  }

  private updateStrobe(T: number, live?: { origin: Vector3; dir: Vector3 }): void {
    const times = [...(this.opts.pulses ?? []), 0];
    let s = 0;
    for (const t0 of times) s = Math.max(s, strobeEnvelope(T - t0) * (t0 === 0 ? 1 : 0.55));
    this.strobe = s;
    const o = live?.origin ?? this.origin;
    // the LED sits a hand's width off the unit: it lights the face and lapels without
    // blowing them out at point-blank range
    this.light.position.copy(o).addScaledVector(live?.dir ?? this.dir, 0.22);
    this.light.intensity = 0.32 * s;

    const fl = this.flash;
    if (fl) {
      if (s > 1e-4) this.billboard(fl, 0, o, 0.05 + 0.03 * s, 0.2, s, 1);
      else fl.hide(0);
      for (let k = 1; k <= N_FLAME; k++) fl.hide(k);
      fl.commit();
    }
  }

  dispose(): void {
    for (const b of [this.smoke, this.sparks, this.flash, this.streakQuad]) b?.dispose();
    this.light.dispose();
    this.group.removeFromParent();
  }
}
