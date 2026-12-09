// Landing FX for every entrant: a torn-turf divot decal at the landing mark, soil clods
// and grass clippings thrown up ballistically (they settle and stay), and soft dust puffs
// that rise and fade. All motion is a closed-form function of the time since landing,
// so scrubbing, slow motion and paused screenshots are exact and repeatable.
import {
  BufferGeometry,
  Color,
  DodecahedronGeometry,
  DynamicDrawUsage,
  Euler,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  Vector3,
} from 'three/webgpu';
import { instancedBufferAttribute } from 'three/tsl';
import type { Flight } from './flight';
import { divotMaterial, dustMaterial } from './materials';

const G = 9.81;
const DUST = 9;

function rng(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Chunk {
  p0: Vector3;
  v: Vector3;
  size: number;
  spin: Vector3;
  grass: boolean;
  /** time until it hits the ground */
  tLand: number;
  /** turf lip piece: a flattened sod clod pushed up around the divot rim */
  lip?: { yaw: number; grow: number };
}

interface Puff {
  p0: Vector3;
  drift: Vector3;
  size: number;
  delay: number;
  life: number;
  peak: number;
}

export interface ImpactSite {
  flight: Flight;
  laneY: number;
  divot: Mesh;
  chunks: Chunk[];
  puffs: Puff[];
  chunkBase: number;
  puffBase: number;
  /** divot footprint (m): along, across */
  size: [number, number];
}

export interface ImpactStyle {
  divot: [number, number];
  debris: number;
  /** soft-particle depth fade for the dust (WebGPU backend) */
  soft?: boolean;
}

const tmpM = new Matrix4();
const tmpQ = new Quaternion();
const tmpE = new Euler();
const tmpP = new Vector3();
const tmpS = new Vector3();
const ZERO = new Matrix4().makeScale(0, 0, 0);

export class ImpactFX {
  readonly group = new Group();
  private readonly sites: ImpactSite[] = [];
  private readonly clods: InstancedMesh;
  private readonly dust: InstancedMesh;
  private readonly fade: InstancedBufferAttribute;
  private readonly age: InstancedBufferAttribute;
  private readonly divotMat = divotMaterial();
  private readonly divotGeo = new PlaneGeometry(1, 1);

  private readonly soft: boolean;

  constructor(flights: { flight: Flight; laneY: number }[], style: ImpactStyle) {
    this.group.name = 'throws:impacts';
    this.soft = style.soft === true;
    let chunkCount = 0;
    let puffCount = 0;
    flights.forEach(({ flight, laneY }, i) => {
      const L = flight.landing;
      // an implement dropped in the circle (no flight) leaves no divot on the concrete
      if (!L?.pos || !flight.arc) return;
      const r = rng(0x9e3779b9 ^ (i * 7919 + Math.round(L.t * 1000)));
      const hx = Math.cos(flight.heading);
      const hy = Math.sin(flight.heading);
      const k = Math.min(1.5, Math.max(0.45, flight.impactSpeed / 9));
      const chunks: Chunk[] = [];
      for (let c = 0; c < style.debris; c++) {
        const grass = c % 3 === 0;
        const fwd = (0.3 + r() * 1.6) * k;
        const side = (r() - 0.5) * 1.6 * k;
        // most clods only hop (a few tens of cm); a few fly higher. Replays end ~0.5 s after
        // landing, so the end frame shows debris settling rather than hanging in the air.
        const ru = r();
        const up = (0.45 + ru * ru * 2.0) * k * (grass ? 0.8 : 1);
        const v = new Vector3(hx * fwd - hy * side, hy * fwd + hx * side, up);
        const p0 = new Vector3(L.pos[0] + (r() - 0.5) * 0.06, L.pos[1] + (r() - 0.5) * 0.06, 0.01);
        const size = grass ? 0.012 + r() * 0.01 : 0.006 + r() * 0.012;
        const spin = new Vector3((r() - 0.5) * 30, (r() - 0.5) * 30, (r() - 0.5) * 30);
        const tLand = (v.z + Math.sqrt(v.z * v.z + 2 * G * Math.max(0, p0.z - size))) / G;
        chunks.push({ p0, v, size, spin, grass, tLand });
      }
      // raised turf lip: sod clods heaved up around the rim of the divot, more on the far side
      const along = style.divot[0];
      const across = style.divot[1];
      const lipCount = 16;
      for (let c = 0; c < lipCount; c++) {
        const a = (c / lipCount) * Math.PI * 2 + (r() - 0.5) * 0.3;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        const far = ca > 0 ? 1 : 0.7;
        const lx = ca * along * 0.46 * far + along * 0.18;
        const ly = sa * across * 0.5;
        const size = (0.022 + r() * 0.018) * (0.8 + 0.4 * Math.max(0, ca)) * Math.min(1.4, Math.max(0.7, along / 0.4));
        const p0 = new Vector3(L.pos[0] + hx * lx - hy * ly, L.pos[1] + hy * lx + hx * ly, 0.0);
        chunks.push({
          p0,
          v: new Vector3(),
          size,
          spin: new Vector3((r() - 0.5) * 0.6, (r() - 0.5) * 0.6, r() * Math.PI),
          grass: r() < 0.7,
          tLand: 0,
          lip: { yaw: flight.heading + a, grow: 0.04 + r() * 0.05 },
        });
      }
      const puffs: Puff[] = [];
      for (let d = 0; d < DUST; d++) {
        const ang = flight.heading + (r() - 0.5) * 2.2;
        const dist = 0.05 + r() * 0.25;
        puffs.push({
          p0: new Vector3(L.pos[0] + Math.cos(ang) * dist * 0.5, L.pos[1] + Math.sin(ang) * dist * 0.5, 0.05 + r() * 0.08),
          drift: new Vector3(Math.cos(ang) * (0.15 + r() * 0.45) * k, Math.sin(ang) * (0.15 + r() * 0.45) * k, 0.12 + r() * 0.35),
          size: (0.22 + r() * 0.35) * (0.7 + 0.3 * k),
          delay: r() * 0.12,
          life: 1.4 + r() * 1.3,
          peak: 0.18 + r() * 0.2,
        });
      }
      const divot = new Mesh(this.divotGeo, this.divotMat);
      divot.position.set(L.pos[0] + hx * style.divot[0] * 0.18, L.pos[1] + hy * style.divot[0] * 0.18 + laneY, 0.0048);
      divot.rotation.z = flight.heading;
      divot.scale.set(style.divot[0], style.divot[1], 1);
      divot.receiveShadow = true;
      divot.visible = false;
      divot.renderOrder = 2;
      divot.name = 'throws:divot';
      this.group.add(divot);
      this.sites.push({ flight, laneY, divot, chunks, puffs, chunkBase: chunkCount, puffBase: puffCount, size: style.divot });
      chunkCount += chunks.length;
      puffCount += puffs.length;
    });

    const clodGeo: BufferGeometry = new DodecahedronGeometry(1, 0);
    const clodMat = new MeshStandardNodeMaterial({ roughness: 0.95 });
    this.clods = new InstancedMesh(clodGeo, clodMat, Math.max(1, chunkCount));
    this.clods.instanceMatrix.setUsage(DynamicDrawUsage);
    this.clods.castShadow = true;
    this.clods.receiveShadow = true;
    this.clods.frustumCulled = false;
    this.clods.name = 'throws:debris';
    const soil = new Color('#5a4330');
    const turf = new Color('#3a5a28');
    for (const s of this.sites) s.chunks.forEach((c, j) => this.clods.setColorAt(s.chunkBase + j, c.grass ? turf : soil));
    for (let i = 0; i < Math.max(1, chunkCount); i++) this.clods.setMatrixAt(i, ZERO);
    if (this.clods.instanceColor) this.clods.instanceColor.needsUpdate = true;
    this.group.add(this.clods);

    const n = Math.max(1, puffCount);
    this.fade = new InstancedBufferAttribute(new Float32Array(n), 1).setUsage(DynamicDrawUsage) as InstancedBufferAttribute;
    this.age = new InstancedBufferAttribute(new Float32Array(n), 1).setUsage(DynamicDrawUsage) as InstancedBufferAttribute;
    const dustGeo = new PlaneGeometry(1, 1);
    const fadeNode = instancedBufferAttribute<'float'>(this.fade, 'float');
    const ageNode = instancedBufferAttribute<'float'>(this.age, 'float');
    this.dust = new InstancedMesh(dustGeo, dustMaterial(fadeNode, ageNode, style.soft === true), n);
    this.dust.receiveShadow = true;
    this.dust.instanceMatrix.setUsage(DynamicDrawUsage);
    this.dust.frustumCulled = false;
    this.dust.renderOrder = 6;
    this.dust.name = 'throws:dust';
    for (let i = 0; i < n; i++) this.dust.setMatrixAt(i, ZERO);
    this.group.add(this.dust);
  }

  /** `timeOf(flight)` gives that entrant's current replay time; `camQuat` orients the dust billboards. */
  update(timeOf: (f: Flight) => number, camQuat: Quaternion): void {
    for (const s of this.sites) {
      const L = s.flight.landing!;
      const tau = timeOf(s.flight) - L.t;
      const on = tau >= 0;
      s.divot.visible = on;
      if (on) {
        const grow = Math.min(1, 0.35 + tau / 0.1);
        s.divot.scale.set(s.size[0] * grow, s.size[1] * grow, 1);
      }
      s.chunks.forEach((c, j) => {
        if (!on) {
          this.clods.setMatrixAt(s.chunkBase + j, ZERO);
          return;
        }
        if (c.lip) {
          // heaves up over the first ~60 ms after impact, then stays
          const g = Math.min(1, tau / c.lip.grow);
          const e = 1 - (1 - g) * (1 - g);
          tmpP.set(c.p0.x, c.p0.y + s.laneY, c.size * 0.25 * e);
          tmpE.set(c.spin.x, c.spin.y, c.lip.yaw + c.spin.z * 0.1);
          tmpQ.setFromEuler(tmpE);
          tmpS.set(c.size * 1.25 * e + 1e-4, c.size * 0.8 * e + 1e-4, c.size * 0.45 * e + 1e-4);
          tmpM.compose(tmpP, tmpQ, tmpS);
          this.clods.setMatrixAt(s.chunkBase + j, tmpM);
          return;
        }
        const tt = Math.min(tau, c.tLand);
        tmpP.set(c.p0.x + c.v.x * tt, c.p0.y + c.v.y * tt + s.laneY, Math.max(c.size * 0.6, c.p0.z + c.v.z * tt - 0.5 * G * tt * tt));
        tmpE.set(c.spin.x * tt, c.spin.y * tt, c.spin.z * tt);
        tmpQ.setFromEuler(tmpE);
        if (c.grass) tmpS.set(c.size * 0.18, c.size * 1.4, c.size * 0.05);
        else tmpS.set(c.size, c.size * 0.8, c.size * 0.7);
        tmpM.compose(tmpP, tmpQ, tmpS);
        this.clods.setMatrixAt(s.chunkBase + j, tmpM);
      });
      s.puffs.forEach((p, j) => {
        const i = s.puffBase + j;
        const a = tau - p.delay;
        if (!on || a < 0 || a > p.life) {
          this.dust.setMatrixAt(i, ZERO);
          this.fade.setX(i, 0);
          return;
        }
        const u = a / p.life;
        const ease = 1 - Math.exp(-3 * u);
        const sz = p.size * (0.35 + 1.3 * Math.sqrt(u));
        // keep most of the billboard above the turf (the soft fade handles the rest)
        tmpP.set(p.p0.x + p.drift.x * ease, p.p0.y + p.drift.y * ease + s.laneY, Math.max(p.p0.z + p.drift.z * ease, sz * (this.soft ? 0.28 : 0.45)));
        this.age.setX(i, u);
        tmpS.set(sz, sz, sz);
        tmpM.compose(tmpP, camQuat, tmpS);
        this.dust.setMatrixAt(i, tmpM);
        this.fade.setX(i, p.peak * Math.min(1, a / 0.06) * (1 - u) * (1 - u));
      });
    }
    this.clods.instanceMatrix.needsUpdate = true;
    this.dust.instanceMatrix.needsUpdate = true;
    this.fade.needsUpdate = true;
    this.age.needsUpdate = true;
  }

  dispose(): void {
    this.clods.geometry.dispose();
    (this.clods.material as { dispose(): void }).dispose();
    this.dust.geometry.dispose();
    (this.dust.material as { dispose(): void }).dispose();
    this.divotGeo.dispose();
    this.divotMat.dispose();
    this.group.removeFromParent();
  }
}
