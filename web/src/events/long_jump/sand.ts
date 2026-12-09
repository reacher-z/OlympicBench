// Deformable sand pit: a CPU heightmap (RG half-float: height in meters, dampness) that
// replays imprint stamps up to broadcast time T, a finely tessellated surface displaced by
// it in the vertex stage, and a fine-sand material (grain normals, rake grooves, damp dark
// sand where it was dug up, quartz glints). Broadcast graphics (WR line + label, mark line,
// ring + label, distance ticks) are projected in the same shader so they follow the
// craters exactly.
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  DataTexture,
  DataUtils,
  HalfFloatType,
  LinearFilter,
  Mesh,
  MeshPhysicalNodeMaterial,
  RGFormat,
  type Texture,
  ClampToEdgeWrapping,
} from 'three/webgpu';
import {
  abs,
  clamp,
  cos,
  exp,
  float,
  fract,
  fwidth,
  length,
  max,
  min,
  mix,
  mx_noise_float,
  positionGeometry,
  positionLocal,
  positionWorld,
  smoothstep,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import type { Stamp } from './contacts';
import { type N, groundDetail, groundNormal, recessDepth, worldToViewNormal } from './materials';

export interface PitRect {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

export interface SandOptions {
  /** heightmap texel size (m) */
  texel?: number;
  /** finest mesh spacing (m) used over the landing zone */
  meshStep?: number;
  /** x beyond which the mesh coarsens (no landings that far) */
  fineUntil?: number;
  /** WR line x (lane-local) and its label texture */
  wrX?: number;
  wrLabel?: Texture | null;
  /** distance origin for ticks (takeoff line) */
  originX?: number;
  seed?: number;
}

const TWO_PI = Math.PI * 2;

export class SandPit {
  readonly mesh: Mesh;
  readonly material: MeshPhysicalNodeMaterial;
  readonly tex: DataTexture;
  readonly nx: number;
  readonly ny: number;
  readonly rect: PitRect;
  private readonly texel: [number, number];
  private readonly base: Float32Array;
  private readonly height: Float32Array;
  private readonly wet: Float32Array;
  private readonly half: Uint16Array;
  private stamps: Stamp[] = [];
  private applied = 0;
  private lastT = Number.NEGATIVE_INFINITY;
  private dirty: [number, number, number, number] | null = null;
  /** mark graphic uniforms */
  readonly markX = uniform(-100);
  readonly markY = uniform(0);
  readonly markReveal = uniform(0);
  readonly markColor = uniform(new Color('#ffffff'));
  /** seconds since the mark was made (the touch ring fades to the bare mark line) */
  readonly markAge = uniform(0);
  readonly wrReveal = uniform(1);

  constructor(rect: PitRect, opts: SandOptions = {}) {
    this.rect = rect;
    const texel = opts.texel ?? 0.012;
    this.nx = Math.max(8, Math.round((rect.x1 - rect.x0) / texel));
    this.ny = Math.max(8, Math.round((rect.y1 - rect.y0) / texel));
    this.texel = [(rect.x1 - rect.x0) / this.nx, (rect.y1 - rect.y0) / this.ny];
    const n = this.nx * this.ny;
    this.base = new Float32Array(n);
    this.height = new Float32Array(n);
    this.wet = new Float32Array(n);
    this.half = new Uint16Array(n * 2);
    this.buildBase(opts.seed ?? 1);
    this.height.set(this.base);
    this.encode(0, 0, this.nx - 1, this.ny - 1);
    this.tex = new DataTexture(this.half, this.nx, this.ny, RGFormat, HalfFloatType);
    this.tex.magFilter = LinearFilter;
    this.tex.minFilter = LinearFilter;
    this.tex.wrapS = this.tex.wrapT = ClampToEdgeWrapping;
    this.tex.generateMipmaps = false;
    this.tex.needsUpdate = true;
    this.tex.name = 'jumps:sand-height';

    const geo = this.buildGeometry(opts.meshStep ?? 0.016, opts.fineUntil ?? rect.x0 + 3.6);
    this.material = this.buildMaterial(opts);
    this.mesh = new Mesh(geo, this.material);
    this.mesh.name = 'sand';
    this.mesh.receiveShadow = true;
    this.mesh.castShadow = false;
    this.mesh.frustumCulled = false;
  }

  /** Raked, settled sand: low undulation, slightly lower along the curbs. */
  private buildBase(seed: number): void {
    const { nx, ny, rect } = this;
    const rnd = (i: number, j: number) => {
      let h = Math.imul(i, 374761393) ^ Math.imul(j, 668265263) ^ Math.imul(seed, 1442695041);
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
    };
    const vn = (x: number, y: number) => {
      const xi = Math.floor(x);
      const yi = Math.floor(y);
      const fx = x - xi;
      const fy = y - yi;
      const sx = fx * fx * (3 - 2 * fx);
      const sy = fy * fy * (3 - 2 * fy);
      const a = rnd(xi, yi);
      const b = rnd(xi + 1, yi);
      const c = rnd(xi, yi + 1);
      const d = rnd(xi + 1, yi + 1);
      return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
    };
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const x = rect.x0 + (i + 0.5) * this.texel[0];
        const y = rect.y0 + (j + 0.5) * this.texel[1];
        const und = (vn(x * 1.4, y * 1.4) - 0.5) * 0.006 + (vn(x * 5, y * 5) - 0.5) * 0.003 + (vn(x * 11, y * 11) - 0.5) * 0.0035 + (vn(x * 26, y * 26) - 0.5) * 0.0012;
        const edge = Math.min(y - rect.y0, rect.y1 - y, rect.x1 - x);
        const sag = -0.007 * (1 - Math.min(1, edge / 0.14)) ** 2;
        this.base[j * nx + i] = -0.004 + und + sag;
      }
    }
  }

  /** Grid in lane-local coordinates: fine over the landing zone, coarser beyond. */
  private buildGeometry(step: number, fineUntil: number): BufferGeometry {
    const { rect } = this;
    const xs: number[] = [];
    let x = rect.x0;
    while (x < rect.x1 - 1e-6) {
      xs.push(x);
      x += x < fineUntil ? step : step * 3.5;
    }
    xs.push(rect.x1);
    const ys: number[] = [];
    const nyv = Math.max(2, Math.round((rect.y1 - rect.y0) / step));
    for (let j = 0; j <= nyv; j++) ys.push(rect.y0 + ((rect.y1 - rect.y0) * j) / nyv);
    const nxv = xs.length;
    const pos = new Float32Array(nxv * ys.length * 3);
    const uvs = new Float32Array(nxv * ys.length * 2);
    const nrm = new Float32Array(nxv * ys.length * 3);
    let k = 0;
    for (let j = 0; j < ys.length; j++) {
      for (let i = 0; i < nxv; i++, k++) {
        pos[k * 3] = xs[i];
        pos[k * 3 + 1] = ys[j];
        pos[k * 3 + 2] = 0;
        uvs[k * 2] = (xs[i] - rect.x0) / (rect.x1 - rect.x0);
        uvs[k * 2 + 1] = (ys[j] - rect.y0) / (rect.y1 - rect.y0);
        nrm[k * 3 + 2] = 1;
      }
    }
    const idx = new Uint32Array((nxv - 1) * (ys.length - 1) * 6);
    let t = 0;
    for (let j = 0; j < ys.length - 1; j++) {
      for (let i = 0; i < nxv - 1; i++) {
        const a = j * nxv + i;
        const b = a + 1;
        const c = a + nxv;
        const d = c + 1;
        idx[t++] = a;
        idx[t++] = b;
        idx[t++] = d;
        idx[t++] = a;
        idx[t++] = d;
        idx[t++] = c;
      }
    }
    const geo = new BufferGeometry();
    geo.setAttribute('position', new BufferAttribute(pos, 3));
    geo.setAttribute('uv', new BufferAttribute(uvs, 2));
    geo.setAttribute('normal', new BufferAttribute(nrm, 3));
    geo.setIndex(new BufferAttribute(idx, 1));
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  }

  private buildMaterial(opts: SandOptions): MeshPhysicalNodeMaterial {
    const m = new MeshPhysicalNodeMaterial();
    const tex = this.tex;
    const [tx, ty] = this.texel;
    const du = 1 / this.nx;
    const dv = 1 / this.ny;

    // vertex: displace by the heightmap
    const hv = texture(tex, uv()).level(float(0));
    m.positionNode = positionLocal.add(vec3(0, 0, 1).mul(hv.r));

    // fragment: macro normal from central differences, damp + cavity tint
    const st = uv();
    const hc = texture(tex, st);
    // Sobel gradient (3x3): smoother than a 4-tap difference over the texel stairs
    const tap = (a: number, b: number): N => texture(tex, st.add(vec2(a * du, b * dv))).r;
    const t00 = tap(-1, -1);
    const t10 = tap(0, -1);
    const t20 = tap(1, -1);
    const t01 = tap(-1, 0);
    const t21 = tap(1, 0);
    const t02 = tap(-1, 1);
    const t12 = tap(0, 1);
    const t22 = tap(1, 1);
    const gx = t20.add(t21.mul(2)).add(t22).sub(t00).sub(t01.mul(2)).sub(t02).div(8 * tx);
    const gy = t02.add(t12.mul(2)).add(t22).sub(t00).sub(t10.mul(2)).sub(t20).div(8 * ty);
    const slope = vec2(gx, gy).negate();
    const h = hc.r;
    const damp = clamp(hc.g, 0, 1);

    const det = groundDetail('sand', 0.32);
    const lx = positionGeometry.x;
    const ly = positionGeometry.y;

    // leveller grooves along the pit, faded where dug up and where they would alias
    const wob = mx_noise_float(vec3(positionWorld.xy.mul(vec2(0.8, 0.25)), 2.0));
    const phase = positionWorld.y.add(wob.mul(0.012)).mul(TWO_PI / 0.021);
    const aa = float(1).sub(smoothstep(0.8, 2.2, fwidth(phase)));
    const rakeAmp = float(0.00055).mul(float(1).sub(damp)).mul(aa).mul(mx_noise_float(vec3(positionWorld.xy.mul(3.0), 5.0)).mul(0.4).add(0.6));
    const rakeSlope = vec2(0, cos(phase).mul(TWO_PI / 0.021).mul(rakeAmp)).negate();

    const nWorld = groundNormal(det, mix(float(1.0), float(0.55), damp), slope.add(rakeSlope));
    m.normalNode = worldToViewNormal(nWorld);

    const dry = vec3(0.25, 0.172, 0.09);
    const wetC = vec3(0.2, 0.13, 0.068);
    const tone = mx_noise_float(vec3(positionWorld.xy.mul(2.3), 9.0)).mul(0.12).add(mx_noise_float(vec3(positionWorld.xy.mul(0.5), 4.0)).mul(0.09)).add(1);
    const alb = det.a.mul(1.22).mul(tone);
    const cavity = mix(float(0.72), float(1), smoothstep(-0.03, -0.003, h));
    const ridge = mix(float(1), float(1.08), smoothstep(0.002, 0.012, h));
    const glint = smoothstep(0.88, 0.95, det.a).mul(float(1).sub(damp));
    m.colorNode = mix(dry, wetC, damp.mul(0.62)).mul(alb).mul(cavity).mul(ridge);
    m.roughnessNode = mix(mix(float(0.94), float(0.78), damp), float(0.28), glint);
    // loose dry grains scatter, they do not shine: no creamy sheen toward the back lights
    m.specularIntensityNode = mix(mix(float(0.35), float(0.7), damp), float(1), glint);

    // projected broadcast graphics; line widths never drop below ~1 px so the lines
    // survive the high overhead comparison shot
    const px = fwidth(lx).max(fwidth(ly));
    const wrX = float(opts.wrX ?? -100);
    const dWR = abs(lx.sub(wrX));
    const wrW = max(float(0.0045), px.mul(0.75));
    const wrCore = float(1).sub(smoothstep(wrW, wrW.mul(2), dWR));
    const wrGlow = exp(dWR.div(max(float(0.04), px.mul(3))).negate()).mul(0.35);
    const wrPulse = this.wrReveal;
    let emissive: N = vec3(1.0, 0.62, 0.12).mul(wrCore.mul(2.2).add(wrGlow)).mul(wrPulse);
    if (opts.wrLabel) {
      // label lies on the sand just past the line, along the far edge (the near edge
      // carries the entrant's mark tab)
      const lw = 1.0;
      const lh = 0.25;
      const lu = lx.sub(wrX.add(0.04)).div(lw);
      const lv = ly.sub(this.rect.y1 - 0.07 - lh).div(lh);
      const inside = step(0, lu).mul(step(lu, 1)).mul(step(0, lv)).mul(step(lv, 1));
      const a = texture(opts.wrLabel, vec2(lu, lv)).a.mul(inside);
      emissive = emissive.add(vec3(1.0, 0.62, 0.12).mul(a.mul(1.6)).mul(wrPulse));
    }
    // distance ticks along both edges every 0.5 m, longer at full meters (measuring tape)
    const ox = float(opts.originX ?? 0);
    const half = lx.sub(ox).mul(2);
    const dTick = abs(fract(half.add(0.5)).sub(0.5)).mul(0.5);
    const isMeter = step(abs(fract(lx.sub(ox).add(0.5)).sub(0.5)), 0.01);
    const edgeDist = min(ly.sub(this.rect.y0), float(this.rect.y1).sub(ly));
    const tickLen = mix(float(0.06), float(0.13), isMeter);
    const tick = float(1).sub(smoothstep(0.003, 0.006, dTick)).mul(step(edgeDist, tickLen)).mul(step(this.rect.x0 + 0.05, lx));
    const meterLine = float(1).sub(smoothstep(0.002, 0.005, dTick)).mul(isMeter).mul(0.12);
    emissive = emissive.add(vec3(0.85, 0.9, 1.0).mul(tick.mul(0.55).add(meterLine)));

    // entrant mark: line across the pit swept out from the mark, ring at the touch point
    const reveal = this.markReveal;
    const dMark = abs(lx.sub(this.markX));
    const sweep = step(abs(ly.sub(this.markY)), reveal.mul(this.rect.y1 - this.rect.y0));
    const mW = max(float(0.0035), px.mul(0.75));
    const markLine = float(1).sub(smoothstep(mW, mW.mul(2), dMark)).mul(sweep);
    const markGlow = exp(dMark.div(max(float(0.03), px.mul(3))).negate()).mul(0.25).mul(sweep);
    const rr = length(vec2(lx.sub(this.markX), ly.sub(this.markY)));
    // touch ring: grows in with the mark, then fades away after 1.5 s to leave the 1 cm line
    const ringR = float(0.13).add(float(0.05).mul(float(1).sub(min(reveal.mul(2), 1))));
    const ringFade = float(1).sub(smoothstep(1.5, 2.2, this.markAge)).mul(step(0.001, reveal));
    const ring = float(1).sub(smoothstep(0.004, 0.008, abs(rr.sub(ringR)))).mul(ringFade).mul(0.6);
    const mc = this.markColor as N;
    emissive = emissive.add(mc.mul(markLine.mul(1.8).add(markGlow).add(ring.mul(2.0))));
    m.emissiveNode = emissive;
    // the raked surface and the craters sit below the venue turf level
    m.depthNode = recessDepth(0);
    m.name = 'jumps:sand';
    return m;
  }

  setStamps(stamps: Stamp[]): void {
    this.stamps = stamps;
    this.reset();
  }

  private reset(): void {
    this.height.set(this.base);
    this.wet.fill(0);
    this.applied = 0;
    this.lastT = Number.NEGATIVE_INFINITY;
    this.encode(0, 0, this.nx - 1, this.ny - 1);
    this.tex.needsUpdate = true;
  }

  /** Brings the sand to its state at broadcast time T (incremental forward, rebuild on rewind). */
  update(T: number): void {
    if (T < this.lastT - 1e-9) this.reset();
    this.lastT = T;
    const s = this.stamps;
    while (this.applied < s.length && s[this.applied].T <= T + 1e-9) this.apply(s[this.applied++]);
    if (this.dirty) {
      const [i0, j0, i1, j1] = this.dirty;
      this.encode(i0, j0, i1, j1);
      this.dirty = null;
      this.tex.needsUpdate = true;
    }
  }

  private apply(s: Stamp): void {
    const { nx, ny, rect } = this;
    const [tx, ty] = this.texel;
    // soft bowl: flat floor to 0.4 r, raised-cosine wall out to SKIRT r (sand runs back
    // into a footprint, so its walls never stand vertical), a ridge of pushed-up sand beyond
    const SKIRT = 1.8;
    const ext = s.r * (SKIRT + 1.6);
    const i0 = Math.max(0, Math.floor((s.x - ext - rect.x0) / tx));
    const i1 = Math.min(nx - 1, Math.ceil((s.x + ext - rect.x0) / tx));
    const j0 = Math.max(0, Math.floor((s.y - ext - rect.y0) / ty));
    const j1 = Math.min(ny - 1, Math.ceil((s.y + ext - rect.y0) / ty));
    if (i0 > i1 || j0 > j1) return;
    const H = this.height;
    const W = this.wet;
    const B = this.base;
    // only a stamp that changes the sand dirties the texture (a resting body re-stamps
    // the same imprint every few frames)
    let changed = false;
    for (let j = j0; j <= j1; j++) {
      const y = rect.y0 + (j + 0.5) * ty;
      for (let i = i0; i <= i1; i++) {
        const x = rect.x0 + (i + 0.5) * tx;
        // crumbly outline: the radius wobbles per texel (fixed per texel, so replays match)
        const d = (Math.hypot(x - s.x, y - s.y) / s.r) * (0.9 + 0.2 * this.grain(i, j));
        const k = j * nx + i;
        if (d < SKIRT) {
          const f = d < 0.4 ? 1 : 0.5 + 0.5 * Math.cos((Math.PI * (d - 0.4)) / (SKIRT - 0.4));
          const target = B[k] - s.depth * f;
          if (target < H[k] - 1e-5) {
            H[k] = target;
            changed = true;
          }
          // damp sand turned up from below: the floor and lower walls, not the skirt
          const w = f > 0.2 ? 0.25 + 0.6 * f : 0;
          if (w > W[k] + 1e-3) {
            W[k] = w;
            changed = true;
          }
        } else if (d < SKIRT + 1.6) {
          if (H[k] < B[k] - 0.0015) continue; // keep earlier imprints
          const g = Math.exp(-(((d - SKIRT - 0.45) / 0.55) ** 2));
          const target = B[k] + s.rim * g;
          if (target > H[k] + 1e-5) {
            H[k] = target;
            changed = true;
          }
          const w = 0.22 * g;
          if (w > W[k] + 1e-3) {
            W[k] = w;
            changed = true;
          }
        }
      }
    }
    if (!changed) return;
    const dr = this.dirty;
    this.dirty = dr ? [Math.min(dr[0], i0), Math.min(dr[1], j0), Math.max(dr[2], i1), Math.max(dr[3], j1)] : [i0, j0, i1, j1];
  }

  /** Fixed per-texel value in [0, 1). */
  private grain(i: number, j: number): number {
    let h = Math.imul(i, 73856093) ^ Math.imul(j, 19349663);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  private encode(i0: number, j0: number, i1: number, j1: number): void {
    const { nx } = this;
    for (let j = j0; j <= j1; j++) {
      for (let i = i0; i <= i1; i++) {
        const k = j * nx + i;
        this.half[k * 2] = DataUtils.toHalfFloat(this.height[k]);
        this.half[k * 2 + 1] = DataUtils.toHalfFloat(this.wet[k]);
      }
    }
  }

  /** Lane-local surface height at (x, y) at the current state (for particles, flags). */
  heightAt(x: number, y: number): number {
    const { rect, nx, ny } = this;
    const i = Math.min(nx - 1, Math.max(0, Math.floor((x - rect.x0) / this.texel[0])));
    const j = Math.min(ny - 1, Math.max(0, Math.floor((y - rect.y0) / this.texel[1])));
    return this.height[j * nx + i];
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.tex.dispose();
  }
}

