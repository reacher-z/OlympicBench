// Camera-facing motion-trail ribbon for an implement, in team colour. The recorded path
// (one point per replay frame) is Catmull-Rom subdivided; a bright head fades with age
// into a faint persistent flight line that stays for the end-of-event comparison.
// Everything is a pure function of the replay time, so scrubbing and paused shots match.
import { BufferAttribute, BufferGeometry, Color, DynamicDrawUsage, Mesh, Vector3 } from 'three/webgpu';
import { type Flight, pathAt } from './flight';
import { uniform } from 'three/tsl';
import { pixelScale, trailMaterial } from './materials';

const SUB = 4; // subdivisions per recorded frame
/** low-pass half window (samples) over the drawn path: +-1.5 recorded frames */
const SMOOTH = 6;

function smooth01(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Symmetric low-pass over the first n points (xyz): a triangular window of half width `half`
 * that shrinks toward both ends, so the tail and the head (the implement) stay exact.
 */
export function smoothPath(src: Float32Array, dst: Float32Array, n: number, half: number): void {
  for (let i = 0; i < n; i++) {
    const h = Math.min(half, i, n - 1 - i);
    let x = 0;
    let y = 0;
    let z = 0;
    let wsum = 0;
    for (let k = -h; k <= h; k++) {
      const w = h + 1 - Math.abs(k);
      const j = (i + k) * 3;
      x += src[j] * w;
      y += src[j + 1] * w;
      z += src[j + 2] * w;
      wsum += w;
    }
    dst[i * 3] = x / wsum;
    dst[i * 3 + 1] = y / wsum;
    dst[i * 3 + 2] = z / wsum;
  }
}

export interface TrailStyle {
  color: string;
  width: number;
  /** time constant of the bright head (s) */
  tau: number;
  /** alpha of the persistent flight line after the head has passed */
  persist: number;
  /** tail length before release (spin trails), s */
  preTail: number;
}

export class Trail {
  readonly mesh: Mesh;
  private readonly geo: BufferGeometry;
  private readonly posAttr: BufferAttribute;
  private readonly colAttr: BufferAttribute;
  private readonly uvAttr: BufferAttribute;
  private readonly cap: number;
  private readonly rgb: [number, number, number];
  private readonly pts: Float32Array;
  private readonly smooth: Float32Array;
  private readonly acc: Float32Array;
  private readonly times: Float32Array;
  private readonly levelU = uniform(1);
  /** scales the persistent comparison line (dim on close rigs, full on the wide views) */
  persistK = 1;
  /**
   * seconds for the live line to cool after first contact; the close rigs use a short one so
   * a line seen down the sector does not hang in the push-in on the mark
   */
  coolTau = 0.55;
  private readonly tmp = [0, 0, 0];
  private readonly cam = new Vector3();

  constructor(
    private readonly flight: Flight,
    private readonly style: TrailStyle,
    private readonly laneY: number,
  ) {
    const frames = flight.nFrames;
    this.cap = frames * SUB + 4;
    this.pts = new Float32Array(this.cap * 3);
    this.smooth = new Float32Array(this.cap * 3);
    this.acc = new Float32Array(this.cap);
    this.times = new Float32Array(this.cap);
    this.geo = new BufferGeometry();
    this.posAttr = new BufferAttribute(new Float32Array(this.cap * 2 * 3), 3).setUsage(DynamicDrawUsage);
    this.colAttr = new BufferAttribute(new Float32Array(this.cap * 2 * 4), 4).setUsage(DynamicDrawUsage);
    this.uvAttr = new BufferAttribute(new Float32Array(this.cap * 2 * 2), 2).setUsage(DynamicDrawUsage);
    this.geo.setAttribute('position', this.posAttr);
    this.geo.setAttribute('color', this.colAttr);
    this.geo.setAttribute('uv', this.uvAttr);
    const idx = new Uint32Array((this.cap - 1) * 6);
    for (let i = 0; i < this.cap - 1; i++) {
      const a = i * 2;
      idx.set([a, a + 1, a + 2, a + 1, a + 3, a + 2], i * 6);
    }
    this.geo.setIndex(new BufferAttribute(idx, 1));
    this.geo.setDrawRange(0, 0);
    const c = new Color(style.color);
    this.rgb = [c.r, c.g, c.b];
    this.mesh = new Mesh(this.geo, trailMaterial(this.levelU));
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 5;
    this.mesh.name = 'throws:trail';
    this.mesh.visible = false;
  }

  /** Catmull-Rom point between recorded frames k and k+1 at fraction s. */
  private curve(k: number, s: number, out: number[]): void {
    const f = this.flight;
    const n = f.nFrames;
    const P = f.path;
    const i0 = Math.max(0, k - 1);
    const i1 = k;
    const i2 = Math.min(n - 1, k + 1);
    const i3 = Math.min(n - 1, k + 2);
    const s2 = s * s;
    const s3 = s2 * s;
    for (let c = 0; c < 3; c++) {
      const p0 = P[i0 * 3 + c];
      const p1 = P[i1 * 3 + c];
      const p2 = P[i2 * 3 + c];
      const p3 = P[i3 * 3 + c];
      out[c] = 0.5 * (2 * p1 + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s3);
    }
  }

  /** Rebuilds the ribbon for replay time t, facing the camera at world `camPos`. */
  update(t: number, camPos: Vector3): void {
    const f = this.flight;
    const st = this.style;
    if (f.trailStart === null || t <= f.trailStart + 1e-6) {
      this.hide();
      return;
    }
    const tRel = f.release ? f.release.t : Infinity;
    // a throw that never flew (dropped, carried down by a fall) keeps only the spin tail
    const stop = f.arc ? f.trailEnd : Math.min(f.trailEnd, tRel);
    const tEnd = Math.min(t, stop);
    // before release only a short spin tail is drawn; afterwards the whole flight
    const from = Math.max(f.trailStart, Math.min(tEnd - st.preTail, tRel));
    if (tEnd <= from + 1e-4) {
      this.hide();
      return;
    }
    let n = 0;
    const kFrom = Math.max(0, Math.floor((from - f.t0) / f.dt));
    const kTo = Math.min(f.nFrames - 1, Math.floor((tEnd - f.t0) / f.dt));
    for (let k = kFrom; k <= kTo && n < this.cap - 2; k++) {
      for (let s = 0; s < SUB && n < this.cap - 2; s++) {
        const tt = f.t0 + (k + s / SUB) * f.dt;
        if (tt < from || tt >= tEnd) continue;
        this.curve(k, s / SUB, this.tmp);
        this.pts.set(this.tmp, n * 3);
        this.times[n] = tt;
        n++;
      }
    }
    pathAt(f, tEnd, this.tmp);
    this.pts.set(this.tmp, n * 3);
    this.times[n] = tEnd;
    n++;
    if (n < 2) {
      this.hide();
      return;
    }
    smoothPath(this.pts, this.smooth, n, SMOOTH);
    this.mesh.visible = true;
    this.cam.copy(camPos);
    this.cam.y -= this.laneY;
    const pos = this.posAttr.array as Float32Array;
    const col = this.colAttr.array as Float32Array;
    const uv = this.uvAttr.array as Float32Array;
    const P = this.smooth;
    // arc length from the tail, for the taper and the fade-in at the release point
    const acc = this.acc;
    acc[0] = 0;
    for (let i = 1; i < n; i++) acc[i] = acc[i - 1] + Math.hypot(P[i * 3] - P[i * 3 - 3], P[i * 3 + 1] - P[i * 3 - 2], P[i * 3 + 2] - P[i * 3 - 1]);
    const total = Math.max(1e-4, acc[n - 1]);
    // once the implement is down the whole line cools to the faint comparison stroke
    const landed = t >= stop - 1e-6 && f.arc;
    const cool = landed ? Math.exp(-(t - stop) / Math.max(0.05, this.coolTau)) : 1;
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - 1);
      const b = Math.min(n - 1, i + 1);
      let tx = P[b * 3] - P[a * 3];
      let ty = P[b * 3 + 1] - P[a * 3 + 1];
      let tz = P[b * 3 + 2] - P[a * 3 + 2];
      const tl = Math.hypot(tx, ty, tz) || 1;
      tx /= tl;
      ty /= tl;
      tz /= tl;
      const px = P[i * 3];
      const py = P[i * 3 + 1];
      const pz = P[i * 3 + 2];
      let vx = this.cam.x - px;
      let vy = this.cam.y - py;
      let vz = this.cam.z - pz;
      const vl = Math.hypot(vx, vy, vz) || 1;
      vx /= vl;
      vy /= vl;
      vz /= vl;
      // side = tangent x view
      let sx = ty * vz - tz * vy;
      let sy = tz * vx - tx * vz;
      let sz = tx * vy - ty * vx;
      const sl = Math.hypot(sx, sy, sz) || 1;
      const post = this.times[i] >= tRel - 1e-6;
      // u: 0 at the tail .. 1 at the head
      const u = acc[i] / total;
      const age = Math.max(0, t - this.times[i]);
      const head = Math.exp(-age / st.tau);
      let alpha: number;
      let taper: number;
      if (post) {
        // energy falls off toward the tail: 1.0 at the head, 0.25 at the tail, and the
        // line grows out of the hand over its first 0.6 m instead of popping in as a stick
        const live = 0.25 + 0.75 * Math.pow(u, 1.4);
        alpha = Math.max(st.persist * this.persistK, live * cool) * Math.max(head * cool, 0.55 + 0.45 * u);
        alpha *= smooth01(0, 0.6, acc[i]) * (0.35 + 0.65 * smooth01(0, 0.9, total));
        taper = 0.35 + 0.65 * u;
      } else {
        // spin tail: fades toward its oldest end
        alpha = head * Math.min(1, (this.times[i] - from) / Math.max(1e-3, st.preTail * 0.6));
        taper = 0.35 + 0.65 * u;
      }
      // at least ~1.5 px at the tail and ~4 px at the head so far flights still read
      const pxW = vl * pixelScale.value;
      const hot = landed ? cool : 1;
      const w = Math.max(st.width * taper * (0.6 + 0.4 * hot), pxW * (1.4 + 2.8 * taper * (0.5 + 0.5 * hot)));
      sx = (sx / sl) * w * 0.5;
      sy = (sy / sl) * w * 0.5;
      sz = (sz / sl) * w * 0.5;
      const o = i * 6;
      pos[o] = px + sx;
      pos[o + 1] = py + sy + this.laneY;
      pos[o + 2] = pz + sz;
      pos[o + 3] = px - sx;
      pos[o + 4] = py - sy + this.laneY;
      pos[o + 5] = pz - sz;
      const c = i * 8;
      col[c] = col[c + 4] = this.rgb[0];
      col[c + 1] = col[c + 5] = this.rgb[1];
      col[c + 2] = col[c + 6] = this.rgb[2];
      col[c + 3] = col[c + 7] = Math.min(1, alpha);
      const uu = i * 4;
      uv[uu] = acc[i];
      uv[uu + 1] = 1;
      uv[uu + 2] = acc[i];
      uv[uu + 3] = 0;
    }
    this.posAttr.needsUpdate = true;
    this.colAttr.needsUpdate = true;
    this.uvAttr.needsUpdate = true;
    this.geo.setDrawRange(0, (n - 1) * 6);
  }

  /** emphasis of this lane's trail (featured 1, others ~0.4) */
  set level(v: number) {
    this.levelU.value = v;
  }

  private hide(): void {
    this.geo.setDrawRange(0, 0);
    this.mesh.visible = false;
  }

  dispose(): void {
    this.geo.dispose();
    (this.mesh.material as { dispose(): void }).dispose();
    this.mesh.removeFromParent();
  }
}
