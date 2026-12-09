// Geometry helpers for fitting garments to the G1: collect the robot's mesh vertices in a
// body frame, take convex-hull slices (cloth spans concavities), sample them as polar rings,
// and loft rings into indexed BufferGeometry with metric and normalized uvs.
import { BufferAttribute, BufferGeometry, Matrix4, Quaternion, Vector3 } from 'three/webgpu';
import type { OlyrGeom } from '../core/types';

export type P2 = [number, number];

/** Point cloud (x, y, z triplets) in some body frame. */
export class Cloud {
  readonly pts: number[] = [];

  addGeometry(geo: BufferGeometry, m: Matrix4, step = 1): void {
    const pos = geo.getAttribute('position');
    const v = new Vector3();
    for (let i = 0; i < pos.count; i += step) {
      v.fromBufferAttribute(pos, i).applyMatrix4(m);
      this.pts.push(v.x, v.y, v.z);
    }
  }

  /** Corners of a primitive geom's box (fallback when the robot asset is missing). */
  addBox(half: [number, number, number], m: Matrix4): void {
    const v = new Vector3();
    for (let i = 0; i < 8; i++) {
      v.set(i & 1 ? half[0] : -half[0], i & 2 ? half[1] : -half[1], i & 4 ? half[2] : -half[2]).applyMatrix4(m);
      this.pts.push(v.x, v.y, v.z);
    }
  }

  get size(): number {
    return this.pts.length / 3;
  }

  /** 2D points (a, b) of the slab |c - c0| <= half, where (a, b, c) picks axes 0..2. */
  slab(axisA: number, axisB: number, axisC: number, c0: number, half: number): P2[] {
    const out: P2[] = [];
    const p = this.pts;
    for (let i = 0; i < p.length; i += 3) {
      if (Math.abs(p[i + axisC] - c0) <= half) out.push([p[i + axisA], p[i + axisB]]);
    }
    return out;
  }
}

/** Matrix of a MuJoCo geom placement (pos, quat w-first). */
export function geomMatrix(g: Pick<OlyrGeom, 'pos' | 'quat'>): Matrix4 {
  return new Matrix4().compose(
    new Vector3(g.pos[0], g.pos[1], g.pos[2]),
    new Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]),
    new Vector3(1, 1, 1),
  );
}

/** Andrew's monotone chain convex hull (counter-clockwise). */
export function hull2d(points: P2[]): P2[] {
  if (points.length < 3) return points.slice();
  const pts = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o: P2, a: P2, b: P2) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: P2[] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: P2[] = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

/** Distance from c along angle th to the hull boundary (max over edges; 0 if none). */
export function rayHull(hull: P2[], c: P2, th: number): number {
  const dx = Math.cos(th);
  const dy = Math.sin(th);
  let best = 0;
  const n = hull.length;
  for (let i = 0; i < n; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % n];
    const ex = b[0] - a[0];
    const ey = b[1] - a[1];
    const den = dx * ey - dy * ex;
    if (Math.abs(den) < 1e-12) continue;
    const ax = a[0] - c[0];
    const ay = a[1] - c[1];
    const t = (ax * ey - ay * ex) / den;
    const s = (ax * dy - ay * dx) / den;
    if (t > 0 && s >= -1e-9 && s <= 1 + 1e-9) best = Math.max(best, t);
  }
  if (best > 0) return best;
  // centre outside the hull: fall back to the farthest projection
  for (const p of hull) best = Math.max(best, (p[0] - c[0]) * dx + (p[1] - c[1]) * dy);
  return Math.max(best, 0);
}

/** Polar radius samples r[j] at angles th_j = 2 pi j / m of a hull around c. */
export function polarRing(hull: P2[], c: P2, m: number, clearance: number): number[] {
  return Array.from({ length: m }, (_, j) => (hull.length >= 3 ? rayHull(hull, c, (2 * Math.PI * j) / m) : 0) + clearance);
}

/** Circular box smoothing of ring samples. */
export function smoothRing(r: number[], passes = 2): number[] {
  let a = r.slice();
  const m = a.length;
  for (let p = 0; p < passes; p++) {
    const b = a.slice();
    for (let j = 0; j < m; j++) b[j] = 0.25 * a[(j + m - 1) % m] + 0.5 * a[j] + 0.25 * a[(j + 1) % m];
    a = b;
  }
  return a;
}

/** Ring point (x, y) at angle th by linear interpolation of polar samples. */
export function ringAt(r: number[], c: P2, th: number): P2 {
  const m = r.length;
  const f = (((th / (2 * Math.PI)) * m) % m + m) % m;
  const j = Math.floor(f);
  const u = f - j;
  const rr = r[j] * (1 - u) + r[(j + 1) % m] * u;
  return [c[0] + rr * Math.cos(th), c[1] + rr * Math.sin(th)];
}

export interface LoftOptions {
  /** rows of points (each row the same length) */
  rows: Vector3[][];
  /** close each row into a loop */
  closed?: boolean;
  /** flip triangle winding */
  flip?: boolean;
}

/**
 * Lofts rows of points into a grid mesh. uv = metric (arc length along the row, distance
 * along the columns) for fabric scale; uv1 = normalized (0..1, 0..1) for seams/panels.
 */
export function loft({ rows, closed = false, flip = false }: LoftOptions): BufferGeometry {
  const nr = rows.length;
  const nc = rows[0].length + (closed ? 1 : 0);
  const pos = new Float32Array(nr * nc * 3);
  const uvm = new Float32Array(nr * nc * 2);
  const uvn = new Float32Array(nr * nc * 2);
  const colLen = new Float64Array(nc);
  const at = (r: number, c: number) => rows[r][c % rows[r].length];
  for (let r = 0; r < nr; r++) {
    let s = 0;
    const lens: number[] = [0];
    for (let c = 1; c < nc; c++) {
      s += at(r, c).distanceTo(at(r, c - 1));
      lens.push(s);
    }
    for (let c = 0; c < nc; c++) {
      const p = at(r, c);
      const i = r * nc + c;
      pos[i * 3] = p.x;
      pos[i * 3 + 1] = p.y;
      pos[i * 3 + 2] = p.z;
      if (r > 0) colLen[c] += p.distanceTo(at(r - 1, c));
      uvm[i * 2] = lens[c] - s / 2;
      uvm[i * 2 + 1] = colLen[c];
      uvn[i * 2] = s > 0 ? lens[c] / s : 0;
      uvn[i * 2 + 1] = nr > 1 ? r / (nr - 1) : 0;
    }
  }
  const idx: number[] = [];
  for (let r = 0; r < nr - 1; r++) {
    for (let c = 0; c < nc - 1; c++) {
      const a = r * nc + c;
      const b = a + 1;
      const d = a + nc;
      const e = d + 1;
      if (flip) idx.push(a, d, b, b, d, e);
      else idx.push(a, b, d, b, e, d);
    }
  }
  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(pos, 3));
  geo.setAttribute('uv', new BufferAttribute(uvm, 2));
  geo.setAttribute('uv1', new BufferAttribute(uvn, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

/** Point on a row ring (polar samples r around c at height z), offset along the ring normal. */
export function ringPoint3(r: number[], c: P2, th: number, z: number, offset = 0): Vector3 {
  const p = ringAt(r, c, th);
  if (offset === 0) return new Vector3(p[0], p[1], z);
  const e = 1e-3;
  const a = ringAt(r, c, th - e);
  const b = ringAt(r, c, th + e);
  // outward normal of a counter-clockwise ring = tangent rotated by -90 degrees
  const tx = b[0] - a[0];
  const ty = b[1] - a[1];
  const l = Math.hypot(tx, ty) || 1;
  return new Vector3(p[0] + (ty / l) * offset, p[1] - (tx / l) * offset, z);
}

/** Angle on the front half of a ring where y equals `y` (bisection on th in [-pi/2, pi/2]). */
export function angleForY(r: number[], c: P2, y: number): number {
  let lo = -Math.PI / 2;
  let hi = Math.PI / 2;
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + hi);
    if (ringAt(r, c, mid)[1] < y) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** Arc-length resampling of a ring between angles a0 -> a1 (a1 > a0) into n points. */
export function resampleArc(r: number[], c: P2, a0: number, a1: number, n: number, fine = 256): number[] {
  const ths: number[] = [];
  const cum: number[] = [0];
  let prev = ringAt(r, c, a0);
  for (let i = 0; i <= fine; i++) {
    const th = a0 + ((a1 - a0) * i) / fine;
    ths.push(th);
    if (i > 0) {
      const p = ringAt(r, c, th);
      cum.push(cum[cum.length - 1] + Math.hypot(p[0] - prev[0], p[1] - prev[1]));
      prev = p;
    }
  }
  const total = cum[cum.length - 1];
  const out: number[] = [];
  let k = 0;
  for (let i = 0; i < n; i++) {
    const s = (total * i) / (n - 1);
    while (k < cum.length - 2 && cum[k + 1] < s) k++;
    const u = cum[k + 1] > cum[k] ? (s - cum[k]) / (cum[k + 1] - cum[k]) : 0;
    out.push(ths[k] + (ths[k + 1] - ths[k]) * u);
  }
  return out;
}
