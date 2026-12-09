// Flat ribbon geometry builder: polylines on (or parallel to) the ground turned into
// strips with per-vertex rgba and uv (u = metres along, v = 0..1 across). Many lines
// merge into one geometry so a whole field of markings is a single draw call.
// Every vertex also carries `line` = (across.xy, half width, kind): the unit offset from
// the centre line (mitre included, signed by side), so the paint shader can widen a strip
// to a minimum on-screen width and fade it by the coverage it lost (no dotted far lines).
import { BufferAttribute, BufferGeometry } from 'three/webgpu';

export type RGBA = [number, number, number, number];
export type P2 = [number, number];

export class RibbonBuilder {
  private pos: number[] = [];
  private col: number[] = [];
  private uv: number[] = [];
  private line: number[] = [];
  private idx: number[] = [];
  /** line class written to `line.w` (0 = primary, 1 = minor: fades out at distance) */
  kind = 0;

  get empty(): boolean {
    return this.idx.length === 0;
  }

  /** Adds a strip of `width` along `pts` at height z (mitred joins). */
  polyline(pts: readonly P2[], width: number, rgba: RGBA | readonly RGBA[], z: number): this {
    if (pts.length < 2) return this;
    const many = Array.isArray(rgba[0]);
    const base = this.pos.length / 3;
    let along = 0;
    for (let i = 0; i < pts.length; i++) {
      const prev = pts[Math.max(0, i - 1)];
      const next = pts[Math.min(pts.length - 1, i + 1)];
      let tx = next[0] - prev[0];
      let ty = next[1] - prev[1];
      const tl = Math.hypot(tx, ty) || 1;
      tx /= tl;
      ty /= tl;
      // mitre: scale the offset so the strip keeps its width at corners (capped)
      let m = 1;
      if (i > 0 && i < pts.length - 1) {
        const ax = pts[i][0] - prev[0];
        const ay = pts[i][1] - prev[1];
        const al = Math.hypot(ax, ay) || 1;
        const dot = (ax / al) * tx + (ay / al) * ty;
        m = 1 / Math.max(0.5, dot);
      }
      const nx = -ty * (width / 2) * m;
      const ny = tx * (width / 2) * m;
      if (i > 0) along += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
      const [x, y] = pts[i];
      const c = many ? (rgba as readonly RGBA[])[Math.min(i, (rgba as readonly RGBA[]).length - 1)] : (rgba as RGBA);
      this.pos.push(x + nx, y + ny, z, x - nx, y - ny, z);
      this.col.push(...c, ...c);
      this.uv.push(along, 1, along, 0);
      this.line.push(-ty * m, tx * m, width / 2, this.kind, ty * m, -tx * m, width / 2, this.kind);
      if (i > 0) {
        const a = base + (i - 1) * 2;
        this.idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
    }
    return this;
  }

  segment(a: P2, b: P2, width: number, rgba: RGBA, z: number): this {
    return this.polyline([a, b], width, rgba, z);
  }

  /** Arc around (cx, cy) of radius r from angle a0 to a1 (radians). */
  arc(cx: number, cy: number, r: number, a0: number, a1: number, width: number, rgba: RGBA, z: number): this {
    const n = Math.max(2, Math.ceil((Math.abs(a1 - a0) * r) / 0.12), Math.ceil(Math.abs(a1 - a0) / (Math.PI / 32)));
    const pts: P2[] = [];
    for (let i = 0; i <= n; i++) {
      const a = a0 + ((a1 - a0) * i) / n;
      pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
    }
    return this.polyline(pts, width, rgba, z);
  }

  /** Dashed straight line. */
  dashed(a: P2, b: P2, dash: number, gap: number, width: number, rgba: RGBA, z: number): this {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (L <= 0) return this;
    const ux = (b[0] - a[0]) / L;
    const uy = (b[1] - a[1]) / L;
    for (let s = 0; s < L; s += dash + gap) {
      const e = Math.min(L, s + dash);
      this.segment([a[0] + ux * s, a[1] + uy * s], [a[0] + ux * e, a[1] + uy * e], width, rgba, z);
    }
    return this;
  }

  build(): BufferGeometry {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(this.pos), 3));
    g.setAttribute('color', new BufferAttribute(new Float32Array(this.col), 4));
    g.setAttribute('uv', new BufferAttribute(new Float32Array(this.uv), 2));
    g.setAttribute('line', new BufferAttribute(new Float32Array(this.line), 4));
    g.setAttribute('normal', new BufferAttribute(new Float32Array((this.pos.length / 3) * 3).map((_, i) => (i % 3 === 2 ? 1 : 0)), 3));
    const count = this.pos.length / 3;
    g.setIndex(count > 65535 ? new BufferAttribute(new Uint32Array(this.idx), 1) : new BufferAttribute(new Uint16Array(this.idx), 1));
    g.computeBoundingSphere();
    return g;
  }
}

/** Rewrites a geometry's uv to its local xy in metres (for procedural materials). */
export function uvFromXY(g: BufferGeometry, ox = 0, oy = 0): BufferGeometry {
  const p = g.getAttribute('position');
  const uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) {
    uv[i * 2] = p.getX(i) + ox;
    uv[i * 2 + 1] = p.getY(i) + oy;
  }
  g.setAttribute('uv', new BufferAttribute(uv, 2));
  return g;
}
