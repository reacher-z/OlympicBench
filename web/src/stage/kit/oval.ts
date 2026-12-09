// "Stadium" curve (two straights joined by half circles) and its parallel offsets, the
// skeleton every bowl element is swept along: track lanes, ad boards, stand rows, the roof
// ring and its truss. Z-up, the home straight runs along +x on the -y side.

export interface OvalSample {
  x: number;
  y: number;
  /** outward unit normal */
  nx: number;
  ny: number;
  /** unit tangent (counter-clockwise seen from +z) */
  tx: number;
  ty: number;
  /** 0 home straight, 1 east bend, 2 back straight, 3 west bend */
  segment: number;
}

export class Oval {
  /**
   * @param cx centre x
   * @param cy centre y
   * @param a half length of each straight
   * @param r radius of the base curve (offset 0)
   */
  /**
   * Optional camera moat: everything swept beyond offset `d0` on the home-straight side moves
   * out by up to `depth` metres (full from `d1` on), tapering to nothing through the first
   * ~70 degrees of each bend. Track, kerb and ad boards (d < d0) stay where they are.
   */
  moat: { depth: number; d0: number; d1: number } | null = null;

  constructor(
    readonly cx: number,
    readonly cy: number,
    readonly a: number,
    readonly r: number,
  ) {}

  /** Extra outward offset (m) the moat adds at offset d for a base point with normal y `ny`. */
  extra(d: number, ny: number): number {
    const m = this.moat;
    if (!m || d <= m.d0) return 0;
    const sm = (x: number) => {
      const t = Math.min(1, Math.max(0, x));
      return t * t * (3 - 2 * t);
    };
    return m.depth * sm((-ny - 0.35) / 0.6) * sm((d - m.d0) / (m.d1 - m.d0));
  }

  /** perimeter of the curve offset outward by d */
  perimeter(d = 0): number {
    return 4 * this.a + 2 * Math.PI * (this.r + d);
  }

  /**
   * Point at arc length s (wrapped) along the curve offset by d. s = 0 is the west end of
   * the home straight.
   */
  at(s: number, d = 0, out: OvalSample = blank()): OvalSample {
    const { cx, cy, a } = this;
    const R = this.r + d;
    const P = this.perimeter(d);
    s = ((s % P) + P) % P;
    const straight = 2 * a;
    const arc = Math.PI * R;
    if (s < straight) {
      out.x = cx - a + s;
      out.y = cy - R;
      out.nx = 0;
      out.ny = -1;
      out.tx = 1;
      out.ty = 0;
      out.segment = 0;
      return out;
    }
    s -= straight;
    if (s < arc) {
      const th = -Math.PI / 2 + s / R;
      return this.arcPoint(cx + a, cy, R, th, 1, out);
    }
    s -= arc;
    if (s < straight) {
      out.x = cx + a - s;
      out.y = cy + R;
      out.nx = 0;
      out.ny = 1;
      out.tx = -1;
      out.ty = 0;
      out.segment = 2;
      return out;
    }
    s -= straight;
    const th = Math.PI / 2 + s / R;
    return this.arcPoint(cx - a, cy, R, th, 3, out);
  }

  /** Same point as `at(s0, 0)` moved out to offset d (stays on the same normal). */
  atBase(s0: number, d: number, out: OvalSample = blank()): OvalSample {
    this.at(s0, 0, out);
    const dd = d + this.extra(d, out.ny);
    out.x += out.nx * dd;
    out.y += out.ny * dd;
    return out;
  }

  /**
   * Base-curve arc lengths for sweeping: straights get 2 samples (+`straightSteps`),
   * arcs `arcSteps` each, closing back on 0.
   */
  sweepParams(arcSteps = 48, straightSteps = 1): number[] {
    const out: number[] = [];
    const straight = 2 * this.a;
    const arc = Math.PI * this.r;
    const push = (start: number, len: number, n: number) => {
      for (let i = 0; i < n; i++) out.push(start + (len * i) / n);
    };
    push(0, straight, straightSteps);
    push(straight, arc, arcSteps);
    push(straight + arc, straight, straightSteps);
    push(2 * straight + arc, arc, arcSteps);
    out.push(this.perimeter(0));
    return out;
  }

  private arcPoint(ox: number, oy: number, R: number, th: number, seg: number, out: OvalSample): OvalSample {
    const c = Math.cos(th);
    const s = Math.sin(th);
    out.x = ox + R * c;
    out.y = oy + R * s;
    out.nx = c;
    out.ny = s;
    out.tx = -s;
    out.ty = c;
    out.segment = seg;
    return out;
  }
}

export function blank(): OvalSample {
  return { x: 0, y: 0, nx: 0, ny: -1, tx: 1, ty: 0, segment: 0 };
}
