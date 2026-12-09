// Stadium oval (two straights joined by semicircles) around the home straight: the
// capsule SDF used by the track shader, and swept geometry (track ring, kerb, stands, roof)
// along offsets of the oval. x runs along the straights, the home straight is the -y side.
import { BufferAttribute, BufferGeometry } from 'three/webgpu';
import { abs, max, sqrt } from 'three/tsl';
import type { Node } from 'three/webgpu';

export interface OvalSpec {
  /** centre of the oval */
  cx: number;
  cy: number;
  /** half length of the straights */
  a: number;
  /** radius of the inner (kerb) edge of the bends */
  r: number;
}

/** A standard 400 m oval whose home-straight kerb sits at y = `kerbY`, centred on x = `cx`. */
export function ovalForStraight(kerbY: number, cx: number, a = 42.195, r = 36.5): OvalSpec {
  return { cx, cy: kerbY + r, a, r };
}

/** Signed distance outward from the kerb line (negative on the infield). */
export function ovalDistance(o: OvalSpec, x: number, y: number): number {
  const qx = Math.max(Math.abs(x - o.cx) - o.a, 0);
  const qy = y - o.cy;
  return Math.hypot(qx, qy) - o.r;
}

/** TSL version of ovalDistance for world xy. */
export function ovalDistanceNode(o: OvalSpec, p: Node<'vec2'>): Node<'float'> {
  const qx = max(abs(p.x.sub(o.cx)).sub(o.a), 0);
  const qy = p.y.sub(o.cy);
  return sqrt(qx.mul(qx).add(qy.mul(qy))).sub(o.r) as Node<'float'>;
}

/** Point (and outward normal) at arc parameter s (metres along the kerb, from the home
 * straight's -x end, running +x) and outward offset d. */
export function ovalPoint(o: OvalSpec, s: number, d: number): { x: number; y: number; nx: number; ny: number } {
  const L = 2 * o.a;
  const arc = Math.PI * o.r;
  const P = 2 * L + 2 * arc;
  let t = ((s % P) + P) % P;
  if (t < L) return { x: o.cx - o.a + t, y: o.cy - o.r - d, nx: 0, ny: -1 };
  t -= L;
  if (t < arc) {
    const th = -Math.PI / 2 + t / o.r;
    return { x: o.cx + o.a + (o.r + d) * Math.cos(th), y: o.cy + (o.r + d) * Math.sin(th), nx: Math.cos(th), ny: Math.sin(th) };
  }
  t -= arc;
  if (t < L) return { x: o.cx + o.a - t, y: o.cy + o.r + d, nx: 0, ny: 1 };
  t -= L;
  const th = Math.PI / 2 + t / o.r;
  return { x: o.cx - o.a + (o.r + d) * Math.cos(th), y: o.cy + (o.r + d) * Math.sin(th), nx: Math.cos(th), ny: Math.sin(th) };
}

export function ovalPerimeter(o: OvalSpec): number {
  return 4 * o.a + 2 * Math.PI * o.r;
}

/** Arc parameters sampling the oval: few on the straights, many on the bends. */
export function ovalSamples(o: OvalSpec, straightSteps = 8, arcSteps = 64): number[] {
  const L = 2 * o.a;
  const arc = Math.PI * o.r;
  const out: number[] = [];
  const seg = (s0: number, len: number, n: number) => {
    for (let i = 0; i < n; i++) out.push(s0 + (len * i) / n);
  };
  seg(0, L, straightSteps);
  seg(L, arc, arcSteps);
  seg(L + arc, L, straightSteps);
  seg(2 * L + arc, arc, arcSteps);
  out.push(2 * L + 2 * arc);
  return out;
}

export interface SweepOptions {
  straightSteps?: number;
  arcSteps?: number;
  /** uv.x = arc length at this offset (m) when true, else at the kerb */
  uAtOffset?: boolean;
  /** restrict to arc range [s0, s1] (open strip) */
  range?: [number, number];
  /** value written to uv1.y (uv1.x is always the kerb arc parameter s) */
  uv1y?: number;
}

/**
 * Sweeps a polyline profile of (outward offset d, height z) points around the oval. uv.x is
 * metres along the oval (at the profile's first offset), uv.y the profile length (m).
 * Normals face away from the profile's left side (profile listed from the field outward
 * gives up/field-facing normals).
 */
export function sweepOval(o: OvalSpec, profile: [number, number][], opts: SweepOptions = {}): BufferGeometry {
  let samples = ovalSamples(o, opts.straightSteps ?? 8, opts.arcSteps ?? 64);
  if (opts.range) {
    const [a0, a1] = opts.range;
    const inner = samples.filter((s) => s > a0 && s < a1);
    samples = [a0, ...inner, a1];
  }
  const d0 = profile[0][0];
  const vlen: number[] = [0];
  for (let i = 1; i < profile.length; i++) {
    vlen.push(vlen[i - 1] + Math.hypot(profile[i][0] - profile[i - 1][0], profile[i][1] - profile[i - 1][1]));
  }
  // arc length at offset d0 for uv.x
  const ulen: number[] = [0];
  let prev = ovalPoint(o, samples[0], d0);
  for (let i = 1; i < samples.length; i++) {
    const p = ovalPoint(o, samples[i], d0);
    ulen.push(ulen[i - 1] + Math.hypot(p.x - prev.x, p.y - prev.y));
    prev = p;
  }
  const nS = samples.length;
  const nP = profile.length;
  const pos = new Float32Array(nS * nP * 3);
  const uvs = new Float32Array(nS * nP * 2);
  const uv1 = new Float32Array(nS * nP * 2);
  for (let i = 0; i < nS; i++) {
    for (let j = 0; j < nP; j++) {
      const [d, z] = profile[j];
      const p = ovalPoint(o, samples[i], d);
      const k = i * nP + j;
      pos[k * 3] = p.x;
      pos[k * 3 + 1] = p.y;
      pos[k * 3 + 2] = z;
      uvs[k * 2] = opts.uAtOffset === false ? samples[i] : ulen[i];
      uvs[k * 2 + 1] = vlen[j];
      uv1[k * 2] = samples[i];
      uv1[k * 2 + 1] = opts.uv1y ?? 0;
    }
  }
  const idx: number[] = [];
  for (let i = 0; i < nS - 1; i++) {
    for (let j = 0; j < nP - 1; j++) {
      const a = i * nP + j;
      const b = (i + 1) * nP + j;
      // winding: profile running outward/up, samples running counter-clockwise
      idx.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(pos, 3));
  g.setAttribute('uv', new BufferAttribute(uvs, 2));
  g.setAttribute('uv1', new BufferAttribute(uv1, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Flat ring between offsets d0 < d1 at height z (normals up). */
export function ovalRing(o: OvalSpec, d0: number, d1: number, z: number, opts: SweepOptions = {}): BufferGeometry {
  return sweepOval(o, [
    [d0, z],
    [d1, z],
  ], opts);
}

/** Filled infield (inside offset d) at height z, normals up. */
export function ovalDisk(o: OvalSpec, d: number, z: number, arcSteps = 64): BufferGeometry {
  const samples = ovalSamples(o, 1, arcSteps);
  const pos: number[] = [o.cx, o.cy, z];
  const uvs: number[] = [o.cx, o.cy];
  for (const s of samples) {
    const p = ovalPoint(o, s, d);
    pos.push(p.x, p.y, z);
    uvs.push(p.x, p.y);
  }
  const idx: number[] = [];
  for (let i = 1; i < samples.length; i++) idx.push(0, i, i + 1);
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  g.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  g.setAttribute('normal', new BufferAttribute(new Float32Array((pos.length / 3) * 3).map((_, i) => (i % 3 === 2 ? 1 : 0)), 3));
  g.setIndex(idx);
  return g;
}

