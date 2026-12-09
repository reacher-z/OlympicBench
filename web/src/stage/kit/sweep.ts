// Sweeps 2D cross-sections (d = offset outward from the oval's base curve, z = height) around
// an Oval to build bowls, tiers, fascias, walls and track rings with crisp per-segment normals.
// Winding: a segment front-faces to the LEFT of its travel direction in (d, z) when seen
// along the curve, i.e. list outer/top points first for surfaces that face the field and sky.
import { BufferGeometry, Float32BufferAttribute } from 'three/webgpu';
import { Oval, blank } from './oval';

export interface SweepOptions {
  arcSteps?: number;
  straightSteps?: number;
  /** restrict to base arc-length range [s0, s1] (open sweep) */
  range?: [number, number];
  /** uv.x scale: metres per uv unit along the curve (default 1) */
  uScale?: number;
  /** uv.y mode: 'length' along the profile (default), 'd' (raw offset), 'z', or 'unit' (1 at the
   *  first profile point to 0 at the last: a top-to-bottom screen strip shows its texture upright) */
  vMode?: 'length' | 'd' | 'z' | 'unit';
  /** reverse face orientation */
  flip?: boolean;
  /** extra steps per metre on straights (for long straights with vertex effects) */
}

export function sweepParams(oval: Oval, o: SweepOptions): number[] {
  if (o.range) {
    const [s0, s1] = o.range;
    const n = Math.max(2, Math.ceil((s1 - s0) / 1.5));
    return Array.from({ length: n + 1 }, (_, i) => s0 + ((s1 - s0) * i) / n);
  }
  return oval.sweepParams(o.arcSteps ?? 48, o.straightSteps ?? 1);
}

export function sweepProfile(oval: Oval, profile: [number, number][], o: SweepOptions = {}): BufferGeometry {
  const ss = sweepParams(oval, o);
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];
  const smp = blank();
  const uScale = o.uScale ?? 1;
  let vAcc = 0;
  let total = 0;
  for (let k = 0; k < profile.length - 1; k++) total += Math.hypot(profile[k + 1][0] - profile[k][0], profile[k + 1][1] - profile[k][1]);
  for (let k = 0; k < profile.length - 1; k++) {
    const [d0, z0] = profile[k];
    const [d1, z1] = profile[k + 1];
    const segLen = Math.hypot(d1 - d0, z1 - z0);
    const base = pos.length / 3;
    for (const s of ss) {
      for (const [d, z, vLen] of [
        [d0, z0, vAcc],
        [d1, z1, vAcc + segLen],
      ] as const) {
        oval.atBase(s, d, smp);
        pos.push(smp.x, smp.y, z);
        const v = o.vMode === 'd' ? d : o.vMode === 'z' ? z : o.vMode === 'unit' ? 1 - vLen / (total || 1) : vLen;
        uvs.push(s / uScale, v);
      }
    }
    for (let i = 0; i < ss.length - 1; i++) {
      const a = base + i * 2;
      const b = base + (i + 1) * 2;
      // a: (s_i, p0)  a+1: (s_i, p1)  b: (s_i+1, p0)  b+1: (s_i+1, p1)
      if (o.flip) idx.push(a, a + 1, b, b, a + 1, b + 1);
      else idx.push(a, b, b + 1, a, b + 1, a + 1);
    }
    vAcc += segLen;
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Flat ring between offsets d0 < d1 at height z (faces up). uv.y = d - d0. */
export function ringGeometry(oval: Oval, d0: number, d1: number, z: number, o: SweepOptions = {}): BufferGeometry {
  return sweepProfile(oval, [
    [d1, z],
    [d0, z],
  ], { ...o, vMode: 'd' });
}

/** Filled interior of the oval offset by d (faces up), as a triangle fan per half. */
export function ovalDisk(oval: Oval, d: number, z: number, arcSteps = 64): BufferGeometry {
  const ss = oval.sweepParams(arcSteps, 8);
  const pos: number[] = [oval.cx, oval.cy, z];
  const uvs: number[] = [oval.cx, oval.cy];
  const smp = blank();
  for (const s of ss) {
    oval.atBase(s, d, smp);
    pos.push(smp.x, smp.y, z);
    uvs.push(smp.x, smp.y);
  }
  const idx: number[] = [];
  for (let i = 1; i < ss.length; i++) idx.push(0, i, i + 1);
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}
