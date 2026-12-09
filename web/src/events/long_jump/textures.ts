// Procedural, tileable detail textures for the jumps venues, generated on the CPU once per
// page (no downloads). Each texture packs a tangent-space normal in RGB and an albedo
// variation factor in A (linear data, mipmapped, anisotropic) so materials get grain-level
// detail that minifies cleanly instead of aliasing like per-pixel shader noise.
import { DataTexture, LinearFilter, LinearMipmapLinearFilter, NoColorSpace, RGBAFormat, RepeatWrapping, UnsignedByteType } from 'three/webgpu';

export type DetailKind = 'sand' | 'track' | 'grass' | 'fabric' | 'clay';

function hash2(ix: number, iy: number, seed: number): number {
  let h = Math.imul(ix | 0, 374761393) ^ Math.imul(iy | 0, 668265263) ^ Math.imul(seed | 0, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

const smooth = (t: number) => t * t * (3 - 2 * t);
const wrap = (i: number, p: number) => ((i % p) + p) % p;

/** Periodic value noise in [0,1); `period` is the number of lattice cells per tile. */
function vnoise(x: number, y: number, period: number, seed: number): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = smooth(x - x0);
  const fy = smooth(y - y0);
  const a = hash2(wrap(x0, period), wrap(y0, period), seed);
  const b = hash2(wrap(x0 + 1, period), wrap(y0, period), seed);
  const c = hash2(wrap(x0, period), wrap(y0 + 1, period), seed);
  const d = hash2(wrap(x0 + 1, period), wrap(y0 + 1, period), seed);
  return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}

/** Tileable fBm over a unit tile (u, v in [0,1)). */
function fbm(u: number, v: number, basePeriod: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let p = basePeriod;
  for (let o = 0; o < octaves; o++) {
    sum += amp * vnoise(u * p, v * p, p, seed + o * 17);
    norm += amp;
    amp *= 0.5;
    p *= 2;
  }
  return sum / norm;
}

function heightToTexture(size: number, height: Float32Array, albedo: Float32Array, strength: number): DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      const hl = height[y * size + wrap(x - 1, size)];
      const hr = height[y * size + wrap(x + 1, size)];
      const hd = height[wrap(y - 1, size) * size + x];
      const hu = height[wrap(y + 1, size) * size + x];
      let nx = -(hr - hl) * strength;
      let ny = -(hu - hd) * strength;
      let nz = 1;
      const len = Math.hypot(nx, ny, nz);
      nx /= len;
      ny /= len;
      nz /= len;
      data[i * 4] = Math.round((nx * 0.5 + 0.5) * 255);
      data[i * 4 + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      data[i * 4 + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      data[i * 4 + 3] = Math.max(0, Math.min(255, Math.round(albedo[i] * 255)));
    }
  }
  const tex = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
  tex.wrapS = tex.wrapT = RepeatWrapping;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.colorSpace = NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/** Fine sand: soft dunes of grains, dark mineral specks and bright quartz glints (A > 0.85). */
function buildSand(size: number): DataTexture {
  const h = new Float32Array(size * size);
  const a = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const v = y / size;
      const grain = hash2(x >> 1, y >> 1, 11) * 0.6 + hash2(x, y, 12) * 0.4;
      const ripple = fbm(u, v, 6, 4, 3);
      h[y * size + x] = ripple * 1.6 + grain * 0.55;
      const s = hash2(x, y, 21);
      let alb = 0.62 + 0.18 * fbm(u, v, 3, 3, 7) + 0.1 * (grain - 0.5);
      if (s < 0.035) alb = 0.32 + 0.1 * hash2(x, y, 22);
      else if (s > 0.986) alb = 0.93 + 0.07 * hash2(x, y, 23);
      a[y * size + x] = alb;
    }
  }
  return heightToTexture(size, h, a, 1.6);
}

/** Polyurethane / EPDM runway: rubber granules in a binder (jittered cells, domed). */
function buildTrack(size: number): DataTexture {
  const h = new Float32Array(size * size);
  const a = new Float32Array(size * size);
  const cell = 8;
  const cells = size / cell;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const cx = Math.floor(x / cell);
      const cy = Math.floor(y / cell);
      let best = 1e9;
      let tone = 0.5;
      let rad = 3;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const gx = cx + ox;
          const gy = cy + oy;
          const wx = wrap(gx, cells);
          const wy = wrap(gy, cells);
          const px = gx * cell + hash2(wx, wy, 31) * cell;
          const py = gy * cell + hash2(wx, wy, 32) * cell;
          const r = 2.6 + hash2(wx, wy, 33) * 2.4;
          const d = Math.hypot(x - px, y - py) / r;
          if (d < best) {
            best = d;
            tone = hash2(wx, wy, 34);
            rad = r;
          }
        }
      }
      const dome = best < 1 ? Math.sqrt(1 - best * best) : 0;
      h[y * size + x] = dome * (rad / 4) + 0.15 * fbm(x / size, y / size, 16, 2, 35);
      const binder = 0.46 + 0.08 * hash2(x, y, 36);
      const gran = 0.62 + 0.3 * tone;
      a[y * size + x] = best < 1 ? gran * (0.88 + 0.12 * dome) : binder;
    }
  }
  return heightToTexture(size, h, a, 0.9);
}

/** Mown turf seen from above: blade streaks, clumps, a few dry blades. */
function buildGrass(size: number): DataTexture {
  const h = new Float32Array(size * size);
  const a = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const v = y / size;
      const blades = vnoise(u * 256, v * 48, 256, 41) * 0.5 + vnoise(u * 48, v * 256, 48, 42) * 0.5;
      const clump = fbm(u, v, 8, 3, 43);
      const fine = hash2(x, y, 44);
      h[y * size + x] = blades * 1.2 + clump * 0.8 + fine * 0.35;
      let alb = 0.55 + 0.25 * clump + 0.15 * (blades - 0.5) + 0.08 * (fine - 0.5);
      if (hash2(x >> 1, y, 45) > 0.992) alb = 0.95;
      a[y * size + x] = alb;
    }
  }
  return heightToTexture(size, h, a, 1.4);
}

/** Plain-weave coated polyester (landing-mat covers): over/under threads. */
function buildFabric(size: number): DataTexture {
  const h = new Float32Array(size * size);
  const a = new Float32Array(size * size);
  const threads = 32;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x / size) * threads;
      const v = (y / size) * threads;
      const iu = Math.floor(u);
      const iv = Math.floor(v);
      const fu = u - iu;
      const fv = v - iv;
      const warpOnTop = (iu + iv) % 2 === 0;
      const warp = Math.sin(Math.PI * fv) * (0.6 + 0.4 * Math.sin(Math.PI * fu));
      const weft = Math.sin(Math.PI * fu) * (0.6 + 0.4 * Math.sin(Math.PI * fv));
      const top = warpOnTop ? warp : weft;
      h[y * size + x] = top + 0.08 * hash2(x, y, 51);
      a[y * size + x] = 0.72 + 0.2 * top + 0.06 * fbm(x / size, y / size, 4, 2, 52);
    }
  }
  return heightToTexture(size, h, a, 1.1);
}

/** Plasticine indicator: smooth clay with finger-smoothed undulation and pits. */
function buildClay(size: number): DataTexture {
  const h = new Float32Array(size * size);
  const a = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const v = y / size;
      h[y * size + x] = fbm(u, v, 4, 4, 61) * 2 + (hash2(x >> 2, y >> 2, 62) > 0.97 ? -0.6 : 0);
      a[y * size + x] = 0.8 + 0.15 * fbm(u, v, 6, 2, 63);
    }
  }
  return heightToTexture(size, h, a, 0.7);
}

const cache = new Map<DetailKind, DataTexture>();

/** Shared detail texture (built on first use). */
export function detailTexture(kind: DetailKind): DataTexture {
  let tex = cache.get(kind);
  if (tex) return tex;
  switch (kind) {
    case 'sand':
      tex = buildSand(512);
      break;
    case 'track':
      tex = buildTrack(512);
      break;
    case 'grass':
      tex = buildGrass(512);
      break;
    case 'fabric':
      tex = buildFabric(256);
      break;
    case 'clay':
      tex = buildClay(128);
      break;
  }
  tex.name = `jumps:${kind}`;
  cache.set(kind, tex);
  return tex;
}

/** Deterministic PRNG (mulberry32) for scene layout and particle seeds. */
export function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
