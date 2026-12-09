// Tileable procedural noise baked once into a small mipmapped RGBA texture. Sampling a
// texture (instead of evaluating noise per pixel) keeps fine grass/concrete/track detail
// cheap on integrated GPUs and lets mipmaps filter it at distance instead of shimmering.
//   R  smooth fBm (4 cells, 5 octaves)       large patches
//   G  fine grain (64 cells, 2 octaves)      blades, granules, pores
//   B  cellular F1 distance (16 cells)       clumps, aggregate stones
//   A  medium fBm (16 cells, 3 octaves)      mid detail
import { DataTexture, LinearFilter, LinearMipmapLinearFilter, NoColorSpace, RGBAFormat, RepeatWrapping, UnsignedByteType } from 'three/webgpu';

export const NOISE_SIZE = 256;

function hash2(ix: number, iy: number, seed: number): number {
  let h = (ix * 374761393 + iy * 668265263 + seed * 2147483647) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

const fade = (t: number) => t * t * (3 - 2 * t);

/** Periodic value noise in [0, 1): `cells` lattice cells across the tile. */
export function valueNoise(u: number, v: number, cells: number, seed: number): number {
  const x = u * cells;
  const y = v * cells;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = fade(x - x0);
  const fy = fade(y - y0);
  const m = (i: number) => ((i % cells) + cells) % cells;
  const a = hash2(m(x0), m(y0), seed);
  const b = hash2(m(x0 + 1), m(y0), seed);
  const c = hash2(m(x0), m(y0 + 1), seed);
  const d = hash2(m(x0 + 1), m(y0 + 1), seed);
  return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}

export function fbm(u: number, v: number, cells: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let c = cells;
  for (let o = 0; o < octaves; o++) {
    sum += amp * valueNoise(u, v, c, seed + o * 17);
    norm += amp;
    amp *= 0.5;
    c *= 2;
  }
  return sum / norm;
}

/** Periodic cellular noise: distance to the nearest feature point, normalised to ~[0, 1]. */
export function cellular(u: number, v: number, cells: number, seed: number): number {
  const x = u * cells;
  const y = v * cells;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  let best = 9;
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      const cx = x0 + i;
      const cy = y0 + j;
      const mx = ((cx % cells) + cells) % cells;
      const my = ((cy % cells) + cells) % cells;
      const px = cx + hash2(mx, my, seed);
      const py = cy + hash2(mx, my, seed + 101);
      const d = (px - x) * (px - x) + (py - y) * (py - y);
      if (d < best) best = d;
    }
  }
  return Math.min(1, Math.sqrt(best) / 0.9);
}

let cached: DataTexture | null = null;

/** The shared noise texture (built on first use). */
export function noiseTexture(): DataTexture {
  if (cached) return cached;
  const n = NOISE_SIZE;
  const data = new Uint8Array(n * n * 4);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const u = x / n;
      const v = y / n;
      const i = (y * n + x) * 4;
      data[i] = Math.round(255 * fbm(u, v, 4, 5, 11));
      data[i + 1] = Math.round(255 * fbm(u, v, 64, 2, 23));
      data[i + 2] = Math.round(255 * cellular(u, v, 16, 37));
      data[i + 3] = Math.round(255 * fbm(u, v, 16, 3, 41));
    }
  }
  const tex = new DataTexture(data, n, n, RGBAFormat, UnsignedByteType);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.colorSpace = NoColorSpace;
  tex.name = 'throws-noise';
  tex.needsUpdate = true;
  cached = tex;
  return tex;
}
