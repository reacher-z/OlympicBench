// Procedural textures for the track kit, generated once per page and shared by every
// track scene: rubber granule detail + normal maps, a large-scale wetness field, the
// painted lane-number atlas and small sign textures. Deterministic (seeded PRNG).
import {
  CanvasTexture,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RGBAFormat,
  RepeatWrapping,
  SRGBColorSpace,
  type Texture,
  UnsignedByteType,
} from 'three/webgpu';

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function dataTexture(data: Uint8Array, size: number, srgb = false): DataTexture {
  const tex = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
  tex.wrapS = tex.wrapT = RepeatWrapping;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export interface GrainTextures {
  /** R albedo multiplier, G roughness variation, B height (cavity), A 1 */
  detail: DataTexture;
  /** tangent-space normal (RGB), +z up */
  normal: DataTexture;
}

let grainCache: GrainTextures | null = null;

/**
 * Tiling poured-rubber surface: packed EPDM granules of varied size and shade. One tile
 * covers GRAIN_TILE metres (≈1.6 mm per texel at 256 px).
 */
export function grainTextures(): GrainTextures {
  if (grainCache) return grainCache;
  const N = 256;
  const height = new Float32Array(N * N);
  const shade = new Float32Array(N * N).fill(0.5);
  const rough = new Float32Array(N * N).fill(0.5);
  const rnd = mulberry32(0x7a3c91);
  const granules = 11000;
  for (let g = 0; g < granules; g++) {
    const cx = rnd() * N;
    const cy = rnd() * N;
    const r = 0.9 + rnd() * rnd() * 2.2;
    const h = 0.45 + rnd() * 0.55;
    const dark = rnd() < 0.07;
    const s = dark ? 0.08 + rnd() * 0.15 : 0.35 + rnd() * 0.5;
    const ro = rnd();
    const R = Math.ceil(r);
    for (let dy = -R; dy <= R; dy++) {
      for (let dx = -R; dx <= R; dx++) {
        const px = Math.floor(cx) + dx;
        const py = Math.floor(cy) + dy;
        const ddx = px + 0.5 - cx;
        const ddy = py + 0.5 - cy;
        const d2 = (ddx * ddx + ddy * ddy) / (r * r);
        if (d2 >= 1) continue;
        const z = h * Math.sqrt(1 - d2);
        const i = (((py % N) + N) % N) * N + (((px % N) + N) % N);
        if (z > height[i]) {
          height[i] = z;
          shade[i] = s;
          rough[i] = ro;
        }
      }
    }
  }
  const detail = new Uint8Array(N * N * 4);
  const normal = new Uint8Array(N * N * 4);
  const H = (x: number, y: number) => height[(((y % N) + N) % N) * N + (((x % N) + N) % N)];
  const strength = 2.4;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      detail[i * 4] = Math.round(255 * Math.min(1, shade[i]));
      detail[i * 4 + 1] = Math.round(255 * rough[i]);
      detail[i * 4 + 2] = Math.round(255 * Math.min(1, height[i]));
      detail[i * 4 + 3] = 255;
      const dx = (H(x + 1, y) - H(x - 1, y)) * strength;
      const dy = (H(x, y + 1) - H(x, y - 1)) * strength;
      const len = Math.hypot(dx, dy, 1);
      normal[i * 4] = Math.round(255 * (0.5 - (0.5 * dx) / len));
      normal[i * 4 + 1] = Math.round(255 * (0.5 - (0.5 * dy) / len));
      normal[i * 4 + 2] = Math.round(255 * (0.5 + 0.5 / len));
      normal[i * 4 + 3] = 255;
    }
  }
  grainCache = { detail: dataTexture(detail, N), normal: dataTexture(normal, N) };
  return grainCache;
}

/** metres covered by one grain tile */
export const GRAIN_TILE = 0.41;

let wetCache: DataTexture | null = null;

/** Tiling smooth value-noise field (R, G: two independent octave sums) for wet patches. */
export function wetTexture(): DataTexture {
  if (wetCache) return wetCache;
  const N = 128;
  const rnd = mulberry32(0x51ed27);
  const lattice = (g: number) => {
    const v = new Float32Array(g * g);
    for (let i = 0; i < v.length; i++) v[i] = rnd();
    return (x: number, y: number) => {
      const fx = (x / N) * g;
      const fy = (y / N) * g;
      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const tx = fx - x0;
      const ty = fy - y0;
      const sx = tx * tx * (3 - 2 * tx);
      const sy = ty * ty * (3 - 2 * ty);
      const at = (a: number, b: number) => v[(((b % g) + g) % g) * g + (((a % g) + g) % g)];
      const a = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * sx;
      const b = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * sx;
      return a + (b - a) * sy;
    };
  };
  const octA = [lattice(4), lattice(8), lattice(16), lattice(32)];
  const octB = [lattice(5), lattice(10), lattice(20), lattice(40)];
  const data = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      let a = 0;
      let b = 0;
      let w = 0;
      for (let o = 0; o < 4; o++) {
        const amp = 0.5 ** o;
        a += octA[o](x, y) * amp;
        b += octB[o](x, y) * amp;
        w += amp;
      }
      const i = (y * N + x) * 4;
      data[i] = Math.round((255 * a) / w);
      data[i + 1] = Math.round((255 * b) / w);
      data[i + 2] = 0;
      data[i + 3] = 255;
    }
  }
  wetCache = dataTexture(data, N);
  wetCache.anisotropy = 1;
  return wetCache;
}

const FONT_STACK = '"Helvetica Neue", "Arial Narrow", Arial, "Liberation Sans", "DejaVu Sans", sans-serif';

function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('2d canvas unavailable');
  return [c, ctx];
}

let laneAtlas: CanvasTexture | null = null;
export const LANE_ATLAS_CELLS = 8;

/**
 * Painted lane numbers 1..8 (white glyph in R, black elsewhere), one cell per lane, glyph
 * upright in texture space (v up). Slight wear speckle so the paint reads as painted.
 */
export function laneNumberAtlas(): CanvasTexture {
  if (laneAtlas) return laneAtlas;
  const cw = 160;
  const ch = 200;
  const [c, ctx] = canvas(cw * LANE_ATLAS_CELLS, ch);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.fillStyle = '#fff';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `700 190px ${FONT_STACK}`;
  for (let i = 0; i < LANE_ATLAS_CELLS; i++) {
    ctx.save();
    ctx.translate(cw * i + cw / 2, ch / 2 + 8);
    ctx.scale(0.82, 1);
    ctx.fillText(String(i + 1), 0, 0);
    ctx.restore();
  }
  // wear: knock out a sparse speckle of granules
  const img = ctx.getImageData(0, 0, c.width, c.height);
  const rnd = mulberry32(0x1a2b3c);
  for (let i = 0; i < img.data.length; i += 4) {
    if (img.data[i] > 0 && rnd() < 0.05) {
      const v = Math.round(img.data[i] * (0.35 + rnd() * 0.4));
      img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
    }
  }
  ctx.putImageData(img, 0, 0);
  laneAtlas = new CanvasTexture(c);
  laneAtlas.colorSpace = NoColorSpace;
  laneAtlas.minFilter = LinearMipmapLinearFilter;
  laneAtlas.generateMipmaps = true;
  laneAtlas.anisotropy = 8;
  return laneAtlas;
}

/** A sign face: text centred on a coloured panel (sRGB). */
export function signTexture(text: string, opts: { w?: number; h?: number; bg?: string; fg?: string; font?: number; sub?: string } = {}): Texture {
  const w = opts.w ?? 256;
  const h = opts.h ?? 256;
  const [c, ctx] = canvas(w, h);
  ctx.fillStyle = opts.bg ?? '#0f2a5c';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = opts.fg ?? '#ffffff';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `700 ${opts.font ?? Math.round(h * 0.55)}px ${FONT_STACK}`;
  ctx.fillText(text, w / 2, opts.sub ? h * 0.42 : h / 2 + h * 0.03);
  if (opts.sub) {
    ctx.font = `600 ${Math.round(h * 0.16)}px ${FONT_STACK}`;
    ctx.globalAlpha = 0.85;
    ctx.fillText(opts.sub, w / 2, h * 0.8);
  }
  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export { FONT_STACK, canvas as makeCanvas };
