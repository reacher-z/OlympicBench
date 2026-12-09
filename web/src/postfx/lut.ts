// Procedural 3D LUTs for broadcast grading. Generated in code (no asset download): each LUT
// maps display-referred sRGB (after tone mapping) to graded sRGB.
import { Data3DTexture, LinearFilter, NoColorSpace, RGBAFormat, UnsignedByteType } from 'three/webgpu';

export interface GradeParams {
  /** contrast around mid grey (1 = neutral) */
  contrast: number;
  /** pivot of the contrast curve (0..1, display space) */
  pivot: number;
  /** saturation multiplier */
  saturation: number;
  /** additive tint in the shadows (rgb, display space) */
  shadowTint: [number, number, number];
  /** additive tint in the highlights */
  highlightTint: [number, number, number];
  /** lifts black (film look) */
  blackLift: number;
  /** compresses the top end (0..1) */
  shoulder: number;
  /** extra saturation multiplier on green/yellow-green hues (floodlit turf reads less acid) */
  greenSat?: number;
  /** pulls the toe down (0..1): deeper blacks below ~10% display level */
  toe?: number;
}

export const GRADES = {
  /** Night final under floodlights: cool shadows, warm hot spots, punchy mids. */
  night: {
    contrast: 1.2,
    pivot: 0.42,
    saturation: 1.0,
    shadowTint: [-0.018, 0.006, 0.026],
    highlightTint: [0.03, 0.012, -0.022],
    blackLift: 0.004,
    shoulder: 0.16,
    greenSat: 0.74,
    toe: 0.35,
  },
  /** Indoor arenas: clean, slightly cool, neutral highlights. */
  indoor: {
    contrast: 1.14,
    pivot: 0.43,
    saturation: 1.04,
    shadowTint: [-0.012, 0.006, 0.024],
    highlightTint: [0.02, 0.01, -0.012],
    blackLift: 0.006,
    shoulder: 0.14,
    toe: 0.25,
  },
  /** Outdoor dusk: amber highlights against violet-blue shadows. */
  dusk: {
    contrast: 1.12,
    pivot: 0.42,
    saturation: 1.14,
    shadowTint: [0.004, -0.004, 0.035],
    highlightTint: [0.05, 0.016, -0.035],
    blackLift: 0.014,
    shoulder: 0.14,
  },
} satisfies Record<string, GradeParams>;

export type GradeName = keyof typeof GRADES;

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};

/** Applies the grade to one display-space colour (used to fill the LUT, exported for tests). */
export function gradeColor(p: GradeParams, r: number, g: number, b: number): [number, number, number] {
  const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  // saturation (less in deep shadows to keep blacks clean), less again on greens
  let sat = p.saturation * (0.85 + 0.15 * smooth(0.02, 0.25, luma));
  if (p.greenSat !== undefined) {
    const mx = Math.max(r, g, b);
    const greenness = mx > 1e-4 ? clamp01((g - Math.max(r * 0.85, b)) / mx * 2.2) : 0;
    sat *= 1 + (p.greenSat - 1) * greenness;
  }
  let cr = luma + (r - luma) * sat;
  let cg = luma + (g - luma) * sat;
  let cb = luma + (b - luma) * sat;
  // contrast: a soft S around the pivot
  const curve = (v: number) => {
    const x = clamp01(v);
    const c = x < p.pivot ? p.pivot * Math.pow(x / p.pivot, p.contrast) : 1 - (1 - p.pivot) * Math.pow((1 - x) / (1 - p.pivot), p.contrast);
    return c;
  };
  cr = curve(cr);
  cg = curve(cg);
  cb = curve(cb);
  // split toning
  const sh = 1 - smooth(0.0, 0.45, luma);
  const hi = smooth(0.5, 1.0, luma);
  cr += p.shadowTint[0] * sh + p.highlightTint[0] * hi;
  cg += p.shadowTint[1] * sh + p.highlightTint[1] * hi;
  cb += p.shadowTint[2] * sh + p.highlightTint[2] * hi;
  // toe (deeper blacks), black lift + shoulder
  const toe = p.toe ?? 0;
  const lift = (v: number) => {
    const t = clamp01(v);
    const toed = toe > 0 ? t * (1 - toe * (1 - smooth(0, 0.16, t))) : t;
    const x = p.blackLift + (1 - p.blackLift) * toed;
    const k = 1 - p.shoulder;
    return x <= k ? x : k + (1 - k) * (1 - Math.exp(-(x - k) / (1 - k)));
  };
  return [clamp01(lift(cr)), clamp01(lift(cg)), clamp01(lift(cb))];
}

export function createGradeLut(name: GradeName, size = 32): Data3DTexture {
  const p = GRADES[name];
  const data = new Uint8Array(size * size * size * 4);
  let i = 0;
  for (let b = 0; b < size; b++) {
    for (let g = 0; g < size; g++) {
      for (let r = 0; r < size; r++) {
        const [cr, cg, cb] = gradeColor(p, r / (size - 1), g / (size - 1), b / (size - 1));
        data[i++] = Math.round(cr * 255);
        data[i++] = Math.round(cg * 255);
        data[i++] = Math.round(cb * 255);
        data[i++] = 255;
      }
    }
  }
  const tex = new Data3DTexture(data, size, size, size);
  tex.format = RGBAFormat;
  tex.type = UnsignedByteType;
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.colorSpace = NoColorSpace;
  tex.unpackAlignment = 1;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}
