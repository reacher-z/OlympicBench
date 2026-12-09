// Post-processing budget per quality tier.
import type { QualityTier } from '../core/types';

export interface PostSettings {
  /** render normals/velocity/material into an MRT (needed by TRAA, GTAO, SSR, motion blur) */
  mrt: boolean;
  /** temporal reprojection anti-aliasing (WebGPU) */
  traa: boolean;
  /** FXAA on the graded LDR image when TRAA is off */
  fxaa: boolean;
  /** GTAO resolution scale (0 = off) */
  ao: number;
  /** SSR resolution scale (0 = off) */
  ssr: number;
  /** SSR ray quality 0..1 */
  ssrQuality: number;
  bloom: boolean;
  /** bloom-driven ghosts + halo */
  flare: boolean;
  /** anamorphic horizontal streaks on hot lamps */
  streaks: boolean;
  /** screen-space sun shafts (venues with a sun) */
  godrays: boolean;
  /** depth of field available (driven by setDof/setFocus) */
  dof: boolean;
  /** motion blur samples (0 = off) */
  motionBlur: number;
  /** film grain + chromatic aberration + vignette */
  lensFx: boolean;
  /** 3D LUT grading */
  lut: boolean;
  /** device pixel ratio cap */
  maxPixelRatio: number;
}

const SETTINGS: Record<QualityTier, PostSettings> = {
  ultra: {
    mrt: true,
    traa: true,
    fxaa: false,
    ao: 1,
    ssr: 1,
    ssrQuality: 0.6,
    bloom: true,
    flare: true,
    streaks: true,
    godrays: true,
    dof: true,
    motionBlur: 12,
    lensFx: true,
    lut: true,
    maxPixelRatio: 2,
  },
  high: {
    mrt: true,
    traa: true,
    fxaa: false,
    ao: 0.5,
    ssr: 0.5,
    ssrQuality: 0.4,
    bloom: true,
    flare: true,
    streaks: true,
    godrays: true,
    dof: true,
    motionBlur: 8,
    lensFx: true,
    lut: true,
    maxPixelRatio: 1.25,
  },
  medium: {
    mrt: false,
    traa: false,
    fxaa: true,
    ao: 0,
    ssr: 0,
    ssrQuality: 0,
    bloom: true,
    flare: false,
    streaks: true,
    godrays: true,
    dof: false,
    motionBlur: 0,
    lensFx: true,
    lut: true,
    maxPixelRatio: 1,
  },
  low: {
    mrt: false,
    traa: false,
    fxaa: true,
    ao: 0,
    ssr: 0,
    ssrQuality: 0,
    bloom: true,
    flare: false,
    streaks: false,
    godrays: false,
    dof: false,
    motionBlur: 0,
    lensFx: false,
    lut: true,
    maxPixelRatio: 1,
  },
};

export function postSettingsFor(tier: QualityTier): PostSettings {
  return { ...SETTINGS[tier] };
}

/**
 * Look-dev / perf overrides from the URL: `#fx=ssr:0,ao:0.5,motionBlur:0,traa:0`. Numbers set
 * numeric fields, 0/1 toggle boolean ones; unknown keys are ignored.
 */
export function applyFxOverrides(s: PostSettings, hash: string = typeof location !== 'undefined' ? location.hash : ''): PostSettings {
  const spec = new URLSearchParams(hash.replace(/^#/, '')).get('fx');
  if (!spec) return s;
  const rec = s as unknown as Record<string, number | boolean>;
  for (const item of spec.split(',')) {
    const [k, v] = item.split(':');
    if (!(k in rec) || v === undefined) continue;
    const n = Number(v);
    if (!Number.isFinite(n)) continue;
    rec[k] = typeof rec[k] === 'boolean' ? n !== 0 : n;
  }
  return s;
}
