// Quality tier detection with a URL override (#tier=... or ?tier=...).
import type { QualityTier } from '../core/types';

export const TIERS: readonly QualityTier[] = ['ultra', 'high', 'medium', 'low'];

export interface GpuInfo {
  backend: 'webgpu' | 'webgl2';
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

export interface DeviceEnv {
  mobile: boolean;
}

const rank = (t: QualityTier) => TIERS.length - TIERS.indexOf(t); // ultra = 4 ... low = 1

export function detectTier(gpu: GpuInfo, env: DeviceEnv): QualityTier {
  if (env.mobile) return 'low';
  // software rasterisers (either backend) compile and draw on the CPU: the light tier
  const text = `${gpu.vendor ?? ''} ${gpu.architecture ?? ''} ${gpu.description ?? ''} ${gpu.device ?? ''}`.toLowerCase();
  if (/swiftshader|llvmpipe|lavapipe|softpipe|software|basic render/.test(text)) return 'low';
  if (gpu.backend !== 'webgpu') return 'medium';
  if (/nvidia|geforce|rtx|quadro/.test(text)) return 'ultra';
  if (/apple/.test(text) && /\b(pro|max|ultra)\b/.test(text)) return 'ultra';
  return 'high';
}

/** Applies a user override; the WebGL2 backend is capped at `medium` (no WebGPU-only effects). */
export function resolveTier(detected: QualityTier, gpu: GpuInfo, override?: QualityTier): QualityTier {
  const want = override ?? detected;
  if (gpu.backend !== 'webgpu' && rank(want) > rank('medium')) return 'medium';
  return want;
}

export function tierFromURL(loc: Pick<Location, 'hash' | 'search'> = location): QualityTier | undefined {
  const pick = (s: string) => new URLSearchParams(s.replace(/^[#?]/, '')).get('tier') as QualityTier | null;
  const t = pick(loc.hash) ?? pick(loc.search);
  return t && TIERS.includes(t) ? t : undefined;
}

export function isMobileEnv(nav: Navigator | undefined = globalThis.navigator): boolean {
  if (!nav) return false;
  const uaData = (nav as Navigator & { userAgentData?: { mobile?: boolean } }).userAgentData;
  if (uaData?.mobile !== undefined) return uaData.mobile;
  return /Android|iPhone|iPad|iPod|Mobile/i.test(nav.userAgent ?? '');
}

export function tierAtLeast(t: QualityTier, min: QualityTier): boolean {
  return rank(t) >= rank(min);
}
