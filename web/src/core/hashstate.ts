// Shareable view state in the URL hash:
//   #e=long_jump&r=<path>,<path>&t=1.8&cam=rail&tier=high&paused=1&speed=0.25&webgl=1&ui=0
// Replay paths are comma-separated; commas inside a path are percent-encoded.
import type { QualityTier } from './types';

export interface HashState {
  e?: string;
  r: string[];
  t?: number;
  cam?: string;
  tier?: QualityTier;
  paused: boolean;
  speed?: number;
  /** force the WebGL2 backend (WebGPURenderer({ forceWebGL: true })) */
  webgl: boolean;
  /** show the HTML overlay (ui=0 hides it for clean frames) */
  ui: boolean;
}

const TIERS: readonly QualityTier[] = ['ultra', 'high', 'medium', 'low'];

function num(v: string | undefined): number | undefined {
  if (v === undefined || v.trim() === '') return undefined;
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
}

function flag(v: string | undefined): boolean {
  return v === '1' || v === 'true' || v === '';
}

export function parseHashState(hash: string): HashState {
  const raw = new Map<string, string>();
  for (const part of hash.replace(/^#/, '').split('&')) {
    if (!part) continue;
    const eq = part.indexOf('=');
    const key = eq < 0 ? part : part.slice(0, eq);
    raw.set(key, eq < 0 ? '' : part.slice(eq + 1));
  }
  const dec = (s: string) => {
    try {
      return decodeURIComponent(s);
    } catch {
      return s;
    }
  };
  const get = (k: string) => (raw.has(k) ? dec(raw.get(k)!) : undefined);
  const r = raw.get('r');
  const tier = get('tier') as QualityTier | undefined;
  const speed = num(get('speed'));
  return {
    e: get('e') || undefined,
    r: r ? r.split(',').map(dec).filter(Boolean) : [],
    t: num(get('t')),
    cam: get('cam') || undefined,
    tier: tier && TIERS.includes(tier) ? tier : undefined,
    paused: raw.has('paused') ? flag(get('paused')) : false,
    speed: speed !== undefined && speed > 0 ? speed : undefined,
    webgl: raw.has('webgl') ? flag(get('webgl')) : false,
    ui: raw.has('ui') ? flag(get('ui')) : true,
  };
}

export function formatHashState(s: Partial<HashState>): string {
  const enc = (v: string) => encodeURIComponent(v).replace(/%2F/gi, '/');
  const parts: string[] = [];
  if (s.e) parts.push(`e=${enc(s.e)}`);
  if (s.r && s.r.length) parts.push(`r=${s.r.map(enc).join(',')}`);
  if (s.t !== undefined && Number.isFinite(s.t)) parts.push(`t=${+s.t.toFixed(3)}`);
  if (s.cam) parts.push(`cam=${enc(s.cam)}`);
  if (s.tier) parts.push(`tier=${s.tier}`);
  if (s.paused) parts.push('paused=1');
  if (s.speed !== undefined && s.speed !== 1) parts.push(`speed=${s.speed}`);
  if (s.webgl) parts.push('webgl=1');
  if (s.ui === false) parts.push('ui=0');
  return '#' + parts.join('&');
}
