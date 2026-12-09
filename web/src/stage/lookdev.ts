// Look-dev URL keys (read by the stage plugin, ignored by the rest of the app):
//   ld=<preset>|x,y,z,tx,ty,tz[,fov]   camera framing from the venue's presets (or raw)
//   env=stadium|aquatics|velodrome|outdoor   force a venue
//   lb=1   letterbox on      dof=<metres>|1   depth of field (focus distance or preset focus)
//   exp=<k>   exposure bias
import { Vector3 } from 'three/webgpu';
import type { CameraPreset } from './venue/types';

export interface LookdevState {
  cam: string | null;
  env: string | null;
  letterbox: boolean;
  dof: number | null;
  exposure: number | null;
  /** debug toggles: hide=beams,glow,motes,crowd,haze */
  hide: Set<string>;
}

export function parseLookdev(hash: string = typeof location !== 'undefined' ? location.hash : ''): LookdevState {
  const q = new URLSearchParams(hash.replace(/^#/, ''));
  const num = (k: string) => {
    const v = q.get(k);
    if (v === null || v === '') return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  return {
    cam: q.get('ld'),
    env: q.get('env'),
    letterbox: q.get('lb') === '1',
    dof: q.has('dof') ? (num('dof') ?? 1) : null,
    exposure: num('exp'),
    hide: new Set((q.get('hide') ?? '').split(',').filter(Boolean)),
  };
}

/** Resolves `ld=` against the venue presets, or a raw "x,y,z,tx,ty,tz[,fov]" list. */
export function resolveCamera(spec: string | null, presets: Record<string, CameraPreset>): CameraPreset | null {
  if (!spec) return null;
  if (presets[spec]) return presets[spec];
  const n = spec.split(',').map(Number);
  if (n.length >= 6 && n.every(Number.isFinite)) {
    return { pos: new Vector3(n[0], n[1], n[2]), target: new Vector3(n[3], n[4], n[5]), fov: n[6] ?? 45 };
  }
  return null;
}
