// Public post-processing controls for the director, overlay and look-dev tools. The pipeline
// (pipeline.ts) reads these every frame, so callers never touch render nodes:
//
//   import { setLetterbox, setFocus, setDof } from '../postfx';
//   setLetterbox(true);                 // animated 2.39:1 bars (slow-mo replays)
//   setFocus(entrant.worldPos('pelvis', v)); setDof(true, { aperture: 1.5 });
//   setFocus(null); setDof(false);
import { Vector3 } from 'three/webgpu';

export interface DofOptions {
  /** bokeh size multiplier (1 = natural, 2 = very shallow) */
  aperture?: number;
  /** depth (m) around the focus plane that stays sharp */
  range?: number;
}

export interface PostState {
  /** letterbox target 0..1 (animated toward by the pipeline) */
  letterbox: number;
  /** current animated letterbox amount */
  letterboxNow: number;
  dof: boolean;
  aperture: number;
  range: number;
  /** world point to keep in focus (null = distance below) */
  focusPoint: Vector3 | null;
  /** focus distance along the view axis when focusPoint is null (m) */
  focusDistance: number;
  /** exposure multiplier on top of the venue's exposure */
  exposureBias: number;
  /** motion blur strength (0 disables) */
  motionBlur: number;
  /** listeners (pipeline) notified on changes */
  version: number;
}

export const postState: PostState = {
  letterbox: 0,
  letterboxNow: 0,
  dof: false,
  aperture: 1,
  range: 2.5,
  focusPoint: null,
  focusDistance: 10,
  exposureBias: 1,
  motionBlur: 1,
  version: 0,
};

/** 2.39:1 cinema bars over the frame; animated over ~0.4 s. */
export function setLetterbox(on: boolean): void {
  postState.letterbox = on ? 1 : 0;
  postState.version++;
}

/**
 * Focus target for depth of field: a world point (tracked every frame from this Vector3,
 * so pass a live vector to follow a subject), a distance in metres, or null.
 */
export function setFocus(target: Vector3 | number | null): void {
  if (target instanceof Vector3) postState.focusPoint = target;
  else {
    postState.focusPoint = null;
    if (typeof target === 'number' && Number.isFinite(target)) postState.focusDistance = Math.max(0.1, target);
  }
  postState.version++;
}

/** Enables/disables depth of field (only rendered on tiers that support it). */
export function setDof(on: boolean, opts: DofOptions = {}): void {
  postState.dof = on;
  if (opts.aperture !== undefined) postState.aperture = Math.max(0, opts.aperture);
  if (opts.range !== undefined) postState.range = Math.max(0.05, opts.range);
  postState.version++;
}

/** Multiplies the venue exposure (1 = neutral). */
export function setExposureBias(bias: number): void {
  postState.exposureBias = Math.max(0.05, bias);
  postState.version++;
}

/** Motion blur strength 0..2 (ultra/high only). */
export function setMotionBlur(strength: number): void {
  postState.motionBlur = Math.max(0, Math.min(2, strength));
  postState.version++;
}

export { type PostSettings, postSettingsFor } from './tiers';
