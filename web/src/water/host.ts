// Contract between water event scenes and the water plugin (plugin.ts), which runs after
// the director has placed the camera each frame.
import type { PerspectiveCamera } from 'three/webgpu';
import type { EventScene } from '../core/types';
import type { Water } from './water';

export interface WaterHost {
  readonly water: Water | null;
  /**
   * Event camera rigs the scene implements itself (e.g. swimming 'underwater'). Return
   * true when the camera was placed. Called for rigs the director falls back on and for
   * the rigs listed in `ownRigs`.
   */
  cameraRig?(rig: string, T: number, dt: number, camera: PerspectiveCamera): boolean;
  /** rig ids the scene always handles, even when the director implements them */
  readonly ownRigs?: readonly string[];
  /** called after every plugin's onScene, e.g. to defer to a stage-provided hall */
  adoptEnvironment?(scene: import('three/webgpu').Scene): void;
  /** every frame once the camera is final (after the director and `cameraRig`) */
  lateUpdate?(T: number, dt: number, camera: PerspectiveCamera): void;
  /**
   * The director's shot on air (its subject entrant and variant), set every frame before
   * `cameraRig`; null when the director has no shot (a manual rig without a subject).
   */
  directedShot?(shot: DirectedShot | null): void;
}

/** What the director asks of the scene's rig this frame. */
export interface DirectedShot {
  rig: string;
  /** entrant index the shot is about */
  subject?: number;
  variant?: string;
  /** broadcast time the shot started */
  t0?: number;
}

export function isWaterHost(scene: EventScene | null | undefined): scene is EventScene & WaterHost {
  return !!scene && 'water' in scene;
}
