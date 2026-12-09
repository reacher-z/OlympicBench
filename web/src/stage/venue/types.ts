// Venue contract: each environment builder (stadium, aquatics, velodrome, outdoor) returns a
// Venue placed around the event's field bounds. The stage plugin installs its lights, haze,
// post look and environment map, and calls update() every frame.
import type { Color, Group, Vector3 } from 'three/webgpu';
import type { EventScene, FieldBounds, QualityTier } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import type { PostLook } from '../../postfx/pipeline';
import type { Atmosphere, GlowSource, HazeParams } from '../kit/atmosphere';
import type { Stage } from '../renderer';

export type VenueKind = EventScene['environment'];

export interface VenueContext {
  stage: Stage;
  tier: QualityTier;
  eventId: string;
  bounds: FieldBounds;
  entrants: Entrant[];
  /** header physics of the first entrant (finish_x, water_z, ...) */
  physics: Record<string, unknown>;
  /** team colours present on the field (crowd shirts/flags) */
  palette: Color[];
  atmosphere: Atmosphere;
}

export interface LightRig {
  /** direction from the scene toward the key (shadow-casting) light */
  keyDir: Vector3;
  keyColor: Color;
  keyIntensity: number;
  fills: { dir: Vector3; color: Color; intensity: number }[];
  hemiSky: Color;
  hemiGround: Color;
  hemiIntensity: number;
  envIntensity: number;
  background: Color;
}

export interface CameraPreset {
  pos: Vector3;
  target: Vector3;
  fov: number;
  /** DOF focus distance (m) for this framing, if any */
  focus?: number;
}

export interface Venue {
  kind: VenueKind;
  group: Group;
  lights: LightRig;
  haze: Partial<HazeParams>;
  glow: GlowSource[];
  look: Partial<PostLook>;
  /** point the environment map is captured from */
  envProbe: Vector3;
  /** direction toward a visible sun (outdoor venues): drives the post sun shafts */
  sunDir?: Vector3;
  /** look-dev / director-friendly framings (`#ld=<name>`) */
  cameras: Record<string, CameraPreset>;
  /** spectators instanced in this venue */
  crowdCount: number;
  update(T: number, dt: number, camera: { position: Vector3 }): void;
  dispose(): void;
}

/** Layer the athletes' shadow casters are also on: cheap secondary shadow maps render only it. */
export const ACTOR_SHADOW_LAYER = 5;

/** Crowd budget per tier. */
export const CROWD_BUDGET: Record<QualityTier, number> = { ultra: 36000, high: 26000, medium: 16000, low: 6000 };
