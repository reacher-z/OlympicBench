// Shared contracts for the broadcast replay app: the .olyr header, the replay, team styles,
// the stage context and the event scene interface.

export type Vec3 = [number, number, number];
export type MjQuat = [number, number, number, number];            // w,x,y,z

export interface OlyrJoint { type: 'free' | 'ball' | 'slide' | 'hinge'; qposadr: number; axis: Vec3; pos: Vec3 }
export interface OlyrGeom { name: string; type: 'mesh'|'box'|'sphere'|'capsule'|'cylinder'|'ellipsoid'|'plane';
  size: number[]; pos: Vec3; quat: MjQuat; rgba: [number, number, number, number]; mesh?: string; group?: number; contype?: number }
export interface OlyrBody { id: number; name: string; parent: number; pos: Vec3; quat: MjQuat;
  joints: OlyrJoint[]; geoms: OlyrGeom[]; role: 'robot' | 'equipment' }
export interface OlyrMark { t: number; kind: string; pos?: Vec3; value?: number; label?: string }
export interface OlyrHeader { format: 'olyr'; version: 1;
  event: { id: string; name: string; category: string; unit: 'm' | 's'; higher_is_better: boolean };
  seed: number;
  agent: { id: string; display_name: string; provider: string; policy_name: string;
           source: 'agent_submission' | 'baseline' | 'harbor_solution'; preview: boolean };
  result: { valid: boolean; raw_score: number; medal: string; normalized_score: number | null;
            fouls: { t: number; code: string; message: string }[]; metrics: Record<string, unknown> };
  timing: { dt: number; n_frames: number; t0: number };
  sync: { t_start: number; t_gun?: number };
  marks: OlyrMark[];
  model: { nq: number; bodies: OlyrBody[] };
  static_geoms: OlyrGeom[];
  cameras: { name: string; pos: Vec3; quat: MjQuat; fovy: number; mode: string; target?: string }[];
  physics: Record<string, unknown> }
export interface Replay { header: OlyrHeader; frames: Float32Array; nq: number; nFrames: number; dt: number; source: string }

export interface BodyPoses { pos: Float64Array; quat: Float64Array }     // per body id: 3 / 4 (w,x,y,z)

export type QualityTier = 'ultra' | 'high' | 'medium' | 'low';
export interface TeamStyle { id: string; name: string; primary: string; secondary: string; logo: string | null }
export interface EntrantInfo { replay: Replay; team: TeamStyle; displayName: string; lane: number; bib: number }

export interface StageContext {
  renderer: import('three/webgpu').WebGPURenderer; scene: import('three/webgpu').Scene;
  camera: import('three/webgpu').PerspectiveCamera; tier: QualityTier;
  clock: import('./clock').BroadcastClock; bus: import('./bus').Bus;
  loadGLTF(url: string): Promise<import('three/examples/jsm/loaders/GLTFLoader.js').GLTF>;
}

export interface KeyMoment { T: number; kind: 'gun'|'takeoff'|'release'|'landing'|'finish'|'clearance'|'split'|'foul'|string;
  entrant?: number; pos?: Vec3 }
export type CameraRigId = 'wide'|'rail'|'low_start'|'overhead'|'follow'|'orbit'|'underwater'|'photo_finish'|'implement'|'free';
export interface ShotPlan { keyMoments: KeyMoment[]; preferred: CameraRigId[]; trackLength?: [number, number];
  /** optional (throws): implements to follow with the 'implement' rig */
  implements?: ImplementHint[] }

export interface EventScene {
  id: string;
  maxLanes: number;
  environment: 'stadium' | 'aquatics' | 'velodrome' | 'outdoor';
  build(ctx: StageContext, entrants: import('../entrants/entrant').Entrant[]): Promise<void>;
  laneTransform(index: number, count: number): import('three/webgpu').Matrix4;
  equipmentFactory?(body: OlyrBody): import('three/webgpu').Object3D | null;  // detailed implement, driven by FK
  update(T: number, dt: number): void;
  shots(): ShotPlan;
  dispose(): void;
  /** optional: see EventSceneExtras */
  starterAnchor?(entrants: import('../entrants/entrant').Entrant[]): StarterAnchor | null;
  /** optional: see EventSceneExtras */
  fieldBounds?(entrants: import('../entrants/entrant').Entrant[]): FieldBounds;
  /** optional: see EventSceneExtras */
  cameraRig?(rig: string, T: number, dt: number, camera: import('three/webgpu').PerspectiveCamera): boolean;
}

// ---------------------------------------------------------------------------
// Event modules and the replay index.

/**
 * Default export of `web/src/events/<event_id>/index.ts`. Called once per scene build
 * with the event id, so one module can serve several ids (e.g. the generic fallback).
 */
export type EventSceneFactory = (eventId: string) => EventScene;

/** One row of `replays/index.json` (written by scripts/record_replays.py). */
export interface IndexEntry {
  event: string; agent_id: string; display_name: string; provider: string;
  source: OlyrHeader['agent']['source']; preview: boolean; seed: number; valid: boolean;
  raw_score: number; unit: 'm' | 's'; medal: string; normalized_score: number | null;
  featured?: boolean; path: string; bytes: number;
}

// ---------------------------------------------------------------------------
// Optional event scene hooks (starter, field bounds, camera rigs, implements).

/** Where the start official stands and how the start is signalled (EventScene.starterAnchor). */
export interface StarterAnchor {
  /** world position of the official's feet (Z-up, meters) */
  pos: Vec3;
  /** heading in radians about +Z (0 = facing +X) */
  yaw: number;
  /** gun for track, horn for swimming/cycling, flag for field events */
  signal: 'gun' | 'horn' | 'flag';
  /** the ground under the anchor is the scene's own venue, wider than the replay's static geoms */
  venueGround?: boolean;
}

/** Axis-aligned bounds of the field of play for all lanes (EventScene.fieldBounds), world frame. */
export interface FieldBounds { min: Vec3; max: Vec3 }

/** Optional EventScene extensions read by the stage environment, director and starter. */
export interface EventSceneExtras {
  starterAnchor?(entrants: import('../entrants/entrant').Entrant[]): StarterAnchor | null;
  fieldBounds?(entrants: import('../entrants/entrant').Entrant[]): FieldBounds;
  /**
   * Event-specific camera rig. The director calls it with the rig it is about to render (the
   * requested id, or its own pick); returning true means the scene placed `camera` for
   * broadcast time T and the director skips its own rig for this frame.
   */
  cameraRig?(rig: string, T: number, dt: number, camera: import('three/webgpu').PerspectiveCamera): boolean;
}

/**
 * Director hint for following a thrown implement (ShotPlan.implements). Times are broadcast
 * T; `body` names the header body to track (e.g. 'javelin', 'discus', 'hammer_head',
 * 'shot_ball'); `landing` is the world-space landing mark when the implement lands.
 */
export interface ImplementHint { entrant: number; body: string; from: number; to: number; landing?: Vec3 }

