// Shared water-module types (swimming pool, triathlon open water).
import type { QualityTier } from '../core/types';

/** Axis-aligned rectangle of water surface in world xy (Z-up). */
export interface WaterRect {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export interface WaterLook {
  /** absorption per metre of water (r, g, b) - higher absorbs faster */
  absorption: [number, number, number];
  /** colour scattered back by the water body (linear rgb) */
  scatter: [number, number, number];
  /** underwater fog colour (linear rgb) */
  fog: [number, number, number];
  /** underwater fog density (1/m) */
  fogDensity: number;
  /** amplitude multiplier for the procedural wind waves */
  chop: number;
}

export interface WaterOptions {
  /** world z of the still surface */
  level: number;
  /** surface extent */
  rect: WaterRect;
  /** world z of the bottom (caustics and underwater fx fade below it) */
  floorZ?: number;
  tier: QualityTier;
  /** ripple-sim cell size (m) */
  cell?: number;
  /** rows that absorb waves (lane ropes) */
  dampLinesY?: number[];
  look?: Partial<WaterLook>;
  /**
   * Environment (PMREM) of what is above the water, seen through Snell's window from
   * below: the refracted ray samples it, so the whole hall compresses into the window.
   */
  windowEnv?: import('three/webgpu').Texture | null;
}

/** A clear, chlorinated competition pool. */
export const POOL_LOOK: WaterLook = {
  absorption: [0.62, 0.19, 0.11],
  scatter: [0.002, 0.04, 0.075],
  fog: [0.01, 0.1, 0.15],
  fogDensity: 0.075,
  chop: 1,
};

export interface WaterTierSettings {
  /** reflector render scale, 0 = no planar reflection */
  reflection: number;
  /** surface mesh segments per metre (vertex displacement) */
  segmentsPerMetre: number;
  /** ripple-sim cell size (m) */
  cell: number;
  /** ripple-sim steps per second of broadcast time */
  simRate: number;
  /** particle budget multiplier */
  particles: number;
  /** caustics texture size */
  caustics: number;
}

export function waterTier(tier: QualityTier): WaterTierSettings {
  switch (tier) {
    case 'ultra':
      return { reflection: 0.75, segmentsPerMetre: 10, cell: 0.035, simRate: 60, particles: 1, caustics: 1024 };
    case 'high':
      return { reflection: 0.42, segmentsPerMetre: 6, cell: 0.04, simRate: 60, particles: 1, caustics: 512 };
    case 'medium':
      return { reflection: 0.35, segmentsPerMetre: 3, cell: 0.05, simRate: 60, particles: 0.6, caustics: 512 };
    default:
      return { reflection: 0, segmentsPerMetre: 1, cell: 0.08, simRate: 30, particles: 0.35, caustics: 256 };
  }
}
