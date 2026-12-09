// Per-event settings for the four throwing events. Geometry comes from the replay header
// (static_geoms + physics); this table only holds look and layout choices.
import type { ImplementSpec, SpacingRule } from './flight';

export type ThrowsEventId = 'javelin_throw' | 'discus_throw' | 'hammer_throw' | 'shot_put';

export interface CageSpec {
  /** extra decorative posts (degrees about the circle centre) added to the header's */
  extraPostAngles: number[];
  /** cage height (m) used when the header posts are missing */
  height: number;
}

export interface ThrowsConfig {
  id: ThrowsEventId;
  layout: 'runway' | 'circle';
  implement: ImplementSpec;
  spacing: SpacingRule;
  cage: CageSpec | null;
  /** landing divot footprint (m): along the flight, across */
  divot: [number, number];
  /** trail ribbon half... full width at the head (m) */
  trailWidth: number;
  /** how many debris chunks a landing throws up */
  debris: number;
  /** label line height (m) at the landing marker */
  labelHeight: number;
  /** grass stripe width (m) */
  stripe: number;
  /** apron colour around circles (synthetic surface) */
  apron: string;
  /** distance-board spacing along the featured sector (m) */
  boardStep: number;
}

export const THROWS: Record<ThrowsEventId, ThrowsConfig> = {
  javelin_throw: {
    id: 'javelin_throw',
    layout: 'runway',
    implement: { body: 'javelin', offset: [0, 0, 0], contactZ: 0.12, ballistic: true },
    spacing: { min: 4.5, max: 10, margin: 1.0 },
    cage: null,
    divot: [0.34, 0.1],
    trailWidth: 0.05,
    debris: 34,
    labelHeight: 0.95,
    stripe: 1.5,
    apron: '#7c2c20',
    boardStep: 5,
  },
  discus_throw: {
    id: 'discus_throw',
    layout: 'circle',
    implement: { body: 'discus', offset: [0, 0, 0], contactZ: 0.06 },
    spacing: { min: 5.5, max: 14, margin: 1.2 },
    cage: { extraPostAngles: [], height: 2.6 },
    divot: [0.5, 0.22],
    trailWidth: 0.07,
    debris: 40,
    labelHeight: 1.1,
    stripe: 1.75,
    apron: '#7c2c20',
    boardStep: 10,
  },
  hammer_throw: {
    id: 'hammer_throw',
    layout: 'circle',
    implement: { body: 'hammer_head', offset: [0, 0, 0], preReleaseTail: 0.32, contactZ: 0.07 },
    spacing: { min: 6.0, max: 14, margin: 1.2 },
    cage: { extraPostAngles: [82, -82], height: 2.8 },
    divot: [0.46, 0.34],
    trailWidth: 0.075,
    debris: 52,
    labelHeight: 1.1,
    stripe: 1.75,
    apron: '#7c2c20',
    boardStep: 10,
  },
  shot_put: {
    id: 'shot_put',
    layout: 'circle',
    implement: { body: 'shot_ball', offset: [0, 0, 0], contactZ: 0.07 },
    spacing: { min: 4.0, max: 10, margin: 1.0 },
    cage: null,
    divot: [0.3, 0.27],
    trailWidth: 0.07,
    debris: 46,
    labelHeight: 0.9,
    stripe: 1.25,
    apron: '#7c2c20',
    boardStep: 5,
  },
};
