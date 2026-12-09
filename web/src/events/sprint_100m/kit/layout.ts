// Home-straight layout shared by sprint_100m, hurdles_110m and race_walk.
//
// The recorded attempt runs in lane 4 of an 8-lane straight: lane k is centred at
// y = (4 - k) * w (lane 1 on the infield side, +y; lane 8 nearest the main stand, -y), so
// the replay's own lane lines (y = ±w/2) are lane 4's lines and every lane transform is a
// whole number of lanes. N entrants take the N middle lanes, exactly like a seeded final.
import type { OlyrGeom, OlyrHeader } from '../../../core/types';

export const TRACK_LANES = 8;
/** lane of the recorded attempt (y = 0) */
export const RECORDED_LANE = 4;

export interface StraightSpec {
  /** lane width (m), from header physics.lane_width */
  laneWidth: number;
  /** start line x (m) */
  startX: number;
  /** finish line x (m) */
  finishX: number;
  /** start / finish line half widths along x, from the header geoms */
  startHalf: number;
  finishHalf: number;
}

/** First lane (1-based) used by `count` entrants centred on the 8-lane straight. */
export function firstLane(count: number, lanes = TRACK_LANES): number {
  const n = Math.max(1, Math.min(lanes, count));
  return Math.floor((lanes - n) / 2) + 1;
}

/** Lane number (1-based) of entrant `index` out of `count`. */
export function laneNumber(index: number, count: number, lanes = TRACK_LANES): number {
  return firstLane(count, lanes) + index;
}

/** World y of a lane's centre line. */
export function laneCenterY(lane: number, width: number): number {
  return (RECORDED_LANE - lane) * width + 0; // + 0 turns -0 into 0
}

/** y of the infield edge of lane 1 and the outer edge of lane 8. */
export function trackEdges(width: number, lanes = TRACK_LANES): { inner: number; outer: number } {
  return { inner: (RECORDED_LANE - 0.5) * width, outer: (RECORDED_LANE - lanes - 0.5) * width };
}

/** Lane (1..lanes) containing world y, or 0 outside the lanes. */
export function laneAt(y: number, width: number, lanes = TRACK_LANES): number {
  const k = Math.floor(RECORDED_LANE + 0.5 - y / width);
  return k >= 1 && k <= lanes ? k : 0;
}

const num = (v: unknown, fallback: number) => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);

/** Reads the straight from a track replay header (physics block + start/finish geoms). */
export function straightFromHeader(header: OlyrHeader | undefined, defaults: { laneWidth: number; finishX: number }): StraightSpec {
  const phys = (header?.physics ?? {}) as Record<string, unknown>;
  const geoms = header?.static_geoms ?? [];
  const start = geoms.find((g) => g.name === 'start_line');
  const finish =
    geoms.find((g) => g.name === 'finish_line') ??
    geoms.find((g) => g.type === 'box' && /^dist_mark_/.test(g.name) && Math.abs(g.pos[0] - num(phys.finish_x, NaN)) < 1e-6);
  return {
    laneWidth: num(phys.lane_width, defaults.laneWidth),
    startX: start ? start.pos[0] : num(phys.start_x, 0),
    finishX: finish ? finish.pos[0] : num(phys.finish_x, defaults.finishX),
    startHalf: start ? start.size[0] : 0.025,
    finishHalf: finish ? finish.size[0] : 0.025,
  };
}

/** A flat painted mark (a box geom no thicker than a coat of paint). */
export interface PaintRect {
  name: string;
  cx: number;
  cy: number;
  hx: number;
  hy: number;
  rgb: [number, number, number];
  alpha: number;
  /** repeated in every lane (y is lane-local) */
  perLane: boolean;
}

export type StaticRole =
  | 'base' // the replay's own track/floor surfaces: replaced by the procedural track
  | 'lane_line' // drawn as the 8-lane line pattern
  | 'paint' // a painted mark
  | 'blocks' // starting block parts
  | 'marker' // distance marker / pylon beside the lane
  | 'finish_post' // finish posts, beacons, laser posts and the finish gantry
  | 'skip'; // decorative props replaced by the scene (finish tape, laser plane)

const FLAT = 0.0045;

export function classifyStatic(g: OlyrGeom): StaticRole {
  const n = g.name;
  if (g.type === 'plane' || /(^|_)(floor|surface)$/.test(n) || n === 'synthetic_track' || n === 'active_lane') return 'base';
  if (/^(lane_line|outer_line)/.test(n)) return 'lane_line';
  if (/^starting_block/.test(n)) return 'blocks';
  // finish_check_*: the recorded checker blocks inside the finish line; a final's finish line
  // is plain white (the photo-finish camera reads it), so they are not painted
  if (/finish_tape|laser_plane|^finish_check_/.test(n)) return 'skip';
  if (/finish_(post|beacon|laser_post|gantry)/.test(n)) return 'finish_post';
  if (/^(dist_marker|pylon)_/.test(n)) return 'marker';
  if (g.type === 'box' && g.size[2] <= FLAT) return 'paint';
  return 'skip';
}

/**
 * Painted marks from the header: lane-wide marks repeat in every lane, marks wider than a
 * lane (start/finish lines, 10 m lines) span all lanes of the straight.
 */
export function paintRects(geoms: readonly OlyrGeom[], width: number, lanes = TRACK_LANES): PaintRect[] {
  const { inner, outer } = trackEdges(width, lanes);
  const out: PaintRect[] = [];
  for (const g of geoms) {
    if (classifyStatic(g) !== 'paint' || (g.rgba?.[3] ?? 1) <= 0.001) continue;
    const hx = g.size[0];
    const hy = g.size[1];
    const rgb: [number, number, number] = [g.rgba[0], g.rgba[1], g.rgba[2]];
    const alpha = g.rgba[3];
    // a mark within the recorded lane (|y| + hy <= w/2 + line) repeats per lane
    const inLane = Math.abs(g.pos[1]) + hy <= width / 2 + 0.03;
    const spansLane = hy >= width * 0.45;
    if (inLane && !spansLane) {
      out.push({ name: g.name, cx: g.pos[0], cy: g.pos[1], hx, hy, rgb, alpha, perLane: true });
    } else if (spansLane) {
      // full-width line across every lane (centre of the lanes, half width to both edges)
      out.push({ name: g.name, cx: g.pos[0], cy: (inner + outer) / 2, hx, hy: (inner - outer) / 2 + 0.025, rgb, alpha, perLane: false });
    } else {
      out.push({ name: g.name, cx: g.pos[0], cy: g.pos[1], hx, hy, rgb, alpha, perLane: false });
    }
  }
  return out;
}

/** Distance markers / pylons of the header, keyed by their x (one marker per side). */
export function markerXs(geoms: readonly OlyrGeom[]): { x: number; height: number; rgb: [number, number, number] }[] {
  const seen = new Map<string, { x: number; height: number; rgb: [number, number, number] }>();
  for (const g of geoms) {
    if (classifyStatic(g) !== 'marker') continue;
    const key = g.pos[0].toFixed(3);
    if (!seen.has(key)) seen.set(key, { x: g.pos[0], height: 2 * g.size[2], rgb: [g.rgba[0], g.rgba[1], g.rgba[2]] });
  }
  return [...seen.values()].sort((a, b) => a.x - b.x);
}

/** Starting block parts of the header (lane-local). */
export function blockGeoms(geoms: readonly OlyrGeom[]): OlyrGeom[] {
  return geoms.filter((g) => classifyStatic(g) === 'blocks');
}
