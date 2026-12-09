// Pool geometry for the swimming scene, derived from the replay header so the dressing
// matches the physics exactly: water surface at physics.water_z, pool floor at z = 0,
// start wall face at physics.start_wall_x, touch-pad face from the finish_touch_pad geom,
// 2.5 m lanes (physics.lane_width). The recorded lane is centred on y = 0; the broadcast
// pool always has 8 lanes and entrants take the centre lanes.
import type { OlyrGeom, OlyrHeader } from '../../core/types';

export const POOL_LANES = 8;

export interface PoolLayout {
  /** world z of the still water surface */
  waterZ: number;
  /** world z of the pool floor */
  floorZ: number;
  /** world z of the deck / coping top */
  deckZ: number;
  /** lane pitch (m) */
  laneWidth: number;
  /** race distance (m) */
  length: number;
  /** x of the start wall face (water side) */
  startX: number;
  /** x of the finish wall face (behind the touch pads) */
  endX: number;
  /** x of the touch-pad face, where a finish is timed */
  padX: number;
  /** touch pad: centre z, half height, half width (y), half thickness (x) */
  pad: { z: number; hz: number; hy: number; hx: number };
  /** start block: centre x/z and half extents */
  block: { x: number; z: number; hx: number; hy: number; hz: number };
  /** half width of the pool (y) for all lanes plus the wall margin */
  halfWidth: number;
  /** distance from the outer lane rope to the side wall */
  wallMargin: number;
  /** x of the backstroke flag lines */
  flagX: number[];
  /** z of the flag wire */
  flagWireZ: number;
  /** x of the deck distance marks, with their colours */
  deckMarks: { x: number; rgba: [number, number, number, number] }[];
}

function geom(statics: OlyrGeom[], name: string): OlyrGeom | undefined {
  return statics.find((g) => g.name === name);
}

function num(v: unknown, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

/** Pool layout from a swimming replay header (defaults match the benchmark's 25 m pool). */
export function poolLayout(header?: Pick<OlyrHeader, 'physics' | 'static_geoms'>): PoolLayout {
  const physics = header?.physics ?? {};
  const statics = header?.static_geoms ?? [];
  const waterZ = num(physics.water_z, 1.4);
  const laneWidth = num(physics.lane_width, 2.5);
  const length = num(physics.pool_length, 25);
  const startX = num(physics.start_wall_x, -0.3);
  const finishWall = geom(statics, 'finish_wall');
  const endX = finishWall ? finishWall.pos[0] - finishWall.size[0] : 25.13;
  const deckZ = finishWall ? finishWall.pos[2] + finishWall.size[2] : 1.64;
  const padG = geom(statics, 'finish_touch_pad');
  const pad = padG
    ? { z: padG.pos[2], hz: padG.size[2], hy: padG.size[1], hx: padG.size[0] }
    : { z: 1.32, hz: 0.36, hy: 1.12, hx: 0.025 };
  const padX = padG ? padG.pos[0] - padG.size[0] : 25.08;
  const blockG = geom(statics, 'start_block');
  const block = blockG
    ? { x: blockG.pos[0], z: blockG.pos[2], hx: blockG.size[0], hy: blockG.size[1], hz: blockG.size[2] }
    : { x: -0.6, z: 1.8, hx: 0.28, hy: 0.28, hz: 0.16 };
  const rope0 = geom(statics, 'lane_rope_cable_0');
  const water = geom(statics, 'water_surface');
  // the recorded pool: outer rope 0.25 m inside the side wall
  const wallMargin = rope0 && water ? Math.max(0.05, water.size[1] - Math.abs(rope0.pos[1])) : 0.25;
  const flagX = [
    ...new Set(statics.filter((g) => /^flag_wire_/.test(g.name)).map((g) => g.pos[0])),
  ].sort((a, b) => a - b);
  const wire = geom(statics, `flag_wire_${flagX[0] ?? 5}`);
  const deckMarks = statics
    .filter((g) => /^deck_mark_\d+_l$/.test(g.name))
    .map((g) => ({ x: g.pos[0], rgba: g.rgba }))
    .sort((a, b) => a.x - b.x);
  return {
    waterZ,
    floorZ: 0,
    deckZ,
    laneWidth,
    length,
    startX,
    endX,
    padX,
    pad,
    block,
    halfWidth: (POOL_LANES * laneWidth) / 2 + wallMargin,
    wallMargin,
    flagX: flagX.length ? flagX : [5, length - 5],
    flagWireZ: wire ? wire.pos[2] : 3.45,
    deckMarks: deckMarks.length
      ? deckMarks
      : [5, 10, 15, 20].map((x) => ({ x, rgba: [0.9, 0.2, 0.2, 1] as [number, number, number, number] })),
  };
}

/** First pool lane (0-based slot) used by `count` entrants: they fill the centre lanes. */
export function firstSlot(count: number, lanes = POOL_LANES): number {
  const n = Math.max(1, Math.min(lanes, count));
  return Math.floor((lanes - n) / 2);
}

/** y of the centre of pool lane slot `s` (slot 0 is lane 1, at +y). */
export function slotY(slot: number, laneWidth: number, lanes = POOL_LANES): number {
  return ((lanes - 1) / 2 - slot) * laneWidth;
}

/** Pool lane slot for entrant `index` of `count`. */
export function entrantSlot(index: number, count: number, lanes = POOL_LANES): number {
  return firstSlot(count, lanes) + index;
}

/** y of each lane rope, including the two along the side walls. */
export function ropeYs(laneWidth: number, lanes = POOL_LANES): number[] {
  return Array.from({ length: lanes + 1 }, (_, k) => (lanes / 2 - k) * laneWidth);
}

/**
 * Lane number painted on pool lane slot `s` when `count` entrants race. Entrant i swims in
 * lane i + 1 (the number on its bib and in every graphic), so the numbering runs on from
 * there across the empty outer slots, like the 0-9 lanes of a 10-lane Olympic pool; a slot
 * that would fall outside 0..9 carries no number (null).
 */
export function slotLabel(s: number, count: number, lanes = POOL_LANES): number | null {
  const n = s - firstSlot(Math.min(count, lanes), lanes) + 1;
  return n >= 0 && n <= 9 ? n : null;
}
