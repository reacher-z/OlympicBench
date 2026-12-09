// Velodrome layout for the cycling time trial. The G1 course from the replay header
// (static_geoms + physics) is one 2*lane_half_width wide lane along +x; the venue places up
// to six copies of it side by side as the flat home straight of an oval whose turns and back
// straight are banked styling. Everything here is pure math so it is unit-tested.
import type { OlyrGeom, OlyrHeader } from '../../core/types';

export const LANE_SLOTS = 6;

export interface PaintLine {
  name: string;
  /** lane-local y (longitudinal lines) or world x (transverse marks) of the centre line */
  at: number;
  halfWidth: number;
  rgb: [number, number, number];
  alpha: number;
}

export interface Post {
  name: string;
  x: number;
  /** lane-local y */
  y: number;
  /** half extents (box) or radius/half height (cylinder) */
  size: number[];
  type: OlyrGeom['type'];
  rgb: [number, number, number];
}

export interface Course {
  laneHalfWidth: number;
  /** lane pitch = painted lane width (lanes touch) */
  pitch: number;
  startX: number;
  finishX: number;
  /** wooden deck extent along x */
  deckMinX: number;
  deckMaxX: number;
  /** longitudinal painted lines in lane-local y */
  lines: PaintLine[];
  /** transverse marks across the lane (start, 10 m marks, finish) at world x */
  marks: PaintLine[];
  /** posts beside the lane (marker posts, start posts, finish posts) */
  posts: Post[];
  /** finish gantry beam: centre height, half height, half depth along x */
  gantry: { x: number; z: number; halfZ: number; halfX: number; rgb: [number, number, number] } | null;
  /** checker blocks on the gantry: pitch along y and half height */
  checker: { pitch: number; halfZ: number; halfX: number } | null;
}

const num = (v: unknown, d: number) => (typeof v === 'number' && Number.isFinite(v) ? v : d);
const rgb = (g: OlyrGeom): [number, number, number] => [g.rgba[0], g.rgba[1], g.rgba[2]];

/** Extracts the exact course from a cycling replay header. */
export function courseFromHeader(h: Pick<OlyrHeader, 'static_geoms' | 'physics'>): Course {
  const phys = h.physics ?? {};
  const statics = h.static_geoms ?? [];
  const deck = statics.find((g) => /wood_deck/.test(g.name));
  const lhw = num(phys.lane_half_width, deck ? deck.size[1] : 1.5);
  const lines: PaintLine[] = [];
  const marks: PaintLine[] = [];
  const posts: Post[] = [];
  let gantry: Course['gantry'] = null;
  let checker: Course['checker'] = null;
  const checkers: OlyrGeom[] = [];
  for (const g of statics) {
    if (g.type === 'plane' || g === deck) continue;
    const [sx, sy, sz] = g.size;
    const paint = g.type === 'box' && sz <= 0.0035 && g.pos[2] < 0.01;
    if (paint && sx >= 5 && sy <= 0.2) {
      lines.push({ name: g.name, at: g.pos[1], halfWidth: sy, rgb: rgb(g), alpha: g.rgba[3] });
    } else if (paint && sy >= lhw * 0.9 && sx <= 0.5) {
      marks.push({ name: g.name, at: g.pos[0], halfWidth: sx, rgb: rgb(g), alpha: g.rgba[3] });
    } else if (/checker/.test(g.name)) {
      checkers.push(g);
    } else if (/gantry|beam/.test(g.name)) {
      gantry = { x: g.pos[0], z: g.pos[2], halfZ: sz, halfX: sx, rgb: rgb(g) };
    } else if (/curb/.test(g.name)) {
      // lane-edge curbs only exist for a single isolated lane; the velodrome has none
    } else if (g.type === 'box' || g.type === 'cylinder') {
      posts.push({ name: g.name, x: g.pos[0], y: g.pos[1], size: g.size, type: g.type, rgb: rgb(g) });
    }
  }
  if (checkers.length >= 2) {
    const ys = checkers.map((c) => c.pos[1]).sort((a, b) => a - b);
    checker = { pitch: Math.abs(ys[1] - ys[0]), halfZ: checkers[0].size[2], halfX: checkers[0].size[0] };
  }
  marks.sort((a, b) => a.at - b.at);
  const startX = num(phys.start_x, marks[0]?.at ?? 0);
  const finishX = num(phys.finish_x, marks[marks.length - 1]?.at ?? 60);
  const deckMinX = deck ? deck.pos[0] - deck.size[0] : Math.min(startX, 0) - 4;
  const deckMaxX = deck ? deck.pos[0] + deck.size[0] : finishX + 12;
  return { laneHalfWidth: lhw, pitch: 2 * lhw, startX, finishX, deckMinX, deckMaxX, lines, marks, posts, gantry, checker };
}

/** Slot (0 = innermost, infield side) used by entrant `index` of `count`, centred on the track. */
export function laneSlot(index: number, count: number): number {
  const n = Math.min(Math.max(1, count), LANE_SLOTS);
  return Math.floor((LANE_SLOTS - n) / 2) + Math.min(index, LANE_SLOTS - 1);
}

/** World y of a slot's lane centre: slot 0 is the infield side (+y). */
export function slotY(slot: number, pitch: number): number {
  return ((LANE_SLOTS - 1) / 2 - slot) * pitch;
}

export interface OvalParams {
  /** home straight from x0 to x1 along the inner edge */
  x0: number;
  x1: number;
  /** y of the inner edge on the home straight (infield is +y of it) */
  yIn: number;
  /** inner radius of the turns */
  radius: number;
  /** width of the laned track (u in [0, width]) */
  width: number;
  /** extra banked strip outside the lanes */
  outer: number;
  /** max banking in the turns, back straight banking, outer strip banking (rad) */
  bankTurn: number;
  bankBack: number;
  bankOuter: number;
}

export interface OvalPoint {
  x: number;
  y: number;
  z: number;
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/**
 * The velodrome oval, parameterised by s (arc length of the inner edge, 0 at the start of
 * the home straight, increasing in the riding direction +x) and u (distance across the
 * track surface from the inner edge outward; negative = cote d'azur / apron / infield).
 */
export class Oval {
  readonly p: OvalParams;
  readonly straight: number;
  readonly turn: number;
  readonly length: number;

  constructor(p: OvalParams) {
    this.p = p;
    this.straight = p.x1 - p.x0;
    this.turn = Math.PI * p.radius;
    this.length = 2 * this.straight + 2 * this.turn;
  }

  /** inner-edge point and outward horizontal normal at s */
  edge(sIn: number): { x: number; y: number; nx: number; ny: number } {
    const { x0, x1, yIn, radius: R } = this.p;
    const L = this.length;
    const s = ((sIn % L) + L) % L;
    const S = this.straight;
    const C = this.turn;
    if (s <= S) return { x: x0 + s, y: yIn, nx: 0, ny: -1 };
    if (s <= S + C) {
      const a = (s - S) / R;
      return { x: x1 + R * Math.sin(a), y: yIn + R - R * Math.cos(a), nx: Math.sin(a), ny: -Math.cos(a) };
    }
    if (s <= 2 * S + C) return { x: x1 - (s - S - C), y: yIn + 2 * R, nx: 0, ny: 1 };
    const a = (s - 2 * S - C) / R;
    return { x: x0 - R * Math.sin(a), y: yIn + R + R * Math.cos(a), nx: -Math.sin(a), ny: Math.cos(a) };
  }

  /** banking of the laned track at s (0 on the home straight: the recorded course is flat) */
  bank(sIn: number): number {
    const { bankTurn: bt, bankBack: bb } = this.p;
    const L = this.length;
    const s = ((sIn % L) + L) % L;
    const S = this.straight;
    const C = this.turn;
    if (s <= S) return 0;
    if (s <= S + C) {
      const t = (s - S) / C;
      return t < 0.5 ? bt * smooth(0, 0.42, t) : bb + (bt - bb) * smooth(1, 0.58, t);
    }
    if (s <= 2 * S + C) return bb;
    const t = (s - 2 * S - C) / C;
    return t < 0.5 ? bb + (bt - bb) * smooth(0, 0.42, t) : bt * smooth(1, 0.58, t);
  }

  /** horizontal offset and height of the surface at (s, u) */
  profile(s: number, u: number): { h: number; z: number } {
    if (u <= 0) return { h: u, z: 0 };
    const b = this.bank(s);
    const W = this.p.width;
    if (u <= W) return { h: u * Math.cos(b), z: u * Math.sin(b) };
    const b2 = Math.max(b, this.p.bankOuter);
    return { h: W * Math.cos(b) + (u - W) * Math.cos(b2), z: W * Math.sin(b) + (u - W) * Math.sin(b2) };
  }

  at(s: number, u: number, out: OvalPoint = { x: 0, y: 0, z: 0 }): OvalPoint {
    const e = this.edge(s);
    const { h, z } = this.profile(s, u);
    out.x = e.x + e.nx * h;
    out.y = e.y + e.ny * h;
    out.z = z;
    return out;
  }
}

/** Oval for a course with `slots` lanes of `pitch` (home straight = the wooden deck). */
export function ovalForCourse(c: Course, slots = LANE_SLOTS): Oval {
  const width = slots * c.pitch;
  return new Oval({
    x0: c.deckMinX,
    x1: c.deckMaxX,
    yIn: width / 2,
    radius: 24,
    width,
    outer: 3.2,
    bankTurn: (27 * Math.PI) / 180,
    bankBack: (11 * Math.PI) / 180,
    bankOuter: (17 * Math.PI) / 180,
  });
}
