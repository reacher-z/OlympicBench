// Where the start official stands. EventScene.starterAnchor wins when the event scene
// provides one; otherwise the stand goes beside lane 1 (lane index 0, the +y side), level
// with or just ahead of the start, derived from where the entrants are at the start signal,
// the event's start/foul line facts and the header's static geoms (stand height, no water).
import { Matrix4, Quaternion, Vector3 } from 'three/webgpu';
import { geomHalfExtents } from '../core/geoms';
import type { OlyrGeom, StarterAnchor, Vec3 } from '../core/types';
import { type StartSignal, anchorKind } from './signal';

export interface AnchorInput {
  eventId: string;
  signal: StartSignal;
  /** world position of each entrant's root (pelvis) at broadcast T = 0, lane order */
  roots: Vec3[];
  /** world transform of each lane (EventScene.laneTransform), lane order */
  lanes: Matrix4[];
  /** header static geoms (lane-local frame) */
  statics: OlyrGeom[];
  /** header physics facts (start_x, start_wall_x, takeoff_line_x, foul_line_x, water_z, ...) */
  physics: Record<string, unknown>;
}

export interface ResolvedAnchor extends StarterAnchor {
  /** height of the stand's deck above the ground it stands on (m) */
  standHeight: number;
  /** ground height under the stand (m) */
  groundZ: number;
}

const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);

/** Lane-local x of the start / foul / takeoff line, from physics facts or named static geoms. */
export function startLineX(signal: StartSignal, physics: Record<string, unknown>, statics: OlyrGeom[]): number | undefined {
  const keys =
    signal === 'gun'
      ? ['start_x']
      : signal === 'horn' || signal === 'beep'
        ? ['start_wall_x', 'start_x']
        : ['takeoff_line_x', 'foul_line_x', 'bar_x', 'start_x'];
  for (const k of keys) {
    const v = num(physics[k]);
    if (v !== undefined) return v;
  }
  const re =
    signal === 'flag' ? /takeoff|foul|toe_board|stop_board|circle|throwing_arc|bar|standard/ : /start_line|start_wall|start_block|start/;
  const hits = statics.filter((g) => re.test(g.name)).map((g) => g.pos[0]);
  return hits.length ? hits.reduce((a, b) => a + b, 0) / hits.length : undefined;
}

const tmpQ = new Quaternion();
const tmpV = new Vector3();
const tmpP = new Vector3();
const IDENTITY = [new Matrix4()];

/** Geoms big and flat enough to put a stand on (decks, floors), not posts, tapes or water. */
function standable(g: OlyrGeom): boolean {
  if (/water|laser|tape|beacon|rope|buoy|cable|net|marker|flag/.test(g.name)) return false;
  if ((g.rgba?.[3] ?? 1) < 0.95) return false;
  if (g.type === 'plane') return true;
  if (g.type !== 'box') return false;
  return g.size[0] >= 0.35 && g.size[1] >= 0.35 && g.pos[2] + g.size[2] < 3;
}

/** Lane pitch (m) of a lane layout along y. */
function pitchOf(lanes: Matrix4[]): number {
  if (lanes.length < 2) return Infinity;
  const a = new Vector3().setFromMatrixPosition(lanes[0]);
  const b = new Vector3().setFromMatrixPosition(lanes[1]);
  return Math.abs(a.y - b.y) || Infinity;
}

/**
 * Lane frames a static geom is drawn in: once for field-wide geoms (planes, anything as wide
 * as a lane), else one copy per lane (GenericEventScene.isFieldWide).
 */
function framesOf(g: OlyrGeom, lanes: Matrix4[], pitch: number): Matrix4[] {
  if (!lanes.length || lanes.length === 1) return lanes.length ? lanes : IDENTITY;
  if (g.type === 'plane' || geomHalfExtents(g)[1] >= pitch * 0.95) return IDENTITY;
  return lanes;
}

interface Placed {
  m: Matrix4;
  inv: Matrix4;
}
const placed = new WeakMap<OlyrGeom, WeakMap<Matrix4, Placed>>();

/** World transform (lane * T(pos) * R(quat)) of a geom copy and its inverse, cached. */
function placement(g: OlyrGeom, lane: Matrix4): Placed {
  let byLane = placed.get(g);
  if (!byLane) placed.set(g, (byLane = new WeakMap()));
  let p = byLane.get(lane);
  if (!p) {
    tmpQ.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    const m = new Matrix4().compose(tmpP.set(g.pos[0], g.pos[1], g.pos[2]), tmpQ, tmpV.set(1, 1, 1)).premultiply(lane);
    p = { m, inv: m.clone().invert() };
    byLane.set(lane, p);
  }
  return p;
}

const tmpL = new Vector3();

/** Top z of a geom at world (x, y) under a lane transform, or -Infinity if outside it. */
function topAt(g: OlyrGeom, lane: Matrix4, x: number, y: number): number {
  const { m, inv } = placement(g, lane);
  const local = tmpL.set(x, y, 0).applyMatrix4(inv);
  const hx = g.type === 'plane' ? (g.size[0] > 0 ? g.size[0] : 1e6) : g.size[0];
  const hy = g.type === 'plane' ? (g.size[1] > 0 ? g.size[1] : 1e6) : g.size[1];
  if (Math.abs(local.x) > hx || Math.abs(local.y) > hy) return -Infinity;
  const hz = g.type === 'plane' ? 0 : g.size[2];
  // world z of the top face above (x, y): intersect the vertical line with the local top plane
  return local.setZ(hz).applyMatrix4(m).z;
}

interface Surface {
  z: number;
  geom: OlyrGeom | null;
}

/** Highest standable surface at world (x, y) and the geom it belongs to. */
function surfaceAt(statics: OlyrGeom[], lanes: Matrix4[], x: number, y: number): Surface {
  const pitch = pitchOf(lanes);
  let best: Surface = { z: -Infinity, geom: null };
  for (const g of statics) {
    if (!standable(g)) continue;
    for (const lane of framesOf(g, lanes, pitch)) {
      const z = topAt(g, lane, x, y);
      if (z > best.z) best = { z, geom: g };
    }
  }
  return Number.isFinite(best.z) ? best : { z: 0, geom: null };
}

/** Highest standable surface at world (x, y) over the drawn copies of the static geoms. */
export function groundHeightAt(statics: OlyrGeom[], lanes: Matrix4[], x: number, y: number): number {
  return surfaceAt(statics, lanes, x, y).z;
}

/** True when (x, y) is over a pit, a mat, a cage, pool water or the pool basin. */
export function blockedAt(statics: OlyrGeom[], lanes: Matrix4[], x: number, y: number, physics: Record<string, unknown>): boolean {
  const pitch = pitchOf(lanes);
  const waterZ = num(physics.water_z);
  for (const g of statics) {
    const pit = g.type === 'box' && /pit|sand|mat|landing|cage|net/.test(g.name);
    const water = waterZ !== undefined && /water/.test(g.name);
    if (!pit && !water) continue;
    for (const lane of framesOf(g, lanes, pitch)) if (topAt(g, lane, x, y) > -Infinity) return true;
  }
  if (waterZ === undefined) return false;
  // a pool: the dry deck is above the water line, the basin floor (pool_* below it) is not
  const s = surfaceAt(statics, lanes, x, y);
  if (s.z >= waterZ - 0.05) return false;
  return s.geom === null || /pool|basin|tank/.test(s.geom.name) || !statics.some((g) => /water/.test(g.name));
}

const STAND_W = 0.9; // along the facing direction
const STAND_D = 0.84;

/**
 * Points of the stand's footprint (world xy): centre, deck corners and edge midpoints, and
 * the back of the steps on a tall stand. Local x is the facing direction (yaw).
 */
export function standFootprint(x: number, y: number, yaw: number, standHeight: number): [number, number][] {
  const hx = STAND_W / 2;
  const hy = STAND_D / 2;
  const local: [number, number][] = [
    [0, 0],
    [hx, hy],
    [hx, -hy],
    [-hx, hy],
    [-hx, -hy],
    [hx, 0],
    [-hx, 0],
    [0, hy],
    [0, -hy],
  ];
  const nSteps = standHeight > 0.3 ? Math.max(1, Math.round(standHeight / 0.17) - 1) : 0;
  if (nSteps > 0) {
    const back = -hx - 0.2 - (nSteps - 1) * 0.2;
    local.push([back, STAND_D * 0.3], [back, -STAND_D * 0.3]);
  }
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return local.map(([u, v]) => [x + c * u - s * v, y + s * u + c * v]);
}

/** Every footprint point is dry, standable and level with the centre (within 3 cm). */
export function footprintSupported(
  statics: OlyrGeom[],
  lanes: Matrix4[],
  physics: Record<string, unknown>,
  x: number,
  y: number,
  yaw: number,
  standHeight: number,
): boolean {
  const pts = standFootprint(x, y, yaw, standHeight);
  const z0 = groundHeightAt(statics, lanes, x, y);
  for (const [px, py] of pts) {
    if (blockedAt(statics, lanes, px, py, physics)) return false;
    if (Math.abs(groundHeightAt(statics, lanes, px, py) - z0) > 0.03) return false;
  }
  return true;
}

const STAND_HEIGHT: Record<StartSignal, number> = { gun: 0.5, horn: 0.18, beep: 0.3, flag: 0.18 };
/** how far outside lane 1's edge the stand goes */
const SIDE_CLEARANCE: Record<StartSignal, number> = { gun: 1.25, horn: 0.75, beep: 1.1, flag: 1.0 };
/** stand x relative to the start/foul line (+ = ahead, toward the finish / landing area) */
const AHEAD: Record<StartSignal, number> = { gun: 2.6, horn: -0.55, beep: 1.6, flag: 0.9 };

/**
 * Fallback anchor beside lane 1. Lanes are laid out along -y (lane 0 at the largest y), so
 * "beside lane 1" is the +y side; the official faces back toward the middle of the start.
 * The whole stand footprint (deck and steps) must rest on dry, level ground.
 */
export function fallbackAnchor(input: AnchorInput): ResolvedAnchor {
  const { signal, roots, lanes, statics, physics } = input;
  const n = Math.max(roots.length, lanes.length, 1);
  const laneY = (i: number) => (lanes[i] ? new Vector3().setFromMatrixPosition(lanes[i]).y : (roots[i]?.[1] ?? 0));
  const ys = Array.from({ length: n }, (_, i) => laneY(i));
  const pitch = n > 1 ? Math.abs(ys[0] - ys[1]) || 1.22 : num(physics.lane_width) ?? 1.22;
  const lane0 = lanes[0] ?? new Matrix4();
  const lineLocal = startLineX(signal, physics, statics);
  const robotX = roots.length ? roots.reduce((a, r) => a + r[0], 0) / roots.length : 0;
  const lineX = lineLocal !== undefined ? new Vector3(lineLocal, 0, 0).applyMatrix4(lane0).x : robotX;
  const yTop = Math.max(...ys);
  const yMid = ys.reduce((a, b) => a + b, 0) / ys.length;
  const halfLane = Math.max(0.6, Math.min(pitch, 3) * 0.5);
  const standHeight = STAND_HEIGHT[signal];
  // face the middle of the start (gun/horn) or lane 1's line (flag official)
  const tx = signal === 'flag' ? lineX - 0.6 : Math.min(lineX, robotX) + (signal === 'gun' ? 0.4 : 0);
  const ty = signal === 'flag' ? yTop : yMid;
  const facing = (px: number, py: number) => Math.atan2(ty - py, tx - px);

  const x0 = lineX + AHEAD[signal];
  const y0 = yTop + halfLane + SIDE_CLEARANCE[signal];
  // the athletes' start surface (track, pool deck, start pontoon): the official stands level
  // with it where he can
  let startZ = -Infinity;
  for (let dx = -1; dx <= 1.001; dx += 0.25) startZ = Math.max(startZ, groundHeightAt(statics, lanes, lineX + dx, yTop));
  // candidates round the preferred spot, nearest (and level with the start) first; the
  // first whose whole footprint is supported wins
  const cands: { x: number; y: number; score: number }[] = [];
  const back = signal === 'horn' || signal === 'beep' ? -1 : 1;
  for (let i = -15; i <= 15; i++) {
    for (let j = -3; j <= 24; j++) {
      const x = x0 + i * 0.1;
      const y = y0 + j * 0.2;
      if (y < yTop + halfLane * 0.6) continue;
      const z = groundHeightAt(statics, lanes, x, y);
      const score = Math.hypot((x - x0) * (i * back > 0 ? 1.4 : 1), y - y0) + 1.5 * Math.abs(z - startZ);
      cands.push({ x, y, score });
    }
  }
  cands.sort((a, b) => a.score - b.score);
  let x = x0;
  let y = y0;
  let yaw = facing(x0, y0);
  // the stand turns toward the start, or squares up with the deck it stands on
  search: for (const c of cands) {
    const f = facing(c.x, c.y);
    for (const a of [f, Math.round(f / (Math.PI / 2)) * (Math.PI / 2)]) {
      if (footprintSupported(statics, lanes, physics, c.x, c.y, a, standHeight)) {
        x = c.x;
        y = c.y;
        yaw = a;
        break search;
      }
    }
  }
  const groundZ = groundHeightAt(statics, lanes, x, y);
  return { pos: [x, y, groundZ + standHeight], yaw, signal: anchorKind(signal), standHeight, groundZ };
}

/**
 * Resolves the anchor: the scene's own (stand height inferred from the ground under it) or
 * the fallback. Returns null only when there is nothing on stage to start.
 */
export function resolveAnchor(sceneAnchor: StarterAnchor | null | undefined, input: AnchorInput): ResolvedAnchor | null {
  if (!input.roots.length && !input.lanes.length) return null;
  if (sceneAnchor) {
    const groundZ = groundHeightAt(input.statics, input.lanes, sceneAnchor.pos[0], sceneAnchor.pos[1]);
    const standHeight = Math.max(0, Math.min(1.2, sceneAnchor.pos[2] - groundZ));
    const [x, y] = sceneAnchor.pos;
    if (input.statics.length && !sceneAnchor.venueGround && !footprintSupported(input.statics, input.lanes, input.physics, x, y, sceneAnchor.yaw, standHeight)) {
      console.warn(`[starter] ${input.eventId}: the scene's starter anchor is not fully on dry, level ground in the replay's static geoms`);
    }
    return { ...sceneAnchor, pos: [...sceneAnchor.pos] as Vec3, standHeight, groundZ: sceneAnchor.pos[2] - standHeight };
  }
  return fallbackAnchor(input);
}
