// Triathlon course facts and the multi-entrant layout. Every number comes from the replay
// header (physics + static geoms, lane-local frame: course along +x, recorded lane centred
// on y = 0); the defaults are the values every recorded triathlon carries, used only when a
// fact is missing. Entrants race in parallel copies of the recorded corridor, side by side
// along y (lane 0 at +y), one glass tank lane / road lane / run lane each; arches, gantries
// and the venue span every lane.
import type { OlyrGeom, OlyrHeader } from '../../core/types';

/** Lane pitch (m): one tank (glass at +-2.34, coping to +-2.50) per lane, copings touching. */
export const TRI_PITCH = 5.0;
export const TRI_MAX_LANES = 8;

export interface Box {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  z0: number;
  z1: number;
}

export interface Course {
  waterZ: number;
  floorZ: number;
  swimStartX: number;
  swimEndX: number;
  bikeStartX: number;
  bikeEndX: number;
  runStartX: number;
  finishX: number;
  corridorHalf: number;
  /** water body of one tank (lane-local) */
  tank: Box;
  /** glass side walls: centre |y| and half thickness, top z */
  glassY: number;
  glassHalf: number;
  glassTop: number;
  /** coping: centre |y|, half width, centre z, half height */
  copingY: number;
  copingHalfW: number;
  copingZ: number;
  copingHalfH: number;
  /** start wall block (lane-local) */
  startWall: Box;
  /** T-bar x positions on the tank floor */
  tbarX: number[];
  /** buoy lines: |y| and buoy x positions with colours */
  buoyY: number;
  buoys: { x: number; y: number; red: boolean }[];
  /** swim exit ramp (centre, half extents, pitch about +y in radians) */
  ramp: { x: number; z: number; hx: number; hy: number; hz: number; pitch: number };
  t1: { carpetX0: number; carpetX1: number; archX: number; archPostY: number; archTop: number; rackX: number; rackY: number };
  road: { x0: number; x1: number; halfW: number; lineY: number; dashes: number[]; dashHalf: number; marks: { x: number; major: boolean }[]; pylons: number[]; pylonY: number };
  t2: { carpetX0: number; carpetX1: number; archX: number; archPostY: number; archTop: number; rackX: number; rackY: number };
  run: { x0: number; x1: number; halfW: number; lineYs: number[]; marks: number[] };
  finish: { x: number; postY: number; beamZ: number; beaconZ: number; tapeZ: number; laserZ: number; laserHalfZ: number };
}

const num = (v: unknown, d: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : d);

function boxOf(g: OlyrGeom | undefined, d: Box): Box {
  if (!g || g.type !== 'box') return d;
  const [cx, cy, cz] = g.pos;
  const [hx, hy, hz] = g.size;
  return { x0: cx - hx, x1: cx + hx, y0: cy - hy, y1: cy + hy, z0: cz - hz, z1: cz + hz };
}

/** Course facts from a triathlon header (any entrant: every recording shares the course). */
export function courseFromHeader(h: Pick<OlyrHeader, 'physics' | 'static_geoms'> | null | undefined): Course {
  const ph = (h?.physics ?? {}) as Record<string, unknown>;
  const geoms = h?.static_geoms ?? [];
  const by = (name: string) => geoms.find((g) => g.name === name);
  const all = (re: RegExp) => geoms.filter((g) => re.test(g.name));

  const waterZ = num(ph.water_z, 1.4);
  const water = boxOf(by('water_surface'), { x0: -0.3, x1: 12.0, y0: -2.28, y1: 2.28, z0: waterZ, z1: waterZ });
  const floor = boxOf(by('pool_floor_tile'), { x0: -0.3, x1: 12.0, y0: -2.3, y1: 2.3, z0: 0, z1: 0.004 });
  const glass = by('pool_wall_glass_left') ?? by('pool_wall_glass_right');
  const glassY = glass ? Math.abs(glass.pos[1]) : 2.34;
  const glassHalf = glass ? glass.size[1] : 0.04;
  const glassTop = glass ? glass.pos[2] + glass.size[2] : 1.5;
  const coping = by('pool_coping_left') ?? by('pool_coping_right');
  const startWall = boxOf(by('swim_start_wall'), { x0: -1.2, x1: -0.3, y0: -2.55, y1: 2.55, z0: 0, z1: 1.56 });
  const tank: Box = { x0: water.x0, x1: water.x1, y0: -(glassY - glassHalf), y1: glassY - glassHalf, z0: floor.z0, z1: waterZ };

  const buoys = all(/^swim_buoy_/)
    .map((g) => ({ x: g.pos[0], y: g.pos[1], red: g.rgba[0] > 0.8 && g.rgba[1] < 0.5 }))
    .sort((a, b) => a.y - b.y || a.x - b.x);
  const cable = by('swim_corridor_cable_0') ?? by('swim_corridor_cable_1');
  const tbarX = all(/^swim_tbar/).map((g) => g.pos[0]).sort((a, b) => a - b);

  const rampG = by('t1_swim_exit_ramp');
  const ramp = rampG
    ? { x: rampG.pos[0], z: rampG.pos[2], hx: rampG.size[0], hy: rampG.size[1], hz: rampG.size[2], pitch: 2 * Math.atan2(rampG.quat[2], rampG.quat[0]) }
    : { x: 12.25, z: 0.72, hx: 0.52, hy: 2.2, hz: 0.04, pitch: 0.9 };

  const arch = (prefix: string, dx: number) => {
    const post = by(`${prefix}_arch_post_l`) ?? by(`${prefix}_arch_post_r`);
    const beam = by(`${prefix}_arch_beam`);
    return {
      archX: post ? post.pos[0] : dx,
      archPostY: post ? Math.abs(post.pos[1]) : 2.32,
      archTop: beam ? beam.pos[2] + beam.size[2] : 3.1,
    };
  };
  const t1Carpet = boxOf(by('t1_transition_carpet'), { x0: 12.0, x1: 13.2, y0: -2.1, y1: 2.1, z0: 0, z1: 0.006 });
  const t2Carpet = boxOf(by('t2_transition_carpet'), { x0: 42.95, x1: 44.05, y0: -2.1, y1: 2.1, z0: 0, z1: 0.006 });
  const t1Rack = by('t1_rack_marker');
  const t2Rack = by('t2_rack_marker');

  const asphalt = boxOf(by('cycling_road_asphalt'), { x0: 13.0, x1: 43.2, y0: -2.15, y1: 2.15, z0: 0, z1: 0.004 });
  const roadLine = by('road_corridor_line_left') ?? by('road_corridor_line_right');
  const dashes = all(/^road_center_dash_/).map((g) => g.pos[0]).sort((a, b) => a - b);
  const dashG = by('road_center_dash_0');
  const marks = all(/^bike_mark_/)
    .map((g) => ({ x: g.pos[0], major: g.size[0] > 0.045 }))
    .sort((a, b) => a.x - b.x);
  const pylonGs = all(/^bike_pylon_/);
  const pylons = [...new Set(pylonGs.map((g) => g.pos[0]))].sort((a, b) => a - b);

  const track = boxOf(by('running_track_surface'), { x0: 43.9, x1: 62.0, y0: -2.15, y1: 2.15, z0: 0, z1: 0.004 });
  const lineYs = all(/^run_lane_line_/).map((g) => g.pos[1]).sort((a, b) => a - b);
  const runMarks = all(/^run_mark_/).map((g) => g.pos[0]).sort((a, b) => a - b);
  const fPost = by('finish_arch_post_l') ?? by('finish_arch_post_r');
  const beam = by('finish_gantry_beam');
  const beacon = by('finish_beacon_l') ?? by('finish_beacon_r');
  const tape = by('finish_tape');
  const laser = by('finish_laser_plane');
  const finishX = num(ph.finish_x, fPost?.pos[0] ?? 56);

  return {
    waterZ,
    floorZ: floor.z0,
    swimStartX: num(ph.swim_start_x, 0.8),
    swimEndX: num(ph.swim_end_x, tank.x1),
    bikeStartX: num(ph.bike_start_x, 13),
    bikeEndX: num(ph.bike_end_x, 43),
    runStartX: num(ph.run_start_x, 44),
    finishX,
    corridorHalf: num(ph.corridor_half_width, 2.0),
    tank,
    glassY,
    glassHalf,
    glassTop,
    copingY: coping ? Math.abs(coping.pos[1]) : 2.38,
    copingHalfW: coping ? coping.size[1] : 0.12,
    copingZ: coping ? coping.pos[2] : 1.52,
    copingHalfH: coping ? coping.size[2] : 0.04,
    startWall,
    tbarX: tbarX.length ? tbarX : [1, 11],
    buoyY: cable ? Math.abs(cable.pos[1]) : 2.0,
    buoys,
    ramp,
    t1: { carpetX0: t1Carpet.x0, carpetX1: t1Carpet.x1, ...arch('t1', 12.5), rackX: t1Rack?.pos[0] ?? 13, rackY: t1Rack?.pos[1] ?? 0 },
    road: {
      x0: asphalt.x0,
      x1: asphalt.x1,
      halfW: (asphalt.y1 - asphalt.y0) / 2,
      lineY: roadLine ? Math.abs(roadLine.pos[1]) : 2.0,
      dashes,
      dashHalf: dashG ? dashG.size[0] : 0.55,
      marks,
      pylons,
      pylonY: pylonGs.length ? Math.abs(pylonGs[0].pos[1]) : 2.28,
    },
    t2: { carpetX0: t2Carpet.x0, carpetX1: t2Carpet.x1, ...arch('t2', 43), rackX: t2Rack?.pos[0] ?? 43, rackY: t2Rack?.pos[1] ?? 1.65 },
    run: { x0: track.x0, x1: track.x1, halfW: (track.y1 - track.y0) / 2, lineYs: lineYs.length ? lineYs : [-2, -0.65, 0.65, 2], marks: runMarks.length ? runMarks : [44, 50, 56] },
    finish: {
      x: finishX,
      postY: fPost ? Math.abs(fPost.pos[1]) : 2.3,
      beamZ: beam ? beam.pos[2] : 2.98,
      beaconZ: beacon ? beacon.pos[2] : 3.2,
      tapeZ: tape ? tape.pos[2] : 0.92,
      laserZ: laser ? laser.pos[2] : 0.72,
      laserHalfZ: laser ? laser.size[2] : 0.7,
    },
  };
}

/**
 * World y of lane i of n: symmetric about the recorded lane line (y = 0), lane 0 at +y,
 * whole pitches apart so every copy of the corridor keeps the recorded geometry.
 */
export function laneY(i: number, n: number, pitch = TRI_PITCH): number {
  const k = Math.max(1, Math.min(n, TRI_MAX_LANES));
  return ((k - 1) / 2 - i) * pitch + 0; // + 0 turns -0 into 0
}

export function laneYs(n: number, pitch = TRI_PITCH): number[] {
  return Array.from({ length: Math.max(1, Math.min(n, TRI_MAX_LANES)) }, (_, i) => laneY(i, n, pitch));
}

/** Extent of the field of play across every lane (world). */
export interface Field {
  /** lane centre lines */
  ys: number[];
  /** outer edge of the outermost tank coping / corridor */
  yMin: number;
  yMax: number;
  /** course x range: start wall to the run-out past the finish */
  xMin: number;
  xMax: number;
}

export function fieldOf(c: Course, n: number, pitch = TRI_PITCH): Field {
  const ys = laneYs(n, pitch);
  const half = Math.max(c.copingY + c.copingHalfW, c.road.halfW, c.run.halfW, pitch / 2);
  return { ys, yMin: Math.min(...ys) - half, yMax: Math.max(...ys) + half, xMin: c.startWall.x0, xMax: c.run.x1 };
}

/** Is a world point inside the water of one of the tanks (any lane)? */
export function inTank(c: Course, ys: readonly number[], x: number, y: number, z: number, margin = 0): boolean {
  const t = c.tank;
  if (x < t.x0 + margin || x > t.x1 - margin || z > c.waterZ || z < t.z0) return false;
  return ys.some((ly) => y > ly + t.y0 + margin && y < ly + t.y1 - margin);
}
