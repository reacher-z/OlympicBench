// Small pieces every venue builder needs: crowd + empty chairs within the tier budget, a
// video board with a live clock, rectangular floors with holes, and group disposal.
import { BufferGeometry, Color, Group, type Material, Mesh, PlaneGeometry } from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { Crowd, type SeatSpot } from '../kit/crowd';
import type { SpillOptions } from '../kit/materials';
import { screenMaterial } from '../kit/materials';
import { Scoreboard } from '../kit/textures';
import { scoreboardInfo } from './common';
import { CROWD_BUDGET, type VenueContext } from './types';

export function addCrowd(
  group: Group,
  ctx: VenueContext,
  seats: SeatSpot[],
  seatColors: Color[],
  seed = 17,
  flashes = 160,
  spill?: SpillOptions,
): Crowd {
  const budget = CROWD_BUDGET[ctx.tier];
  const crowd = new Crowd({
    seats,
    occupancy: Math.min(0.92, budget / Math.max(1, seats.length)),
    maxCount: budget,
    palette: ctx.palette,
    flashes: ctx.tier === 'low' ? 0 : flashes,
    flagFraction: 0.014,
    seed,
    seatColors: seatColors.map((c) => (c.r + c.g + c.b > 2.2 ? c.clone().multiplyScalar(0.35) : c)),
    maxEmpty: ctx.tier === 'ultra' ? 20000 : ctx.tier === 'high' ? 12000 : 6000,
    spill,
  });
  group.add(crowd.group);
  return crowd;
}

export class VideoBoard {
  readonly board = new Scoreboard();
  readonly material;
  private clock = -1;
  private readonly title: string;

  constructor(private readonly ctx: VenueContext, intensity = 2.2) {
    this.title = ctx.entrants[0]?.replay.header.event.name ?? ctx.eventId.replace(/_/g, ' ');
    this.board.draw(scoreboardInfo(ctx.entrants, this.title));
    this.material = screenMaterial(this.board.texture, { intensity });
  }

  /** a screen of w x h metres, centred at the origin facing -y (place/rotate the mesh) */
  mesh(w: number, h: number): Mesh {
    const m = new Mesh(new PlaneGeometry(w, h).rotateX(Math.PI / 2), this.material);
    m.name = 'videoboard';
    return m;
  }

  update(T: number): void {
    const k = Math.floor(Math.max(0, T) * 10);
    if (k === this.clock) return;
    this.clock = k;
    const info = scoreboardInfo(this.ctx.entrants, this.title);
    info.clock = T < 0 ? '0.0' : (Math.floor(T * 10) / 10).toFixed(1);
    this.board.draw(info);
  }

  dispose(): void {
    this.board.dispose();
    this.material.dispose();
  }
}

export interface Rect {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

/** A floor over `outer` at height z with rectangular holes (pools, pits), as one geometry. */
export function floorWithHoles(outer: Rect, holes: Rect[], z: number): BufferGeometry {
  const xs = [...new Set([outer.x0, outer.x1, ...holes.flatMap((h) => [h.x0, h.x1])])].filter((x) => x >= outer.x0 && x <= outer.x1).sort((a, b) => a - b);
  const ys = [...new Set([outer.y0, outer.y1, ...holes.flatMap((h) => [h.y0, h.y1])])].filter((y) => y >= outer.y0 && y <= outer.y1).sort((a, b) => a - b);
  const parts: BufferGeometry[] = [];
  for (let i = 0; i < xs.length - 1; i++) {
    for (let j = 0; j < ys.length - 1; j++) {
      const cx = (xs[i] + xs[i + 1]) / 2;
      const cy = (ys[j] + ys[j + 1]) / 2;
      if (holes.some((h) => cx > h.x0 && cx < h.x1 && cy > h.y0 && cy < h.y1)) continue;
      const w = xs[i + 1] - xs[i];
      const h = ys[j + 1] - ys[j];
      if (w < 1e-3 || h < 1e-3) continue;
      parts.push(new PlaneGeometry(w, h).translate(cx, cy, z).toNonIndexed());
    }
  }
  const g = mergeGeometries(parts) ?? new PlaneGeometry(1, 1);
  parts.forEach((p) => p.dispose());
  return g;
}

export function disposeGroup(group: Group, materials: Material[]): void {
  group.traverse((o) => {
    const m = o as Mesh;
    if (m.isMesh) m.geometry?.dispose();
  });
  materials.forEach((m) => m.dispose());
  group.removeFromParent();
}

/** Marks every mesh as shadow caster/receiver except FX and screens. */
export function shadowFlags(group: Group): void {
  group.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh || o.userData.noShadow) return;
    if (o.name.startsWith('crowd') || o.name.startsWith('seats')) {
      m.receiveShadow = true;
      return;
    }
    if (o.name.startsWith('beam') || o.name.startsWith('lamps:lens') || o.name === 'videoboard' || o.name.startsWith('sky') || o.name === 'banner') return;
    m.castShadow = true;
    m.receiveShadow = true;
  });
}
