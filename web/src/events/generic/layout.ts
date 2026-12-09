// Multi-lane field layout. A replay records one entrant in a lane centred on y = 0, inside
// a field built for that one entrant. To put n entrants side by side, each static geom is
// placed by where it sits relative to the recorded lane band |y| <= pitch / 2:
//   lanes   - inside the band (blocks, pits, touch pads, lane ropes): one copy per lane
//   shift   - outside the band (decks, coping, sector lines): once, moved with the outermost lane
//   stretch - across the band (water, walls, track surface, finish lines): widened to span all lanes
//   once    - planes and single-entrant fields: as recorded
// A copy that would overlap a copy of the same shape already placed (a rope shared by two
// lanes, pennants on a wire) is dropped; touching copies are kept.
import { geomHalfExtents } from '../../core/geoms';
import type { OlyrGeom } from '../../core/types';

export type Placement =
  | { kind: 'once'; geom: OlyrGeom }
  | { kind: 'lanes'; geom: OlyrGeom; offsets: number[] }
  | { kind: 'shift'; geom: OlyrGeom; dy: number }
  | { kind: 'stretch'; geom: OlyrGeom; scaleY: number; dy: number };

/** y offset of lane i of n, centred on the recorded lane; lane 0 is at +y. */
export function laneOffsets(n: number, pitch: number): number[] {
  const mid = Math.floor((n - 1) / 2);
  return Array.from({ length: Math.max(1, n) }, (_, i) => (mid - i) * pitch + 0); // + 0 turns -0 into 0
}

const r3 = (v: number) => Math.round(v * 1000) / 1000;

/** Placed copies grouped by shape; a new copy is refused if it overlaps one of the same shape. */
class Occupancy {
  private readonly boxes = new Map<string, { c: [number, number, number]; h: [number, number, number] }[]>();

  claim(g: OlyrGeom, dy: number): boolean {
    const shape = [g.type, ...g.size.map(r3), ...g.quat.map(r3)].join(',');
    const h = geomHalfExtents(g);
    const c: [number, number, number] = [g.pos[0], g.pos[1] + dy, g.pos[2]];
    const list = this.boxes.get(shape) ?? [];
    const overlaps = list.some((b) =>
      [0, 1, 2].every((k) => {
        const overlap = Math.min(c[k] + h[k], b.c[k] + b.h[k]) - Math.max(c[k] - h[k], b.c[k] - b.h[k]);
        return overlap > 0.1 * 2 * Math.min(h[k], b.h[k]) || (h[k] === 0 && b.h[k] === 0 && Math.abs(c[k] - b.c[k]) < 1e-3);
      }),
    );
    if (overlaps) return false;
    list.push({ c, h });
    this.boxes.set(shape, list);
    return true;
  }
}

export function planFieldLayout(geoms: OlyrGeom[], pitch: number, n: number): Placement[] {
  if (n <= 1) return geoms.map((geom) => ({ kind: 'once', geom }));
  const offsets = laneOffsets(n, pitch);
  const top = offsets[0];
  const bottom = offsets[offsets.length - 1];
  const band = pitch / 2;
  const eps = Math.max(0.05, 0.03 * pitch);
  const occupied = new Occupancy();
  const claim = (g: OlyrGeom, dy: number) => occupied.claim(g, dy);

  const out: Placement[] = [];
  for (const geom of geoms) {
    if (geom.type === 'plane') {
      out.push({ kind: 'once', geom });
      continue;
    }
    const c = geom.pos[1];
    const h = geomHalfExtents(geom)[1];
    const lo = c - h;
    const hi = c + h;
    if (lo < -band - eps && hi > band + eps) {
      const scaleY = (hi - lo + top - bottom) / (hi - lo);
      out.push({ kind: 'stretch', geom, scaleY, dy: lo + bottom - scaleY * lo });
    } else if (Math.abs(c) <= band + eps) {
      const mine = offsets.filter((o) => claim(geom, o));
      if (mine.length) out.push({ kind: 'lanes', geom, offsets: mine });
    } else {
      const dy = c > 0 ? top : bottom;
      if (claim(geom, dy)) out.push({ kind: 'shift', geom, dy });
    }
  }
  return out;
}
