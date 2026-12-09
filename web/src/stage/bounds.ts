// Field-of-play bounds for venue placement: EventScene.fieldBounds when the event provides
// it, else the union of every lane's static geoms and the robots' paths over the replay.
import { Box3, Vector3 } from 'three/webgpu';
import { geomHalfExtents, isVisibleGeom } from '../core/geoms';
import type { EventScene, FieldBounds } from '../core/types';
import type { Entrant } from '../entrants/entrant';

const MAX_GEOM_HALF = 45;

export function fallbackFieldBounds(entrants: Entrant[]): FieldBounds {
  const box = new Box3();
  const p = new Vector3();
  const h = new Vector3();
  for (const e of entrants) {
    e.root.updateMatrixWorld(true);
    for (const g of e.replay.header.static_geoms ?? []) {
      if (g.type === 'plane' || !isVisibleGeom(g)) continue;
      const he = geomHalfExtents(g);
      if (Math.max(he[0], he[1]) > MAX_GEOM_HALF) continue;
      p.set(g.pos[0], g.pos[1], g.pos[2]).applyMatrix4(e.root.matrixWorld);
      h.set(he[0], he[1], he[2]);
      box.expandByPoint(p.clone().sub(h));
      box.expandByPoint(p.clone().add(h));
    }
    const { start, end } = e.span;
    const steps = Math.max(2, Math.min(200, Math.ceil((end - start) / 0.25)));
    for (let i = 0; i <= steps; i++) {
      e.rootPosAt(start + ((end - start) * i) / steps, p);
      if (Number.isFinite(p.x) && Number.isFinite(p.y)) box.expandByPoint(p);
    }
  }
  if (box.isEmpty()) box.set(new Vector3(-5, -5, 0), new Vector3(5, 5, 2));
  return { min: [box.min.x, box.min.y, Math.min(0, box.min.z)], max: [box.max.x, box.max.y, Math.max(1.4, box.max.z)] };
}

export function fieldBoundsFor(scene: EventScene, entrants: Entrant[]): FieldBounds {
  try {
    const b = scene.fieldBounds?.(entrants);
    if (b && b.min.every(Number.isFinite) && b.max.every(Number.isFinite)) return b;
  } catch (err) {
    console.warn('[stage] fieldBounds failed, using fallback', err);
  }
  return fallbackFieldBounds(entrants);
}
