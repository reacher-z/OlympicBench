// Gives an entrant its visuals: the G1 rig for robot bodies and, for equipment bodies,
// the event's detailed implement (EventScene.equipmentFactory) or header primitives.
import type { GeomFactory } from '../core/geoms';
import type { EventScene } from '../core/types';
import { type RobotAssets, buildRobot } from '../robot/rig';
import type { Entrant } from './entrant';

export interface DressOptions {
  scene: EventScene;
  assets: RobotAssets | null;
  factory: GeomFactory;
}

export function dressEntrant(entrant: Entrant, { scene, assets, factory }: DressOptions): void {
  buildRobot(entrant, assets, factory);
  for (const body of entrant.modelBodies) {
    if (body.role !== 'equipment') continue;
    const custom = scene.equipmentFactory?.(body) ?? null;
    if (custom) {
      entrant.attach(body.id, custom);
      continue;
    }
    for (const geom of body.geoms) {
      const mesh = factory.mesh(geom, { roughness: 0.45, metalness: 0.25 });
      if (mesh) entrant.attach(body.id, mesh);
    }
  }
}
