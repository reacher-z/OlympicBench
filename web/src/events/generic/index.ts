// Generic EventScene: works for every event straight from the replay header. Renders
// header static_geoms with rgba materials, widened to hold one lane per entrant (see
// layout.ts), lays entrants out in parallel lanes along -y, and derives key moments from marks.
import { Group, Matrix4, type Object3D } from 'three/webgpu';
import { GeomFactory, isVisibleGeom } from '../../core/geoms';
import type { EventScene, KeyMoment, ShotPlan, StageContext } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { laneOffsets, planFieldLayout } from './layout';

const MARK_KIND: Record<string, string> = { landing_mark: 'landing', release_point: 'release' };

/** Lane pitch (m) matching each event's painted lanes; field events use parallel copies. */
export const LANE_PITCH: Record<string, number> = {
  sprint_100m: 1.22,
  hurdles_110m: 1.22,
  race_walk: 1.4,
  swimming: 2.5,
  cycling: 3.0,
  triathlon: 4.0,
};
const DEFAULT_PITCH = 3.0;

export class GenericEventScene implements EventScene {
  readonly id: string;
  maxLanes = 8;
  environment: EventScene['environment'] = 'stadium';
  /** lane pitch (m) along -y */
  laneSpacing: number;
  readonly dressing = new Group();
  protected entrants: Entrant[] = [];
  protected readonly factory = new GeomFactory();

  constructor(id: string) {
    this.id = id;
    this.laneSpacing = LANE_PITCH[id] ?? DEFAULT_PITCH;
    this.dressing.name = `dressing:${id}`;
  }

  /** Lane i sits a whole number of lanes from the recorded lane (y = 0), centred on the field. */
  laneTransform(index: number, count: number): Matrix4 {
    return new Matrix4().makeTranslation(0, laneOffsets(count, this.laneSpacing)[index] ?? 0, 0);
  }

  async build(ctx: StageContext, entrants: Entrant[]): Promise<void> {
    this.entrants = entrants;
    const statics = (entrants[0]?.replay.header.static_geoms ?? []).filter((g) => isVisibleGeom(g) && g.type !== 'mesh');
    const add = (obj: Object3D | null, dy = 0) => {
      if (!obj) return;
      obj.position.y += dy;
      this.dressing.add(obj);
    };
    for (const p of planFieldLayout(statics, this.laneSpacing, Math.max(1, entrants.length))) {
      // lane and shifted geoms often lie flat on a stretched surface: draw them on top
      const opts = { roughness: 0.85, polygonOffset: p.kind === 'lanes' || p.kind === 'shift' ? 1 : 0 };
      if (p.kind === 'once') add(this.factory.mesh(p.geom, opts));
      else if (p.kind === 'shift') add(this.factory.mesh(p.geom, opts), p.dy);
      else if (p.kind === 'lanes') for (const o of p.offsets) add(this.factory.mesh(p.geom, opts), o);
      else {
        const mesh = this.factory.mesh(p.geom, opts);
        if (!mesh) continue;
        const span = new Group();
        span.name = `span:${p.geom.name}`;
        span.scale.y = p.scaleY;
        span.position.y = p.dy;
        span.add(mesh);
        this.dressing.add(span);
      }
    }
    ctx.scene.add(this.dressing);
  }

  update(_T: number, _dt: number): void {}

  shots(): ShotPlan {
    const keyMoments: KeyMoment[] = [];
    if (this.entrants.some((e) => e.replay.header.sync.t_gun !== undefined)) keyMoments.push({ T: 0, kind: 'gun' });
    this.entrants.forEach((e, i) => {
      for (const m of e.replay.header.marks) {
        if (m.kind === 'gun') continue;
        keyMoments.push({ T: m.t - e.anchor, kind: MARK_KIND[m.kind] ?? m.kind, entrant: i, pos: m.pos });
      }
    });
    keyMoments.sort((a, b) => a.T - b.T);
    return { keyMoments, preferred: ['orbit', 'follow', 'wide'] };
  }

  dispose(): void {
    this.dressing.removeFromParent();
    this.dressing.clear();
    this.factory.dispose();
    this.entrants = [];
  }
}

export default function createGenericScene(id: string): EventScene {
  return new GenericEventScene(id);
}
