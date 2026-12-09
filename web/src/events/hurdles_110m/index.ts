// 110 m hurdles: the shared home straight with five flights of detailed hurdles per lane
// (equipment/hurdle.ts, FK-driven so knocked hurdles topple as recorded), painted hurdle
// marks, starting blocks and finish at x = 22 m.
import type { Object3D } from 'three/webgpu';
import type { EventScene, KeyMoment, OlyrBody, StageContext } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { buildHurdle, isHurdleBody } from '../../equipment/hurdle';
import type { PaintRect } from '../sprint_100m/kit/layout';
import { TrackEventScene } from '../sprint_100m/kit/scene';
import { hurdleImpacts } from './impacts';

export class HurdlesScene extends TrackEventScene {
  constructor(id = 'hurdles_110m') {
    super({
      id,
      laneWidth: 1.22,
      finishX: 22,
      blocks: true,
      markerStyle: 'board',
      finish: 'clock',
      wetness: 0.55,
      preferred: ['low_start', 'rail', 'follow', 'photo_finish', 'wide'],
    });
  }

  equipmentFactory(body: OlyrBody): Object3D | null {
    return isHurdleBody(body) ? buildHurdle(body) : null;
  }

  private hurdleXs(): number[] {
    const phys = (this.entrants[0]?.replay.header.physics ?? {}) as Record<string, unknown>;
    const xs = Array.isArray(phys.hurdle_xs) ? (phys.hurdle_xs as unknown[]).filter((v): v is number => typeof v === 'number') : [];
    if (xs.length) return xs;
    const bodies = this.entrants[0]?.modelBodies ?? [];
    return bodies.filter(isHurdleBody).map((b) => b.pos[0]);
  }

  /** Small blue hurdle-position marks at both lane edges of every lane. */
  protected override extraPaint(): PaintRect[] {
    const W = this.cfg.laneWidth;
    const out: PaintRect[] = [];
    for (const x of this.hurdleXs()) {
      for (const s of [-1, 1]) {
        out.push({ name: `hurdle_mark_${x}`, cx: x, cy: s * (W / 2 - 0.085), hx: 0.025, hy: 0.05, rgb: [0.16, 0.42, 0.86], alpha: 1, perLane: true });
      }
    }
    return out;
  }

  protected override async buildExtras(_ctx: StageContext, entrants: Entrant[]): Promise<void> {
    const puffs = entrants.flatMap((e) => hurdleImpacts(e));
    this.dust?.addPuffs(puffs);
  }

  protected override extraMoments(): KeyMoment[] {
    return [];
  }
}

export default function createHurdlesScene(id: string): EventScene {
  return new HurdlesScene(id);
}
