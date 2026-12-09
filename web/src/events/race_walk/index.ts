// Race walk: the shared straight with 1.40 m lanes (as recorded), yellow distance pylons,
// a full-width finish gantry with the race clock at x = 20 m, judges with paddles on both
// sides of the course and a red-card posting board driven by the recorded judging.
import type { EventScene, KeyMoment, StageContext } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { trackEdges } from '../sprint_100m/kit/layout';
import { TrackEventScene } from '../sprint_100m/kit/scene';
import { type RedCard, cardTimeline } from './cards';
import { JudgeCorps, type JudgeSpot } from './judges';

export class RaceWalkScene extends TrackEventScene {
  private judges: JudgeCorps | null = null;
  private cards: RedCard[][] = [];

  constructor(id = 'race_walk') {
    super({
      id,
      laneWidth: 1.4,
      finishX: 20,
      blocks: false,
      markerStyle: 'pylon',
      finish: 'gantry',
      wetness: 0.5,
      preferred: ['wide', 'rail', 'follow', 'overhead', 'photo_finish'],
    });
  }

  /** Judge stations: three on the infield apron, two on the outer apron, chief past the line. */
  judgeSpots(): JudgeSpot[] {
    const { inner, outer } = trackEdges(this.cfg.laneWidth);
    const { startX: s, finishX: f } = this.straight;
    const L = f - s;
    return [
      { x: s + L * 0.18, y: inner + 0.95, yaw: -Math.PI / 2 },
      { x: s + L * 0.47, y: inner + 0.95, yaw: -Math.PI / 2 },
      { x: s + L * 0.76, y: inner + 0.95, yaw: -Math.PI / 2 },
      { x: s + L * 0.32, y: outer - 1.25, yaw: Math.PI / 2 },
      { x: s + L * 0.62, y: outer - 1.25, yaw: Math.PI / 2 },
      { x: f + 2.6, y: inner + 1.3, yaw: Math.atan2(-1, -0.7), chief: true },
    ];
  }

  protected override async buildExtras(ctx: StageContext, entrants: Entrant[]): Promise<void> {
    this.cards = entrants.map((e) => cardTimeline(e.replay));
    if (!entrants.length) return;
    const { inner } = trackEdges(this.cfg.laneWidth);
    const n = entrants.length;
    this.judges = new JudgeCorps({
      spots: this.judgeSpots(),
      cards: entrants.map((e, i) => ({ entrant: e, lane: this.laneNumber(i, n), cards: this.cards[i] })),
      // past the finish on the infield, facing the oncoming walkers and the main stand
      board: { x: this.straight.finishX + 4.6, y: inner + 2.6, yaw: Math.atan2(0.75, 1) },
    });
    try {
      await this.judges.build(ctx, entrants[0]);
    } catch (err) {
      console.warn('[race_walk] judges unavailable', err);
      this.judges.dispose();
      this.judges = null;
    }
  }

  protected override updateExtras(T: number): void {
    this.judges?.update(T);
  }

  protected override extraMoments(): KeyMoment[] {
    const out: KeyMoment[] = [];
    this.entrants.forEach((e, i) => {
      for (const c of this.cards[i] ?? []) out.push({ T: c.t - e.anchor, kind: c.dq ? 'disqualification' : 'card', entrant: i });
    });
    return out;
  }

  protected override disposeExtras(): void {
    this.judges?.dispose();
    this.judges = null;
    this.cards = [];
  }
}

export default function createRaceWalkScene(id: string): EventScene {
  return new RaceWalkScene(id);
}
