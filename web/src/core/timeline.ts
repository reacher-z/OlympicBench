// Emits broadcast bus events (gun/start, marks, finish, results) as the clock plays
// through them. Seeks and scrubs (backwards or > 0.5 s jumps) emit nothing.
import type { Bus } from './bus';
import type { Entrant } from '../entrants/entrant';

const MAX_PLAY_STEP = 0.5;

/** Entrant indexes in finishing order: valid results first by score, invalid last. */
export function rankOrder(entrants: readonly Pick<Entrant, 'replay'>[]): number[] {
  return entrants
    .map((e, i) => ({ i, r: e.replay.header.result, hib: e.replay.header.event.higher_is_better }))
    .sort((a, b) => {
      if (a.r.valid !== b.r.valid) return a.r.valid ? -1 : 1;
      if (!a.r.valid) return a.i - b.i;
      const d = a.hib ? b.r.raw_score - a.r.raw_score : a.r.raw_score - b.r.raw_score;
      return d !== 0 ? d : a.i - b.i;
    })
    .map((x) => x.i);
}

export class Timeline {
  private prevT = Number.NaN;
  private resultsSent = false;
  private readonly end: number;

  constructor(
    private readonly bus: Bus,
    private readonly entrants: readonly Entrant[],
  ) {
    this.end = entrants.reduce((m, e) => Math.max(m, e.span.end), 0);
  }

  update(T: number): void {
    const prev = this.prevT;
    this.prevT = T;
    if (Number.isNaN(prev) || T < prev || T - prev > MAX_PLAY_STEP) {
      if (T < this.end) this.resultsSent = false;
      return;
    }
    if (T === prev) return;
    const crossed = (t: number) => prev < t && t <= T;
    if (crossed(0)) {
      if (this.entrants.some((e) => e.replay.header.sync.t_gun !== undefined)) this.bus.emit('gun', { T: 0 });
      this.bus.emit('start', { T: 0 });
    }
    this.entrants.forEach((e, i) => {
      for (const mark of e.replay.header.marks) {
        const Tm = mark.t - e.anchor;
        if (!crossed(Tm)) continue;
        this.bus.emit('mark', { entrant: i, mark });
        if (mark.kind === 'finish') {
          this.bus.emit('finish', { entrant: i, T: Tm, value: mark.value ?? e.replay.header.result.raw_score });
        }
      }
    });
    if (!this.resultsSent && this.entrants.length && T >= this.end) {
      this.resultsSent = true;
      this.bus.emit('results', { order: rankOrder(this.entrants) });
    }
  }
}
