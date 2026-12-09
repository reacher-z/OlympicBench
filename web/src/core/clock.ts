// Broadcast clock. T = 0 is the start signal (gun) shared by every entrant; T < 0 is pre-roll.

export interface BroadcastClockOptions {
  start?: number;
  duration?: number;
  speed?: number;
  loop?: boolean;
}

export class BroadcastClock {
  /** current broadcast time (s) */
  T: number;
  /** playback rate (1 = real time, 0.25 = quarter-speed slow motion) */
  speed: number;
  playing = false;
  /** last broadcast time with motion (s); the clock stops (or loops) there */
  duration: number;
  /** first broadcast time (s); negative when entrants have pre-gun motion */
  start: number;
  loop: boolean;
  /**
   * Minimum pre-roll (s) before T = 0 that setSpan always keeps, so pre-start broadcast
   * moments (starter's commands, line-up) have time even when no entrant moves before the
   * start. 0 = the span is exactly what the entrants cover.
   */
  preroll = 0;

  constructor(opts: BroadcastClockOptions = {}) {
    this.start = opts.start ?? 0;
    this.duration = opts.duration ?? 0;
    this.speed = opts.speed ?? 1;
    this.loop = opts.loop ?? false;
    this.T = this.start;
  }

  /** Advances by realDt * speed while playing; returns T. */
  tick(realDt: number): number {
    if (!this.playing || !(realDt > 0)) return this.T;
    const next = this.T + realDt * this.speed;
    const end = Math.max(this.start, this.duration);
    if (next >= end) {
      if (this.loop && end > this.start) {
        this.T = this.start + ((next - this.start) % (end - this.start));
      } else {
        this.T = end;
        this.playing = false;
      }
    } else if (next < this.start) {
      this.T = this.start;
    } else {
      this.T = next;
    }
    return this.T;
  }

  seek(T: number): void {
    this.T = Math.min(Math.max(T, this.start), Math.max(this.start, this.duration));
  }

  setSpan(start: number, duration: number): void {
    this.start = Math.min(start, -Math.max(0, this.preroll));
    this.duration = duration;
    this.seek(this.T);
  }
}
