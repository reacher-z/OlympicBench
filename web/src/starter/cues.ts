// The start official's script in broadcast time (T = 0 is the start signal): the commands
// shown as captions and heard by the crowd, and how much pre-roll each signal needs.
import type { StartSignal } from './signal';

export type CueKey = 'marks' | 'set' | 'go' | 'whistle' | 'count' | 'ready' | 'raise';

export interface Cue {
  T: number;
  key: CueKey;
  /** caption text for the broadcast overlay ('' = no caption, e.g. a countdown beep) */
  text: string;
  /** seconds the caption stays up */
  hold: number;
  /** countdown value for `count` cues */
  count?: number;
}

/** Seconds of broadcast before T = 0 that each start needs (BroadcastClock.preroll). */
export const PREROLL: Record<StartSignal, number> = { gun: 7.2, horn: 5.2, beep: 6.0, flag: 3.6 };

const SCRIPTS: Record<StartSignal, Cue[]> = {
  gun: [
    { T: -6.2, key: 'marks', text: 'ON YOUR MARKS', hold: 2.4 },
    { T: -3.7, key: 'raise', text: '', hold: 0 },
    { T: -2.0, key: 'set', text: 'SET', hold: 1.7 },
    { T: 0, key: 'go', text: 'GO', hold: 0.9 },
  ],
  horn: [
    { T: -4.6, key: 'whistle', text: '', hold: 0 },
    { T: -2.6, key: 'marks', text: 'TAKE YOUR MARKS', hold: 2.0 },
    { T: 0, key: 'go', text: 'GO', hold: 0.9 },
  ],
  beep: [
    { T: -4.4, key: 'raise', text: '', hold: 0 },
    { T: -4, key: 'count', text: '', hold: 0, count: 4 },
    { T: -3, key: 'count', text: '', hold: 0, count: 3 },
    { T: -2, key: 'count', text: '', hold: 0, count: 2 },
    { T: -1, key: 'count', text: '', hold: 0, count: 1 },
    { T: 0, key: 'go', text: 'GO', hold: 0.9 },
  ],
  flag: [
    { T: -2.7, key: 'raise', text: '', hold: 0 },
    { T: -1.9, key: 'ready', text: 'READY', hold: 1.5 },
    { T: 0, key: 'go', text: 'GO', hold: 0.9 },
  ],
};

export function cuesFor(signal: StartSignal): readonly Cue[] {
  return SCRIPTS[signal];
}

/** Longest forward step (s) treated as playback; bigger jumps are seeks and emit nothing. */
export const MAX_PLAY_STEP = 0.5;

/** Cues crossed when playing forward from prevT to T (prevT < cue.T <= T); none on seeks. */
export function crossedCues(cues: readonly Cue[], prevT: number, T: number): Cue[] {
  if (!Number.isFinite(prevT) || T <= prevT || T - prevT > MAX_PLAY_STEP) return [];
  return cues.filter((c) => prevT < c.T && c.T <= T);
}

/** The caption on screen at broadcast time T (pure function of T, for paused frames). */
export function activeCaption(cues: readonly Cue[], T: number): Cue | null {
  let cur: Cue | null = null;
  for (const c of cues) if (c.text && c.T <= T && T < c.T + c.hold) cur = c;
  return cur;
}
