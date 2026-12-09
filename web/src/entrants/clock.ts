// Per-entrant time alignment. Broadcast T = 0 is the start signal for every entrant:
// an entrant's replay time is t = T + anchor, anchor = sync.t_gun ?? sync.t_start,
// clamped to the recording so entrants hold frame 0 before and the last frame after.
import type { Replay } from '../core/types';

export type EntrantPhase = 'pre' | 'active' | 'done';

export function entrantAnchor(replay: Replay): number {
  const s = replay.header.sync;
  return s?.t_gun ?? s?.t_start ?? replay.header.timing.t0 ?? 0;
}

/** Replay time range [t0, t0 + (n-1) dt] in sim seconds. */
export function replayTimeRange(replay: Replay): [number, number] {
  const t0 = replay.header.timing.t0 ?? 0;
  return [t0, t0 + (replay.nFrames - 1) * replay.dt];
}

export function entrantLocalTime(replay: Replay, T: number, anchor = entrantAnchor(replay)): number {
  const [a, b] = replayTimeRange(replay);
  const t = T + anchor;
  return t < a ? a : t > b ? b : t;
}

export function entrantPhase(replay: Replay, T: number, anchor = entrantAnchor(replay)): EntrantPhase {
  const [a, b] = replayTimeRange(replay);
  const t = T + anchor;
  const eps = 1e-9;
  return t < a - eps ? 'pre' : t > b + eps ? 'done' : 'active';
}

/** Broadcast-time span covered by a replay. */
export function replaySpan(replay: Replay, anchor = entrantAnchor(replay)): { start: number; end: number } {
  const [a, b] = replayTimeRange(replay);
  return { start: a - anchor, end: b - anchor };
}

/** Converts a replay-time event (e.g. a header mark) to broadcast time. */
export function toBroadcastTime(replay: Replay, t: number, anchor = entrantAnchor(replay)): number {
  return t - anchor;
}
