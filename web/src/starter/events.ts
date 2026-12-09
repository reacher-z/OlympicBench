// Bus events published by the start official (typed by augmenting core/bus BusEvents, so
// no shared file changes). Emitted only while playing forward through the cue (never on
// seeks), in broadcast time:
//   caption  { key, text, T, hold, source }   'ON YOUR MARKS' / 'TAKE YOUR MARKS' / 'SET' /
//                                             'READY' / 'GO' -> lower-third caption for `hold` s
//   starter  { cue, T, signal, count? }        every scripted cue, incl. silent ones
//                                             (whistle, countdown beeps, arm raise)
import type { CueKey } from './cues';
import type { StartSignal } from './signal';

export interface CaptionEvent {
  key: string;
  text: string;
  /** broadcast time the caption starts */
  T: number;
  /** seconds to keep it on screen */
  hold: number;
  source: 'starter';
}

export interface StarterCueEvent {
  cue: CueKey;
  T: number;
  signal: StartSignal;
  count?: number;
}

declare module '../core/bus' {
  interface BusEvents {
    caption: CaptionEvent;
    starter: StarterCueEvent;
  }
}
