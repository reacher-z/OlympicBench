// What the broadcast sounds like at each moment: a pure map from bus events (starter
// cues, gun/start, marks, finishes, results, landings) to sounds and crowd excitement.
import type { StartSignal } from '../starter/signal';
import type { SoundName } from './synth';

export interface Cue {
  sound: SoundName;
  /** seconds after the event */
  delay?: number;
  gain?: number;
  pan?: number;
}

export interface Reaction {
  cues: Cue[];
  /** crowd excitement to jump to (0..1); omitted = unchanged */
  excitement?: number;
  /** seconds the excitement is held before relaxing toward the baseline */
  hold?: number;
}

const NONE: Reaction = { cues: [] };

const RACES = /^(sprint|hurdles|race_walk|relay|swimming|cycling|triathlon|rowing|canoe|marathon)/;
const SAND = /^(long_jump|triple_jump)/;
const MAT = /^(high_jump|pole_vault)/;
const THROWS = /^(javelin|discus|hammer|shot_put)/;

export function isRace(eventId: string): boolean {
  return RACES.test(eventId);
}

/** Sound of an athlete landing after a takeoff, if the event has one. */
export function landingSound(eventId: string): SoundName | null {
  if (SAND.test(eventId)) return 'sand';
  if (MAT.test(eventId)) return 'thud';
  return null;
}

/** Spoken/acoustic commands of the start official. */
export function starterReaction(cue: string, signal: StartSignal): Reaction {
  switch (cue) {
    case 'marks':
      return { cues: [], excitement: 0.14, hold: 30 };
    case 'set':
      return { cues: [], excitement: 0.04, hold: 30 };
    case 'ready':
      return { cues: [], excitement: 0.12, hold: 30 };
    case 'whistle':
      return { cues: [{ sound: 'whistle' }], excitement: 0.2, hold: 30 };
    case 'count':
      return { cues: [{ sound: 'beep' }] };
    case 'go':
      if (signal === 'gun') return { cues: [{ sound: 'gun' }] };
      if (signal === 'horn') return { cues: [{ sound: 'horn' }] };
      if (signal === 'beep') return { cues: [{ sound: 'beepGo' }] };
      return { cues: [], excitement: 0.4, hold: 0 };
    default:
      return NONE;
  }
}

/** The timeline's `gun` event: sounds the gun only when no start official is on stage. */
export function gunReaction(hasStarter: boolean): Reaction {
  return hasStarter ? NONE : { cues: [{ sound: 'gun' }] };
}

/** T = 0: the crowd erupts for races; field events get a lighter lift. */
export function startReaction(eventId: string): Reaction {
  if (/^swimming|^triathlon/.test(eventId)) {
    return { cues: [{ sound: 'splash', delay: 0.12, gain: 0.8 }, { sound: 'roar', delay: 0.25, gain: 0.8 }], excitement: 0.75, hold: 1.5 };
  }
  if (isRace(eventId)) return { cues: [{ sound: 'roar', delay: 0.18, gain: 0.85 }], excitement: 0.75, hold: 1.5 };
  return { cues: [], excitement: 0.45, hold: 1 };
}

export function markReaction(eventId: string, kind: string): Reaction {
  switch (kind) {
    case 'release':
      return THROWS.test(eventId) && eventId.startsWith('javelin')
        ? { cues: [{ sound: 'whoosh' }, { sound: 'roar', delay: 0.5, gain: 0.55 }], excitement: 0.7, hold: 1.2 }
        : { cues: [{ sound: 'roar', delay: 0.4, gain: 0.55 }], excitement: 0.7, hold: 1.2 };
    case 'takeoff':
      return { cues: [], excitement: 0.6, hold: 0.8 };
    case 'clearance':
      return { cues: [{ sound: 'roar', gain: 0.7 }], excitement: 0.8, hold: 1.5 };
    case 'foul':
      return { cues: [{ sound: 'groan', gain: 0.8 }], excitement: 0.25, hold: 1.5 };
    default:
      return NONE;
  }
}

/** Athlete hits the pit or the mat. */
export function landingReaction(eventId: string): Reaction {
  const s = landingSound(eventId);
  if (!s) return NONE;
  return { cues: [{ sound: s }, { sound: 'roar', delay: 0.15, gain: 0.6 }], excitement: 0.75, hold: 1 };
}

/** `place` is 0 for the first finisher. */
export function finishReaction(eventId: string, place: number): Reaction {
  const touch: Cue[] = eventId.startsWith('swimming') ? [{ sound: 'splash', gain: 0.35 }] : [];
  if (place === 0) return { cues: [...touch, { sound: 'roar', gain: 1 }, { sound: 'applause', delay: 1.2, gain: 0.8 }], excitement: 1, hold: 2.5 };
  return { cues: touch, excitement: 0.7, hold: 1 };
}

export function resultsReaction(): Reaction {
  return { cues: [{ sound: 'applause', gain: 0.7 }], excitement: 0.5, hold: 2 };
}

/** Resting crowd level between moments. */
export function baselineExcitement(eventId: string, T: number, finished: boolean): number {
  if (T < 0) return 0.3;
  if (finished) return 0.4;
  return isRace(eventId) ? 0.55 : 0.32;
}

/** Excitement at time T after a reaction at T0 (held, then relaxing exponentially). */
export function excitementAt(T: number, T0: number, level: number, hold: number, baseline: number): number {
  const dt = T - T0 - hold;
  if (dt <= 0) return level;
  return baseline + (level - baseline) * Math.exp(-dt / 2.5);
}

/**
 * Landing time after a takeoff from a sampled root height: the first moment, once the
 * body is falling, where it decelerates harder than ~3.5 g (impact). Null if none.
 */
export function findLanding(zAt: (T: number) => number, takeoffT: number, window = 3, step = 1 / 50): number | null {
  let prevZ = zAt(takeoffT);
  let prevV = 0;
  let falling = false;
  for (let T = takeoffT + step; T <= takeoffT + window; T += step) {
    const z = zAt(T);
    const v = (z - prevZ) / step;
    if (v < -1.2) falling = true;
    if (falling && (v - prevV) / step > 35) return T;
    prevZ = z;
    prevV = v;
  }
  return null;
}
