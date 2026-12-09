// Which start signal an event uses: the pistol where the physics has a gun
// (sprint, hurdles, race walk), the electronic horn for swimming and triathlon, the
// countdown beep for cycling, and the official's white flag for field events.
import type { Replay, StarterAnchor } from '../core/types';

/** Visual + audio variant of the start. `beep` is the horn kit with a countdown clock. */
export type StartSignal = 'gun' | 'horn' | 'beep' | 'flag';

const GUN_EVENTS = new Set(['sprint_100m', 'hurdles_110m', 'race_walk']);
const HORN_EVENTS = new Set(['swimming', 'triathlon']);
const BEEP_EVENTS = new Set(['cycling']);

export function signalForEvent(eventId: string, replays: readonly Pick<Replay, 'header'>[] = []): StartSignal {
  if (GUN_EVENTS.has(eventId) || replays.some((r) => r.header.sync?.t_gun !== undefined)) return 'gun';
  if (BEEP_EVENTS.has(eventId)) return 'beep';
  if (HORN_EVENTS.has(eventId)) return 'horn';
  return 'flag';
}

/** Merges the scene's anchor signal (gun|horn|flag) with the event: cycling's horn beeps. */
export function resolveSignal(anchorSignal: StarterAnchor['signal'] | undefined, eventId: string, replays: readonly Pick<Replay, 'header'>[] = []): StartSignal {
  const fromEvent = signalForEvent(eventId, replays);
  if (!anchorSignal) return fromEvent;
  if (anchorSignal === 'horn' && fromEvent === 'beep') return 'beep';
  return anchorSignal;
}

/** The anchor-level kind for a signal (StarterAnchor.signal has no `beep`). */
export function anchorKind(signal: StartSignal): StarterAnchor['signal'] {
  return signal === 'beep' ? 'horn' : signal;
}
