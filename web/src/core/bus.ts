// Typed event bus shared by director, broadcast overlay, audio, starter and UI.
import type { CameraRigId, OlyrMark, QualityTier } from './types';
import type { Entrant } from '../entrants/entrant';

export interface BusEvents {
  gun: { T: number };
  start: { T: number };
  mark: { entrant: number; mark: OlyrMark };
  finish: { entrant: number; T: number; value: number };
  results: { order: number[] };
  shot: { rig: CameraRigId; entrant?: number };
  replay: { from: number; to: number; speed: number };
  /** the director returned from a slow-motion replay to live time T */
  live: { T: number };
  entrants: { list: Entrant[] };
  tier: { tier: QualityTier };
}

export type BusEvent = keyof BusEvents;
type Handler<K extends BusEvent> = (payload: BusEvents[K]) => void;

export class Bus {
  private readonly handlers = new Map<BusEvent, Set<Handler<BusEvent>>>();

  /** Subscribes; returns an unsubscribe function. */
  on<K extends BusEvent>(type: K, fn: Handler<K>): () => void {
    let set = this.handlers.get(type);
    if (!set) {
      set = new Set();
      this.handlers.set(type, set);
    }
    set.add(fn as Handler<BusEvent>);
    return () => this.off(type, fn);
  }

  once<K extends BusEvent>(type: K, fn: Handler<K>): () => void {
    const off = this.on(type, (p) => {
      off();
      fn(p);
    });
    return off;
  }

  off<K extends BusEvent>(type: K, fn: Handler<K>): void {
    this.handlers.get(type)?.delete(fn as Handler<BusEvent>);
  }

  emit<K extends BusEvent>(type: K, payload: BusEvents[K]): void {
    const set = this.handlers.get(type);
    if (!set) return;
    for (const fn of [...set]) {
      try {
        fn(payload);
      } catch (err) {
        console.error(`[bus] ${type} handler failed`, err);
      }
    }
  }

  clear(): void {
    this.handlers.clear();
  }
}
