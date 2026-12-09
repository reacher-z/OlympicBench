// Roster model for the line-up picker: which index entries race, capped at the event
// scene's lane count. One model may race twice (two seeds); the same file may not.
import type { IndexEntry } from '../core/types';

export type AddResult = { ok: true } | { ok: false; reason: 'full' | 'duplicate' | 'event' };

export interface AgentGroup<T extends IndexEntry = IndexEntry> {
  agent_id: string;
  display_name: string;
  provider: string;
  source: IndexEntry['source'];
  preview: boolean;
  /** all seeds, ascending */
  seeds: T[];
  /** the featured seed (best valid seed), else the best valid one, else the first */
  featured: T;
}

function better(a: IndexEntry, b: IndexEntry): number {
  if (a.valid !== b.valid) return a.valid ? -1 : 1;
  return (b.normalized_score ?? 0) - (a.normalized_score ?? 0);
}

/** One group per agent for an event, strongest agents first. */
export function agentsForEvent<T extends IndexEntry>(entries: readonly T[], event: string): AgentGroup<T>[] {
  const by = new Map<string, T[]>();
  for (const e of entries) {
    if (e.event !== event) continue;
    const list = by.get(e.agent_id) ?? [];
    list.push(e);
    by.set(e.agent_id, list);
  }
  const groups: AgentGroup<T>[] = [];
  for (const [agent_id, list] of by) {
    const seeds = [...list].sort((a, b) => a.seed - b.seed);
    const featured = seeds.find((e) => e.featured) ?? [...seeds].sort(better)[0];
    groups.push({
      agent_id,
      display_name: featured.display_name,
      provider: featured.provider,
      source: featured.source,
      preview: seeds.some((e) => e.preview),
      seeds,
      featured,
    });
  }
  return groups.sort((a, b) => better(a.featured, b.featured) || a.display_name.localeCompare(b.display_name));
}

/**
 * Lane order for a ranked list: the strongest entrants get the centre lanes (as in a
 * final), the weakest the outside lanes. Returns the entries in lane order.
 */
export function centreSeed<T>(ranked: readonly T[]): T[] {
  const n = ranked.length;
  const c = (n - 1) / 2;
  const lanes = Array.from({ length: n }, (_, i) => i).sort((a, b) => Math.abs(a - c) - Math.abs(b - c) || b - a);
  const out = new Array<T>(n);
  lanes.forEach((lane, k) => (out[lane] = ranked[k]));
  return out;
}

export class Roster {
  private list: IndexEntry[] = [];

  constructor(
    readonly event: string,
    readonly maxLanes: number,
    entries: readonly IndexEntry[] = [],
  ) {
    for (const e of entries) this.add(e);
  }

  get entries(): readonly IndexEntry[] {
    return this.list;
  }

  get size(): number {
    return this.list.length;
  }

  get full(): boolean {
    return this.list.length >= this.maxLanes;
  }

  has(e: Pick<IndexEntry, 'path'>): boolean {
    return this.list.some((x) => x.path === e.path);
  }

  add(e: IndexEntry): AddResult {
    if (e.event !== this.event) return { ok: false, reason: 'event' };
    if (this.has(e)) return { ok: false, reason: 'duplicate' };
    if (this.full) return { ok: false, reason: 'full' };
    this.list.push(e);
    return { ok: true };
  }

  remove(e: Pick<IndexEntry, 'path'>): boolean {
    const n = this.list.length;
    this.list = this.list.filter((x) => x.path !== e.path);
    return this.list.length < n;
  }

  /** Adds or removes; returns the add result (removal is always ok). */
  toggle(e: IndexEntry): AddResult {
    if (this.remove(e)) return { ok: true };
    return this.add(e);
  }

  /** Swaps one entry for another in place (e.g. a different seed of the same model). */
  replace(from: Pick<IndexEntry, 'path'>, to: IndexEntry): AddResult {
    const i = this.list.findIndex((x) => x.path === from.path);
    if (i < 0) return this.add(to);
    if (to.event !== this.event) return { ok: false, reason: 'event' };
    if (this.has(to)) return { ok: false, reason: 'duplicate' };
    this.list[i] = to;
    return { ok: true };
  }

  clear(): void {
    this.list = [];
  }

  /** Entries in lane order (strongest in the centre lanes). */
  lanes(): IndexEntry[] {
    return centreSeed([...this.list].sort(better));
  }
}

/**
 * Featured seed of every agent, strongest first. Real recordings replace preview stand-ins
 * entirely, so a featured line-up never mixes them.
 */
export function featuredEntries<T extends IndexEntry>(groups: readonly AgentGroup<T>[]): T[] {
  const real = groups.filter((g) => !g.preview);
  return (real.length ? real : groups).map((g) => g.featured);
}

/** Default line-up: each model's featured seed, strongest first, capped at the lane count. */
export function defaultRoster(entries: readonly IndexEntry[], event: string, maxLanes: number): Roster {
  return new Roster(event, maxLanes, featuredEntries(agentsForEvent(entries, event)));
}
