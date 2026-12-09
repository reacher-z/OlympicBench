// Everything the graphics package derives once per scene from the entrants on stage.
import { eventName } from '../core/events';
import type { IndexEntry, TeamStyle } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import {
  type BenchRecord,
  type Callout,
  type Course,
  type Discipline,
  type EntrantFacts,
  benchRecord,
  callouts,
  courseOf,
  disciplineOf,
  entrantFacts,
  motionEnd,
} from './model';
import { type ResultRow, buildResults } from './results';

export interface Person {
  index: number;
  lane: number;
  name: string;
  team: TeamStyle;
  provider: string;
  agentId: string;
  seed: number;
  preview: boolean;
  source: string;
  /** another entrant on stage is the same model (graphics then add the seed) */
  twin: boolean;
}

export interface BroadcastData {
  eventId: string;
  eventName: string;
  discipline: Discipline;
  unit: string;
  higherIsBetter: boolean;
  course: Course | null;
  entrants: Entrant[];
  people: Person[];
  facts: EntrantFacts[];
  callouts: Callout[];
  results: ResultRow[];
  record: BenchRecord | null;
  /** broadcast T when every entrant has stopped */
  motionEnd: number;
  /** broadcast T the results board comes up */
  resultsT: number;
  /** finishers in crossing order (races) */
  finishers: EntrantFacts[];
  preview: boolean;
  physics: Record<string, unknown>;
}

/** Broadcast timing of the pre-race graphics (T = 0 is the start signal). */
export const TIMING = {
  preroll: 9,
  postroll: 6.5,
  titleIn: -9,
  titleOut: -6.35,
  lineupIn: -6.15,
  /** start list leaves; the AR name tags carry the line-up through the start */
  lineupOut: -2.4,
};

/** Broadcast T the results board comes up: after every entrant has stopped and the last callout. */
function resultsTime(facts: readonly EntrantFacts[], list: readonly Callout[]): number {
  if (!facts.length) return Infinity;
  const end = motionEnd(facts);
  const lastCallout = list.length ? list[list.length - 1] : null;
  return Math.max(end + 0.6, lastCallout ? Math.min(lastCallout.T + 2.6, end + 3.2) : 0);
}

/** When the results board comes up for these entrants (the director frames around it). */
export function resultsTimeFor(entrants: readonly Entrant[]): number {
  const h = entrants[0]?.replay.header;
  if (!h) return Infinity;
  const facts = entrants.map((e, i) => entrantFacts(e.replay, i));
  return resultsTime(facts, callouts(facts, disciplineOf(h), h.event.higher_is_better ?? false));
}

export function buildData(eventId: string, entrants: Entrant[], index: readonly IndexEntry[]): BroadcastData {
  const h = entrants[0]?.replay.header;
  const discipline: Discipline = h ? disciplineOf(h) : 'race';
  const hib = h?.event.higher_is_better ?? false;
  const facts = entrants.map((e, i) => entrantFacts(e.replay, i));
  const end = motionEnd(facts);
  const list = callouts(facts, discipline, hib);
  const finishers = facts.filter((f) => f.valid && f.finishT !== null).sort((a, b) => (a.finishT ?? 0) - (b.finishT ?? 0));
  const resultsT = resultsTime(facts, list);
  const people: Person[] = entrants.map((e, i) => ({
    index: i,
    lane: e.info.lane + 1,
    name: e.info.displayName,
    team: e.info.team,
    provider: e.replay.header.agent.provider,
    agentId: e.replay.header.agent.id,
    seed: e.replay.header.seed,
    preview: !!e.replay.header.agent.preview,
    source: e.replay.header.agent.source,
    twin: entrants.some((o, j) => j !== i && o.info.displayName === e.info.displayName),
  }));
  return {
    eventId,
    eventName: h?.event.name ?? eventName(eventId),
    discipline,
    unit: h?.event.unit ?? 's',
    higherIsBetter: hib,
    course: h ? courseOf(h) : null,
    entrants,
    people,
    facts,
    callouts: list,
    results: buildResults(entrants),
    record: h ? benchRecord(index, eventId, hib) : null,
    motionEnd: end,
    resultsT,
    finishers,
    preview: people.some((p) => p.preview),
    physics: (h?.physics ?? {}) as Record<string, unknown>,
  };
}
