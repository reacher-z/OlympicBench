// Result order for a set of entrants: valid results by score (event's direction), then
// fouls / DNFs in lane order.

export interface Ranked {
  replay: { header: { event: { higher_is_better: boolean }; result: { valid: boolean; raw_score: number } } };
}

export function rankByResult<T extends Ranked>(entrants: readonly T[]): T[] {
  const score = (e: T) => {
    const { event, result } = e.replay.header;
    if (!result.valid || !Number.isFinite(result.raw_score)) return Number.POSITIVE_INFINITY;
    return event.higher_is_better ? -result.raw_score : result.raw_score;
  };
  return entrants
    .map((e, lane) => ({ e, lane, s: score(e) }))
    .sort((a, b) => a.s - b.s || a.lane - b.lane)
    .map((x) => x.e);
}
