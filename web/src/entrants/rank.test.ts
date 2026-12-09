import { describe, expect, it } from 'vitest';
import { rankByResult, type Ranked } from './rank';

const entrant = (name: string, valid: boolean, raw: number | null, higher: boolean): Ranked & { name: string } => ({
  name,
  replay: { header: { event: { higher_is_better: higher }, result: { valid, raw_score: raw as number } } },
});

describe('rankByResult', () => {
  it('ranks timed events fastest first and puts invalid results last', () => {
    const es = [entrant('a', true, 15.0, false), entrant('b', true, 10.0, false), entrant('c', false, null, false)];
    expect(rankByResult(es).map((e) => e.name)).toEqual(['b', 'a', 'c']);
  });

  it('ranks distance events longest first', () => {
    const es = [entrant('a', true, 1.5, true), entrant('b', false, null, true), entrant('c', true, 2.5, true), entrant('d', true, 2.0, true)];
    expect(rankByResult(es).map((e) => e.name)).toEqual(['c', 'd', 'a', 'b']);
  });

  it('keeps lane order among invalid results and does not mutate the input', () => {
    const es = [entrant('x', false, null, false), entrant('y', false, null, false)];
    const copy = [...es];
    expect(rankByResult(es).map((e) => e.name)).toEqual(['x', 'y']);
    expect(es).toEqual(copy);
  });
});
