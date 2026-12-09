import { describe, expect, it } from 'vitest';
import { makeReplay } from '../../test/helpers/synthetic';
import { Entrant } from '../entrants/entrant';
import { Bus } from './bus';
import { Timeline, rankOrder } from './timeline';
import type { OlyrHeader } from './types';

function entrant(valid: boolean, score: number, sync: OlyrHeader['sync'], marks: OlyrHeader['marks'] = []) {
  const rows = Array.from({ length: 101 }, (_, k) => [k * 0.01, 0, 0.8, 1, 0, 0, 0, 0]);
  const replay = makeReplay(rows, {
    sync,
    marks,
    result: { valid, raw_score: score, medal: 'NONE', normalized_score: null, fouls: [], metrics: {} },
  });
  return new Entrant({
    replay,
    team: { id: 'b', name: 'b', primary: '#fff', secondary: '#000', logo: null },
    displayName: 'x',
    lane: 0,
    bib: 1,
  });
}

describe('timeline', () => {
  it('ranks invalid last and orders by score direction', () => {
    const es = [entrant(true, 10.5, { t_start: 0 }), entrant(false, 0, { t_start: 0 }), entrant(true, 9.9, { t_start: 0 })];
    expect(rankOrder(es)).toEqual([2, 0, 1]); // lower time is better (unit header)
  });

  it('emits gun, marks, finish and results while playing, not on seeks', () => {
    const bus = new Bus();
    const got: string[] = [];
    bus.on('gun', () => got.push('gun'));
    bus.on('start', () => got.push('start'));
    bus.on('mark', (m) => got.push(`mark:${m.entrant}:${m.mark.kind}`));
    bus.on('finish', (f) => got.push(`finish:${f.entrant}:${f.T.toFixed(2)}`));
    bus.on('results', (r) => got.push(`results:${r.order.join('')}`));
    const a = entrant(true, 1.2, { t_start: 0, t_gun: 0.4 }, [{ t: 1.6, kind: 'finish', value: 1.2 }]);
    const b = entrant(true, 1.0, { t_start: 0, t_gun: 0.2 }, [{ t: 1.2, kind: 'finish', value: 1.0 }]);
    const tl = new Timeline(bus, [a, b]);
    tl.update(-0.4);
    for (let T = -0.4; T <= 2; T += 0.1) tl.update(+T.toFixed(3));
    expect(got).toEqual(['gun', 'start', 'mark:1:finish', 'finish:1:1.00', 'mark:0:finish', 'finish:0:1.20', 'results:10']);
    got.length = 0;
    tl.update(0.5); // backwards seek
    tl.update(1.5); // big jump forward
    expect(got).toEqual([]);
  });
});
