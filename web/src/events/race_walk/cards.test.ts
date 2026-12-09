import { describe, expect, it } from 'vitest';
import type { Replay } from '../../core/types';
import { endedAt, lifted, loadReplay } from '../../../test/helpers/replays';
import { cardTimeline, deriveCards } from './cards';

/** The walker lifted off the ground (a loss of contact) at each time, with that many cards recorded. */
function carded(r: Replay, at: number[]): Replay {
  const out = lifted(r, at);
  return { ...out, header: { ...out.header, physics: { ...out.header.physics, red_cards: at.length } } };
}

describe('race walk red cards', () => {
  it('shows exactly the recorded number of cards', async () => {
    const ref = await loadReplay('race_walk/reference__s0.olyr');
    const oracle = await loadReplay('race_walk/reference_oracle__s101.olyr');
    expect(deriveCards(ref)).toEqual([]);
    const cases: [string, Replay][] = [
      ['reference', ref],
      ['reference_oracle', oracle],
      ['two warnings', carded(ref, [4, 9])],
      ['disqualified on the third card', endedAt(carded(oracle, [3, 7, 11]), 11.1, 'LOSS_OF_CONTACT_DQ')],
    ];
    for (const [name, r] of cases) {
      const cards = cardTimeline(r);
      const physics = r.header.physics as { red_cards?: number };
      expect(cards.length, name).toBe(physics.red_cards ?? 0);
      cards.forEach((c, i) => {
        expect(c.n).toBe(i + 1);
        if (i > 0) expect(c.t).toBeGreaterThanOrEqual(cards[i - 1].t);
      });
      const foul = r.header.result.fouls.find((f) => /^(LOSS_OF_CONTACT|BENT_KNEE)_DQ$/.test(f.code));
      if (foul) {
        expect(cards.at(-1)?.dq, name).toBe(true);
        expect(cards.at(-1)?.t).toBeCloseTo(foul.t, 6);
        expect(cards.slice(0, -1).every((c) => !c.dq && c.reason === 'loss_of_contact')).toBe(true);
      } else {
        expect(cards.some((c) => c.dq), name).toBe(false);
      }
    }
    // the warnings land on the lifts
    const warned = cardTimeline(cases[2][1]);
    expect(warned.map((c) => c.reason)).toEqual(['loss_of_contact', 'loss_of_contact']);
    expect(warned[0].t).toBeGreaterThan(4);
    expect(warned[0].t).toBeLessThan(4.12);
    expect(warned[1].t).toBeGreaterThan(9);
    expect(warned[1].t).toBeLessThan(9.12);
  });
});
