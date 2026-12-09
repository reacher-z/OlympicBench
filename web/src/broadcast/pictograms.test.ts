import { describe, expect, it } from 'vitest';
import { EVENTS } from '../core/events';
import { pictogramMarkup } from './pictograms';

describe('event pictograms', () => {
  const generic = pictogramMarkup('generic');

  it('every listed event has its own figure', () => {
    const marks = EVENTS.map((e) => pictogramMarkup(e.id));
    for (const [i, e] of EVENTS.entries()) {
      if (e.id === 'sprint_100m') continue; // the runner itself, with speed lines
      expect(marks[i], e.id).not.toBe(generic);
    }
    expect(new Set(marks).size).toBe(EVENTS.length);
  });

  it('keeps every figure point on the 64 x 64 grid', () => {
    for (const e of EVENTS) {
      const nums = [...pictogramMarkup(e.id).matchAll(/(?:cx|cy|d)="([^"]+)"/g)].flatMap((m) => m[1].match(/-?\d+(\.\d+)?/g) ?? []).map(Number);
      for (const n of nums) {
        expect(n, e.id).toBeGreaterThanOrEqual(-64);
        expect(n, e.id).toBeLessThanOrEqual(64);
      }
    }
  });
});
