import { describe, expect, it } from 'vitest';
import type { BroadcastData } from './data';
import { TIMING } from './data';
import type { GfxFrame } from './gfx';
import { calloutOnAir } from './lowerthird';
import type { Callout, EntrantFacts } from './model';
import { formatTime, photoFinishPlan } from './model';
import { TAGS, fullTags, placeBelow, tagState } from './nametags';
import { placePlate } from './recordline';

describe('photo finish', () => {
  it('reports the 1st-to-2nd margin, not first to last', () => {
    const plan = photoFinishPlan([12.0, 12.004, 12.01, 12.02, 12.04], 'sprint_100m');
    expect(plan.margin).toBeCloseTo(0.004, 6);
    expect(plan.active).toBe(true);
    expect(plan.shown).toBe(5);
    expect(plan.more).toBe(0);
  });

  it('margin is the difference of the two times as printed', () => {
    for (const [a, b] of [
      [6.0004, 6.1006],
      [6.00049, 6.10051],
      [10.0005, 10.0015],
      [12.0345, 12.0355],
    ]) {
      const plan = photoFinishPlan([a, b], 'cycling');
      const printed = Number(formatTime(b, 3)) - Number(formatTime(a, 3));
      expect(formatTime(plan.margin!, 3)).toBe(formatTime(printed, 3));
    }
  });

  it('stays off air unless the top two are close', () => {
    // swimming: 15.0 vs 15.8 is 0.8 s apart
    const swim = photoFinishPlan([15.0, 15.8, 16.0, 17.5, 30.0], 'swimming');
    expect(swim.margin).toBeCloseTo(0.8, 6);
    expect(swim.active).toBe(false);
    expect(photoFinishPlan([10.0, 10.3], 'sprint_100m').active).toBe(false);
    expect(photoFinishPlan([20.0, 20.4], 'swimming').active).toBe(true);
    expect(photoFinishPlan([12.0], 'sprint_100m').active).toBe(false);
  });

  it('windows the axis on the close pack and counts the rest', () => {
    const plan = photoFinishPlan([6.0, 6.05, 6.1, 7.0], 'cycling');
    expect(plan.active).toBe(true);
    expect(plan.from).toBeLessThan(6.0);
    expect(plan.to).toBeGreaterThan(6.1);
    expect(plan.to - 6.0).toBeLessThan(0.3 * 1.12 + 1e-9);
    expect(plan.shown).toBe(3);
    expect(plan.more).toBe(1);
  });
});

function fact(over: Partial<EntrantFacts>): EntrantFacts {
  return {
    index: 0,
    anchor: 0,
    start: 0,
    end: 20,
    valid: true,
    status: null,
    value: null,
    finishT: null,
    finishValue: null,
    foulT: null,
    foulCode: null,
    markT: null,
    revealT: 20,
    ...over,
  };
}

function data(discipline: BroadcastData['discipline'], facts: EntrantFacts[]): BroadcastData {
  return {
    discipline,
    facts,
    finishers: facts.filter((f) => f.valid && f.finishT !== null),
    resultsT: 30,
    unit: discipline === 'race' ? 's' : 'm',
  } as unknown as BroadcastData;
}

describe('AR name tags', () => {
  it('field crowd: only the top three marks and the robot on camera carry full tags', () => {
    const vals = [4.0, 12.0, 3.0, 8.0, null, 6.0, 5.0];
    const facts = vals.map((v, i) => fact({ index: i, revealT: 2, value: v, valid: v !== null, status: v === null ? 'FOUL' : null }));
    const d = { ...data('distance', facts), higherIsBetter: true } as BroadcastData;
    const live = facts.map((_, i) => i);
    expect([...fullTags(d, live, 3, 2)].sort()).toEqual([1, 2, 3, 5]);
    // a lower-is-better field event ranks the other way
    expect([...fullTags({ ...d, higherIsBetter: false }, live, 3, -1)].sort()).toEqual([0, 2, 6]);
    // a few tags: everyone keeps the full tag; races never thin out
    expect([...fullTags(d, [0, 1, 2, 3], 3, -1)].sort()).toEqual([0, 1, 2, 3]);
    expect([...fullTags({ ...d, discipline: 'race' } as BroadcastData, live, 3, -1)].sort()).toEqual(live);
    // before any mark is in, the crowd keeps names only on the robot on camera
    expect([...fullTags(d, live, 1, 4)]).toEqual([4]);
  });

  it('race: on for the line-up and start, then briefly at each finish or fall', () => {
    const d = data('race', [
      fact({ index: 0, finishT: 12.5, finishValue: 12.5, value: 12.5, revealT: 12.5 }),
      fact({ index: 1, valid: false, status: 'DNF', foulT: 1.3, revealT: 1.3 }),
    ]);
    expect(tagState(d, 0, TIMING.lineupOut - 0.1).on).toBe(false); // start list on air
    expect(tagState(d, 0, -1).on).toBe(true);
    expect(tagState(d, 0, TAGS.startUntil + 0.5).on).toBe(false);
    const fin = tagState(d, 0, 13);
    expect(fin.on).toBe(true);
    expect(fin.value?.tone).toBe('gold');
    expect(fin.value?.text).toContain('12.50');
    expect(tagState(d, 0, 12.5 + TAGS.hold + 0.1).on).toBe(false);
    const out = tagState(d, 1, 2);
    expect(out.on).toBe(true);
    expect(out.value).toEqual({ text: 'DNF', tone: 'red' });
    expect(tagState(d, 0, 31).on).toBe(false); // results board
  });

  it('field: on through the attempt until the mark is in, with the mark or the foul', () => {
    const d = data('distance', [
      fact({ index: 0, value: 6.5, revealT: 2 }),
      fact({ index: 1, valid: false, status: 'FOUL', revealT: 1 }),
    ]);
    expect(tagState(d, 0, 1).on).toBe(true);
    expect(tagState(d, 0, 1).value).toBeNull();
    expect(tagState(d, 0, 3).value).toEqual({ text: '6.50 m', tone: 'plain' });
    expect(tagState(d, 0, 2 + TAGS.hold + 0.1).on).toBe(false);
    expect(tagState(d, 1, 1.5).value?.tone).toBe('red');
  });
});

describe('lower third', () => {
  const list: Callout[] = [
    { T: 2, dur: 3.2, kind: 'out', index: 1, place: null, leads: false },
    { T: 10, dur: 3.2, kind: 'finish', index: 0, place: 1, leads: true },
  ];
  const frame = (T: number, over: Partial<Pick<GfxFrame, 'replay' | 'subject' | 'callout'>> = {}) => ({ T, replay: false, ...over });

  it('names only the robot the camera is on, or any on a wide', () => {
    expect(calloutOnAir(list, frame(3, { subject: 1 }), 30)?.index).toBe(1);
    expect(calloutOnAir(list, frame(3, { subject: -1 }), 30)?.index).toBe(1);
    expect(calloutOnAir(list, frame(3, { subject: 0 }), 30)).toBeNull();
    expect(calloutOnAir(list, frame(11, { subject: 0 }), 30)?.index).toBe(0);
  });

  it("follows the director's schedule when it has one", () => {
    // scheduled late (the camera reached the entrant after the moment)
    expect(calloutOnAir(list, frame(6, { subject: 1, callout: { T: 2, index: 1 } }), 30)?.index).toBe(1);
    expect(calloutOnAir(list, frame(3, { subject: 1, callout: null }), 30)).toBeNull();
  });

  it('stays off during replays and under the results board', () => {
    expect(calloutOnAir(list, frame(3, { subject: 1, replay: true }), 30)).toBeNull();
    expect(calloutOnAir(list, frame(11, { subject: -1 }), 10.5)).toBeNull();
  });
});

describe('record plate placement', () => {
  const safe = { x0: 20, y0: 40, x1: 370, y1: 760 };
  it('takes the far end of the line when it is clear', () => {
    const spot = placePlate([{ x: 200, y: 400, d: 30 }, { x: 120, y: 600, d: 10 }], 120, 30, 20, safe, [], []);
    expect(spot?.ay).toBe(400);
    expect(spot?.above).toBe(true);
  });

  it('steps off air instead of covering a robot (390x844 hero close-up)', () => {
    // the hero fills the middle of a phone frame; every spot along the line lands on it
    const hero = { x0: 60, y0: 200, x1: 330, y1: 700 };
    const cands = [{ x: 190, y: 420, d: 20 }, { x: 200, y: 520, d: 12 }];
    expect(placePlate(cands, 120, 30, 20, safe, [hero], [])).toBeNull();
  });

  it('accepts a sliver of overlap with a robot box', () => {
    const robot = { x0: 0, y0: 370, x1: 160, y1: 600 };
    const spot = placePlate([{ x: 200, y: 400, d: 30 }], 120, 30, 20, safe, [robot], []);
    expect(spot).not.toBeNull();
  });

  it('never sits on another graphic', () => {
    const l3 = { x0: 0, y0: 300, x1: 390, y1: 500 };
    expect(placePlate([{ x: 200, y: 400, d: 30 }], 120, 30, 20, safe, [], [l3])).toBeNull();
  });
});

describe('name tag fallback', () => {
  it('puts a crowded line-up chip under the robot when a board covers its head', () => {
    const r = { x0: 0, y0: 0, x1: 0, y1: 0 };
    expect(placeBelow(r, { x0: 300, y0: 100, x1: 360, y1: 400 }, 30, 20, 6, 1920, 1000)).toBe(true);
    expect(r).toEqual({ x0: 315, y0: 406, x1: 345, y1: 426 });
    // no room under the feet above the dock
    expect(placeBelow(r, { x0: 300, y0: 600, x1: 360, y1: 990 }, 30, 20, 6, 1920, 1000)).toBe(false);
  });
});
