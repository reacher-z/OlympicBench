import { describe, expect, it } from 'vitest';
import { parseHashState, formatHashState } from './hashstate';

describe('hash state', () => {
  it('parses a full state string', () => {
    const s = parseHashState('#e=long_jump&r=/replays/a.olyr,/replays/b%2Cc.olyr&t=1.8&cam=rail&tier=high&paused=1');
    expect(s).toEqual({
      e: 'long_jump',
      r: ['/replays/a.olyr', '/replays/b,c.olyr'],
      t: 1.8,
      cam: 'rail',
      tier: 'high',
      paused: true,
      speed: undefined,
      webgl: false,
      ui: true,
    });
  });

  it('ignores junk and roundtrips', () => {
    const s = parseHashState('#t=abc&tier=nope&speed=0.25&webgl=1&zzz=1&ui=0');
    expect(s.ui).toBe(false);
    expect(s.t).toBeUndefined();
    expect(s.tier).toBeUndefined();
    expect(s.speed).toBe(0.25);
    expect(s.webgl).toBe(true);
    const back = parseHashState(formatHashState({ e: 'x', r: ['a,b.olyr'], t: 2, paused: false, webgl: false, ui: false }));
    expect(back.ui).toBe(false);
    expect(back.r).toEqual(['a,b.olyr']);
    expect(back.t).toBe(2);
    expect(back.paused).toBe(false);
    expect(parseHashState('')).toEqual({ r: [], paused: false, webgl: false, ui: true, e: undefined, t: undefined, cam: undefined, tier: undefined, speed: undefined });
  });
});
