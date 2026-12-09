import { describe, expect, it } from 'vitest';
import { makeReplay } from '../../test/helpers/synthetic';
import { entrantAnchor, entrantLocalTime, entrantPhase, replaySpan } from './clock';
import { Entrant } from './entrant';
import type { EntrantInfo, Replay } from '../core/types';

function info(replay: Replay, lane = 0): EntrantInfo {
  return {
    replay,
    team: { id: 'baseline', name: 'Baseline', primary: '#888888', secondary: '#222222', logo: null },
    displayName: replay.header.agent.display_name,
    lane,
    bib: lane + 1,
  };
}

/** Free-joint replay whose x position equals its frame index. */
function rampReplay(n: number, sync: { t_start: number; t_gun?: number }): Replay {
  const rows = Array.from({ length: n }, (_, k) => [k, 0, 0.8, 1, 0, 0, 0, 0]);
  return makeReplay(rows, { sync });
}

describe('entrant clock', () => {
  it('aligns on t_gun and holds last frame', () => {
    const a = rampReplay(51, { t_start: 0, t_gun: 0.4 }); // 1.0 s long, gun at 0.4
    const b = rampReplay(151, { t_start: 0, t_gun: 1.0 }); // 3.0 s long, gun at 1.0
    const c = rampReplay(26, { t_start: 0 }); // no gun -> anchor t_start
    expect(entrantAnchor(a)).toBe(0.4);
    expect(entrantAnchor(b)).toBe(1.0);
    expect(entrantAnchor(c)).toBe(0);

    // broadcast T = 0 is the gun for everyone
    expect(entrantLocalTime(a, 0)).toBeCloseTo(0.4, 12);
    expect(entrantLocalTime(b, 0)).toBeCloseTo(1.0, 12);
    expect(entrantLocalTime(c, 0)).toBe(0);
    expect(entrantLocalTime(a, 0.25)).toBeCloseTo(0.65, 12);

    // pre-roll holds frame 0; past the end holds the last frame
    expect(entrantLocalTime(a, -5)).toBe(0);
    expect(entrantLocalTime(a, 100)).toBeCloseTo(1.0, 12);
    expect(entrantLocalTime(b, 100)).toBeCloseTo(3.0, 12);
    expect(entrantPhase(a, -0.5)).toBe('pre');
    expect(entrantPhase(a, -0.4)).toBe('active');
    expect(entrantPhase(a, 0.5)).toBe('active');
    expect(entrantPhase(a, 0.61)).toBe('done');
    expect(entrantPhase(b, 0.61)).toBe('active');
    expect(replaySpan(a)).toEqual({ start: -0.4, end: expect.closeTo(0.6, 12) });
    expect(replaySpan(b)).toEqual({ start: -1.0, end: expect.closeTo(2.0, 12) });

    // Entrant poses follow the same clock and hold the last frame
    const ea = new Entrant(info(a, 0));
    const eb = new Entrant(info(b, 1));
    expect(ea.anchor).toBe(0.4);
    ea.update(0);
    eb.update(0);
    expect(ea.bodies[1].position.x).toBeCloseTo(20, 4); // 0.4 s / 0.02
    expect(eb.bodies[1].position.x).toBeCloseTo(50, 4); // 1.0 s / 0.02
    ea.update(100);
    expect(ea.bodies[1].position.x).toBeCloseTo(50, 4);
    expect(ea.phase(100)).toBe('done');
    eb.update(-100);
    expect(eb.bodies[1].position.x).toBe(0);
    expect(eb.phase(-100)).toBe('pre');
  });

  it('places entrants by lane transform and reports world positions', async () => {
    const { Matrix4, Vector3 } = await import('three/webgpu');
    const e = new Entrant(info(rampReplay(3, { t_start: 0 }), 2));
    e.setLaneTransform(new Matrix4().makeTranslation(0, 2.44, 0));
    e.update(0.02);
    const p = e.worldPos('root', new Vector3());
    expect(p.x).toBeCloseTo(1, 5);
    expect(p.y).toBeCloseTo(2.44, 5);
    expect(p.z).toBeCloseTo(0.8, 5);
    expect(() => e.worldPos('missing', new Vector3())).toThrow(/missing/);
    expect(e.rootBodyId).toBe(1);
    const q = e.rootPosAt(0.03, new Vector3()); // between frames 1 and 2, without re-posing
    expect(q.x).toBeCloseTo(1.5, 5);
    expect(q.y).toBeCloseTo(2.44, 5);
    expect(e.bodies[1].position.x).toBeCloseTo(1, 5);
  });
});
