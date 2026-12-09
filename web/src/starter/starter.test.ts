import { readFileSync } from 'node:fs';
import { Matrix4, Vector3 } from 'three/webgpu';
import { describe, expect, it, vi } from 'vitest';
import { BroadcastClock } from '../core/clock';
import type { OlyrGeom, Replay } from '../core/types';
import { decodeOlyr } from '../replay/decode';
import { type AnchorInput, blockedAt, fallbackAnchor, footprintSupported, groundHeightAt, resolveAnchor, standFootprint } from './anchor';
import { PREROLL, activeCaption, crossedCues, cuesFor } from './cues';
import { flashEnvelope, rand, smokeParticle } from './fx';
import { CLIPS, evalClip, recoilEnvelope } from './poses';
import { resolveSignal, signalForEvent } from './signal';

const lane = (y: number) => new Matrix4().makeTranslation(0, y, 0);
const box = (name: string, pos: [number, number, number], size: [number, number, number]): OlyrGeom => ({
  name,
  type: 'box',
  size,
  pos,
  quat: [1, 0, 0, 0],
  rgba: [1, 1, 1, 1],
});

async function headerOf(event: string) {
  const b = readFileSync(`public/replays/${event}/reference__s0.olyr`);
  return (await decodeOlyr(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer, event)).header;
}

/** Generic-scene lanes (GenericEventScene.laneTransform) for n entrants at `pitch`. */
function genericLanes(n: number, pitch: number): Matrix4[] {
  return Array.from({ length: n }, (_, i) => lane((Math.floor((n - 1) / 2) - i) * pitch));
}

function sprintInput(): AnchorInput {
  const ys = [0, -1.22, -2.44, -3.66, -4.88, -6.1];
  return {
    eventId: 'sprint_100m',
    signal: 'gun',
    roots: ys.map((y) => [0.2, y, 0.78]),
    lanes: ys.map(lane),
    statics: [],
    physics: { start_x: 0 },
  };
}

describe('start signal', () => {
  it('maps events to the signal used in competition', () => {
    expect(signalForEvent('sprint_100m')).toBe('gun');
    expect(signalForEvent('hurdles_110m')).toBe('gun');
    expect(signalForEvent('swimming')).toBe('horn');
    expect(signalForEvent('cycling')).toBe('beep');
    expect(signalForEvent('long_jump')).toBe('flag');
    expect(signalForEvent('javelin_throw')).toBe('flag');
  });

  it('uses a gun for any replay timed from a gun', () => {
    const r = { header: { sync: { t_start: 0, t_gun: 0.35 } } } as unknown as Pick<Replay, 'header'>;
    expect(signalForEvent('mystery_dash', [r])).toBe('gun');
  });

  it("prefers the scene anchor's signal", () => {
    expect(resolveSignal('horn', 'sprint_100m')).toBe('horn');
    expect(resolveSignal('flag', 'cycling')).toBe('flag');
    expect(resolveSignal(undefined, 'swimming')).toBe('horn');
  });
});

describe('starter anchor', () => {
  it('stands beside lane 1, ahead of the start line, facing the field', () => {
    const a = fallbackAnchor(sprintInput());
    expect(a.pos[1]).toBeGreaterThan(0.6); // outside lane 1 (+y side)
    expect(a.pos[0]).toBeGreaterThan(0); // ahead of the line at x = 0
    expect(a.standHeight).toBeGreaterThan(0.3);
    expect(a.pos[2]).toBeCloseTo(a.groundZ + a.standHeight, 9);
    // faces toward the lanes (negative y)
    expect(Math.sin(a.yaw)).toBeLessThan(-0.5);
  });

  it('steps off pits and water onto dry ground', () => {
    const input: AnchorInput = {
      ...sprintInput(),
      eventId: 'swimming',
      signal: 'horn',
      physics: { start_wall_x: -0.3, water_z: 1.4 },
      statics: [box('deck', [-6, 0, 0.82], [5.5, 30, 0.82])],
    };
    const a = fallbackAnchor(input);
    expect(blockedAt(input.statics, input.lanes, a.pos[0], a.pos[1], input.physics)).toBe(false);
    expect(a.groundZ).toBeCloseTo(1.64, 6);
    expect(a.pos[0]).toBeLessThan(-0.3); // on the deck behind the wall
  });

  it('rests the whole stand on dry, level ground beside the triathlon swim start', async () => {
    const h = await headerOf('triathlon');
    const lanes = genericLanes(3, 3.0);
    const input: AnchorInput = {
      eventId: 'triathlon',
      signal: 'horn',
      roots: lanes.map((m) => [0.8, new Vector3().setFromMatrixPosition(m).y, 1.5]),
      lanes,
      statics: h.static_geoms ?? [],
      physics: h.physics ?? {},
    };
    const a = fallbackAnchor(input);
    const corners = standFootprint(a.pos[0], a.pos[1], a.yaw, a.standHeight);
    expect(corners.length).toBeGreaterThanOrEqual(9);
    for (const [x, y] of corners) {
      expect(blockedAt(input.statics, lanes, x, y, input.physics)).toBe(false);
      expect(Math.abs(groundHeightAt(input.statics, lanes, x, y) - a.groundZ)).toBeLessThanOrEqual(0.03);
    }
    expect(footprintSupported(input.statics, lanes, input.physics, a.pos[0], a.pos[1], a.yaw, a.standHeight)).toBe(true);
    // level with the athletes on the start pontoon, not down on the grass below it
    expect(a.groundZ).toBeGreaterThan(1.4);
  });

  it('keeps the horn official on the pool deck, clear of the water', async () => {
    const h = await headerOf('swimming');
    const lanes = genericLanes(4, 2.5);
    const input: AnchorInput = {
      eventId: 'swimming',
      signal: 'horn',
      roots: lanes.map((m) => [0.2, new Vector3().setFromMatrixPosition(m).y, 1.4]),
      lanes,
      statics: h.static_geoms ?? [],
      physics: h.physics ?? {},
    };
    const a = fallbackAnchor(input);
    expect(a.groundZ).toBeGreaterThan(1.4);
    expect(footprintSupported(input.statics, lanes, input.physics, a.pos[0], a.pos[1], a.yaw, a.standHeight)).toBe(true);
  });

  it("checks a scene anchor against the replay's ground unless it stands on the scene's own venue", async () => {
    const h = await headerOf('swimming');
    const lanes = genericLanes(5, 2.5);
    const input: AnchorInput = {
      eventId: 'swimming',
      signal: 'horn',
      roots: lanes.map((m) => [0.2, new Vector3().setFromMatrixPosition(m).y, 1.4]),
      lanes,
      statics: h.static_geoms ?? [],
      physics: h.physics ?? {},
    };
    // the hall deck beside lane 8 lies outside the replay's 3-lane pool model
    const deck = { pos: [-2.5, -11.85, 1.64] as [number, number, number], yaw: Math.PI / 4, signal: 'horn' as const };
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      expect(resolveAnchor({ ...deck, venueGround: true }, input)?.pos).toEqual(deck.pos);
      expect(warn).not.toHaveBeenCalled();
      resolveAnchor(deck, input);
      expect(warn).toHaveBeenCalledTimes(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('reads standable ground height from static boxes across lanes', () => {
    const lanes = [lane(0), lane(-2)];
    const statics = [box('platform', [5, 0, 0.25], [1, 0.5, 0.25])];
    expect(groundHeightAt(statics, lanes, 5, -2)).toBeCloseTo(0.5, 9);
    expect(groundHeightAt(statics, lanes, 9, -2)).toBe(0);
  });

  it("takes the scene's anchor when present and infers the stand height", () => {
    const a = resolveAnchor({ pos: [3, 2, 0.6], yaw: 1, signal: 'gun' }, sprintInput());
    expect(a).not.toBeNull();
    expect(a!.pos).toEqual([3, 2, 0.6]);
    expect(a!.standHeight).toBeCloseTo(0.6, 9);
    expect(resolveAnchor(null, { ...sprintInput(), roots: [], lanes: [] })).toBeNull();
  });
});

describe('start commands', () => {
  it('fit inside the pre-roll and end on GO at T = 0', () => {
    for (const s of ['gun', 'horn', 'beep', 'flag'] as const) {
      const cues = cuesFor(s);
      expect(cues[0].T).toBeGreaterThan(-PREROLL[s]);
      const go = cues.find((c) => c.key === 'go');
      expect(go?.T).toBe(0);
      expect(go?.text).toBe('GO');
    }
    expect(cuesFor('gun').map((c) => c.text).filter(Boolean)).toEqual(['ON YOUR MARKS', 'SET', 'GO']);
  });

  it('fires cues only on forward playback steps', () => {
    const cues = cuesFor('gun');
    expect(crossedCues(cues, -0.1, 0.05).map((c) => c.key)).toEqual(['go']);
    expect(crossedCues(cues, -2.05, -1.95).map((c) => c.key)).toEqual(['set']);
    expect(crossedCues(cues, -7, 1)).toEqual([]); // seek
    expect(crossedCues(cues, 0.1, -0.1)).toEqual([]); // rewind
    expect(crossedCues(cues, Number.NaN, 0.1)).toEqual([]);
  });

  it('shows the caption that is up at T (paused frames)', () => {
    const cues = cuesFor('gun');
    expect(activeCaption(cues, -5)?.text).toBe('ON YOUR MARKS');
    expect(activeCaption(cues, -1)?.text).toBe('SET');
    expect(activeCaption(cues, 0.3)?.text).toBe('GO');
    expect(activeCaption(cues, 3)).toBeNull();
  });

  it('keeps a pre-roll on the broadcast clock', () => {
    const c = new BroadcastClock();
    c.preroll = PREROLL.gun;
    c.setSpan(-0.4, 12);
    expect(c.start).toBeCloseTo(-7.2, 9);
    c.preroll = 0;
    c.setSpan(-0.4, 12);
    expect(c.start).toBeCloseTo(-0.4, 9);
  });
});

describe('official motion', () => {
  it('holds still at SET and kicks back on the shot', () => {
    const clip = CLIPS.gun;
    const a = evalClip(clip, -1.5, {});
    const b = evalClip(clip, -0.2, {});
    for (const k of Object.keys(a)) expect(Math.abs(b[k] - a[k])).toBeLessThan(0.005);
    const fire = evalClip(clip, 0.025, {});
    expect(fire.right_wrist_pitch).toBeLessThan(b.right_wrist_pitch - 0.2);
    expect(recoilEnvelope(-0.01)).toBe(0);
    expect(recoilEnvelope(0.025)).toBeGreaterThan(0.9);
    expect(Math.abs(recoilEnvelope(1.5))).toBeLessThan(0.01);
  });

  it('raises the pistol arm before the shot and lowers it after', () => {
    const clip = CLIPS.gun;
    const idle = evalClip(clip, -6.5, {});
    const up = evalClip(clip, -1, {});
    const down = evalClip(clip, 4, {});
    expect(up.right_shoulder_pitch).toBeLessThan(idle.right_shoulder_pitch - 2);
    expect(down.right_shoulder_pitch).toBeGreaterThan(up.right_shoulder_pitch + 2);
  });
});

describe('muzzle effects', () => {
  it('are deterministic functions of time', () => {
    expect(rand(3, 7)).toBe(rand(3, 7));
    expect(flashEnvelope(-0.001)).toBe(0);
    expect(flashEnvelope(0.006)).toBeGreaterThan(0.7);
    expect(flashEnvelope(0.2)).toBeLessThan(0.01);
    const o = new Vector3(0, 0, 2);
    const d = new Vector3(0, 0, 1);
    const w = new Vector3(0.3, 0, 0);
    const s = { pos: new Vector3(), size: 0, alpha: 0, rot: 0 };
    const a = smokeParticle(5, 0.8, o, d, w, s).pos.clone();
    const b = smokeParticle(5, 0.8, o, d, w, s).pos.clone();
    expect(a.equals(b)).toBe(true);
    // the puff rises and drifts downwind
    let zSum = 0;
    let xSum = 0;
    for (let i = 0; i < 64; i++) {
      const p = smokeParticle(i, 1.2, o, d, w, s);
      zSum += p.pos.z - o.z;
      xSum += p.pos.x;
    }
    expect(zSum / 64).toBeGreaterThan(0.1);
    expect(xSum / 64).toBeGreaterThan(0.1);
  });
});
