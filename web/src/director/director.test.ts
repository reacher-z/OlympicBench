import { readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { BoxGeometry, type Material, Matrix4, Mesh, MeshStandardNodeMaterial, PerspectiveCamera, Vector3 } from 'three/webgpu';
import { beforeAll, describe, expect, it } from 'vitest';
import { makeReplay } from '../../test/helpers/synthetic';
import { Bus } from '../core/bus';
import { BroadcastClock } from '../core/clock';
import type { EntrantInfo, OlyrMark, Replay } from '../core/types';
import { Entrant } from '../entrants/entrant';
import { GenericEventScene } from '../events/generic';
import { decodeOlyr } from '../replay/decode';
import type { Stage } from '../stage/renderer';
import { Analysis } from './analysis';
import { Director, IMPLEMENTED_RIGS, parseRig } from './director';
import { MIN_AIR, MIN_SHOT, REPLAY_SPEED, TAIL, type Shot, airAt, buildProgram, coverCallouts, normalizeShots, shotAt } from './program';
import { LEAD_FRACTION, RAIL_MAX_FOV, RAIL_Z, Rigs, makePose } from './rigs';
import { MarkBoard } from './markers';
import { springAt } from './smooth';

const REPLAYS = resolve(import.meta.dirname, '../../public/replays');

function info(replay: Replay, lane: number): EntrantInfo {
  return {
    replay,
    team: { id: 'baseline', name: 'Baseline', primary: '#888888', secondary: '#222222', logo: null },
    displayName: replay.header.agent.display_name,
    lane,
    bib: lane + 1,
  };
}

/** Runner along +x: speed v (m/s) after the gun, falls (z drops) at fallAt if given. */
function runner(v: number, opts: { dur?: number; tGun?: number; fallAt?: number; finishX?: number } = {}): Replay {
  const dt = 0.02;
  const dur = opts.dur ?? 12;
  const tGun = opts.tGun ?? 0.4;
  const n = Math.round(dur / dt) + 1;
  const rows: number[][] = [];
  let finishT: number | null = null;
  for (let k = 0; k < n; k++) {
    const t = k * dt;
    const run = Math.max(0, t - tGun);
    const fallen = opts.fallAt !== undefined && t > opts.fallAt;
    const x = fallen ? v * Math.max(0, opts.fallAt! - tGun) : v * run;
    if (finishT === null && opts.finishX !== undefined && x >= opts.finishX) finishT = t;
    rows.push([x, 0, fallen ? 0.35 : 0.79, 1, 0, 0, 0, 0]);
  }
  const marks: OlyrMark[] = [{ t: tGun, kind: 'gun' }];
  if (finishT !== null) marks.push({ t: finishT, kind: 'finish', value: finishT - tGun, pos: [opts.finishX!, 0, 0] });
  const valid = finishT !== null;
  return makeReplay(rows, {
    event: { id: 'sprint_100m', name: '100m', category: 'track', unit: 's', higher_is_better: false },
    sync: { t_start: 0, t_gun: tGun },
    marks,
    physics: { start_x: 0, finish_x: opts.finishX ?? 25 },
    result: {
      valid,
      raw_score: valid ? finishT! - tGun : (null as unknown as number),
      medal: 'NONE',
      normalized_score: null,
      fouls: opts.fallAt !== undefined ? [{ t: opts.fallAt, code: 'FALL_DNF', message: 'fell' }] : [],
      metrics: {},
    },
  });
}

function place(replays: Replay[], eventId: string): { entrants: Entrant[]; scene: GenericEventScene } {
  const scene = new GenericEventScene(eventId);
  const entrants = replays.map((r, i) => new Entrant(info(r, i)));
  entrants.forEach((e, i) => e.setLaneTransform(scene.laneTransform(i, entrants.length)));
  (scene as unknown as { entrants: Entrant[] }).entrants = entrants;
  return { entrants, scene };
}

function sprintField(): { entrants: Entrant[]; scene: GenericEventScene } {
  return place(
    [
      runner(2.0, { finishX: 25, dur: 14 }),
      runner(1.9, { finishX: 25, dur: 14 }),
      runner(1.6, { fallAt: 6, dur: 7 }),
      runner(1.2, { fallAt: 1.2, dur: 2 }),
      runner(1.7, { finishX: 25, dur: 16 }),
      runner(0.5, { fallAt: 0.9, dur: 1.5 }),
    ],
    'sprint_100m',
  );
}

function fakeStage(): Stage {
  const camera = new PerspectiveCamera(40, 16 / 9, 0.05, 1500);
  camera.up.set(0, 0, 1);
  const clock = new BroadcastClock();
  const bus = new Bus();
  const stage = { camera, clock, bus, setFocus: () => undefined } as unknown as Stage;
  return stage;
}

/** Screen-space x fraction (0 = left, 1 = right) of a world point for a pose. */
function screenX(pos: Vector3, look: Vector3, fov: number, aspect: number, p: Vector3): number {
  const cam = new PerspectiveCamera(fov, aspect, 0.05, 1000);
  cam.up.set(0, 0, 1);
  cam.position.copy(pos);
  cam.lookAt(look);
  cam.updateMatrixWorld(true);
  const v = p.clone().project(cam);
  return (v.x + 1) / 2;
}

describe('program cut rules', () => {
  it('normalizes shots to a contiguous list with no cut faster than the minimum', () => {
    const shots = normalizeShots(
      [
        { t0: 0, t1: 0.4, rig: 'wide' },
        { t0: 0.4, t1: 3, rig: 'rail' },
        { t0: 3, t1: 3.6, rig: 'overhead' },
        { t0: 3.6, t1: 8, rig: 'rail' },
        { t0: 8, t1: 9, rig: 'follow' },
      ],
      0,
      9,
      MIN_SHOT,
    );
    expect(shots[0].t0).toBe(0);
    expect(shots[shots.length - 1].t1).toBe(9);
    for (let i = 0; i < shots.length; i++) {
      expect(shots[i].t1 - shots[i].t0).toBeGreaterThanOrEqual(MIN_SHOT - 1e-9);
      if (i) {
        expect(shots[i].t0).toBeCloseTo(shots[i - 1].t1, 9);
        expect(shots[i].rig === shots[i - 1].rig && shots[i].variant === shots[i - 1].variant).toBe(false);
      }
    }
  });

  it('directs a race: start, tracking, photo finish, replay of the first finish, results', () => {
    const { entrants, scene } = sprintField();
    const an = new Analysis({ eventId: 'sprint_100m', entrants, scene });
    const prog = buildProgram(an);
    expect(prog.end).toBeCloseTo(an.end + TAIL, 9);
    expect(prog.shots[0].rig).toBe('low_start');
    for (const s of prog.shots) expect(s.t1 - s.t0).toBeGreaterThanOrEqual(MIN_SHOT - 1e-9);
    expect(prog.shots.some((s) => s.rig === 'rail')).toBe(true);
    const winner = an.tracks.findIndex((t) => t.finishT === an.firstFinishT);
    expect(winner).toBe(0);
    expect(prog.replays).toHaveLength(1);
    const r = prog.replays[0];
    expect(r.key.kind).toBe('finish');
    expect(r.subject).toBe(winner);
    expect(r.speed).toBe(REPLAY_SPEED);
    expect(r.from).toBeLessThan(r.key.T);
    expect(r.to).toBeGreaterThan(r.key.T);
    expect(r.trigger).toBeGreaterThan(r.key.T);
    expect(r.trigger).toBeLessThanOrEqual(an.end);
    // a cut lands exactly on the trigger, so live resumes on a fresh shot of full length
    expect(prog.shots.some((s) => Math.abs(s.t0 - r.trigger) < 1e-9)).toBe(true);
    const finish = shotAt(prog.shots, r.trigger - 0.01);
    expect(finish?.rig).toBe('low_start');
    expect(finish?.variant).toBe('finishwide');
    for (const s of r.shots) expect((s.t1 - s.t0) / REPLAY_SPEED).toBeGreaterThanOrEqual(MIN_SHOT - 1e-9);
    // replay angles differ from the live shot at the moment
    const live = shotAt(prog.shots, r.key.T)!;
    expect(r.shots.every((s) => s.rig !== live.rig || s.variant !== live.variant)).toBe(true);
  });

  it('puts a call-out on air only while the edit frames its entrant or the field', () => {
    // hero (0) on a rail all race; entrant 2 falls at 4 s; entrant 1 finishes at 9 s on a wide
    const shots: Shot[] = [
      { t0: -3, t1: 2, rig: 'low_start', label: 'start' },
      { t0: 2, t1: 7, rig: 'rail', subject: 0 },
      { t0: 7, t1: 16, rig: 'wide' },
    ];
    const subjectAt = (s: Shot) => (s.rig === 'wide' || s.rig === 'low_start' ? -1 : (s.subject ?? 0));
    const cues = [
      { T: 0.4, dur: 3.2, kind: 'out', index: 3 },
      { T: 4, dur: 3.2, kind: 'out', index: 2 },
      { T: 4.5, dur: 3.2, kind: 'out', index: 4 },
      { T: 9, dur: 3.2, kind: 'finish', index: 1 },
      { T: 15.5, dur: 3.2, kind: 'finish', index: 0 },
    ];
    const { shots: out, airs } = coverCallouts(shots, -3, 16, [], [[-3, 1]], {
      callouts: cues,
      subjectAt,
      until: 15,
      rigFor: () => ({ rig: 'follow' }),
    });
    // contiguous, no cut faster than the minimum
    for (let i = 0; i < out.length; i++) {
      expect(out[i].t1 - out[i].t0).toBeGreaterThanOrEqual(MIN_SHOT - 1e-9);
      if (i) expect(out[i].t0).toBeCloseTo(out[i - 1].t1, 9);
    }
    // the fall in the start shot airs over the head-on wide; the fall at 4 s gets its own shot
    expect(airs.find((a) => a.index === 3)?.from).toBeCloseTo(0.4, 6);
    const a2 = airs.find((a) => a.index === 2)!;
    expect(a2.from).toBeCloseTo(4, 6);
    expect(shotAt(out, 4.1)?.subject).toBe(2);
    // the second fall waits for the first lower third to leave, then gets its cut
    const a4 = airs.find((a) => a.index === 4)!;
    expect(a4.from).toBeGreaterThanOrEqual(a2.to - 1e-9);
    // the finish at 9 airs on the wide once the fall before it has left; the call-out after
    // `until` is left to the results board
    const a1 = airs.find((a) => a.index === 1)!;
    expect(a1.from).toBeCloseTo(Math.max(9, a4.to), 6);
    expect(airs.some((a) => a.index === 0)).toBe(false);
    for (let i = 1; i < airs.length; i++) expect(airs[i].from).toBeGreaterThanOrEqual(airs[i - 1].to - 1e-9);
    for (const a of airs) {
      expect(a.to - a.from).toBeGreaterThanOrEqual(MIN_AIR - 1e-9);
      for (let t = a.from; t < a.to; t += 0.05) {
        const k = subjectAt(shotAt(out, t)!);
        expect(k < 0 || k === a.index, `air ${a.index} @${t}`).toBe(true);
      }
    }
    // a protected window (the replayed moment) is never cut into
    const kept = coverCallouts(shots, -3, 16, [], [[-3, 1], [3, 7]], { callouts: [cues[1]], subjectAt, until: 15, rigFor: () => ({ rig: 'follow' }) });
    for (let t = 3; t < 7; t += 0.1) expect(shotAt(kept.shots, t)?.subject).toBe(0);
  });

  it('is a pure function of the analysis', () => {
    const a = sprintField();
    const b = sprintField();
    const pa = buildProgram(new Analysis({ eventId: 'sprint_100m', ...a }));
    const pb = buildProgram(new Analysis({ eventId: 'sprint_100m', ...b }));
    expect(JSON.stringify(pa)).toBe(JSON.stringify(pb));
  });
});

describe('rigs', () => {
  it('keep screen direction: every rig shoots from the main-stand (-y) side', () => {
    const { entrants, scene } = sprintField();
    const an = new Analysis({ eventId: 'sprint_100m', entrants, scene });
    const rigs = new Rigs(an);
    const pose = makePose();
    const rigIds = ['wide', 'rail', 'low_start', 'overhead', 'follow', 'photo_finish'] as const;
    for (const rig of rigIds) {
      for (let T = 0; T < an.end; T += 0.7) {
        rigs.pose(rig, T, {}, pose);
        expect(pose.pos.y, `${rig} @ ${T}`).toBeLessThan(pose.look.y + 1e-6);
        // travelling +x must read left -> right: camera right vector has +x component >= 0
        const fwd = pose.look.clone().sub(pose.pos).normalize();
        const right = fwd.clone().cross(new Vector3(0, 0, 1));
        expect(right.x, `${rig} @ ${T}`).toBeGreaterThanOrEqual(-1e-6);
      }
    }
  });

  it('rail: long lens just above the hips, leader framed with lead room', () => {
    const { entrants, scene } = sprintField();
    const an = new Analysis({ eventId: 'sprint_100m', entrants, scene });
    const rigs = new Rigs(an);
    const pose = makePose();
    for (const T of [3, 5, 7, 9]) {
      rigs.pose('rail', T, {}, pose);
      expect(pose.fov).toBeLessThanOrEqual(RAIL_MAX_FOV);
      expect(pose.pos.z).toBeCloseTo(RAIL_Z, 6);
      const lead = an.tracks[an.leaderAt(T)].rootAt(T, new Vector3());
      const sx = screenX(pose.pos, pose.look, pose.fov, rigs.aspect, lead);
      expect(sx).toBeGreaterThan(LEAD_FRACTION - 0.06);
      expect(sx).toBeLessThan(LEAD_FRACTION + 0.06);
    }
  });

  it('spring smoothing has no lag at constant velocity and is continuous', () => {
    const out = new Vector3();
    const lin = (t: number, o: Vector3) => o.set(3 * t, 0, 0);
    springAt(lin, 5, 2.4, out);
    expect(out.x).toBeCloseTo(15, 6);
    // a 0.1 s ramp (the fastest change a recorded track makes, e.g. a lead change)
    const step = (t: number, o: Vector3) => o.set(Math.min(1, Math.max(0, (t - 1) / 0.1)), 0, 0);
    let prev = springAt(step, 0, 2.4, new Vector3()).x;
    for (let T = 0.01; T < 3; T += 0.01) {
      const x = springAt(step, T, 2.4, out).x;
      expect(Math.abs(x - prev)).toBeLessThan(0.05);
      prev = x;
    }
  });
});

describe('director', () => {
  it('parses rig requests with an optional lane', () => {
    expect(parseRig('follow:3')).toEqual({ rig: 'follow', lane: 3 });
    expect(parseRig('rail')).toEqual({ rig: 'rail' });
    expect(parseRig('bogus')).toEqual({ rig: 'auto' });
    expect(parseRig(undefined)).toEqual({ rig: 'auto' });
    for (const r of ['wide', 'rail', 'low_start', 'overhead', 'follow', 'orbit', 'underwater', 'photo_finish', 'implement', 'free']) {
      expect(IMPLEMENTED_RIGS).toContain(r);
    }
  });

  it('is deterministic for a given T regardless of history', () => {
    const { entrants, scene } = sprintField();
    const sa = fakeStage();
    const da = new Director(sa, sa.bus);
    sa.clock.setSpan(-0.4, 15.6);
    da.setEntrants(entrants, scene);
    da.setRig('auto');
    const sb = fakeStage();
    const db = new Director(sb, sb.bus);
    sb.clock.setSpan(-0.4, 15.6);
    db.setEntrants(entrants, scene);
    db.setRig('auto');
    for (const T of [-0.3, 1, 4.2, 8.8, 12.1, 13.9, 16.5]) {
      da.update(T, 0);
      for (const h of [0.5, 9, 2.2, T + 3]) db.update(h, 0);
      db.update(T, 0);
      const ma = new Matrix4().copy(sa.camera.matrixWorld);
      sa.camera.updateMatrixWorld(true);
      sb.camera.updateMatrixWorld(true);
      expect(sb.camera.matrixWorld.toArray().map((v) => +v.toFixed(9))).toEqual(sa.camera.matrixWorld.toArray().map((v) => +v.toFixed(9)));
      expect(sb.camera.fov).toBeCloseTo(sa.camera.fov, 9);
      void ma;
    }
  });

  it('plays a slow-motion replay after the key moment and returns to live', () => {
    const { entrants, scene } = sprintField();
    const stage = fakeStage();
    const clock = stage.clock;
    const d = new Director(stage, stage.bus);
    const span = { start: Math.min(0, ...entrants.map((e) => e.span.start)), end: Math.max(...entrants.map((e) => e.span.end)) };
    clock.setSpan(span.start, span.end);
    d.setEntrants(entrants, scene);
    d.setRig('auto');
    const prog = d.program!;
    expect(clock.duration).toBeCloseTo(span.end + TAIL, 9);
    const r = prog.replays[0];
    const events: string[] = [];
    stage.bus.on('replay', (p) => events.push(`replay ${p.from.toFixed(2)} ${p.speed}`));
    stage.bus.on('live', (p) => events.push(`live ${p.T.toFixed(2)}`));
    clock.seek(r.key.T - 1);
    clock.playing = true;
    let sawLetterbox = false;
    let minSpeed = 1;
    let entryRig: string | null = null;
    let rigBeforeEntry: string | null = null;
    for (let i = 0; i < 2000 && clock.playing; i++) {
      const before = d.active;
      const T = clock.tick(1 / 60);
      d.update(T, 1 / 60);
      if (events.length === 1 && entryRig === null) {
        // the frame the replay is triggered still shows the shot that led into it
        entryRig = d.active;
        rigBeforeEntry = before;
        expect(d.cinema.letterbox).toBe(false);
      }
      sawLetterbox ||= d.cinema.letterbox;
      minSpeed = Math.min(minSpeed, clock.speed);
      if (events.length >= 2 && T > r.trigger + 0.5) break;
    }
    expect(entryRig).toBe(rigBeforeEntry);
    expect(events[0]).toBe(`replay ${r.from.toFixed(2)} ${REPLAY_SPEED}`);
    expect(events[1]).toBe(`live ${r.trigger.toFixed(2)}`);
    expect(sawLetterbox).toBe(true);
    expect(minSpeed).toBe(REPLAY_SPEED);
    expect(clock.speed).toBe(1);
    expect(d.cinema.letterbox).toBe(false);
    expect(clock.T).toBeGreaterThan(r.trigger);
  });

  it('prewarms its material swaps in one render and undoes them', () => {
    const { entrants, scene } = sprintField();
    for (const e of entrants) e.root.add(new Mesh(new BoxGeometry(0.3, 0.3, 1.6), new MeshStandardNodeMaterial()));
    const stage = fakeStage();
    const d = new Director(stage, stage.bus);
    stage.clock.setSpan(-0.4, 15.6);
    d.setEntrants(entrants, scene);
    const meshes = entrants.flatMap((e) => {
      const list: Mesh[] = [];
      e.root.traverse((o) => {
        if ((o as Mesh).isMesh) list.push(o as Mesh);
      });
      return list;
    });
    expect(meshes.length).toBeGreaterThanOrEqual(entrants.length);
    const before = meshes.map((m) => [m.material, m.castShadow]);
    let renders = 0;
    d.prewarmSwaps(() => {
      renders++;
      for (const m of meshes) expect((m.material as Material).name).toBe('director-ghost');
    });
    expect(renders).toBe(1);
    expect(meshes.map((m) => [m.material, m.castShadow])).toEqual(before);
  });

  it("hands the live auto camera to a scene that directs itself, keeping replays", () => {
    const { entrants, scene } = sprintField();
    const stage = fakeStage();
    const clock = stage.clock;
    const d = new Director(stage, stage.bus);
    clock.setSpan(-0.4, 15.6);
    const asked: string[] = [];
    // a self-directing scene (triathlon): 'auto' places a fixed marker camera, other rigs decline
    (scene as unknown as { cameraRig: (rig: string, T: number, dt: number, cam: PerspectiveCamera) => boolean }).cameraRig = (rig, _T, _dt, cam) => {
      asked.push(rig);
      if (rig !== 'auto') return false;
      cam.position.set(1, -50, 7);
      cam.lookAt(1, 0, 0);
      return true;
    };
    d.setEntrants(entrants, scene);
    d.setRig('auto');
    d.update(2, 0);
    expect(asked[0]).toBe('auto');
    expect(stage.camera.position.toArray()).toEqual([1, -50, 7]);
    expect(d.replaySubject).toBe(-1);
    // the replay itself is still the director's: its own angles, about the replayed entrant
    const r = d.program!.replays[0];
    d.setRig('replay');
    d.update((r.from + r.to) / 2, 0);
    expect(stage.camera.position.y).not.toBe(-50);
    expect(d.replaySubject).toBe(r.subject);
  });

  it('does not replay a moment the viewer skipped over', () => {
    const { entrants, scene } = sprintField();
    const stage = fakeStage();
    const clock = stage.clock;
    const d = new Director(stage, stage.bus);
    clock.setSpan(-0.4, 15.6);
    d.setEntrants(entrants, scene);
    const r = d.program!.replays[0];
    let replays = 0;
    stage.bus.on('replay', () => replays++);
    clock.seek(r.trigger - 0.1); // scrubbed straight past the finish
    d.update(clock.T, 0);
    clock.playing = true;
    for (let i = 0; i < 60; i++) d.update(clock.tick(1 / 60), 1 / 60);
    expect(replays).toBe(0);
  });
});

describe('baseline replays (all 19 events)', () => {
  const cases: { event: string; replays: Replay[] }[] = [];
  beforeAll(async () => {
    for (const ev of readdirSync(REPLAYS, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name).sort()) {
      const files = readdirSync(resolve(REPLAYS, ev)).filter((f) => f.endsWith('.olyr')).sort();
      const replays: Replay[] = [];
      for (const f of files) {
        const u8 = readFileSync(resolve(REPLAYS, ev, f));
        replays.push(await decodeOlyr(u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength) as ArrayBuffer, f));
      }
      cases.push({ event: ev, replays });
    }
  });

  it('build a valid program and finite poses for every rig', () => {
    expect(cases.length).toBe(19);
    for (const { event, replays } of cases) {
      const { entrants, scene } = place(replays, event);
      const an = new Analysis({ eventId: event, entrants, scene });
      const prog = buildProgram(an);
      expect(prog.shots.length, event).toBeGreaterThan(0);
      expect(prog.shots[0].t0).toBeCloseTo(prog.start, 9);
      expect(prog.shots[prog.shots.length - 1].t1).toBeCloseTo(prog.end, 9);
      const total = prog.end - prog.start;
      for (const s of prog.shots) if (total >= MIN_SHOT) expect(s.t1 - s.t0, `${event} ${s.rig}`).toBeGreaterThanOrEqual(MIN_SHOT - 1e-9);
      for (const r of prog.replays) {
        expect(r.trigger, event).toBeGreaterThan(prog.start);
        for (const s of r.shots) expect((s.t1 - s.t0) / r.speed, `${event} replay ${s.rig}`).toBeGreaterThanOrEqual(MIN_SHOT - 1e-9);
      }
      if (['long_jump', 'javelin_throw', 'discus_throw', 'hammer_throw', 'shot_put'].includes(event) && an.landingMarks().length) {
        const last = prog.shots[prog.shots.length - 1];
        expect(last.rig, event).toBe('overhead');
        expect(last.variant, event).toBe('compare');
        // the compare shot carries a ground marker per landing mark, shown only while on air
        const rigsC = new Rigs(an);
        const board = new MarkBoard(an, entrants.map((e) => e.info.team.primary));
        expect(board.count, event).toBe(an.landingMarks().length);
        rigsC.pose('overhead', last.t0 + 0.5, { variant: 'compare', t0: last.t0 }, makePose());
        expect(rigsC.comparing, event).toBe(true);
        board.update(rigsC.comparing, 30);
        expect(board.group.visible, event).toBe(true);
        rigsC.pose('rail', last.t0 + 0.5, {}, makePose());
        board.update(rigsC.comparing, 30);
        expect(board.group.visible, event).toBe(false);
        board.dispose();
      }
      // the live edit's lower thirds always match the picture
      const stage = fakeStage();
      const director = new Director(stage, new Bus());
      director.setEntrants(entrants, scene);
      const airs = director.program?.airs ?? [];
      if (event !== 'triathlon') expect(airs.length, `${event} call-outs on air`).toBeGreaterThan(0);
      const p = director.program!;
      let mism = 0;
      for (let T = Math.max(p.start, -2); T < p.end; T += 0.1) {
        const a = airAt(airs, T);
        if (!a) continue;
        const s = shotAt(p.shots, T)!;
        const rigsP = director.rigs!;
        rigsP.letterbox = false;
        const k = s.variant === 'results' || s.variant === 'compare' || s.variant === 'lineup' ? -1 : rigsP.pose(s.rig, T, { subject: s.subject, variant: s.variant, t0: s.t0, t1: s.t1 }, makePose()).subject;
        if (k >= 0 && k !== a.index) {
          mism++;
          console.log(event, T.toFixed(2), JSON.stringify(s), k, JSON.stringify(a));
        }
      }
      expect(mism, `${event} lower third about a robot off screen`).toBe(0);
      director.dispose();
      const rigs = new Rigs(an);
      const pose = makePose();
      for (const rig of ['wide', 'rail', 'low_start', 'overhead', 'follow', 'orbit', 'underwater', 'photo_finish', 'implement'] as const) {
        for (let T = prog.start; T <= prog.end; T += 0.9) {
          rigs.pose(rig, T, {}, pose);
          for (const v of [pose.pos.x, pose.pos.y, pose.pos.z, pose.look.x, pose.look.y, pose.look.z, pose.fov]) {
            expect(Number.isFinite(v), `${event} ${rig} @${T}`).toBe(true);
          }
          expect(pose.pos.distanceTo(pose.look), `${event} ${rig}`).toBeGreaterThan(0.1);
          if (rig === 'underwater' && an.waterZ !== undefined) {
            const wall = rigs.pose('underwater', T, { variant: 'wall' }, makePose());
            expect(wall.pos.z, event).toBeGreaterThanOrEqual(0.35 - 1e-9);
            expect(wall.pos.z, event).toBeLessThanOrEqual(an.waterZ - 0.35 + 1e-9);
            rigs.pose(rig, T, {}, pose);
            // inside the water, clear of the floor and the surface
            expect(pose.pos.z, event).toBeGreaterThanOrEqual(0.35 - 1e-9);
            expect(pose.pos.z, event).toBeLessThanOrEqual(an.waterZ - 0.35 + 1e-9);
          }
        }
      }
    }
  });
});
