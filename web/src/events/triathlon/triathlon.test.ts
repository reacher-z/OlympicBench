import { beforeAll, describe, expect, it } from 'vitest';
import type { Replay } from '../../core/types';
import { endedAt, loadReplay, retimed } from '../../../test/helpers/replays';
import { TRI_PITCH, courseFromHeader, fieldOf, inTank, laneY, laneYs } from './layout';
import { LegTimeline, RootTrack } from './legs';
import { MIN_SHOT, type ShotKind, buildTriProgram, leaderAt, shotAt } from './program';
import { TriCameras, kindForRig } from './cameras';
import { MAX_CANVAS, PANEL_W, ribbonChunks, startListPanels } from './textures';
import { PerspectiveCamera, Vector3 } from 'three/webgpu';

// A field of four from the recorded runs:
//   ref    the fastest recorded run, finishes first (18.90 s)
//   slow   the other recorded run, finishes second (19.32 s)
//   fell   the slower run stopped by a fall on the run leg at 16.0 s
//   crash  the fastest run at 1.25x pace, first out of the water, crashed on the bike at 8.0 s
type Key = 'ref' | 'slow' | 'fell' | 'crash';
const FALL_T = 16.0;
const CRASH_T = 8.0;

const R = {} as Record<Key, Replay>;
beforeAll(async () => {
  R.ref = await loadReplay('triathlon/reference_oracle__s303.olyr');
  R.slow = await loadReplay('triathlon/reference__s0.olyr');
  R.fell = endedAt(R.slow, FALL_T, 'FALL');
  R.crash = endedAt(retimed(R.ref, 0.8), CRASH_T, 'CRASH');
});

const rootAdr = (r: Replay) => r.header.model.bodies.find((b) => b.name === 'pelvis')!.joints[0].qposadr;

describe('triathlon course layout', () => {
  it('reads the course facts from the header', () => {
    const c = courseFromHeader(R.ref.header);
    expect(c.waterZ).toBeCloseTo(1.4, 6);
    expect(c.tank.x0).toBeCloseTo(-0.3, 3);
    expect(c.tank.x1).toBeCloseTo(12.0, 3);
    expect(c.glassY).toBeCloseTo(2.34, 6);
    expect(c.copingZ).toBeCloseTo(1.52, 6);
    expect(c.startWall.x0).toBeCloseTo(-1.2, 3);
    expect(c.tbarX).toEqual([1, 11]);
    expect(c.buoyY).toBeCloseTo(2.0, 6);
    expect(c.buoys.length).toBe(48);
    expect(c.t1.archX).toBeCloseTo(12.5, 6);
    expect(c.road.x0).toBeCloseTo(13.0, 3);
    expect(c.road.x1).toBeCloseTo(43.2, 3);
    expect(c.road.pylons).toEqual([18, 23, 28, 33, 38]);
    expect(c.t2.archX).toBeCloseTo(43, 6);
    expect(c.t2.rackY).toBeCloseTo(1.65, 6);
    expect(c.run.lineYs).toEqual([-2, -0.65, 0.65, 2]);
    expect(c.finish.x).toBeCloseTo(56, 6);
    expect(c.finish.beamZ).toBeCloseTo(2.98, 6);
    expect([c.swimStartX, c.swimEndX, c.bikeStartX, c.bikeEndX, c.runStartX]).toEqual([0.8, 12, 13, 43, 44]);
  });

  it('falls back to the recorded course without a header', () => {
    const c = courseFromHeader(null);
    expect(c.finishX).toBe(56);
    expect(c.waterZ).toBe(1.4);
    expect(c.tank.y1).toBeCloseTo(2.3, 6);
  });

  it('puts lanes side by side, symmetric, lane 0 at +y, one pitch apart', () => {
    expect(laneYs(1)).toEqual([0]);
    expect(laneYs(2)).toEqual([2.5, -2.5]);
    expect(laneYs(4)).toEqual([7.5, 2.5, -2.5, -7.5]);
    const ys = laneYs(8);
    for (let i = 1; i < ys.length; i++) expect(ys[i - 1] - ys[i]).toBeCloseTo(TRI_PITCH, 9);
    expect(ys.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 9);
    expect(laneY(3, 4)).toBe(-7.5);
  });

  it('keeps neighbouring tanks apart and spans the field over every lane', () => {
    const c = courseFromHeader(R.ref.header);
    // copings of neighbouring tanks meet but never overlap
    expect(TRI_PITCH).toBeGreaterThanOrEqual(2 * (c.copingY + c.copingHalfW) - 1e-9);
    const f = fieldOf(c, 4);
    expect(f.yMax).toBeCloseTo(7.5 + 2.5, 6);
    expect(f.yMin).toBeCloseTo(-7.5 - 2.5, 6);
    expect(f.xMin).toBeCloseTo(-1.2, 3);
    expect(f.xMax).toBeGreaterThan(c.finish.x);
    const ys = laneYs(4);
    expect(inTank(c, ys, 6, 2.5, 1.0)).toBe(true);
    expect(inTank(c, ys, 6, 5.0, 1.0)).toBe(false); // between two tanks
    expect(inTank(c, ys, 20, 2.5, 0.5)).toBe(false); // on the road
    expect(inTank(c, ys, 6, 2.5, 1.6)).toBe(false); // above the water
  });
});

describe('triathlon leg timeline', () => {
  it('splits the race at the recorded teleports', () => {
    const tl = new LegTimeline(R.ref);
    expect(tl.disc.length).toBe(2);
    expect(tl.disc[0]).toBeCloseTo(7.9398, 3);
    expect(tl.disc[1]).toBeCloseTo(12.6612, 3);
    expect(tl.leg(0)).toBe('swim');
    expect(tl.leg(7.93)).toBe('swim');
    expect(tl.leg(7.94)).toBe('bike');
    expect(tl.leg(12.7)).toBe('run');
    expect(tl.legSpan('bike')).toEqual([tl.disc[0], tl.disc[1]]);
    expect(tl.finishT).toBeCloseTo(18.896, 3);
    expect(tl.outT).toBeNull();
    expect(tl.status(-1)).toBe('pre');
    expect(tl.status(10)).toBe('racing');
    expect(tl.status(19)).toBe('finished');
  });

  it('marks crashes and falls as out of the race', () => {
    const crash = new LegTimeline(R.crash);
    expect(crash.disc.length).toBe(1);
    expect(crash.lastLeg).toBe('bike');
    expect(crash.outT).toBeCloseTo(CRASH_T, 3);
    expect(crash.status(CRASH_T - 0.7)).toBe('racing');
    expect(crash.status(CRASH_T + 0.02)).toBe('out');
    expect(crash.legSpan('run')).toBeNull();
    const fell = new LegTimeline(R.fell);
    expect(fell.lastLeg).toBe('run');
    expect(fell.outT).toBeCloseTo(FALL_T, 2);
    expect(fell.finishT).toBeNull();
  });

  it('never interpolates across a teleport', () => {
    for (const k of ['ref', 'slow', 'fell', 'crash'] as Key[]) {
      const r = R[k];
      const tl = new LegTimeline(r);
      const adr = rootAdr(r);
      tl.discLocal.forEach((d, i) => {
        const kPost = tl.firstFrameAfter(i);
        // the recording jumps between the two frames around the teleport...
        const xPre = r.frames[(kPost - 1) * r.nq + adr];
        const xPost = r.frames[kPost * r.nq + adr];
        expect(xPost - xPre).toBeGreaterThan(0.5);
        // ...and every replay time in that step samples one of them exactly
        const tPre = tl.t0 + (kPost - 1) * tl.dt;
        const tPost = tl.t0 + kPost * tl.dt;
        expect(tPre).toBeLessThan(d);
        expect(tPost).toBeGreaterThanOrEqual(d);
        for (let u = 0.01; u < 1; u += 0.07) {
          const t = tPre + u * tl.dt;
          const s = tl.snapLocal(t);
          const isPre = Math.abs(s - tPre) < 1e-9;
          const isPost = Math.abs(s - tPost) < 1e-9;
          expect(isPre || isPost).toBe(true);
          expect(isPost).toBe(t >= d);
        }
        // away from teleports time is untouched
        expect(tl.snapLocal(tPre - 0.013)).toBe(tPre - 0.013);
      });
    }
  });

  it('samples root tracks inside the segment only', () => {
    const r = R.ref;
    const tl = new LegTimeline(r);
    const tr = new RootTrack(tl, r.frames, r.nq, rootAdr(r), 2.5);
    const p = { x: 0, y: 0, z: 0 };
    const d = tl.disc[0];
    tr.at(d - 1e-4, p);
    expect(p.x).toBeLessThan(12); // still swimming
    expect(p.z).toBeGreaterThan(1.1);
    tr.at(d + 1e-4, p);
    expect(p.x).toBeGreaterThan(12.5); // on the bike, no blend with the swim
    expect(p.z).toBeLessThan(0.9);
    expect(p.y).toBeCloseTo(2.5, 0);
    // smoothing right after the teleport never reaches back into the swim
    tr.smooth(d + 0.05, 0.6, 0.3, p);
    expect(p.x).toBeGreaterThan(12.5);
    tr.smooth(d - 0.05, 0.3, 0.6, p);
    expect(p.x).toBeLessThan(12);
    expect(tr.speedX(10)).toBeGreaterThan(3);
  });
});

describe('triathlon broadcast program', () => {
  function input(keys: Key[]) {
    const tls = keys.map((k) => new LegTimeline(R[k]));
    const tracks = keys.map((k, i) => new RootTrack(tls[i], R[k].frames, R[k].nq, rootAdr(R[k]), laneY(i, keys.length)));
    const p = { x: 0, y: 0, z: 0 };
    return { timelines: tls, progress: (i: number, T: number) => tracks[i].at(T, p).x };
  }

  it('covers the whole broadcast with shots of at least MIN_SHOT', () => {
    const inp = input(['slow', 'ref', 'fell', 'crash']);
    const prog = buildTriProgram(inp);
    expect(prog.shots[0].t0).toBe(prog.start);
    expect(prog.shots[prog.shots.length - 1].t1).toBe(prog.end);
    for (let i = 0; i < prog.shots.length; i++) {
      const s = prog.shots[i];
      expect(s.t1 - s.t0).toBeGreaterThanOrEqual(MIN_SHOT - 1e-6);
      if (i > 0) expect(s.t0).toBeCloseTo(prog.shots[i - 1].t1, 9);
    }
    expect(prog.shots[0].kind).toBe('horn');
    expect(prog.shots[prog.shots.length - 1].kind).toBe('results');
  });

  it('cuts on the leader teleports into transition shots and ends on the winner at the gantry', () => {
    const inp = input(['slow', 'ref', 'fell', 'crash']);
    const prog = buildTriProgram(inp);
    const kinds = prog.shots.map((s) => s.kind);
    expect(kinds).toContain('t1');
    expect(kinds).toContain('t2');
    expect(kinds).toContain('finish');
    // every transition shot starts exactly on its subject's teleport
    for (const s of prog.shots.filter((x) => x.kind === 't1' || x.kind === 't2')) {
      const tl = inp.timelines[s.subject];
      expect(tl.disc).toContain(s.t0);
      expect(tl.leg(s.t0)).toBe(s.kind === 't1' ? 'bike' : 'run');
    }
    // the winner (Reference, 18.90 s) crosses the line inside a finish shot about them
    const fin = shotAt(prog.shots, 18.9)!;
    expect(fin.kind).toBe('finish');
    expect(fin.subject).toBe(1);
    // no shot spans a teleport of its own subject except transition shots starting on it
    for (const s of prog.shots) {
      const tl = inp.timelines[s.subject];
      for (const d of tl.disc) expect(d > s.t0 + 1e-6 && d < s.t1 - 1e-6).toBe(false);
    }
  });

  it('films each shot on the leg its subject is in', () => {
    const inp = input(['slow', 'ref', 'fell', 'crash']);
    const prog = buildTriProgram(inp);
    const legOf: Record<string, string> = { swim_under: 'swim', swim_rail: 'swim', swim_top: 'swim', bike_moto: 'bike', bike_top: 'bike', bike_wide: 'bike', run_low: 'run', run_chase: 'run' };
    for (const s of prog.shots) {
      const want = legOf[s.kind];
      if (!want) continue;
      const mid = (s.t0 + s.t1) / 2;
      expect(inp.timelines[s.subject].leg(mid)).toBe(want);
    }
  });

  it('shows the bike crash and follows the race leader', () => {
    const inp = input(['slow', 'ref', 'fell', 'crash']);
    const prog = buildTriProgram(inp);
    const crash = shotAt(prog.shots, CRASH_T + 0.01)!;
    expect(crash.subject).toBe(3);
    // the fast entrant leads out of the water and on the bike; once it has crashed it is never
    // the leader, although it lies further up the course than anyone still racing
    expect(leaderAt(inp, 3.0)).toBe(3);
    expect(leaderAt(inp, CRASH_T - 0.5)).toBe(3);
    const T = CRASH_T + 1.0;
    expect(inp.progress(3, T)).toBeGreaterThan(Math.max(inp.progress(0, T), inp.progress(1, T), inp.progress(2, T)));
    expect(leaderAt(inp, T)).not.toBe(3);
    expect(leaderAt(inp, 15)).toBe(1);
  });

  it('handles a single entrant and an entrant that never leaves the water', () => {
    const one = buildTriProgram(input(['ref']));
    expect(one.shots.length).toBeGreaterThan(4);
    expect(one.shots.every((s) => s.subject === 0)).toBe(true);
    const crashOnly = buildTriProgram(input(['crash']));
    expect(crashOnly.shots.some((s) => s.kind === 'crash' || s.kind === 't1')).toBe(true);
    expect(buildTriProgram({ timelines: [], progress: () => 0 }).shots).toEqual([]);
  });
});

describe('triathlon cameras', () => {
  // the app's default line-up order
  const keys: Key[] = ['crash', 'slow', 'ref', 'fell'];
  function rig() {
    const c = courseFromHeader(R.ref.header);
    const field = fieldOf(c, keys.length);
    const tls = keys.map((k) => new LegTimeline(R[k]));
    const tracks = keys.map((k, i) => new RootTrack(tls[i], R[k].frames, R[k].nq, rootAdr(R[k]), field.ys[i]));
    const p = { x: 0, y: 0, z: 0 };
    const prog = buildTriProgram({ timelines: tls, progress: (i, T) => tracks[i].at(T, p).x, start: -6.5 });
    return { c, field, tls, tracks, prog, cams: new TriCameras({ course: c, field, tracks, timelines: tls }) };
  }

  it('opens on the course overview during the pre-start, then the horn wide', () => {
    const { prog } = rig();
    expect(prog.start).toBe(-6.5);
    expect(prog.shots[0].kind).toBe('overview');
    expect(prog.shots[1].kind).toBe('horn');
    expect(prog.shots[1].t0).toBeLessThan(0);
    expect(shotAt(prog.shots, 0)!.kind).toBe('horn');
  });

  it('keeps the underwater camera in its subject tank and every other camera out of the water', () => {
    const { c, field, prog, cams } = rig();
    for (let T = prog.start; T < prog.end; T += 0.05) {
      const s = shotAt(prog.shots, T)!;
      const p = cams.place(s.kind, s.subject, T, s).pos;
      const ly = field.ys[s.subject];
      if (s.kind === 'swim_under') {
        expect(inTank(c, [ly], p.x, p.y, p.z, 0.2)).toBe(true);
        expect(p.z).toBeLessThan(c.waterZ - 0.3);
      } else {
        expect(inTank(c, field.ys, p.x, p.y, p.z)).toBe(false);
        expect(p.z).toBeGreaterThan(0.3);
      }
      expect(Number.isFinite(p.x + p.y + p.z)).toBe(true);
    }
  });

  it('frames the finisher large on the head-on finish and shoots the photo finish side-on, clear of the posts', () => {
    const { c, field, tls, cams } = rig();
    const i = tls.findIndex((t) => t.finishT !== null);
    const T = tls[i].finishT!;
    const ly = field.ys[i];
    for (const dt of [-1.5, -0.5, 0]) {
      const p = cams.place('finish', i, T + dt, null);
      // runner (~1.32 m) fills 40-75 % of the frame height
      const d = p.pos.x - p.target.x;
      const frameH = 2 * d * Math.tan((p.fov * Math.PI) / 360);
      expect(1.32 / frameH).toBeGreaterThan(0.4);
      expect(1.32 / frameH).toBeLessThan(0.75);
      expect(p.pos.x).toBeGreaterThan(c.finishX + 5);
    }
    const ph = cams.place('photo', i, T, null);
    // just past the line, between corridors (no post, no lane), looking back across the lane
    expect(ph.pos.x - c.finishX).toBeGreaterThan(0.25);
    expect(ph.pos.x - c.finishX).toBeLessThan(1.2);
    expect(Math.abs(ph.pos.y - ly)).toBeGreaterThan(c.corridorHalf + 0.25);
    expect(Math.abs(Math.abs(ph.pos.y - ly) - c.finish.postY)).toBeGreaterThan(0.15);
    expect(Math.abs(ph.target.y - ly)).toBeLessThan(0.5);
  });

  it('keeps the arch clocks inside title-safe or out of frame on the finish shot', () => {
    const { c, field, tls, cams } = rig();
    const yMid = (Math.min(...field.ys) + Math.max(...field.ys)) / 2;
    const cam = new PerspectiveCamera(45, 16 / 9, 0.1, 2000);
    const v = new Vector3();
    tls.forEach((tl, i) => {
      if (tl.finishT === null) return;
      for (const dt of [-1.5, -0.8, -0.3, 0]) {
        cams.place('finish', i, tl.finishT + dt, null, cam);
        // the run side sees the T1 clock (T2's clock faces the bike leg only)
        for (const a of [c.t1]) {
          const pts = [-1, 1].flatMap((sy) => [-1, 1].map((sz) => v.set(a.archX, yMid + sy * 1.2, a.archTop + 0.4 + sz * 0.3).project(cam).clone()));
          const safe = pts.every((q) => Math.abs(q.x) <= 0.8 && Math.abs(q.y) <= 0.8);
          const out = pts.every((q) => q.y > 1) || pts.every((q) => q.y < -1) || pts.every((q) => q.x > 1) || pts.every((q) => q.x < -1);
          expect(safe || out).toBe(true);
        }
      }
    });
  });

  it('is a pure function of time (the director and the plugin may both place it)', () => {
    const { prog, cams } = rig();
    const s = shotAt(prog.shots, 11.6)!;
    const a = cams.place(s.kind, s.subject, 11.6, s).pos.clone();
    cams.place('bike_top', 0, 3.0, null);
    const b = cams.place(s.kind, s.subject, 11.6, s).pos;
    expect(b.distanceTo(a)).toBe(0);
  });

  it('maps director rigs to shots on the subject leg', () => {
    const m = (rig: string, leg: 'swim' | 'bike' | 'run', T = 5): ShotKind | null => kindForRig(rig, leg, T);
    expect(m('underwater', 'swim')).toBe('swim_under');
    expect(m('follow', 'bike')).toBe('bike_moto');
    expect(m('wide', 'bike')).toBe('bike_wide');
    expect(m('wide', 'run')).toBe('run_wide');
    expect(m('overhead', 'swim')).toBe('swim_top');
    expect(m('photo_finish', 'run')).toBe('photo');
    expect(m('low_start', 'swim', 0.5)).toBe('horn');
    expect(m('orbit', 'run')).toBeNull();
    expect(m('free', 'run')).toBeNull();
  });
});

describe('triathlon venue textures', () => {
  it('never draws a board ribbon wider than MAX_CANVAS, for every line-up size', () => {
    for (let n = 1; n <= 8; n++) {
      const agents = Array.from({ length: n }, (_, i) => ({ name: `Agent ${i}`, primary: '#3366ff', secondary: '#ffcc00' }));
      const panels = startListPanels(agents);
      const chunks = ribbonChunks(panels);
      expect(chunks.flat()).toEqual(panels);
      for (const ch of chunks) {
        expect(ch.length).toBeGreaterThan(0);
        expect(ch.length * PANEL_W).toBeLessThanOrEqual(MAX_CANVAS);
      }
      // every agent gets a board
      for (const a of agents) expect(panels.some((p) => p.text === a.name.toUpperCase())).toBe(true);
    }
    expect(MAX_CANVAS).toBeLessThanOrEqual(4096);
  });
});
