// Composition checks on the real line-ups (the default line-up of each event in
// web/public/replays): what each shot keeps in the picture, measured by projecting the
// entrants through the rig's pose.
import { readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import { beforeAll, describe, expect, it } from 'vitest';
import type { EntrantInfo, Replay } from '../core/types';
import { Entrant } from '../entrants/entrant';
import { GenericEventScene } from '../events/generic';
import { decodeOlyr } from '../replay/decode';
import { Analysis } from './analysis';
import { COMPARE_HOLD, holdForCompare } from './director';
import { MAX_LIVE, buildProgram, capLive } from './program';
import { type CamPose, LETTERBOX_ASPECT, MAX_COMPARE_DIST, Rigs, WIDE_MIN_ROBOT, boardBottom, makePose } from './rigs';
import { Scenery } from './scenery';
import { defaultRoster } from '../ui/roster';
import { publicIndex } from '../../test/helpers/replays';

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

const cases = new Map<string, Replay[]>();

beforeAll(async () => {
  const index = publicIndex();
  for (const ev of readdirSync(REPLAYS, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name).sort()) {
    // the line-up the viewer opens the event with, in lane order
    const files = defaultRoster(index, ev, 8).lanes().map((e) => e.path.split('/').pop()!);
    const replays: Replay[] = [];
    for (const f of files) {
      const u8 = readFileSync(resolve(REPLAYS, ev, f));
      replays.push(await decodeOlyr(u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength) as ArrayBuffer, f));
    }
    cases.set(ev, replays);
  }
});

const placed = new Map<string, Entrant[]>();

function analysis(event: string): Analysis {
  const replays = cases.get(event)!;
  const scene = new GenericEventScene(event);
  const entrants = replays.map((r, i) => new Entrant(info(r, i)));
  entrants.forEach((e, i) => e.setLaneTransform(scene.laneTransform(i, entrants.length)));
  (scene as unknown as { entrants: Entrant[] }).entrants = entrants;
  placed.set(event, entrants);
  return new Analysis({ eventId: event, entrants, scene });
}

/** Top of the head, both feet and both hands of the posed robot at T. */
function posedBody(e: Entrant, T: number): Vector3[] {
  e.update(T);
  const pelvis = e.worldPos('pelvis', new Vector3());
  const torso = e.worldPos('torso_link', new Vector3());
  const head = torso.clone().addScaledVector(torso.clone().sub(pelvis).normalize(), 0.47);
  const out = [head];
  for (const n of ['left_ankle_roll_link', 'right_ankle_roll_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link']) out.push(e.worldPos(n, new Vector3()));
  return out;
}

const cam = new PerspectiveCamera(40, 16 / 9, 0.05, 2000);
cam.up.set(0, 0, 1);

/** NDC of a world point through a pose (z > 1: behind the camera). */
function ndc(pose: CamPose, aspect: number, p: Vector3): Vector3 {
  cam.fov = pose.fov;
  cam.aspect = aspect;
  cam.updateProjectionMatrix();
  cam.position.copy(pose.pos);
  cam.lookAt(pose.look);
  cam.updateMatrixWorld(true);
  return p.clone().project(cam);
}

/** Head and feet of a robot whose pelvis is at `root` (lying down: both near the ground). */
function body(root: Vector3): [Vector3, Vector3] {
  const up = root.z > 0.45;
  return [root.clone().setZ(root.z + (up ? 0.58 : 0.25)), root.clone().setZ(Math.max(0, root.z - (up ? 0.76 : 0.3)))];
}

describe('framing on the real line-ups', () => {
  it('replays keep the subject head to feet inside the letterboxed picture', () => {
    const aspect = 16 / 9;
    const vis = aspect / LETTERBOX_ASPECT;
    for (const [event] of cases) {
      const an = analysis(event);
      if (an.kind === 'tri') continue; // the triathlon scene places its own cameras
      const prog = buildProgram(an);
      const rigs = new Rigs(an);
      rigs.aspect = aspect;
      rigs.letterbox = true;
      const pose = makePose();
      for (const r of prog.replays) {
        for (const s of r.shots) {
          // the implement rig follows the flight and the race finish camera the whole run-in
          // and the pool's wall camera has the swimmer touch right in front of the lens
          if (s.rig === 'implement' || (s.rig === 'photo_finish' && an.kind !== 'vjump') || s.variant === 'wall') continue;
          const e = placed.get(event)![s.subject ?? r.subject];
          for (const f of [0.15, 0.5, 0.85]) {
            const T = s.t0 + f * (s.t1 - s.t0);
            rigs.pose(s.rig, T, { subject: s.subject, variant: s.variant, t0: s.t0, t1: s.t1 }, pose);
            const pts = posedBody(e, T);
            pts.forEach((p, k) => {
              const v = ndc(pose, aspect, p);
              const label = `${event} replay ${s.rig}${s.variant ? ':' + s.variant : ''} ${['head', 'left foot', 'right foot', 'left hand', 'right hand'][k]} @${T.toFixed(2)}`;
              expect(v.z, label).toBeLessThan(1);
              // head and feet 14%..86% down the picture (inside the 2.39:1 bars); hands inside it
              expect(Math.abs(v.y), label).toBeLessThanOrEqual((k < 3 ? 0.72 : 0.96) * vis + 1e-6);
              expect(Math.abs(v.x), label).toBeLessThanOrEqual(1);
            });
          }
        }
      }
    }
  });

  it.each([
    ['from the stand', false],
    ['from the infield jib', true],
  ])('race wides %s keep the robots readable and the pack in the lower middle of the frame', (_, venue) => {
    for (const event of ['sprint_100m', 'hurdles_110m', 'race_walk', 'cycling']) {
      const an = analysis(event);
      const prog = buildProgram(an);
      const rigs = new Rigs(an);
      // an open venue: nothing near any lens
      if (venue) rigs.scenery = new Scenery(null, { exclude: [], y0: an.laneMinY - 3, x0: an.bounds.min[0] - 20, x1: an.bounds.max[0] + 20, field: an.bounds });
      const pose = makePose();
      for (const s of prog.shots.filter((x) => x.rig === 'wide' && !x.variant && x.t0 >= 0)) {
        const T = (s.t0 + s.t1) / 2;
        rigs.pose('wide', T, { subject: s.subject, t0: s.t0, t1: s.t1 }, pose);
        let top = Infinity;
        let bottom = -Infinity;
        let tallest = 0;
        for (const t of an.tracks) {
          const root = t.rootAt(T, new Vector3());
          if (root.z < 0.5) continue;
          const [head, feet] = body(root);
          const h = ndc(pose, rigs.aspect, head);
          const f = ndc(pose, rigs.aspect, feet);
          top = Math.min(top, (1 - h.y) / 2);
          bottom = Math.max(bottom, (1 - f.y) / 2);
          tallest = Math.max(tallest, (h.y - f.y) / 2);
        }
        if (!Number.isFinite(top)) continue;
        const label = `${event} wide @${T.toFixed(2)}`;
        expect(tallest, label).toBeGreaterThanOrEqual(WIDE_MIN_ROBOT * 0.85);
        // no band of empty infield above the pack: it sits around 55-64% down the frame
        expect(top, label).toBeGreaterThan(0.25);
        expect(bottom, label).toBeLessThan(0.95);
        expect((top + bottom) / 2, label).toBeGreaterThan(0.42);
      }
    }
  });

  it('no live shot runs longer than MAX_LIVE except the results backdrops', () => {
    for (const [event] of cases) {
      const an = analysis(event);
      const prog = buildProgram(an);
      for (const s of prog.shots) {
        if (s.variant === 'results' || s.variant === 'compare' || s.variant === 'lineup') continue;
        expect(s.t1 - s.t0, `${event} ${s.rig} ${s.t0.toFixed(2)}`).toBeLessThanOrEqual(MAX_LIVE + 1e-6);
      }
    }
  });

  it('splits a long shot into alternating angles', () => {
    const an = analysis('swimming');
    const out = capLive([{ t0: 0, t1: 13, rig: 'rail', subject: 1 }], an);
    expect(out.length).toBe(3);
    expect(out.map((s) => s.rig)).toEqual(['rail', 'underwater', 'rail']);
    expect(out[0].t0).toBe(0);
    expect(out[2].t1).toBe(13);
  });

  it('race walk stays on the walkers still moving after the winner, then the results', () => {
    const an = analysis('race_walk');
    const prog = buildProgram(an);
    const results = prog.shots.find((s) => s.variant === 'results')!;
    const moving = an.tracks.filter((t) => !(t.valid && t.finishT !== null)).map((t) => Math.min(t.moveEnd, t.downT ?? Infinity, t.fallT ?? Infinity));
    const lastMove = Math.max(...moving, an.firstFinishT ?? 0);
    expect(results.t0).toBeGreaterThanOrEqual(Math.min(lastMove, prog.end - 3.5) - 1e-6);
    expect(results.t1 - results.t0).toBeLessThanOrEqual(MAX_LIVE + 1e-6);
  });

  it('the hurdles start shot sees over the flights: rails project below the robots in the blocks', () => {
    const an = analysis('hurdles_110m');
    const rigs = new Rigs(an);
    const pose = rigs.pose('low_start', 0.2, {}, makePose());
    const t0 = an.tracks[0];
    const xs = t0.physics.hurdle_xs as number[];
    const hH = (t0.physics.hurdle_height as number) ?? 0.3;
    for (const t of an.tracks) {
      const feet = ndc(pose, rigs.aspect, t.rootAt(0.2, new Vector3()).setZ(0));
      for (const hx of xs) {
        const rail = new Vector3(hx, 0, hH + 0.02).applyMatrix4(t.laneMatrix);
        if (rail.x > pose.pos.x - 0.2) continue; // behind the lens
        const r = ndc(pose, rigs.aspect, rail);
        if (Math.abs(r.x) > 1 || Math.abs(r.y) > 1) continue; // outside the frame
        expect(r.y, `lane ${t.index} hurdle ${hx}`).toBeLessThan(feet.y);
      }
    }
  });

  it('the mark comparison keeps every mark (and its tag) above the control dock', () => {
    for (const event of ['long_jump', 'hammer_throw', 'shot_put', 'discus_throw', 'javelin_throw']) {
      const an = analysis(event);
      const prog = buildProgram(an);
      const cmp = prog.shots[prog.shots.length - 1];
      const rigs = new Rigs(an);
      rigs.resultsT = Infinity;
      for (const T of [cmp.t0, cmp.t0 + 2.5, cmp.t0 + 5]) {
        const pose = rigs.pose('overhead', T, { variant: 'compare', t0: cmp.t0, t1: cmp.t1 }, makePose());
        for (const m of an.landingMarks()) {
          const y = (1 - ndc(pose, rigs.aspect, m.pos).y) / 2;
          // the dock holds the bottom ~11% of a 1080p frame; a tag sits above its mark
          expect(y, `${event} T=${T}`).toBeLessThanOrEqual(0.86);
          expect(y, `${event} T=${T}`).toBeGreaterThanOrEqual(0.08);
        }
      }
    }
  });

  it('the mark comparison makes room for the results board: marks drop into the band below it', () => {
    for (const event of ['long_jump', 'hammer_throw', 'shot_put', 'discus_throw', 'javelin_throw']) {
      const an = analysis(event);
      const prog = buildProgram(an);
      const cmp = prog.shots[prog.shots.length - 1];
      const rigs = new Rigs(an);
      rigs.resultsT = cmp.t0 + 0.5;
      const pose = rigs.pose('overhead', cmp.t1 - 0.05, { variant: 'compare', t0: cmp.t0, t1: cmp.t1 }, makePose());
      const band = rigs.boardSafe();
      const marks = an.landingMarks().map((m) => m.pos);
      const c = marks.reduce((a, p) => a.add(p), new Vector3()).divideScalar(Math.max(1, marks.length));
      // the venue stays at scale: at most MAX_COMPARE_DIST from the marks (plus the push-in)
      expect(pose.pos.distanceTo(c), event).toBeLessThanOrEqual(MAX_COMPARE_DIST + 8);
      // the marks sit in the band, or at least their centre does when the sector is long
      const ys = marks.map((p) => (1 - ndc(pose, rigs.aspect, p).y) / 2);
      const mid = ys.reduce((a, y) => a + y, 0) / Math.max(1, ys.length);
      expect(mid, event).toBeGreaterThanOrEqual(band.y0 - 0.05);
      expect(mid, event).toBeLessThanOrEqual(band.y1 + 0.05);
      if (pose.pos.distanceTo(c) < MAX_COMPARE_DIST - 1) {
        for (const y of ys) {
          expect(y, event).toBeGreaterThanOrEqual(band.y0 - 0.02);
          expect(y, event).toBeLessThanOrEqual(band.y1 + 0.02);
        }
      }
    }
  });

  it('field end cards play the comparison before the results board covers it', () => {
    for (const event of ['long_jump', 'hammer_throw', 'shot_put', 'high_jump', 'pole_vault']) {
      const an = analysis(event);
      const prog = buildProgram(an);
      const last = prog.shots[prog.shots.length - 1];
      const r = holdForCompare(prog, last.t0 + 0.5);
      expect(r, event).toBeGreaterThanOrEqual(Math.min(last.t0 + COMPARE_HOLD, prog.end - 3) - 1e-6);
      expect(prog.end - r, event).toBeGreaterThanOrEqual(3 - 1e-6);
    }
    const race = buildProgram(analysis('sprint_100m'));
    expect(holdForCompare(race, 12)).toBe(12);
  });

  it('places the results board where its CSS lays it out', () => {
    // 1920x1080, dock down: 130 px top, 938 px tall, 184 px chrome + 70 px rows (58 dense)
    expect(boardBottom(5, 16 / 9) * 1080).toBeCloseTo(130 + (938 + 184 + 5 * 70) / 2, 0);
    expect(boardBottom(8, 16 / 9) * 1080).toBeCloseTo(130 + (938 + 184 + 8 * 58) / 2, 0);
    // a wider frame keeps u = 1/1080 of the height
    expect(boardBottom(5, 21 / 9)).toBeCloseTo(boardBottom(5, 16 / 9), 6);
  });

  it('the race photo-finish replay keeps its finisher whole and at least a fifth of the picture tall', () => {
    for (const event of ['sprint_100m', 'hurdles_110m', 'race_walk']) {
      const an = analysis(event);
      const prog = buildProgram(an);
      const rigs = new Rigs(an);
      rigs.letterbox = true;
      const vis = rigs.aspect / LETTERBOX_ASPECT;
      for (const r of prog.replays) {
        for (const s of r.shots.filter((x) => x.rig === 'photo_finish')) {
          const e = placed.get(event)![s.subject ?? r.subject];
          const T = (s.t0 + s.t1) / 2;
          const pose = rigs.pose('photo_finish', T, { subject: s.subject ?? r.subject, t0: s.t0, t1: s.t1 }, makePose());
          const pts = posedBody(e, T).map((p) => ndc(pose, rigs.aspect, p));
          for (const v of pts) {
            expect(Math.abs(v.x), event).toBeLessThanOrEqual(1);
            expect(Math.abs(v.y), event).toBeLessThanOrEqual(vis);
          }
          expect((pts[0].y - Math.min(pts[1].y, pts[2].y)) / 2 / vis, event).toBeGreaterThanOrEqual(0.2);
        }
      }
    }
  });
});
