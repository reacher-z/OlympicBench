import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import { beforeAll, describe, expect, it } from 'vitest';
import type { Replay } from '../../core/types';
import { Entrant } from '../../entrants/entrant';
import { pickEntries } from '../../replay/index';
import { fallsInCircle, loadReplay, publicIndex } from '../../../test/helpers/replays';
import { LOWER_THIRD, type ThrowCamContext, placeFollowCam, placeThrowCam, placeWideCam } from './camera';
import { parseField } from './field';
import { pathAt } from './flight';
import { ThrowsEventScene } from './scene';
import { smoothPath } from './trail';

function entrant(replay: Replay, lane: number): Entrant {
  return new Entrant({
    replay,
    team: { id: 'baseline', name: 'Baseline', primary: '#888888', secondary: '#222222', logo: null },
    displayName: replay.header.agent.display_name,
    lane,
    bib: lane + 1,
  });
}

type ThrowEvent = 'discus_throw' | 'javelin_throw' | 'shot_put' | 'hammer_throw';

/** Replays by file name (under web/public/replays/<event>/), or already loaded. */
async function setup(event: ThrowEvent, files: (string | Replay)[]): Promise<{ scene: ThrowsEventScene; ctx: ThrowCamContext }> {
  const replays = await Promise.all(files.map((f) => (typeof f === 'string' ? loadReplay(`${event}/${f}`) : f)));
  const entrants = replays.map((r, i) => entrant(r, i));
  const scene = new ThrowsEventScene(event);
  scene.layout(entrants);
  const spec = parseField(replays[0].header);
  const runway = event === 'javelin_throw';
  const ctx: ThrowCamContext = {
    entrants,
    flights: scene.flights,
    laneYs: scene.laneYs,
    runway,
    circleR: runway ? 0 : (spec.circleR ?? 1),
    sectorHalf: spec.sectorHalf,
    bounds: scene.fieldBounds(entrants),
  };
  return { scene, ctx };
}

/** NDC of a world point through the camera (x right, y up, in [-1, 1] when on screen). */
function ndc(cam: PerspectiveCamera, p: Vector3): Vector3 {
  cam.updateMatrixWorld();
  return p.clone().project(cam);
}

describe('throw camera (implement rig)', () => {
  let discus: { scene: ThrowsEventScene; ctx: ThrowCamContext };
  beforeAll(async () => {
    discus = await setup('discus_throw', ['reference_oracle__s101.olyr', 'reference__s0.olyr', 'reference_oracle__s101.olyr']);
  });

  it('holds the thrower right of centre, clear of the lower third, with the far stand in the top third', () => {
    const { ctx } = discus;
    const e = ctx.entrants[0];
    const f = ctx.flights[0];
    const T = f.release!.t - e.anchor - 0.5;
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    expect(placeThrowCam(ctx, 0, T, cam)).toBe(true);
    // a 3/4 lens at 2.2-2.5 m, behind and to the main-stand side of the circle
    expect(cam.position.z).toBeGreaterThan(2.1);
    expect(cam.position.z).toBeLessThan(2.6);
    expect(cam.position.x).toBeLessThan(-3);
    expect(cam.position.y).toBeLessThan(ctx.laneYs[0] - 2);
    expect(cam.fov).toBeCloseTo(30, 0);
    const root = e.rootPosAt(T, new Vector3());
    const feet = ndc(cam, new Vector3(root.x, root.y, 0));
    const head = ndc(cam, new Vector3(root.x, root.y, 1.3));
    expect(feet.x).toBeGreaterThan(0.0);
    expect(feet.x).toBeLessThan(0.4);
    expect(feet.y).toBeGreaterThan(-0.56);
    expect(head.y).toBeLessThan(0.4);
    // the far end of the field (stand base) sits in the top third: crowd <= ~1/3 of the frame
    const far = ndc(cam, new Vector3(90, ctx.laneYs[0], 0));
    expect(far.y).toBeGreaterThan(0.2);
    expect(far.y).toBeLessThan(0.45);
  });

  it('keeps the implement on screen and clear of the top-right board through the flight', () => {
    const { ctx } = discus;
    const e = ctx.entrants[0];
    const f = ctx.flights[0];
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    const tmp = [0, 0, 0];
    const rel = f.release!.t;
    for (let rt = rel + 0.1; rt < f.trailEnd; rt += 0.2) {
      placeThrowCam(ctx, 0, rt - e.anchor, cam);
      pathAt(f, rt, tmp, f.origin);
      const p = ndc(cam, new Vector3(tmp[0], tmp[1] + ctx.laneYs[0], tmp[2]));
      expect(Math.abs(p.x)).toBeLessThan(0.95);
      expect(Math.abs(p.y)).toBeLessThan(0.95);
      expect(p.x > 0.45 && p.y > 0.0).toBe(false);
    }
  });

  it('holds the thrower in the free band of a portrait (phone) frame, then the mark', () => {
    const { ctx } = discus;
    const e = ctx.entrants[0];
    const f = ctx.flights[0];
    const cam = new PerspectiveCamera(40, 390 / 844, 0.1, 2000);
    // between the standings (top ~38 %) and the player bar (bottom ~22 %): ndc y in (-0.56, 0.24)
    for (let rt = f.release!.t - 1; rt < f.trailEnd - 0.3; rt += 0.2) {
      placeThrowCam(ctx, 0, rt - e.anchor, cam);
      const r = e.rootPosAt(rt - e.anchor, new Vector3());
      const p = ndc(cam, new Vector3(r.x, r.y, 0.6));
      expect(Math.abs(p.x)).toBeLessThan(0.8);
      expect(p.y).toBeLessThan(0.24);
      expect(p.y).toBeGreaterThan(-0.56);
    }
    placeThrowCam(ctx, 0, f.trailEnd - e.anchor + 1.2, cam);
    const L = f.landing!.pos!;
    const m = ndc(cam, new Vector3(L[0], L[1] + ctx.laneYs[0], 0));
    expect(Math.abs(m.x)).toBeLessThan(0.6);
    expect(m.y).toBeLessThan(0.24);
    expect(m.y).toBeGreaterThan(-0.56);
  });

  it('cuts a held throw shot to the landing camera: the mark in the foreground, the circle behind', () => {
    const { ctx } = discus;
    const e = ctx.entrants[0];
    const f = ctx.flights[0];
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    placeThrowCam(ctx, 0, f.trailEnd - e.anchor + 1.0, cam, true);
    const L = f.landing!.pos!;
    const mark = new Vector3(L[0], L[1] + ctx.laneYs[0], 0);
    // beyond the mark, looking back at the circle
    expect(cam.position.x).toBeGreaterThan(L[0]);
    expect(cam.position.distanceTo(mark)).toBeLessThan(12);
    const m = ndc(cam, mark);
    const c = ndc(cam, new Vector3(0, ctx.laneYs[0], 0));
    expect(m.y).toBeLessThan(c.y);
    // composed in the safe box: right of the lower third, left of the standings
    expect((m.x + 1) / 2).toBeGreaterThan(LOWER_THIRD.u1 - 0.12);
    expect((m.x + 1) / 2).toBeLessThan(0.72);
    expect(Math.abs(c.x)).toBeLessThan(1);
  });

  it('settles on the landing mark after the implement is down', () => {
    const { ctx } = discus;
    const e = ctx.entrants[0];
    const f = ctx.flights[0];
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    placeThrowCam(ctx, 0, f.trailEnd - e.anchor + 1.2, cam);
    const L = f.landing!.pos!;
    const p = ndc(cam, new Vector3(L[0], L[1] + ctx.laneYs[0], 0));
    expect(Math.abs(p.x)).toBeLessThan(0.4);
    expect(Math.abs(p.y)).toBeLessThan(0.5);
    // pushed in: a narrower lens than the wind-up
    expect(cam.fov).toBeLessThan(34);
  });

  it('is a pure function of broadcast time (paused frames match playback)', () => {
    const { ctx } = discus;
    const a = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    const b = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    placeThrowCam(ctx, 1, 1.234, a);
    placeThrowCam(ctx, 1, 3.0, b);
    placeThrowCam(ctx, 1, 1.234, b);
    expect(b.position.toArray()).toEqual(a.position.toArray());
    expect(b.quaternion.toArray()).toEqual(a.quaternion.toArray());
    expect(b.fov).toBe(a.fov);
  });

  it('tracks the javelin approach from beside the runway', async () => {
    const { ctx } = await setup('javelin_throw', ['reference_oracle__s303.olyr', 'reference__s0.olyr']);
    const e = ctx.entrants[0];
    const f = ctx.flights[0];
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    const T = f.release!.t - e.anchor - 0.3;
    placeThrowCam(ctx, 0, T, cam);
    const root = e.rootPosAt(T, new Vector3());
    expect(cam.position.x).toBeLessThan(root.x);
    expect(root.x - cam.position.x).toBeLessThan(11);
    const th = ndc(cam, root);
    expect(Math.abs(th.x)).toBeLessThan(0.9);
    expect(Math.abs(th.y)).toBeLessThan(0.9);
  });
});

describe('throw camera keeps the subject clear of the lower third (default line-ups)', () => {
  for (const event of ['shot_put', 'discus_throw', 'hammer_throw', 'javelin_throw'] as const) {
    it(event, async () => {
      const files = pickEntries(publicIndex(), event, 8).map((x) => x.path.split('/').pop()!);
      expect(files.length).toBeGreaterThan(0);
      const { scene, ctx } = await setup(event, files);
      const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
      const inLowerThird = (p: Vector3) => (p.x + 1) / 2 < LOWER_THIRD.u1 && (1 - p.y) / 2 > LOWER_THIRD.v0 && p.z < 1;
      const box = (e: Entrant, T: number) => {
        const r = e.rootPosAt(T, new Vector3());
        const out: Vector3[] = [];
        for (const dz of [0, 0.7, 1.3]) for (const d of [-0.3, 0.3]) out.push(ndc(cam, new Vector3(r.x, r.y + d, dz)));
        return out;
      };
      for (const i of [scene.hero, ...ctx.entrants.keys()]) {
        const e = ctx.entrants[i];
        const f = ctx.flights[i];
        if (f.bodyId < 0 || !f.release) continue;
        const rel = f.release.t - e.anchor;
        const end = f.trailEnd - e.anchor;
        // wind-up and release: the thrower
        for (const T of [rel - 1, rel - 0.3, rel]) {
          placeThrowCam(ctx, i, T, cam);
          for (const p of box(e, T)) expect(inLowerThird(p), `${event} lane ${i} thrower at T ${T.toFixed(2)}`).toBe(false);
        }
        // in the air: the thrower stays clear while the lens follows the implement
        if (f.arc) {
          for (const T of [rel + 0.3, (rel + end) / 2]) {
            placeThrowCam(ctx, i, T, cam);
            for (const p of box(e, T)) expect(inLowerThird(p), `${event} lane ${i} thrower in flight at T ${T.toFixed(2)}`).toBe(false);
          }
        }
        // landing and the hold on the mark: the mark
        const L = f.landing?.pos;
        if (!L || !f.arc) continue;
        for (const T of [end + 0.4, end + 1.2]) {
          placeThrowCam(ctx, i, T, cam);
          const m = ndc(cam, new Vector3(L[0], L[1] + ctx.laneYs[i], 0));
          expect(inLowerThird(m), `${event} lane ${i} mark at T ${T.toFixed(2)}`).toBe(false);
          expect(Math.abs(m.x)).toBeLessThan(1);
          expect(Math.abs(m.y)).toBeLessThan(1);
        }
      }
    });
  }
});

describe('throw camera (follow rig, replay angle)', () => {
  it('holds the whole robot from ~6 m, also after it goes down in the circle', async () => {
    const r = await loadReplay('shot_put/reference_oracle__s303.olyr');
    const release = r.header.marks.find((m) => m.kind === 'release')!.t;
    const { ctx } = await setup('shot_put', [fallsInCircle(r, 'shot_ball', release + 0.02)]);
    const e = ctx.entrants[0];
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    for (const T of [e.span.start + 0.5, 1.0, 2.0, 3.0, 4.0]) {
      expect(placeFollowCam(ctx, 0, T, cam)).toBe(true);
      const root = e.rootPosAt(T, new Vector3());
      expect(cam.position.distanceTo(root)).toBeGreaterThan(4.5);
      const p = ndc(cam, root);
      expect(Math.abs(p.x)).toBeLessThan(0.6);
      expect(Math.abs(p.y)).toBeLessThan(0.6);
    }
  });
});

describe('throw camera (wide rig)', () => {
  it('sits on the infield corner above the field, every throwing area in frame', async () => {
    const { ctx } = await setup('discus_throw', [
      'reference_oracle__s101.olyr',
      'reference__s0.olyr',
      'reference_oracle__s101.olyr',
      'reference__s0.olyr',
      'reference_oracle__s101.olyr',
      'reference__s0.olyr',
    ]);
    expect(ctx.laneYs).toHaveLength(6);
    const cam = new PerspectiveCamera(40, 16 / 9, 0.1, 2000);
    expect(placeWideCam(ctx, cam, 16 / 9)).toBe(true);
    const b = ctx.bounds;
    // not in a stand: below roof height and inside the infield margin of the field of play
    expect(cam.position.z).toBeGreaterThan(6);
    expect(cam.position.z).toBeLessThan(20);
    expect(cam.position.y).toBeLessThan(b.min[1]);
    expect(cam.position.y).toBeGreaterThan(b.min[1] - 14);
    for (const y of ctx.laneYs) {
      const p = ndc(cam, new Vector3(0, y, 0));
      expect(Math.abs(p.x)).toBeLessThan(1);
      expect(Math.abs(p.y)).toBeLessThan(1);
      expect(p.z).toBeLessThan(1);
    }
  });
});

describe('smoothPath', () => {
  it('keeps both ends exact and smooths a zig-zag in between', () => {
    const n = 21;
    const src = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      src[i * 3] = i;
      src[i * 3 + 2] = i % 2 ? 0.2 : 0;
    }
    const dst = new Float32Array(n * 3);
    smoothPath(src, dst, n, 4);
    expect(dst[0]).toBe(0);
    expect(dst[2]).toBe(0);
    expect(dst[(n - 1) * 3]).toBeCloseTo(n - 1, 6);
    expect(dst[(n - 1) * 3 + 2]).toBeCloseTo(src[(n - 1) * 3 + 2], 6);
    // the middle is close to the mean height and keeps its x
    expect(dst[10 * 3]).toBeCloseTo(10, 5);
    expect(Math.abs(dst[10 * 3 + 2] - 0.1)).toBeLessThan(0.03);
  });
});
