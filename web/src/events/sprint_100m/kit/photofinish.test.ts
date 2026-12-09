import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import type { EntrantInfo, Replay } from '../../../core/types';
import { Analysis } from '../../../director/analysis';
import { buildProgram } from '../../../director/program';
import { Entrant } from '../../../entrants/entrant';
import { pickEntries } from '../../../replay/index';
import { loadReplay, publicIndex, retimed } from '../../../../test/helpers/replays';
import { HurdlesScene } from '../../hurdles_110m/index';
import { RaceWalkScene } from '../../race_walk/index';
import { SprintScene } from '../index';
import { straightFromHeader } from './layout';
import { leaderPosition, lineWeight, photoFinishCamera } from './photofinish';
import type { TrackEventScene } from './scene';

const DEFAULT_LINEUP = 6;

function info(replay: Replay, lane: number): EntrantInfo {
  return {
    replay,
    team: { id: 'baseline', name: 'Baseline', primary: '#888888', secondary: '#222222', logo: null },
    displayName: replay.header.agent.display_name,
    lane,
    bib: lane + 1,
  };
}

/** Pace of each extra lane of a full field relative to the recorded run it repeats. */
const FIELD_PACE = [1.003, 1.008, 1.02, 1.05, 1.12];

/**
 * A full field for an event, placed in lanes the way the scene places them: the app's default
 * line-up, then every other recorded run of the event, then those runs again at a slightly
 * slower pace (a close pack and a straggler) up to the default lane count.
 */
async function lineup(event: string, scene: TrackEventScene): Promise<Entrant[]> {
  const index = publicIndex();
  const picks = pickEntries(index, event, DEFAULT_LINEUP);
  const rest = index.filter((e) => e.event === event && !picks.includes(e));
  const runs = await Promise.all([...picks, ...rest].map((e) => loadReplay(e.path)));
  const replays: Replay[] = [...runs];
  for (let i = 0; replays.length < DEFAULT_LINEUP; i++) replays.push(retimed(runs[i % runs.length], FIELD_PACE[i]));
  const entrants = replays.map((r, i) => new Entrant(info(r, i)));
  entrants.forEach((e, i) => e.setLaneTransform(scene.laneTransform(i, entrants.length)));
  const s = scene as unknown as { entrants: Entrant[]; straight: TrackEventScene['straight'] };
  s.entrants = entrants;
  s.straight = straightFromHeader(replays[0].header, { laneWidth: scene.cfg.laneWidth, finishX: scene.cfg.finishX });
  return entrants;
}

/** NDC of a world point (inside the frame when |x|, |y| < 1 and it lies in front of the lens). */
function ndc(camera: PerspectiveCamera, p: Vector3): Vector3 {
  return p.clone().project(camera);
}

const SCENES: [string, () => TrackEventScene][] = [
  ['sprint_100m', () => new SprintScene()],
  ['hurdles_110m', () => new HurdlesScene()],
  ['race_walk', () => new RaceWalkScene()],
];

describe('photo-finish camera', () => {
  it('settles on the line as the leader closes', () => {
    expect(lineWeight(25, 20)).toBe(0);
    expect(lineWeight(25, 24.4)).toBe(1);
    expect(lineWeight(25, 23)).toBeGreaterThan(0);
    expect(lineWeight(25, 23)).toBeLessThan(1);
    const line = photoFinishCamera(25, [-2, 3], false, null);
    const atLine = photoFinishCamera(25, [-2, 3], false, new Vector3(24.8, 0, 0.7));
    expect(atLine.pos.distanceTo(line.pos)).toBeLessThan(1e-9);
  });

  for (const [event, make] of SCENES) {
    it(`${event}: a full field keeps an entrant in frame through every photo-finish window, live or replayed`, async () => {
      const scene = make();
      const entrants = await lineup(event, scene);
      expect(entrants.length).toBe(DEFAULT_LINEUP);
      const an = new Analysis({ eventId: event, entrants, scene });
      const prog = buildProgram(an);
      // live (the pack at the line) and replay (the finish angle) windows on the photo-finish camera
      const windows = [...prog.shots, ...prog.replays.flatMap((r) => r.shots)].filter((s) => s.rig === 'photo_finish');
      expect(windows.length).toBeGreaterThan(0);
      const camera = new PerspectiveCamera(30, 16 / 9, 0.1, 600);
      const p = new Vector3();
      const lead = new Vector3();
      for (const w of windows) {
        for (let T = w.t0; T <= w.t1 + 1e-9; T += 0.05) {
          expect(scene.cameraRig('photo_finish', T, 0.05, camera)).toBe(true);
          camera.updateMatrixWorld();
          let inFrame = 0;
          for (const e of entrants) {
            const q = ndc(camera, e.rootPosAt(T, p));
            if (Math.abs(q.x) < 0.92 && Math.abs(q.y) < 0.92 && q.z > -1 && q.z < 1) inFrame++;
          }
          expect(inFrame, `${event} T=${T.toFixed(2)}`).toBeGreaterThanOrEqual(1);
          // the leading finisher itself is in frame until it has crossed the line
          const leader = leaderPosition(entrants, T, lead);
          if (leader && leader.x < scene.straight.finishX + 0.5) {
            const q = ndc(camera, leader);
            expect(Math.abs(q.x), `${event} leader x T=${T.toFixed(2)}`).toBeLessThan(0.95);
            expect(Math.abs(q.y), `${event} leader y T=${T.toFixed(2)}`).toBeLessThan(0.95);
          }
        }
      }
    });
  }
});
