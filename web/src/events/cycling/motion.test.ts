import { Matrix4, Quaternion, Vector3 } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import type { Replay } from '../../core/types';
import { Entrant } from '../../entrants/entrant';
import { endedAt, loadReplay } from '../../../test/helpers/replays';
import { AfterMotion, FALL_TIME, crashSamples } from './motion';

function entrant(replay: Replay): Entrant {
  const team = { id: 't', name: 'T', primary: '#3366ff', secondary: '#ffffff', logo: null };
  return new Entrant({ replay, team, displayName: 'x', lane: 0, bib: 1 });
}

/** World z of every body origin and hull sample of the entrant posed for T. */
function heights(e: Entrant, a: AfterMotion, T: number): { origins: number[]; hull: number[]; frameUpZ: number } {
  e.update(T);
  a.pose(T);
  const m = a.matrixAt(T, new Matrix4());
  const P = e.poses;
  const v = new Vector3();
  const q = new Quaternion();
  const origins = e.modelBodies.map((b) => v.set(P.pos[b.id * 3], P.pos[b.id * 3 + 1], P.pos[b.id * 3 + 2]).applyMatrix4(m).z);
  const hull = crashSamples(e.modelBodies)
    .filter((s) => !/crank/.test(e.modelBodies.find((b) => b.id === s.body)?.name ?? ''))
    .map((s) => {
      const id = s.body;
      q.set(P.quat[id * 4 + 1], P.quat[id * 4 + 2], P.quat[id * 4 + 3], P.quat[id * 4]);
      return v.copy(s.p).applyQuaternion(q).add(new Vector3(P.pos[id * 3], P.pos[id * 3 + 1], P.pos[id * 3 + 2])).applyMatrix4(m).z;
    });
  const frame = e.modelBodies.find((b) => b.name === 'bike_frame')!;
  const id = frame.id;
  q.set(P.quat[id * 4 + 1], P.quat[id * 4 + 2], P.quat[id * 4 + 3], P.quat[id * 4]);
  const rq = new Quaternion().setFromRotationMatrix(m);
  const frameUpZ = new Vector3(0, 0, 1).applyQuaternion(q).applyQuaternion(rq).z;
  return { origins, hull, frameUpZ };
}

describe('crash after-motion', () => {
  // the recorded rides cut short by a crash: just after the start, at speed, near the line
  const cases: [string, number][] = [
    ['reference__s0', 0.6],
    ['reference__s0', 3.5],
    ['reference_oracle__s404', 2.2],
    ['reference_oracle__s404', 6.5],
  ];
  for (const [file, t] of cases) {
    it(`${file} crashing at ${t} s: the rider and bike come to rest lying on the boards, nothing below them`, async () => {
      const e = entrant(endedAt(await loadReplay(`cycling/${file}.olyr`), t, 'CRASH_FOUL'));
      const a = new AfterMotion(e, 0, null);
      expect(a.kind).toBe('crash');
      const T = a.tEnd + FALL_TIME + 0.3;
      const h = heights(e, a, T);
      // the bike lies on its side (frame rolled past 75 degrees), not propped on a knee
      expect(h.frameUpZ).toBeLessThan(Math.cos((75 * Math.PI) / 180));
      expect(Math.min(...h.origins)).toBeGreaterThan(-0.01);
      expect(Math.min(...h.hull)).toBeGreaterThan(-0.04);
      // at rest: the pose no longer changes
      const h2 = heights(e, a, T + 2);
      expect(h2.frameUpZ).toBeCloseTo(h.frameUpZ, 6);
    });
  }
});
