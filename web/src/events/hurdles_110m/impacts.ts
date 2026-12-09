// When a knocked hurdle's board hits the track: first frame its up axis tilts past ~70°.
import type { Entrant } from '../../entrants/entrant';
import { isHurdleBody } from '../../equipment/hurdle';

export interface HurdleImpact {
  /** broadcast time */
  T: number;
  /** world position of the board centre at impact */
  x: number;
  y: number;
  power: number;
}

export function hurdleImpactFrames(e: Pick<Entrant, 'replay' | 'modelBodies'>): { body: string; k: number; x: number; y: number }[] {
  const { frames, nq, nFrames } = e.replay;
  const out: { body: string; k: number; x: number; y: number }[] = [];
  for (const b of e.modelBodies) {
    if (!isHurdleBody(b) || b.joints[0]?.type !== 'free') continue;
    const a = b.joints[0].qposadr;
    const board = b.geoms.find((g) => /topbar$/.test(g.name));
    const bz = board ? board.pos[2] : 0.245;
    for (let k = 1; k < nFrames; k++) {
      const o = k * nq + a;
      const qw = frames[o + 3];
      const qx = frames[o + 4];
      const qy = frames[o + 5];
      const qz = frames[o + 6];
      const upZ = 1 - 2 * (qx * qx + qy * qy);
      if (upZ < 0.34) {
        // board centre = body pos + R * (0, 0, bz)
        const bx = 2 * (qx * qz + qw * qy) * bz;
        const by = 2 * (qy * qz - qw * qx) * bz;
        out.push({ body: b.name, k, x: frames[o] + bx, y: frames[o + 1] + by });
        break;
      }
    }
  }
  return out;
}

export function hurdleImpacts(e: Entrant): HurdleImpact[] {
  const t0 = e.replay.header.timing.t0 ?? 0;
  const off = e.root.position;
  return hurdleImpactFrames(e).map((h) => ({ T: t0 + h.k * e.replay.dt - e.anchor, x: h.x + off.x, y: h.y + off.y, power: 1.0 }));
}
