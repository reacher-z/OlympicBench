// Photo-finish camera for the home straight, from the infield on the finish-line extension.
// While the leader is still a few metres out the lens rides with the leader (an approach
// framing over the last metres), then settles on the line as the leader dips, so the frame
// is never an empty finish line. Pure functions of the lane span and the leader position.
import { Vector3 } from 'three/webgpu';

export interface PhotoFinishPose {
  pos: Vector3;
  look: Vector3;
  fov: number;
}

/** Leader distance to the line (m) where the approach framing starts / ends blending to the line pose. */
export const APPROACH_FROM = 4.0;
export const APPROACH_TO = 0.6;

/** Horizontal distance (m) from the lens to the middle of the occupied lanes, and lens heights. */
export const LINE_BACK = 10.5;
const LINE_Z = 2.8;
const GANTRY_Z = 3.2;
const APPROACH_Z = 3.4;

/**
 * Line pose across the lanes span [lo, hi]: low on the finish-line extension in the infield,
 * looking across the line at the main stand. The occupied lanes (near feet to far heads) fill
 * the lower ~45% of the frame; the upper part holds the finish clock or gantry, the LED boards
 * and the floodlit stand behind them. Under a finish gantry the lens stands 2.6 m short of the
 * line, so the gantry beam frames the left edge instead of lying along the line of sight.
 */
export function photoFinishLinePose(finishX: number, [lo, hi]: [number, number], gantry = false): PhotoFinishPose {
  const cy = (lo + hi) / 2;
  const pos = gantry ? new Vector3(finishX - 2.6, cy + LINE_BACK, GANTRY_Z) : new Vector3(finishX + 0.4, cy + LINE_BACK, LINE_Z);
  // elevation of a point on the line seen from the lens (the lens looks toward -y)
  const elev = (y: number, z: number) => Math.atan2(z - pos.z, pos.y - y);
  const aN = elev(hi + 0.6, 0);
  const aF = elev(lo - 0.6, 1.7);
  const deg = Math.PI / 180;
  const fov = Math.min(42 * deg, Math.max(28 * deg, (aF - aN) / 0.45));
  const centre = aN - 0.06 * fov + fov / 2;
  const lookX = finishX - 0.3;
  const dx = lookX - pos.x;
  const d = Math.hypot(dx, pos.y - cy);
  const look = new Vector3(lookX, pos.y - d * Math.cos(centre) * ((pos.y - cy) / d), pos.z + d * Math.sin(centre));
  return { pos, look, fov: fov / deg };
}

/**
 * Approach pose: from the infield just short of the line, a medium-long lens on the leader
 * coming in (the finish furniture stays behind the lens), framed a little ahead of the leader,
 * with the line entering from the left of frame as the leader closes. Low enough that the
 * outer lanes, the LED boards and the floodlit stand fill the back of the frame.
 */
export function photoFinishApproachPose(finishX: number, [lo, hi]: [number, number], leader: Vector3, gantry = false): PhotoFinishPose {
  const cy = (lo + hi) / 2;
  const pos = new Vector3(finishX - 2.2, cy + LINE_BACK, gantry ? APPROACH_Z + 0.2 : APPROACH_Z);
  const look = new Vector3(Math.min(leader.x, finishX) + 0.9, (leader.y + cy) / 2, 0.85);
  // a frame ~4.4 m tall round the leader (the robot fills about a third of it)
  const d = pos.distanceTo(look);
  const fov = Math.min(26, Math.max(10, (2 * Math.atan(2.2 / Math.max(1, d)) * 180) / Math.PI));
  return { pos, look, fov };
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/** Blend weight of the line pose (0 = approach framing, 1 = on the line). */
export function lineWeight(finishX: number, leaderX: number): number {
  return smoothstep(APPROACH_FROM, APPROACH_TO, finishX - leaderX);
}

/**
 * The photo-finish camera at a moment: approach framing on `leader` blended into the line pose
 * as the leader closes on the line. Without a leader it is the line pose.
 */
export function photoFinishCamera(finishX: number, span: [number, number], gantry: boolean, leader: Vector3 | null): PhotoFinishPose {
  const line = photoFinishLinePose(finishX, span, gantry);
  if (!leader) return line;
  const k = lineWeight(finishX, leader.x);
  if (k >= 1) return line;
  const app = photoFinishApproachPose(finishX, span, leader, gantry);
  return {
    pos: app.pos.lerp(line.pos, k),
    look: app.look.lerp(line.look, k),
    fov: app.fov + (line.fov - app.fov) * k,
  };
}

/** What the leader search needs from an entrant. */
export interface LeaderSource {
  replay: { header: { result: { valid: boolean } } };
  rootPosAt(T: number, out: Vector3): Vector3;
}

/**
 * Root position of the leading finisher at T (the furthest along x among the valid finishers;
 * among every entrant when nobody finished). Writes `out` and returns it, null with no entrants.
 */
export function leaderPosition(entrants: readonly LeaderSource[], T: number, out: Vector3, tmp = new Vector3()): Vector3 | null {
  const valid = entrants.filter((e) => e.replay.header.result.valid);
  const pool = valid.length ? valid : entrants;
  let best = -Infinity;
  for (const e of pool) {
    e.rootPosAt(T, tmp);
    if (tmp.x > best) {
      best = tmp.x;
      out.copy(tmp);
    }
  }
  return Number.isFinite(best) ? out : null;
}
