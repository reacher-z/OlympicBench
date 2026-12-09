// Ground impacts read from the recorded motion: foot strikes (rubber-dust puffs) and
// knee/hand touch-downs of falling robots. Runs exact FK over every frame once per scene.
import type { Replay } from '../../../core/types';
import { KinematicModel } from '../../../kinematics/fk';

export interface GroundStrike {
  /** replay time (s) of first contact */
  t: number;
  /** lane-local contact point (m) */
  x: number;
  y: number;
  /** horizontal speed of the body at contact (m/s) */
  hspeed: number;
  /** downward speed at contact (m/s) */
  vspeed: number;
  kind: 'foot' | 'knee' | 'hand';
  side: 'left' | 'right';
}

interface Probe {
  id: number;
  kind: GroundStrike['kind'];
  side: GroundStrike['side'];
  /** contact when z <= ground + on; re-armed after z > ground + off */
  on: number;
  off: number;
  /** absolute ground height of the body origin when touching (null = learn from frame 0 / min) */
  ground: number | null;
}

const FOOT_BODIES: [string, GroundStrike['side']][] = [
  ['left_ankle_roll_link', 'left'],
  ['right_ankle_roll_link', 'right'],
];
const KNEE_BODIES: [string, GroundStrike['side']][] = [
  ['left_knee_link', 'left'],
  ['right_knee_link', 'right'],
];
const HAND_BODIES: [string, GroundStrike['side']][] = [
  ['left_wrist_yaw_link', 'left'],
  ['right_wrist_yaw_link', 'right'],
];

/** Lowest value below which `frac` of the samples lie (robust minimum). */
function lowQuantile(values: Float64Array, frac: number): number {
  const s = Float64Array.from(values).sort();
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(frac * (s.length - 1))))];
}

/**
 * Detects ground strikes in a replay. Feet: transition from lifted (> ground + 3.5 cm) to
 * contact (< ground + 1.6 cm) while moving down. Knees and hands: first touch below 9 cm.
 */
export function detectGroundStrikes(replay: Replay, kin = new KinematicModel(replay.header.model)): GroundStrike[] {
  const { frames, nq, nFrames, dt } = replay;
  const t0 = replay.header.timing.t0 ?? 0;
  const probes: Probe[] = [];
  const add = (list: [string, GroundStrike['side']][], kind: GroundStrike['kind'], on: number, off: number, ground: number | null) => {
    for (const [name, side] of list) {
      const id = kin.bodyIndex(name);
      if (id > 0) probes.push({ id, kind, side, on, off, ground });
    }
  };
  add(FOOT_BODIES, 'foot', 0.016, 0.035, null);
  add(KNEE_BODIES, 'knee', 0.09, 0.16, 0);
  add(HAND_BODIES, 'hand', 0.07, 0.14, 0);
  if (!probes.length || nFrames < 3) return [];

  const poses = kin.createPoses();
  const P = probes.length;
  const xs = new Float64Array(P * nFrames);
  const ys = new Float64Array(P * nFrames);
  const zs = new Float64Array(P * nFrames);
  for (let k = 0; k < nFrames; k++) {
    kin.compute(frames.subarray(k * nq, (k + 1) * nq), poses);
    for (let p = 0; p < P; p++) {
      const id = probes[p].id;
      xs[p * nFrames + k] = poses.pos[id * 3];
      ys[p * nFrames + k] = poses.pos[id * 3 + 1];
      zs[p * nFrames + k] = poses.pos[id * 3 + 2];
    }
  }
  // feet: ground = robust minimum of both feet (sole on the track)
  const footZ: number[] = [];
  probes.forEach((pr, p) => {
    if (pr.kind === 'foot') footZ.push(lowQuantile(zs.subarray(p * nFrames, (p + 1) * nFrames), 0.02));
  });
  const footGround = footZ.length ? Math.min(...footZ) : 0;

  const out: GroundStrike[] = [];
  for (let p = 0; p < P; p++) {
    const pr = probes[p];
    const ground = pr.ground ?? footGround;
    const base = p * nFrames;
    let armed = pr.kind !== 'foot' || zs[base] > ground + pr.off;
    let lastT = -Infinity;
    for (let k = 1; k < nFrames; k++) {
      const z = zs[base + k];
      if (z > ground + pr.off) armed = true;
      if (!armed || z > ground + pr.on) continue;
      const zPrev = zs[base + Math.max(0, k - 2)];
      const vspeed = (zPrev - z) / (dt * Math.min(2, k));
      if (pr.kind === 'foot' && vspeed < 0.05) continue;
      armed = false;
      const t = t0 + k * dt;
      if (t - lastT < 0.12) continue;
      lastT = t;
      const kp = Math.max(0, k - 2);
      const hspeed = Math.hypot(xs[base + k] - xs[base + kp], ys[base + k] - ys[base + kp]) / (dt * Math.max(1, k - kp));
      out.push({ t, x: xs[base + k], y: ys[base + k], hspeed, vspeed: Math.max(0, vspeed), kind: pr.kind, side: pr.side });
    }
  }
  out.sort((a, b) => a.t - b.t);
  return out;
}
