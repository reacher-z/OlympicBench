// Keyframed joint-angle clips for the start official, one per start signal, in broadcast
// time (T = 0 is the signal). Joints are named after their G1 body without `_link`; hinge
// angles are the qpos values directly. Everything here is a pure function of T so paused
// frames and scripted screenshots are reproducible.
import type { StartSignal } from './signal';

export type Pose = Record<string, number>;

export type Ease = 'smooth' | 'fast' | 'snap' | 'linear';

export interface Key {
  T: number;
  pose: Pose;
  /** easing of the segment that ends at this key */
  ease?: Ease;
}

export interface Clip {
  keys: Key[];
  /** joints driven by the firing recoil (additive, from T = 0) */
  recoil?: Pose;
}

// ---------------------------------------------------------------------------- base poses

/** relaxed stance: soft knees, weight even, arms hanging */
const STANCE: Pose = {
  left_hip_pitch: -0.1, left_knee: 0.2, left_ankle_pitch: -0.1,
  right_hip_pitch: -0.1, right_knee: 0.2, right_ankle_pitch: -0.1,
  left_hip_roll: 0.05, left_ankle_roll: -0.05, right_hip_roll: -0.05, right_ankle_roll: 0.05,
  left_hip_yaw: 0.06, right_hip_yaw: -0.06,
  waist_yaw: 0, waist_roll: 0, torso: 0.02,
};

const LEFT_ARM_DOWN: Pose = {
  left_shoulder_pitch: 0.12, left_shoulder_roll: 0.14, left_shoulder_yaw: 0.05, left_elbow: 1.22,
  left_wrist_roll: 0, left_wrist_pitch: 0, left_wrist_yaw: 0,
  left_hand_thumb_0: 0, left_hand_thumb_1: 0.35, left_hand_thumb_2: 0.3,
  left_hand_index_0: -0.35, left_hand_index_1: -0.45, left_hand_middle_0: -0.35, left_hand_middle_1: -0.45,
};

/** right hand closed round a grip (pistol, horn unit or flag stick) */
const RIGHT_GRIP: Pose = {
  right_hand_thumb_0: 0, right_hand_thumb_1: -0.75, right_hand_thumb_2: -0.7,
  right_hand_index_0: 1.15, right_hand_index_1: 1.25, right_hand_middle_0: 1.2, right_hand_middle_1: 1.35,
};

// Arm poses below were solved offline against the MuJoCo G1 (palm point = wrist_yaw frame
// (0.09, 0, 0), targets in the torso frame) and rounded.

/** pistol held low at the side, pointing down and forward */
const RIGHT_ARM_LOW: Pose = {
  right_shoulder_pitch: 0.347, right_shoulder_roll: -0.183, right_shoulder_yaw: 0.093, right_elbow: 0.346,
  right_wrist_roll: -0.063, right_wrist_pitch: 0.508, right_wrist_yaw: 0.108,
};

/** pistol / flag straight up overhead, a touch outward (hand x axis = up) */
const RIGHT_ARM_UP: Pose = {
  right_shoulder_pitch: -2.812, right_shoulder_roll: -0.715, right_shoulder_yaw: 0.067, right_elbow: 1.173,
  right_wrist_roll: -0.014, right_wrist_pitch: 0.139, right_wrist_yaw: 0.027,
};

/** free hand cupped over the left ear for the shot */
const LEFT_EAR: Pose = {
  left_shoulder_pitch: -1.089, left_shoulder_roll: 2.119, left_shoulder_yaw: 0.998, left_elbow: -1.04,
  left_wrist_roll: -0.11, left_wrist_pitch: -0.063, left_wrist_yaw: -1.577,
  left_hand_index_0: -0.55, left_hand_index_1: -0.7, left_hand_middle_0: -0.55, left_hand_middle_1: -0.7, left_hand_thumb_1: 0.5,
};

/** horn unit held up in front of the chin, mic head toward the mouth */
const RIGHT_HORN_UP: Pose = {
  right_shoulder_pitch: -0.704, right_shoulder_roll: -0.184, right_shoulder_yaw: 0.136, right_elbow: -1.047,
  right_wrist_roll: 0.51, right_wrist_pitch: 1.188, right_wrist_yaw: 0.153,
};

/** flag arm swept forward to point along the runway (the start signal) */
const RIGHT_FLAG_DOWN: Pose = {
  right_shoulder_pitch: -1.5, right_shoulder_roll: -0.22, right_shoulder_yaw: 0.0, right_elbow: 1.42,
  right_wrist_roll: 0, right_wrist_pitch: 0.1, right_wrist_yaw: 0,
};

/** flag held low, stick pointing down and forward */
const RIGHT_FLAG_LOW: Pose = {
  right_shoulder_pitch: 0.12, right_shoulder_roll: -0.16, right_shoulder_yaw: 0.0, right_elbow: 1.2,
  right_wrist_roll: 0, right_wrist_pitch: 0.2, right_wrist_yaw: 0,
};

function pose(...parts: Pose[]): Pose {
  return Object.assign({}, STANCE, LEFT_ARM_DOWN, RIGHT_GRIP, ...parts);
}

// --------------------------------------------------------------------------------- clips

const IDLE = pose(RIGHT_ARM_LOW);

export const CLIPS: Record<StartSignal, Clip> = {
  gun: {
    keys: [
      { T: -1e3, pose: IDLE },
      { T: -6.6, pose: IDLE },
      // "On your marks": a slight turn toward the blocks
      { T: -6.0, pose: pose(RIGHT_ARM_LOW, { waist_yaw: -0.12, torso: 0.05 }) },
      { T: -4.2, pose: pose(RIGHT_ARM_LOW, { waist_yaw: -0.1, torso: 0.04 }) },
      // raise the pistol
      { T: -3.0, pose: pose(RIGHT_ARM_UP, { waist_yaw: -0.05, torso: 0.0 }), ease: 'smooth' },
      // free hand to the ear before "Set"
      { T: -2.3, pose: pose(RIGHT_ARM_UP, LEFT_EAR, { waist_yaw: -0.05, torso: -0.02 }), ease: 'smooth' },
      // "Set" — perfectly still
      { T: 0, pose: pose(RIGHT_ARM_UP, LEFT_EAR, { waist_yaw: -0.05, torso: -0.02 }), ease: 'linear' },
      { T: 0.9, pose: pose(RIGHT_ARM_UP, LEFT_EAR, { waist_yaw: -0.05, torso: -0.02 }), ease: 'linear' },
      { T: 2.1, pose: pose(RIGHT_ARM_LOW, { waist_yaw: -0.15, torso: 0.03 }), ease: 'smooth' },
      { T: 1e3, pose: pose(RIGHT_ARM_LOW, { waist_yaw: -0.15, torso: 0.03 }) },
    ],
    recoil: { right_wrist_pitch: -0.42, right_elbow: -0.22, right_shoulder_pitch: 0.1, torso: -0.03 },
  },
  horn: {
    keys: [
      { T: -1e3, pose: IDLE },
      { T: -3.9, pose: IDLE },
      { T: -3.2, pose: pose(RIGHT_HORN_UP, { waist_yaw: -0.08 }), ease: 'smooth' },
      { T: 0, pose: pose(RIGHT_HORN_UP, { waist_yaw: -0.08, torso: 0.03 }), ease: 'linear' },
      { T: 1.0, pose: pose(RIGHT_HORN_UP, { waist_yaw: -0.08, torso: 0.03 }), ease: 'linear' },
      { T: 2.0, pose: pose(RIGHT_ARM_LOW, { waist_yaw: -0.15 }), ease: 'smooth' },
      { T: 1e3, pose: pose(RIGHT_ARM_LOW, { waist_yaw: -0.15 }) },
    ],
    recoil: { right_hand_thumb_1: 0.35, torso: 0.025 },
  },
  beep: {
    keys: [
      { T: -1e3, pose: IDLE },
      { T: -5.0, pose: IDLE },
      { T: -4.3, pose: pose(RIGHT_HORN_UP, { waist_yaw: -0.08 }), ease: 'smooth' },
      { T: 0, pose: pose(RIGHT_HORN_UP, { waist_yaw: -0.08 }), ease: 'linear' },
      { T: 1.0, pose: pose(RIGHT_HORN_UP, { waist_yaw: -0.08 }), ease: 'linear' },
      { T: 2.0, pose: pose(RIGHT_ARM_LOW, { waist_yaw: -0.15 }), ease: 'smooth' },
      { T: 1e3, pose: pose(RIGHT_ARM_LOW, { waist_yaw: -0.15 }) },
    ],
    recoil: { right_hand_thumb_1: 0.35, torso: 0.02 },
  },
  flag: {
    keys: [
      { T: -1e3, pose: pose(RIGHT_FLAG_LOW) },
      { T: -2.8, pose: pose(RIGHT_FLAG_LOW) },
      { T: -1.9, pose: pose(RIGHT_ARM_UP, { waist_yaw: -0.06, torso: -0.02 }), ease: 'smooth' },
      { T: 0, pose: pose(RIGHT_ARM_UP, { waist_yaw: -0.06, torso: -0.02 }), ease: 'linear' },
      // the signal: one decisive sweep down toward the runway
      { T: 0.26, pose: pose(RIGHT_FLAG_DOWN, { waist_yaw: -0.16, torso: 0.08 }), ease: 'fast' },
      { T: 1.4, pose: pose(RIGHT_FLAG_DOWN, { waist_yaw: -0.16, torso: 0.06 }), ease: 'linear' },
      { T: 2.4, pose: pose(RIGHT_FLAG_LOW, { waist_yaw: -0.1 }), ease: 'smooth' },
      { T: 1e3, pose: pose(RIGHT_FLAG_LOW, { waist_yaw: -0.1 }) },
    ],
  },
};

// ---------------------------------------------------------------------------- evaluation

function easeAt(e: Ease | undefined, u: number): number {
  switch (e ?? 'smooth') {
    case 'linear':
      return u;
    case 'snap':
      return u < 1 ? 0 : 1;
    case 'fast':
      return 1 - Math.pow(1 - u, 3); // fast out, settles into the key
    default:
      return u * u * (3 - 2 * u);
  }
}

/** Firing recoil envelope: a sharp kick peaking ~25 ms after T = 0, settling by ~0.4 s. */
export function recoilEnvelope(tau: number): number {
  if (tau < 0) return 0;
  const k = 0.025;
  const kick = (tau / k) * Math.exp(1 - tau / k);
  const ring = 0.18 * Math.exp(-tau / 0.12) * Math.sin(tau * 2 * Math.PI * 4.5);
  return kick + ring * (1 - Math.exp(-tau / 0.02));
}

/** Small living-body motion (breathing, weight shift) that never moves the feet. */
export function idleLayer(T: number, still: number, out: Pose): void {
  const a = 1 - still;
  const breath = Math.sin(T * 2 * Math.PI * 0.24);
  const sway = Math.sin(T * 2 * Math.PI * 0.07 + 1.3);
  out.torso = (out.torso ?? 0) + 0.012 * breath * (0.4 + 0.6 * a);
  out.waist_roll = (out.waist_roll ?? 0) + 0.015 * sway * a;
  out.left_shoulder_roll = (out.left_shoulder_roll ?? 0) + 0.01 * breath * a;
}

/** Joint angles at broadcast time T, written into `out` (which is returned). */
export function evalClip(clip: Clip, T: number, out: Pose = {}): Pose {
  const keys = clip.keys;
  let i = 0;
  while (i < keys.length - 1 && keys[i + 1].T <= T) i++;
  const a = keys[i];
  const b = keys[Math.min(i + 1, keys.length - 1)];
  const span = b.T - a.T;
  const u = span > 0 ? Math.min(1, Math.max(0, (T - a.T) / span)) : 1;
  const w = easeAt(b.ease, u);
  for (const k of Object.keys(a.pose)) out[k] = a.pose[k];
  for (const k of Object.keys(b.pose)) {
    const va = a.pose[k] ?? b.pose[k];
    out[k] = va + (b.pose[k] - va) * w;
  }
  if (clip.recoil) {
    const r = recoilEnvelope(T);
    if (r !== 0) for (const k of Object.keys(clip.recoil)) out[k] = (out[k] ?? 0) + clip.recoil[k] * r;
  }
  // the official freezes between "Set" and the signal
  const still = T > -2.2 && T < 0.4 ? 1 : 0;
  idleLayer(T, still, out);
  return out;
}
