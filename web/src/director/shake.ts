// Subtle camera shake on impacts (falls, landings, the gun), as a pure function of broadcast
// time: each impact adds a decaying sum of fixed sinusoids, attenuated by the camera's
// distance to the impact. In slow motion the same T-driven wobble plays slowed down.
import { Vector3 } from 'three/webgpu';
import type { Analysis } from './analysis';

export interface Impact {
  T: number;
  /** relative strength (1 = a robot hitting the ground right next to the camera) */
  amp: number;
  pos?: Vector3;
}

export interface Shake {
  yaw: number;
  pitch: number;
  roll: number;
}

/** Peak angular shake (rad) for amp = 1 at zero distance with a 40 degree lens. */
const BASE = 0.0065;
const DECAY = 0.3;
const LIFE = 1.6;

export function impactsFor(an: Analysis): Impact[] {
  const out: Impact[] = [];
  const v = new Vector3();
  if (an.tracks.some((t) => t.marks.some((m) => m.kind === 'gun'))) out.push({ T: 0, amp: 0.22 });
  for (const t of an.tracks) {
    const groundT = t.downT;
    if (groundT !== null && an.kind !== 'swim') {
      const heavy = an.kind === 'race' || an.kind === 'tri' || t.fallT !== null;
      out.push({ T: groundT, amp: heavy ? 1 : 0.55, pos: t.rootAt(groundT, v).clone() });
    }
    for (const m of t.marks) {
      if (m.kind === 'landing_mark' && an.kind === 'throw') {
        const shot = t.implName === 'shot_ball' || t.implName === 'shot' || t.implName === 'hammer_head';
        out.push({ T: m.T, amp: shot ? 0.6 : 0.3, pos: m.pos?.clone() });
      } else if (m.kind === 'landing' || (m.kind === 'landing_mark' && an.kind !== 'throw')) {
        if (groundT === null || Math.abs(groundT - m.T) > 0.15) out.push({ T: m.T, amp: 0.55, pos: m.pos?.clone() });
      } else if (m.kind === 'hurdle_knock' || m.kind === 'bar_knock') {
        out.push({ T: m.T, amp: 0.35, pos: m.pos?.clone() });
      }
    }
  }
  return out.sort((a, b) => a.T - b.T);
}

export function shakeAt(T: number, impacts: readonly Impact[], cam: Vector3, fovDeg: number, gain = 1, out: Shake = { yaw: 0, pitch: 0, roll: 0 }): Shake {
  out.yaw = 0;
  out.pitch = 0;
  out.roll = 0;
  const lens = Math.min(1.2, Math.max(0.35, fovDeg / 40));
  for (let i = 0; i < impacts.length; i++) {
    const im = impacts[i];
    const u = T - im.T;
    if (u < 0 || u > LIFE) continue;
    const dist = im.pos ? im.pos.distanceTo(cam) : 12;
    const a = BASE * gain * lens * im.amp * Math.exp(-u / DECAY) * (1 / (1 + dist / 9));
    const ph = i * 1.7;
    out.yaw += a * (0.6 * Math.sin(2 * Math.PI * 11.3 * u + ph) + 0.4 * Math.sin(2 * Math.PI * 6.1 * u + 2 * ph));
    out.pitch += a * (0.7 * Math.sin(2 * Math.PI * 13.7 * u + 0.5 + ph) + 0.3 * Math.sin(2 * Math.PI * 4.9 * u + 1.3));
    out.roll += 0.4 * a * Math.sin(2 * Math.PI * 9.2 * u + 2.1 + ph);
  }
  return out;
}
