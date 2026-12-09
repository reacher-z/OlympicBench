// qpos sampling between recorded control frames: lerp for scalars and positions,
// shortest-path slerp for free-joint and ball-joint quaternions.
import type { OlyrHeader, Replay } from '../core/types';
import { slerpQuat } from './quat';

const quatSlotCache = new WeakMap<OlyrHeader['model'], Int32Array>();

/** qpos addresses of every quaternion (free joint orientation, ball joint). */
export function quatSlots(model: OlyrHeader['model']): Int32Array {
  let slots = quatSlotCache.get(model);
  if (!slots) {
    const list: number[] = [];
    for (const b of model.bodies) {
      for (const j of b.joints) {
        if (j.type === 'free') list.push(j.qposadr + 3);
        else if (j.type === 'ball') list.push(j.qposadr);
      }
    }
    slots = Int32Array.from(list);
    quatSlotCache.set(model, slots);
  }
  return slots;
}

/** Fractional frame index for replay time t (sim seconds), clamped to the recording. */
export function frameAt(replay: Replay, t: number): number {
  const t0 = replay.header.timing.t0 ?? 0;
  const f = (t - t0) / replay.dt;
  if (!(f > 0)) return 0;
  return Math.min(f, replay.nFrames - 1);
}

/**
 * Writes the interpolated qpos at replay time `t` (sim seconds, same clock as header
 * marks/sync) into `out` (length >= nq). t is clamped to [t0, t0 + (n-1) dt].
 */
export function sampleQpos(replay: Replay, t: number, out: Float64Array): void {
  const { nq, frames } = replay;
  const f = frameAt(replay, t);
  let i0 = Math.floor(f);
  let u = f - i0;
  if (u < 1e-9) u = 0;
  else if (u > 1 - 1e-9) {
    i0 += 1;
    u = 0;
  }
  if (i0 >= replay.nFrames - 1) {
    i0 = replay.nFrames - 1;
    u = 0;
  }
  const o0 = i0 * nq;
  if (u === 0) {
    for (let i = 0; i < nq; i++) out[i] = frames[o0 + i];
    return;
  }
  const o1 = o0 + nq;
  for (let i = 0; i < nq; i++) {
    const a = frames[o0 + i];
    out[i] = a + (frames[o1 + i] - a) * u;
  }
  const slots = quatSlots(replay.header.model);
  for (let s = 0; s < slots.length; s++) {
    const adr = slots[s];
    slerpQuat(out, adr, frames, o0 + adr, frames, o1 + adr, u);
  }
}
