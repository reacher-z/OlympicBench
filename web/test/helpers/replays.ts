// Replays from web/public/replays for tests, and variants derived from them: an attempt cut
// short by a foul, the same attempt run faster or slower, or with a body's motion edited.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { IndexEntry, OlyrHeader, Replay } from '../../src/core/types';
import { decodeOlyr } from '../../src/replay/decode';

export const REPLAYS = resolve(import.meta.dirname, '../../public/replays');

/** Entries of web/public/replays/index.json. */
export function publicIndex(): IndexEntry[] {
  return (JSON.parse(readFileSync(resolve(REPLAYS, 'index.json'), 'utf8')) as { entries: IndexEntry[] }).entries;
}

/** Decodes a replay by its path under web/public/replays ("sprint_100m/reference__s0.olyr"). */
export function loadReplay(path: string): Promise<Replay> {
  const b = readFileSync(resolve(REPLAYS, path));
  return decodeOlyr(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer, path);
}

function rebuilt(r: Replay, frames: Float32Array, header: OlyrHeader, tag: string): Replay {
  const nFrames = frames.length / r.nq;
  return { ...r, header: { ...header, timing: { ...header.timing, n_frames: nFrames } }, frames, nFrames, source: `${r.source}#${tag}` };
}

function discontinuities(h: OlyrHeader): number[] {
  const d = (h.physics as Record<string, unknown>).discontinuities;
  return Array.isArray(d) ? d.filter((x): x is number => typeof x === 'number') : [];
}

/** Body by name from the replay header. */
export function bodyOf(r: Replay, name: string) {
  const b = r.header.model.bodies.find((x) => x.name === name);
  if (!b) throw new Error(`no body ${name} in ${r.source}`);
  return b;
}

/** qpos address of a body's free joint (xyz then quaternion w,x,y,z). */
export function freeAdr(r: Replay, name: string): number {
  const j = bodyOf(r, name).joints[0];
  if (j?.type !== 'free') throw new Error(`${name} has no free joint`);
  return j.qposadr;
}

/** A copy of the replay with `edit` applied to every frame's qpos (t: replay time). */
export function editFrames(r: Replay, edit: (q: Float32Array, t: number, k: number) => void, header: Partial<OlyrHeader> = {}): Replay {
  const frames = r.frames.slice();
  const t0 = r.header.timing.t0 ?? 0;
  for (let k = 0; k < r.nFrames; k++) edit(frames.subarray(k * r.nq, (k + 1) * r.nq), t0 + k * r.dt, k);
  return rebuilt(r, frames, { ...r.header, ...header }, 'edit');
}

/** The recording held `seconds` longer on its last frame. */
export function extended(r: Replay, seconds: number): Replay {
  const extra = Math.round(seconds / r.dt);
  const frames = new Float32Array((r.nFrames + extra) * r.nq);
  frames.set(r.frames);
  const last = r.frames.subarray((r.nFrames - 1) * r.nq, r.nFrames * r.nq);
  for (let k = r.nFrames; k < r.nFrames + extra; k++) frames.set(last, k * r.nq);
  return rebuilt(r, frames, r.header, 'extended');
}

/**
 * The attempt ends at replay time t with foul `code` (a crash, a fall, a disqualification):
 * later frames, marks and teleports are dropped and the result is invalid.
 */
export function endedAt(r: Replay, t: number, code: string): Replay {
  const h = r.header;
  const t0 = h.timing.t0 ?? 0;
  const n = Math.min(r.nFrames, Math.floor((t - t0) / r.dt + 1e-9) + 1);
  const tEnd = t0 + (n - 1) * r.dt;
  const header: OlyrHeader = {
    ...h,
    result: { ...h.result, valid: false, medal: 'NONE', normalized_score: null, fouls: [{ t: tEnd, code, message: code }] },
    marks: h.marks.filter((m) => m.t <= tEnd),
    physics: { ...h.physics, discontinuities: discontinuities(h).filter((d) => d <= tEnd) },
  };
  return rebuilt(r, r.frames.slice(0, n * r.nq), header, `ended@${tEnd.toFixed(2)}`);
}

/**
 * The same attempt k times slower (k < 1: faster) from the start signal on. Frames are taken
 * from the nearest recorded frame, so teleports stay between two frames; marks, teleports and
 * a time result move with the motion.
 */
export function retimed(r: Replay, k: number): Replay {
  const h = r.header;
  const t0 = h.timing.t0 ?? 0;
  const a = h.sync.t_gun ?? h.sync.t_start ?? t0;
  const fwd = (t: number) => (t <= a ? t : a + (t - a) * k);
  const back = (t: number) => (t <= a ? t : a + (t - a) / k);
  const tLast = t0 + (r.nFrames - 1) * r.dt;
  const n = Math.floor((fwd(tLast) - t0) / r.dt + 1e-9) + 1;
  const src = new Int32Array(n);
  const frames = new Float32Array(n * r.nq);
  for (let j = 0; j < n; j++) {
    src[j] = Math.min(r.nFrames - 1, Math.max(0, Math.round((back(t0 + j * r.dt) - t0) / r.dt)));
    frames.set(r.frames.subarray(src[j] * r.nq, (src[j] + 1) * r.nq), j * r.nq);
  }
  // a teleport lands on the first new frame that shows the far side of it
  const disc = discontinuities(h).map((d) => {
    const kPost = Math.ceil((d - t0) / r.dt - 1e-9);
    const j = src.findIndex((s) => s >= kPost);
    return j < 0 ? fwd(d) : t0 + j * r.dt;
  });
  const timed = h.event.unit === 's' && typeof h.result.raw_score === 'number';
  const header: OlyrHeader = {
    ...h,
    result: { ...h.result, raw_score: timed ? h.result.raw_score * k : h.result.raw_score, fouls: h.result.fouls.map((f) => ({ ...f, t: fwd(f.t) })) },
    marks: h.marks.map((m) => ({ ...m, t: fwd(m.t) })),
    physics: disc.length ? { ...h.physics, discontinuities: disc } : h.physics,
  };
  return rebuilt(r, frames, header, `x${k}`);
}

type V3 = [number, number, number];

/** Rotates v by unit quaternion q (w, x, y, z). */
function rotate(q: ArrayLike<number>, v: V3): V3 {
  const [w, x, y, z] = [q[0], q[1], q[2], q[3]];
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}

/** Quaternion product a * b (w, x, y, z), written to q at offset o. */
function mulInto(a: ArrayLike<number>, b: ArrayLike<number>, q: Float32Array, o: number): void {
  const [aw, ax, ay, az] = [a[0], a[1], a[2], a[3]];
  const [bw, bx, by, bz] = [b[0], b[1], b[2], b[3]];
  q[o] = aw * bw - ax * bx - ay * by - az * bz;
  q[o + 1] = aw * bx + ax * bw + ay * bz - az * by;
  q[o + 2] = aw * by - ax * bz + ay * bw + az * bx;
  q[o + 3] = aw * bz + ax * by - ay * bx + az * bw;
}

function axisAngle(axis: V3, angle: number): number[] {
  const s = Math.sin(angle / 2);
  return [Math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s];
}

/**
 * From replay time t the thrower topples forward in the circle (rigid, about the ground line
 * under the pelvis, ~80 degrees in 0.6 s) and the implement drops straight down from where it
 * is to the turf; the recording runs on `after` seconds with the robot lying there.
 */
export function fallsInCircle(r: Replay, implement: string, t: number, after = 3.5): Replay {
  const long = extended(r, after);
  const h = r.header;
  const t0 = h.timing.t0 ?? 0;
  const kf = Math.round((t - t0) / r.dt);
  const tf = t0 + kf * r.dt;
  const root = freeAdr(r, 'pelvis');
  const imp = freeAdr(r, implement);
  const held = r.frames.slice(kf * r.nq, (kf + 1) * r.nq);
  const pivot: V3 = [held[root], held[root + 1], 0];
  const top = held[imp + 2];
  return editFrames(
    long,
    (q, time) => {
      if (time <= tf) return;
      const dt = time - tf;
      q.set(held);
      const u = Math.min(1, dt / 0.6);
      const turn = axisAngle([0, 1, 0], ((80 * Math.PI) / 180) * u * u);
      const p = rotate(turn, [held[root] - pivot[0], held[root + 1] - pivot[1], held[root + 2] - pivot[2]]);
      q[root] = pivot[0] + p[0];
      q[root + 1] = pivot[1] + p[1];
      q[root + 2] = pivot[2] + p[2];
      mulInto(turn, held.subarray(root + 3, root + 7), q, root + 3);
      q[imp + 2] = Math.max(0.06, top - 0.5 * 9.81 * dt * dt);
    },
    {
      result: { ...h.result, valid: false, medal: 'NONE', normalized_score: null, fouls: [{ t: tf, code: 'FALL', message: 'fell in the circle' }] },
      marks: h.marks.filter((m) => m.t <= tf),
    },
  );
}

/**
 * The implement spins about the vertical axis through a centre of mass `lever` metres ahead
 * of its body origin, `rps` turns per second, from release to the landing mark.
 */
export function spunInFlight(r: Replay, implement: string, lever: number, rps: number): Replay {
  const adr = freeAdr(r, implement);
  const rel = r.header.marks.find((m) => m.kind === 'release')!.t;
  const land = r.header.marks.find((m) => m.kind === 'landing_mark')?.t ?? Infinity;
  return editFrames(r, (q, t) => {
    if (t <= rel || t > land) return;
    const a = 2 * Math.PI * rps * (t - rel);
    q[adr] += lever * (1 - Math.cos(a));
    q[adr + 1] -= lever * Math.sin(a);
    const orient = Array.from(q.subarray(adr + 3, adr + 7));
    mulInto(axisAngle([0, 0, 1], a), orient, q, adr + 3);
  });
}

/** The robot lifted dz for `dur` seconds from each time in `at`: both feet leave the ground. */
export function lifted(r: Replay, at: number[], dz = 0.12, dur = 0.12): Replay {
  const root = freeAdr(r, 'pelvis');
  return editFrames(r, (q, t) => {
    if (at.some((a) => t >= a && t < a + dur - 1e-9)) q[root + 2] += dz;
  });
}
