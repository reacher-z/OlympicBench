// Deterministic camera smoothing. A real dolly or crane follows its target like a critically
// damped spring; here the spring's impulse response h(s) = w^2 s e^(-w s) is applied as a
// short FIR over the recorded future/past of the target, so the result is a pure function
// of broadcast time T (paused frames and scripted screenshots are reproducible) and, with a
// look-ahead equal to the spring's mean delay (2/w), it has no lag at constant velocity.
import { Vector3 } from 'three/webgpu';

export type Sampler = (t: number, out: Vector3) => Vector3;

const TAPS = 24;
const SPAN = 6; // kernel support in units of 1/omega
const tmp = new Vector3();
// tap positions u_k (in units of 1/omega) and weights u e^-u, plus their weighted mean delay
const TAP_U = Array.from({ length: TAPS }, (_, k) => ((k + 0.5) / TAPS) * SPAN);
const TAP_W = TAP_U.map((u) => u * Math.exp(-u));
const TAP_WSUM = TAP_W.reduce((a, b) => a + b, 0);
const MEAN_DELAY = TAP_U.reduce((a, u, k) => a + u * TAP_W[k], 0) / TAP_WSUM;

export interface SpringOptions {
  /** clamp sample times to [lo, hi] (e.g. between teleports) */
  lo?: number;
  hi?: number;
  /** look-ahead (s); defaults to the kernel's mean delay (~2/omega: zero steady-state lag) */
  lead?: number;
}

/** Spring-smoothed value of `sample` at T. omega is the spring's natural frequency (rad/s). */
export function springAt(sample: Sampler, T: number, omega: number, out: Vector3, opts: SpringOptions = {}): Vector3 {
  const w = Math.max(0.05, omega);
  const lead = opts.lead ?? MEAN_DELAY / w;
  const lo = opts.lo ?? -Infinity;
  const hi = opts.hi ?? Infinity;
  out.set(0, 0, 0);
  for (let k = 0; k < TAPS; k++) {
    const weight = TAP_W[k];
    let t = T + lead - TAP_U[k] / w;
    if (t < lo) t = lo;
    if (t > hi) t = hi;
    sample(t, tmp);
    out.x += tmp.x * weight;
    out.y += tmp.y * weight;
    out.z += tmp.z * weight;
  }
  return out.multiplyScalar(1 / TAP_WSUM);
}

/** Scalar variant of springAt. */
export function springScalar(sample: (t: number) => number, T: number, omega: number, opts: SpringOptions = {}): number {
  const w = Math.max(0.05, omega);
  const lead = opts.lead ?? MEAN_DELAY / w;
  const lo = opts.lo ?? -Infinity;
  const hi = opts.hi ?? Infinity;
  let acc = 0;
  for (let k = 0; k < TAPS; k++) {
    let t = T + lead - TAP_U[k] / w;
    if (t < lo) t = lo;
    if (t > hi) t = hi;
    acc += sample(t) * TAP_W[k];
  }
  return acc / TAP_WSUM;
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Smooth ease in/out of u in [0, 1]. */
export function ease(u: number): number {
  const t = clamp(u, 0, 1);
  return t * t * (3 - 2 * t);
}

/** Horizontal half-angle tangent for a vertical fov (deg) and aspect. */
export function tanHalfH(fovDeg: number, aspect: number): number {
  return Math.tan((fovDeg * Math.PI) / 360) * aspect;
}

/** Vertical fov (deg) that shows `height` metres at `dist`. */
export function fovForHeight(height: number, dist: number): number {
  return (2 * Math.atan(height / 2 / Math.max(0.01, dist)) * 180) / Math.PI;
}

/** Vertical fov (deg) that shows `width` metres across at `dist` for an aspect ratio. */
export function fovForWidth(width: number, dist: number, aspect: number): number {
  const th = width / 2 / Math.max(0.01, dist) / Math.max(0.2, aspect);
  return (2 * Math.atan(th) * 180) / Math.PI;
}
