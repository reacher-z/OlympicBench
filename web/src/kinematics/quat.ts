// MuJoCo-convention vector/quaternion helpers on flat arrays. Quaternions are [w, x, y, z].
// These mirror engine_util_spatial.c (mju_mulQuat, mju_rotVecQuat, mju_normalize4, ...).

type Arr = Float64Array | number[];

const MINVAL = 1e-15;

/** res = a * b (Hamilton product). res may alias a or b. */
export function mulQuat(res: Arr, ro: number, a: ArrayLike<number>, ao: number, b: ArrayLike<number>, bo: number): void {
  const a0 = a[ao], a1 = a[ao + 1], a2 = a[ao + 2], a3 = a[ao + 3];
  const b0 = b[bo], b1 = b[bo + 1], b2 = b[bo + 2], b3 = b[bo + 3];
  res[ro] = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3;
  res[ro + 1] = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2;
  res[ro + 2] = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1;
  res[ro + 3] = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0;
}

/** res = rotate vec by unit quat q. res may alias vec. */
export function rotVecQuat(res: Arr, ro: number, v: ArrayLike<number>, vo: number, q: ArrayLike<number>, qo: number): void {
  const w = q[qo], x = q[qo + 1], y = q[qo + 2], z = q[qo + 3];
  const vx = v[vo], vy = v[vo + 1], vz = v[vo + 2];
  // t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
  const tx = 2 * (y * vz - z * vy);
  const ty = 2 * (z * vx - x * vz);
  const tz = 2 * (x * vy - y * vx);
  res[ro] = vx + w * tx + (y * tz - z * ty);
  res[ro + 1] = vy + w * ty + (z * tx - x * tz);
  res[ro + 2] = vz + w * tz + (x * ty - y * tx);
}

/** Normalizes in place; a degenerate quaternion becomes identity (as mju_normalize4). */
export function normalize4(q: Arr, o: number): void {
  const n = Math.sqrt(q[o] * q[o] + q[o + 1] * q[o + 1] + q[o + 2] * q[o + 2] + q[o + 3] * q[o + 3]);
  if (n < MINVAL) {
    q[o] = 1;
    q[o + 1] = 0;
    q[o + 2] = 0;
    q[o + 3] = 0;
  } else if (Math.abs(n - 1) > 1e-15) {
    q[o] /= n;
    q[o + 1] /= n;
    q[o + 2] /= n;
    q[o + 3] /= n;
  }
}

/** res = rotation by `angle` about unit `axis`. */
export function axisAngle2Quat(res: Arr, ro: number, axis: ArrayLike<number>, ao: number, angle: number): void {
  if (angle === 0) {
    res[ro] = 1;
    res[ro + 1] = 0;
    res[ro + 2] = 0;
    res[ro + 3] = 0;
    return;
  }
  const s = Math.sin(angle * 0.5);
  res[ro] = Math.cos(angle * 0.5);
  res[ro + 1] = axis[ao] * s;
  res[ro + 2] = axis[ao + 1] * s;
  res[ro + 3] = axis[ao + 2] * s;
}

/** Shortest-path slerp of a (at ao) to b (at bo), u in [0,1], writes a unit quat to res. */
export function slerpQuat(
  res: Arr, ro: number, a: ArrayLike<number>, ao: number, b: ArrayLike<number>, bo: number, u: number,
): void {
  let a0 = a[ao], a1 = a[ao + 1], a2 = a[ao + 2], a3 = a[ao + 3];
  let b0 = b[bo], b1 = b[bo + 1], b2 = b[bo + 2], b3 = b[bo + 3];
  const na = Math.hypot(a0, a1, a2, a3) || 1;
  const nb = Math.hypot(b0, b1, b2, b3) || 1;
  a0 /= na; a1 /= na; a2 /= na; a3 /= na;
  b0 /= nb; b1 /= nb; b2 /= nb; b3 /= nb;
  let d = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
  if (d < 0) {
    d = -d;
    b0 = -b0; b1 = -b1; b2 = -b2; b3 = -b3;
  }
  let s0: number;
  let s1: number;
  if (d > 0.9995) {
    s0 = 1 - u;
    s1 = u;
  } else {
    const th = Math.acos(d);
    const sth = Math.sin(th);
    s0 = Math.sin((1 - u) * th) / sth;
    s1 = Math.sin(u * th) / sth;
  }
  res[ro] = s0 * a0 + s1 * b0;
  res[ro + 1] = s0 * a1 + s1 * b1;
  res[ro + 2] = s0 * a2 + s1 * b2;
  res[ro + 3] = s0 * a3 + s1 * b3;
  normalize4(res, ro);
}
