// The only place MuJoCo [w,x,y,z] quaternions meet three.js Quaternion(x,y,z,w).
import type { Object3D, Quaternion } from 'three/webgpu';
import type { BodyPoses, MjQuat } from '../core/types';

export function mjQuatToThree(q: ArrayLike<number>, offset: number, out: Quaternion): Quaternion {
  return out.set(q[offset + 1], q[offset + 2], q[offset + 3], q[offset]);
}

export function threeQuatToMj(q: Quaternion, out: MjQuat = [1, 0, 0, 0]): MjQuat {
  out[0] = q.w;
  out[1] = q.x;
  out[2] = q.y;
  out[3] = q.z;
  return out;
}

/** Sets obj.position/quaternion from body `id` in poses. */
export function applyBodyPose(obj: Object3D, poses: BodyPoses, id: number): void {
  obj.position.set(poses.pos[id * 3], poses.pos[id * 3 + 1], poses.pos[id * 3 + 2]);
  mjQuatToThree(poses.quat, id * 4, obj.quaternion);
}

/** Sets obj.position/quaternion from a MuJoCo (pos, quat) pair. */
export function applyMjPose(obj: Object3D, pos: ArrayLike<number>, quat: ArrayLike<number>): void {
  obj.position.set(pos[0], pos[1], pos[2]);
  mjQuatToThree(quat, 0, obj.quaternion);
}
