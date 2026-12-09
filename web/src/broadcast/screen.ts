// Projects each entrant's posed robot to the screen once per frame: a padded box around
// head, pelvis, hands and feet (graphics keep clear of it) and the point above the head
// where an AR name tag stands. Reads the poses the entrants already computed for T.
import { Quaternion, Vector3 } from 'three/webgpu';
import type { PerspectiveCamera } from 'three/webgpu';
import type { Entrant } from '../entrants/entrant';
import type { EntrantScreen } from './gfx';

/** torso_link origin → top of the G1 head, along the torso's own up axis (m) */
const HEAD_UP = 0.47;
/** gap between the top of the head and the tag anchor (world z, m); the stem adds a screen gap */
const TAG_LIFT = 0.12;
/** half-width of a robot body for the screen box (m) */
const BODY_R = 0.32;

const LIMBS = [
  'left_ankle_roll_link',
  'right_ankle_roll_link',
  'left_wrist_yaw_link',
  'right_wrist_yaw_link',
  'left_knee_link',
  'right_knee_link',
];

interface Ids {
  torso: number;
  limbs: number[];
}

const idCache = new WeakMap<Entrant, Ids>();

function idsFor(e: Entrant): Ids {
  let ids = idCache.get(e);
  if (!ids) {
    const torso = e.kin.bodyIndex('torso_link');
    ids = {
      torso: torso >= 0 ? torso : e.rootBodyId,
      limbs: LIMBS.map((n) => e.kin.bodyIndex(n)).filter((i) => i >= 0),
    };
    idCache.set(e, ids);
  }
  return ids;
}

const v = new Vector3();
const c = new Vector3();
const q = new Quaternion();
const up = new Vector3();

export class ScreenProjector {
  private readonly out: EntrantScreen[] = [];

  /** Updates and returns one EntrantScreen per entrant (reused objects). */
  project(entrants: readonly Entrant[], cam: PerspectiveCamera | null, w: number, h: number): EntrantScreen[] {
    const out = this.out;
    out.length = entrants.length;
    if (!cam) {
      for (let i = 0; i < entrants.length; i++) out[i] = hidden(i, out[i]);
      return out;
    }
    cam.updateMatrixWorld();
    const focal = h / (2 * Math.tan(((cam.fov * Math.PI) / 180) / 2));
    for (let i = 0; i < entrants.length; i++) {
      const e = entrants[i];
      const s = (out[i] = out[i] ?? hidden(i));
      s.index = i;
      e.root.updateMatrixWorld();
      const m = e.root.matrixWorld;
      const ids = idsFor(e);
      const p = e.poses.pos;
      const qq = e.poses.quat;
      let x0 = Infinity;
      let y0 = Infinity;
      let x1 = -Infinity;
      let y1 = -Infinity;
      let front = 0;
      let depth = Infinity;
      const add = (wx: number, wy: number, wz: number, isPelvis: boolean) => {
        v.set(wx, wy, wz);
        const z = -c.copy(v).applyMatrix4(cam.matrixWorldInverse).z;
        if (z <= cam.near) return;
        front++;
        if (isPelvis) depth = z;
        v.project(cam);
        const sx = ((v.x + 1) / 2) * w;
        const sy = ((1 - v.y) / 2) * h;
        const r = (BODY_R * focal) / z;
        x0 = Math.min(x0, sx - r);
        x1 = Math.max(x1, sx + r);
        y0 = Math.min(y0, sy - r);
        y1 = Math.max(y1, sy + r);
      };
      const world = (id: number, target: Vector3) => target.set(p[id * 3], p[id * 3 + 1], p[id * 3 + 2]).applyMatrix4(m);
      world(e.rootBodyId, up);
      add(up.x, up.y, up.z, true);
      for (const id of ids.limbs) {
        world(id, up);
        add(up.x, up.y, up.z, false);
      }
      // head top: torso origin + HEAD_UP along the torso's z axis (works for fallen robots)
      const t = ids.torso;
      q.set(qq[t * 4 + 1], qq[t * 4 + 2], qq[t * 4 + 3], qq[t * 4]);
      up.set(0, 0, HEAD_UP).applyQuaternion(q).add(c.set(p[t * 3], p[t * 3 + 1], p[t * 3 + 2])).applyMatrix4(m);
      const hx = up.x;
      const hy = up.y;
      const hz = up.z;
      add(hx, hy, hz, false);
      s.box.x0 = x0;
      s.box.y0 = y0;
      s.box.x1 = x1;
      s.box.y1 = y1;
      s.depth = Number.isFinite(depth) ? depth : c.set(hx, hy, hz).distanceTo(cam.position);
      s.visible = front > 0 && x1 > 0 && x0 < w && y1 > 0 && y0 < h;
      // tag anchor straight above the head in world z
      v.set(hx, hy, hz + TAG_LIFT);
      const tz = -c.copy(v).applyMatrix4(cam.matrixWorldInverse).z;
      if (tz > cam.near) {
        v.project(cam);
        s.tag = s.tag ?? { x: 0, y: 0 };
        s.tag.x = ((v.x + 1) / 2) * w;
        s.tag.y = ((1 - v.y) / 2) * h;
      } else s.tag = null;
    }
    return out;
  }
}

function hidden(index: number, reuse?: EntrantScreen): EntrantScreen {
  const s = reuse ?? { index, visible: false, box: { x0: 0, y0: 0, x1: 0, y1: 0 }, tag: null, depth: Infinity };
  s.index = index;
  s.visible = false;
  s.tag = null;
  return s;
}
