// Camera placements for every triathlon shot kind. Each placement is a pure function of
// broadcast time (positions come from the recorded root tracks, smoothed inside one
// teleport-free segment), so seeking, pausing and the director calling twice per frame all
// give the same frame. Coordinates: course along +x, lanes side by side along y (lane 0 at
// +y), the broadcast side is -y (the main grandstand faces the cameras from +y).
import { MathUtils, type PerspectiveCamera, Vector3 } from 'three/webgpu';
import type { Course, Field } from './layout';
import type { Leg, LegTimeline, RootTrack } from './legs';
import type { ShotKind, TriShot } from './program';

export interface CamRigInput {
  course: Course;
  field: Field;
  tracks: readonly RootTrack[];
  timelines: readonly LegTimeline[];
}

export interface Placement {
  pos: Vector3;
  target: Vector3;
  fov: number;
}

type P = { x: number; y: number; z: number };

const smooth01 = (t: number) => MathUtils.smoothstep(t, 0, 1);

/** Director rig ids mapped to the shot that rig means on each leg. */
export function kindForRig(rig: string, leg: Leg, T: number): ShotKind | null {
  switch (rig) {
    case 'wide':
      return leg === 'swim' ? 'horn' : leg === 'bike' ? 'bike_wide' : 'run_wide';
    case 'rail':
      return leg === 'swim' ? 'swim_rail' : leg === 'bike' ? 'bike_moto' : 'run_chase';
    case 'follow':
      return leg === 'swim' ? 'swim_rail' : leg === 'bike' ? 'bike_moto' : 'run_chase';
    case 'overhead':
      return leg === 'swim' ? 'swim_top' : 'bike_top';
    case 'underwater':
      return leg === 'swim' ? 'swim_under' : leg === 'bike' ? 'bike_moto' : 'run_low';
    case 'low_start':
      return leg === 'swim' ? (T < 1.5 ? 'horn' : 'swim_under') : leg === 'bike' ? 'bike_moto' : 'run_low';
    case 'photo_finish':
      return leg === 'run' ? 'photo' : leg === 'bike' ? 'bike_moto' : 'swim_rail';
    default:
      return null;
  }
}

export class TriCameras {
  private readonly a: P = { x: 0, y: 0, z: 0 };
  private readonly b: P = { x: 0, y: 0, z: 0 };
  readonly out: Placement = { pos: new Vector3(), target: new Vector3(), fov: 45 };

  constructor(private readonly I: CamRigInput) {}

  /** The subject's smoothed root from the last placement (where the lens focuses). */
  get aim(): Readonly<P> {
    return this.a;
  }

  /** Lane centre y of entrant i. */
  laneY(i: number): number {
    return this.I.tracks[i]?.laneY ?? 0;
  }

  /** Smoothed root of entrant i at T (camera position and aim use different windows). */
  private root(i: number, T: number, back: number, ahead: number, out: P): P {
    const tr = this.I.tracks[i];
    if (!tr) {
      out.x = 0;
      out.y = 0;
      out.z = 1;
      return out;
    }
    return tr.smooth(T, back, ahead, out);
  }

  /** Places the camera for `kind` about `subject`; `shot` gives the cut window. */
  place(kind: ShotKind, subject: number, T: number, shot: Pick<TriShot, 't0' | 't1' | 'at'> | null, camera?: PerspectiveCamera): Placement {
    const { course: c, field: F } = this.I;
    const o = this.out;
    const ly = this.laneY(subject);
    const yMid = (F.ys[0] + F.ys[F.ys.length - 1]) / 2;
    const yLo = Math.min(...F.ys);
    const t0 = shot?.t0 ?? T;
    const t1 = shot?.t1 ?? T + 4;
    const u = MathUtils.clamp((T - t0) / Math.max(0.5, t1 - t0), 0, 1);
    const at = this.root(subject, T, 0.35, 0.15, this.a); // aim
    const cam = this.root(subject, T, 0.7, 0.25, this.b); // dolly
    switch (kind) {
      case 'horn': {
        // establishing: high over the start end, the tanks and the course stretching away
        const k = smooth01(u);
        o.pos.set(-7.2 + 1.6 * k, yLo - 10.5 + 1.2 * k, 6.4 - 0.8 * k);
        o.target.set(9.5 + 1.0 * k, yMid + 0.6, 0.4);
        o.fov = 46;
        break;
      }
      case 'swim_under': {
        const x = MathUtils.clamp(cam.x + 1.15, c.tank.x0 + 0.5, c.tank.x1 - 0.4);
        o.pos.set(x, ly + c.tank.y0 + 0.62, MathUtils.lerp(c.tank.z0, c.waterZ, 0.36));
        o.target.set(at.x - 0.05, ly + 0.05, Math.min(at.z, c.waterZ - 0.05) - 0.08);
        o.fov = 64;
        break;
      }
      case 'swim_rail': {
        o.pos.set(cam.x + 2.0, ly - 2.5, 2.35);
        o.target.set(at.x + 0.3, ly, 1.2);
        o.fov = 46;
        break;
      }
      case 'swim_top': {
        o.pos.set(cam.x + 0.5, ly - 1.0, 6.4);
        o.target.set(at.x + 0.8, ly, 1.25);
        o.fov = 40;
        break;
      }
      case 't1':
      case 't2': {
        // locked off just past the arch, low beside the lane: the athlete comes out under the
        // arch (fascia and clock above) with the transition zone (and for T1 the tanks) behind
        const arch = kind === 't1' ? c.t1.archX : c.t2.archX;
        o.pos.set(arch + 4.8, ly - 1.95, 1.3);
        const k = smooth01(MathUtils.clamp((T - t0) / 1.0, 0, 1));
        const tx = Math.max(at.x, arch - 0.6);
        o.target.set(MathUtils.lerp(arch + 0.2, tx, 0.35 + 0.65 * k), ly - 0.05, MathUtils.lerp(1.45, Math.max(1.0, at.z + 0.35), k));
        o.fov = 46;
        break;
      }
      case 'bike_moto': {
        o.pos.set(cam.x + 2.5, ly - 2.45, 1.3);
        o.target.set(at.x + 0.25, ly, 0.82);
        o.fov = 44;
        break;
      }
      case 'bike_top': {
        o.pos.set(cam.x + 2.6, ly - 3.6, 8.6);
        o.target.set(at.x + 1.3, ly, 0.5);
        o.fov = 38;
        break;
      }
      case 'bike_wide': {
        o.pos.set(cam.x - 2.0, F.yMin - 0.8, 4.6);
        o.target.set(at.x + 1.2, ly, 0.8);
        o.fov = 26;
        break;
      }
      case 'run_wide': {
        // high behind the runner on the broadcast side, the finish gantry ahead as the backdrop
        o.pos.set(cam.x - 8.0, F.yMin - 5.0, 5.0);
        o.target.set(at.x + 2.0, ly, 1.0);
        o.fov = 30;
        break;
      }
      case 'run_low': {
        o.pos.set(cam.x + 3.0, ly - 1.15, 0.45);
        o.target.set(at.x + 0.2, ly, 0.82);
        o.fov = 36;
        break;
      }
      case 'run_chase': {
        o.pos.set(cam.x - 2.7, ly - 2.4, 1.6);
        o.target.set(at.x + 1.7, ly, 0.75);
        o.fov = 44;
        break;
      }
      case 'finish': {
        // head-on past the line on a long lens that zooms with the runner: the finisher fills
        // about half the frame, the gantry legs and the course behind are compressed
        const fx = c.finishX;
        // low, looking slightly up: the T2 clock stays above the frame and the far T1 clock
        // sits inside title-safe over the runner's head
        o.pos.set(fx + 10, ly - 0.3, 1.1);
        const d = Math.max(2, o.pos.x - at.x);
        o.target.set(at.x, MathUtils.lerp(ly, at.y, 0.6), MathUtils.clamp(at.z, 0.45, 0.85));
        o.fov = MathUtils.clamp(2 * MathUtils.RAD2DEG * Math.atan(1.5 / d), 9, 14.5);
        break;
      }
      case 'photo': {
        // photo finish: locked off just past the line, in the gap between this lane's corridor
        // and the next (clear of the posts), looking back along the line across the lane
        const fx = c.finishX;
        o.pos.set(fx + 0.7, ly + 2.5, 1.3);
        o.target.set(fx - 0.15, ly - 0.2, 0.75);
        o.fov = 46;
        break;
      }
      case 'crash': {
        o.pos.set(cam.x + 1.8, ly - 2.7, 1.35);
        o.target.set(at.x, ly, 0.5);
        o.fov = 40;
        break;
      }
      case 'overview': {
        // the whole course from the air, off the start end, drifting along it
        const k = smooth01(u);
        o.pos.set(F.xMin - 20 + 6 * k, F.yMin - 15 - 1 * k, 25 - 2 * k);
        o.target.set((F.xMin + F.xMax) / 2 + 4 + 3 * k, yMid + 1, 0);
        o.fov = 50;
        break;
      }
      case 'results': {
        const k = smooth01(u);
        const cx = (F.xMin + F.xMax) / 2;
        o.pos.set(cx - 14 + 10 * k, F.yMin - 26, 15 - 2 * k);
        o.target.set(cx + 2, yMid + 2, 0);
        o.fov = 50;
        break;
      }
    }
    if (camera) apply(camera, o);
    return o;
  }
}

export function apply(camera: PerspectiveCamera, p: Placement): void {
  camera.position.copy(p.pos);
  camera.up.set(0, 0, 1);
  camera.lookAt(p.target);
  if (Math.abs(camera.fov - p.fov) > 1e-3) {
    camera.fov = p.fov;
    camera.updateProjectionMatrix();
  }
  camera.updateMatrixWorld();
}
