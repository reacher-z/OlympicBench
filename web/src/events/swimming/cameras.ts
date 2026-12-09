// Swimming camera rigs, placed after the director each frame (water plugin):
//   wide          elevated side view across all lanes from the main stand, the far stand and
//                 the light rig across the top ('results': a slow push past the finish wall;
//                 'start' / 'establishing': from the start-end corner, down the lanes)
//   low_start     behind the blocks, low, looking down the pool ('finish': head-on at the wall)
//   rail          travelling rail above the featured lane; it swings round to look back up
//                 the lane as the swimmer reaches the wall
//   follow        low chase camera behind the featured swimmer, same swing at the wall
//   underwater    side tracking under water from the neighbouring lane line
//   photo_finish  finish-wall close-up of the touch on the featured lane
// The featured entrant is the director's shot subject when it names one. Otherwise it is the
// race winner until shortly after the touch, then the leading swimmer still racing, and
// once everyone has touched, an entrant who never finished (DNF). Every rig is a pure
// function of broadcast time T (and the subject).
import { MathUtils, type PerspectiveCamera, Vector3 } from 'three/webgpu';
import { rankOrder } from '../../core/timeline';
import type { Entrant } from '../../entrants/entrant';
import type { DirectedShot } from '../../water/host';
import type { PoolLayout } from './layout';

export const SWIM_RIGS = ['wide', 'low_start', 'rail', 'follow', 'underwater', 'photo_finish'] as const;

/** seconds the close rigs stay on a swimmer after the touch before moving on */
export const HOLD_AFTER_TOUCH = 2.5;

const tmp = new Vector3();
const look = new Vector3();
const pos = new Vector3();

export class SwimCameras {
  private winner = 0;
  private finishT: number[] = [];
  private endT: number[] = [];
  private shot: DirectedShot | null = null;

  constructor(
    private readonly L: PoolLayout,
    private entrants: Entrant[] = [],
  ) {
    this.setEntrants(entrants);
  }

  setEntrants(entrants: Entrant[]): void {
    this.entrants = entrants;
    this.winner = entrants.length ? rankOrder(entrants)[0] : 0;
    this.finishT = entrants.map((e) => {
      const m = e.replay.header.marks.find((k) => k.kind === 'finish');
      return m ? m.t - e.anchor : Number.POSITIVE_INFINITY;
    });
    this.endT = entrants.map((e) => e.span.end);
  }

  /** The director's shot this frame (its subject overrides the automatic choice). */
  setShot(shot: DirectedShot | null): void {
    this.shot = shot;
  }

  /** Broadcast time of entrant i's touch (Infinity if it never finished). */
  finishOf(i: number): number {
    return this.finishT[i] ?? Number.POSITIVE_INFINITY;
  }

  /** Still racing at T: not yet touched and its recording has not ended. */
  private racing(i: number, T: number): boolean {
    return this.finishOf(i) > T && T < (this.endT[i] ?? Number.POSITIVE_INFINITY) - 0.05;
  }

  /** Entrant the close rigs follow at broadcast time T. */
  featuredAt(T: number): number {
    const n = this.entrants.length;
    const s = this.shot?.subject;
    if (s !== undefined && s >= 0 && s < n) return s;
    if (!n) return 0;
    const w = this.winner;
    if (!(T > this.finishOf(w) + HOLD_AFTER_TOUCH)) return w;
    // the leading swimmer still in the race, held through its own touch
    let best = -1;
    let bx = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < n; i++) {
      const live = this.racing(i, T) || (Number.isFinite(this.finishOf(i)) && T <= this.finishOf(i) + HOLD_AFTER_TOUCH);
      if (!live || i === w) continue;
      const x = this.entrants[i].rootPosAt(T, tmp).x;
      if (x > bx) {
        bx = x;
        best = i;
      }
    }
    if (best >= 0) return best;
    // everyone is home or out: the one who did not finish, else the winner
    const out = this.finishT.findIndex((f) => !Number.isFinite(f));
    return out >= 0 ? out : w;
  }

  /** index of the entrant the close rigs follow (at the last placed T) */
  get featuredIndex(): number {
    return this.lastFeatured;
  }

  private lastFeatured = 0;

  /** Broadcast time of the winner's touch (Infinity if nobody finished). */
  get featuredFinishT(): number {
    return this.finishOf(this.winner);
  }

  /** Root position of entrant i averaged over [T - window, T] (removes stroke jitter). */
  private smoothRoot(i: number, T: number, window: number, out: Vector3): Vector3 {
    const e = this.entrants[i];
    out.set(0, 0, 0);
    if (!e) return out;
    const taps = 6;
    for (let k = 0; k < taps; k++) out.add(e.rootPosAt(T - (window * k) / (taps - 1), tmp));
    return out.divideScalar(taps);
  }

  private meanX(T: number): number {
    if (!this.entrants.length) return 8;
    let x = 0;
    for (let i = 0; i < this.entrants.length; i++) x += this.smoothRoot(i, T, 0.8, look).x;
    return x / this.entrants.length;
  }

  private laneY(i: number): number {
    const e = this.entrants[i];
    return e ? e.root.position.y : 0;
  }

  private setFov(cam: PerspectiveCamera, fov: number): void {
    if (Math.abs(cam.fov - fov) > 1e-3) {
      cam.fov = fov;
      cam.updateProjectionMatrix();
    }
  }

  /**
   * A camera that travels behind a swimmer and swings round it, through the pool side, as
   * the swimmer nears the wall, so it ends up level with the head, short of the wall, looking
   * across and back at the touch with the pads in frame instead of over the finish deck.
   * `behind`/`front`: horizontal offsets from the swimmer at the start and end of the swing;
   * heights hz0/hz1 above the water; the look point runs from `ahead` of the swimmer to
   * `back` behind it.
   */
  private swing(x: number, y: number, behind: [number, number], front: [number, number], hz0: number, hz1: number, ahead: number, back: number, cam: PerspectiveCamera): void {
    const L = this.L;
    const s = MathUtils.smoothstep(x, L.padX - 5.5, L.padX - 1.2);
    const a0 = Math.atan2(behind[1], behind[0]);
    const a1 = Math.atan2(front[1], front[0]);
    const a = MathUtils.lerp(a0, a1, s);
    const r = MathUtils.lerp(Math.hypot(...behind), Math.hypot(...front), s);
    // never past the wall plane, where the pads would be seen from behind
    pos.set(Math.min(x + Math.cos(a) * r, L.padX - 0.15), y + Math.sin(a) * r, L.waterZ + MathUtils.lerp(hz0, hz1, s));
    cam.position.copy(pos);
    cam.lookAt(look.set(x + MathUtils.lerp(ahead, -back, s), y + 0.15 * (1 - s), L.waterZ - 0.1 + 0.15 * s));
  }

  update(rig: string, T: number, cam: PerspectiveCamera): boolean {
    const L = this.L;
    const W = L.waterZ;
    const variant = this.shot && this.shot.rig === rig ? this.shot.variant : undefined;
    const i = this.featuredAt(T);
    this.lastFeatured = i;
    cam.up.set(0, 0, 1);
    switch (rig) {
      case 'wide': {
        if (variant === 'results') {
          // closing push past the finish wall: the timing board, every lane, the far stand
          const t0 = this.shot?.t0 ?? T;
          const drift = MathUtils.smoothstep(T, t0, t0 + 9);
          cam.position.set(L.padX + 3.2 - 1.4 * drift, -L.halfWidth - 3.2 + 0.6 * drift, L.deckZ + 6.2 - 0.8 * drift);
          cam.lookAt(look.set(L.padX - 11, 1.2, W + 1.6));
          this.setFov(cam, 50);
          return true;
        }
        if (variant === 'start' || variant === 'establishing') {
          // the gun from the start-end corner: outboard of the last lane, behind the wall,
          // looking down the lanes so the blocks, the line-up and the entry fill the frame
          // ('establishing': higher, the whole pool and hall before the swimmers step up)
          const t0 = this.shot?.t0 ?? T;
          const u = MathUtils.smoothstep(T, t0, t0 + 7);
          const outer = -(L.halfWidth - L.wallMargin - L.laneWidth / 2);
          if (variant === 'establishing') {
            cam.position.set(L.startX - 2.4 + 0.9 * u, outer - 4.6 + 0.4 * u, L.deckZ + 6.0 - 0.6 * u);
            cam.lookAt(look.set(L.startX + 10.5, 0.8, W + 0.4));
            this.setFov(cam, 54);
          } else {
            cam.position.set(L.startX - 2.6 + 1.1 * u, outer - 3.4 + 0.5 * u, L.deckZ + 2.4 - 0.25 * u);
            cam.lookAt(look.set(L.startX + 6.4 + 1.2 * u, -0.6, W + 0.15));
            this.setFov(cam, 48);
          }
          return true;
        }
        // from a camera position in the main stand: lanes in the lower two thirds, the far
        // stand and the light rig with its banks across the top; open deck kept to a thin band
        // once the winner is home it pans with the swimmers still racing
        // and once nobody is racing it settles on the finish end, where the field is
        const won = T > this.featuredFinishT + HOLD_AFTER_TOUCH && i !== this.winner;
        const anyRacing = this.entrants.some((_, k) => this.racing(k, T));
        const home = T > this.featuredFinishT + HOLD_AFTER_TOUCH && !anyRacing;
        const cx = home ? L.length - 7.5 : won ? this.smoothRoot(i, T, 1.2, tmp).x - 2.5 : this.meanX(T);
        const fx = MathUtils.clamp(cx, 9.5, L.length - 7.5);
        cam.position.set(fx - 1.2, -L.halfWidth - 7.0, L.deckZ + 5.2);
        cam.lookAt(look.set(fx + 0.6, 2.5, W + 2.4));
        this.setFov(cam, 44);
        return true;
      }
      case 'low_start': {
        if (variant === 'finish') {
          // replay of the touch: head-on from beyond the wall, low over the deck, down the lane
          const y = this.laneY(i);
          cam.position.set(L.padX + 2.4, y - 0.7, W + 0.62);
          cam.lookAt(look.set(L.padX - 3.5, y + 0.1, W + 0.02));
          this.setFov(cam, 34);
          return true;
        }
        // behind the blocks: pre-race it tilts up to take in the hall, then settles on the water
        const drift = MathUtils.clamp(T, -3, 6) * 0.12;
        const up = 1 - MathUtils.smoothstep(T, -0.5, 2.5);
        cam.position.set(L.startX - 3.4 + drift, -L.halfWidth * 0.62, L.deckZ + 1.15);
        cam.lookAt(look.set(L.startX + 9, -1.2, W + 0.05 + up * 1.9));
        this.setFov(cam, 44 + up * 6);
        return true;
      }
      case 'rail': {
        const p = this.smoothRoot(i, T, 0.7, new Vector3());
        const y = this.laneY(i);
        const x = MathUtils.clamp(p.x, L.startX + 0.5, L.padX - 0.9);
        this.swing(x, y, [-3.2, -1.6], [0.6, -2.6], 2.9, 1.5, 1.6, 0.1, cam);
        this.setFov(cam, 40);
        return true;
      }
      case 'follow': {
        const p = this.smoothRoot(i, T, 0.9, new Vector3());
        const y = this.laneY(i);
        const x = MathUtils.clamp(p.x, L.startX + 0.5, L.padX - 0.9);
        this.swing(x, y, [-3.4, -1.3], [0.55, -2.2], 0.95, 0.8, 2.4, 0.0, cam);
        this.setFov(cam, 42);
        return true;
      }
      case 'underwater': {
        const p = this.smoothRoot(i, T, 0.6, new Vector3());
        const y = this.laneY(i);
        const x = MathUtils.clamp(p.x, L.startX + 1.2, L.padX - 0.4);
        // low in the next lane, tilted up so the top of frame reaches Snell's window
        const z = MathUtils.lerp(L.floorZ, W, 0.36);
        cam.position.set(x - 0.9, y - L.laneWidth * 0.86, z);
        cam.lookAt(look.set(x + 0.55, y + 0.1, W - 0.12));
        this.setFov(cam, 58);
        return true;
      }
      case 'photo_finish': {
        const y = this.laneY(i);
        cam.position.set(L.padX - 2.3, y - 1.75, W + 0.62);
        cam.lookAt(look.set(L.padX - 0.2, y + 0.05, W - 0.02));
        this.setFov(cam, 38);
        return true;
      }
      default:
        return false;
    }
  }
}
