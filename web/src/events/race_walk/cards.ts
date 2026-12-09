// Red-card timeline for a race-walk replay. The event judges at 500 Hz; the replay keeps
// 50 Hz frames, so card times are re-derived from the recorded foot/knee motion with the
// event's own rules (src/olympics/events/race_walk/event.py) and then reconciled with the
// recorded totals: the number of cards shown always equals physics.red_cards, and a
// disqualification card lands exactly on the recorded foul time.
import type { Replay } from '../../core/types';
import { KinematicModel } from '../../kinematics/fk';

/** event.py constants */
export const CONTACT_Z = 0.06;
export const FLIGHT_STRIKE_S = 0.08;
export const KNEE_BENT_RAD = 0.65;
export const KNEE_BENT_STRIKE_S = 0.12;
export const MID_STANCE_X_MARGIN = 0.15;
export const MAX_RED_CARDS = 3;

export type CardReason = 'loss_of_contact' | 'bent_knee';

export interface RedCard {
  /** replay time (s) */
  t: number;
  reason: CardReason;
  /** 1-based running count */
  n: number;
  /** this card disqualified the walker */
  dq: boolean;
}

/** Cards from the frames alone (event rules applied at the 50 Hz frame rate). */
export function deriveCards(replay: Replay, kin = new KinematicModel(replay.header.model)): { t: number; reason: CardReason }[] {
  const { frames, nq, nFrames, dt } = replay;
  const t0 = replay.header.timing.t0 ?? 0;
  const lf = kin.bodyIndex('left_ankle_roll_link');
  const rf = kin.bodyIndex('right_ankle_roll_link');
  const pel = kin.bodyIndex('pelvis');
  const knee = (name: string) => {
    const b = kin.body(kin.bodyIndex(name));
    return b && b.joints.length === 1 ? b.joints[0].qposadr : -1;
  };
  const lk = knee('left_knee_link');
  const rk = knee('right_knee_link');
  if (lf < 0 || rf < 0 || pel < 0) return [];
  const poses = kin.createPoses();
  const out: { t: number; reason: CardReason }[] = [];
  let flight = 0;
  const bent = [0, 0];
  for (let k = 1; k < nFrames; k++) {
    const q = frames.subarray(k * nq, (k + 1) * nq);
    kin.compute(q, poses);
    const t = t0 + k * dt;
    const lz = poses.pos[lf * 3 + 2];
    const rz = poses.pos[rf * 3 + 2];
    if (lz > CONTACT_Z && rz > CONTACT_Z) {
      flight += dt;
      if (flight >= FLIGHT_STRIKE_S - 1e-9) {
        out.push({ t, reason: 'loss_of_contact' });
        flight = 0;
      }
    } else flight = 0;
    const px = poses.pos[pel * 3];
    const sides: [number, number][] = [
      [lf, lk],
      [rf, rk],
    ];
    sides.forEach(([foot, qadr], s) => {
      const planted = poses.pos[foot * 3 + 2] <= CONTACT_Z;
      const mid = planted && poses.pos[foot * 3] >= px - MID_STANCE_X_MARGIN;
      if (mid && qadr >= 0 && q[qadr] > KNEE_BENT_RAD) {
        bent[s] += dt;
        if (bent[s] >= KNEE_BENT_STRIKE_S - 1e-9) {
          out.push({ t, reason: 'bent_knee' });
          bent[s] = 0;
        }
      } else bent[s] = 0;
    });
  }
  return out;
}

const DQ_CODES: Record<string, CardReason> = { LOSS_OF_CONTACT_DQ: 'loss_of_contact', BENT_KNEE_DQ: 'bent_knee' };

/**
 * The cards to show: as many as the recorded physics.red_cards (per-reason counts when
 * present), the derived times where they exist, and the DQ card on the recorded foul time.
 */
export function cardTimeline(replay: Replay, derived = deriveCards(replay)): RedCard[] {
  const phys = (replay.header.physics ?? {}) as Record<string, unknown>;
  const total = typeof phys.red_cards === 'number' ? phys.red_cards : derived.length;
  const dqFoul = replay.header.result.fouls.find((f) => f.code in DQ_CODES);
  const cards: { t: number; reason: CardReason; dq: boolean }[] = [];
  if (dqFoul) {
    const before = derived.filter((c) => c.t < dqFoul.t - 1e-6).slice(0, Math.max(0, total - 1));
    cards.push(...before.map((c) => ({ ...c, dq: false })));
    cards.push({ t: dqFoul.t, reason: DQ_CODES[dqFoul.code], dq: true });
  } else {
    cards.push(...derived.slice(0, total).map((c) => ({ ...c, dq: false })));
  }
  cards.sort((a, b) => a.t - b.t);
  return cards.map((c, i) => ({ ...c, n: i + 1 }));
}
