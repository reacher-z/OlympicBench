// Race-walk judging: G1 judges in officials' kit on numbered stations along both sides of
// the course, each holding a yellow paddle (~ loss of contact, > bent knee). When a walker
// receives a red card (cards.ts) the nearest judge raises the paddle toward the field; on
// disqualification the chief judge near the finish shows the red paddle. A posting board
// past the finish lists every lane's red cards as they accumulate.
import {
  BoxGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  Group,
  type Material,
  Mesh,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  type Object3D,
  PlaneGeometry,
  SRGBColorSpace,
  Vector3,
} from 'three/webgpu';
import { texture, uv } from 'three/tsl';
import { GeomFactory } from '../../core/geoms';
import type { StageContext } from '../../core/types';
import { Entrant } from '../../entrants/entrant';
import { applyBodyPose } from '../../kinematics/convert';
import { buildRobot, loadRobotAssets } from '../../robot/rig';
import { BASELINE_TEAM } from '../../teams/registry';
import { facingMinusX } from '../sprint_100m/kit/finish';
import { GeoBatch, tube } from '../sprint_100m/kit/geo';
import { type KitMaterialId, kitMaterial } from '../sprint_100m/kit/materials';
import { FONT_STACK, makeCanvas, signTexture } from '../sprint_100m/kit/textures';
import type { CardReason, RedCard } from './cards';

export interface JudgeSpot {
  x: number;
  y: number;
  yaw: number;
  chief?: boolean;
}

interface Raise {
  T0: number;
  T1: number;
  reason: CardReason | 'dq';
}

/** Arm joint targets (rad): rest = the G1 default stance, raised = paddle held up toward the field. */
const REST = { pitch: 0.2, roll: -0.2, yaw: 0, elbow: 1.28, wpitch: 0 };
const RAISED = { pitch: -1.55, roll: -0.42, yaw: 0.2, elbow: 0.32, wpitch: -0.9 };
const RISE_S = 0.28;
const FALL_S = 0.4;

const smooth = (u: number) => u * u * (3 - 2 * u);

function paddleTexture(symbol: string, bg: string, fg: string): CanvasTexture {
  const [c, ctx] = makeCanvas(256, 256);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = 'rgba(0,0,0,0.35)';
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.arc(128, 128, 120, 0, Math.PI * 2);
  ctx.stroke();
  if (symbol) {
    ctx.fillStyle = fg;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `800 170px ${FONT_STACK}`;
    ctx.fillText(symbol, 128, 136);
  }
  const t = new CanvasTexture(c);
  t.colorSpace = SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

class Judge {
  readonly fig: Entrant;
  readonly qpos: Float64Array;
  raises: Raise[] = [];
  readonly paddle: Mesh;
  private readonly adr: Record<keyof typeof REST, number>;
  constructor(
    readonly spot: JudgeSpot,
    fig: Entrant,
    paddle: Mesh,
    base: Float32Array,
    platformH: number,
  ) {
    this.fig = fig;
    this.paddle = paddle;
    this.qpos = Float64Array.from(base);
    const kin = fig.kin;
    const q = (body: string) => kin.body(kin.bodyIndex(body))?.joints[0]?.qposadr ?? -1;
    this.adr = {
      pitch: q('right_shoulder_pitch_link'),
      roll: q('right_shoulder_roll_link'),
      yaw: q('right_shoulder_yaw_link'),
      elbow: q('right_elbow_link'),
      wpitch: q('right_wrist_pitch_link'),
    };
    const rootAdr = fig.modelBodies.find((b) => b.parent === 0 && b.joints[0]?.type === 'free')?.joints[0].qposadr ?? 0;
    this.qpos[rootAdr] = spot.x;
    this.qpos[rootAdr + 1] = spot.y;
    this.qpos[rootAdr + 2] = base[rootAdr + 2] + platformH;
    this.qpos[rootAdr + 3] = Math.cos(spot.yaw / 2);
    this.qpos[rootAdr + 4] = 0;
    this.qpos[rootAdr + 5] = 0;
    this.qpos[rootAdr + 6] = Math.sin(spot.yaw / 2);
  }

  /** 0..1 raise weight at T and the active raise. */
  weight(T: number): { w: number; r: Raise | null } {
    for (const r of this.raises) {
      if (T < r.T0 || T > r.T1 + FALL_S) continue;
      const up = smooth(Math.min(1, (T - r.T0) / RISE_S));
      const down = T > r.T1 ? 1 - smooth(Math.min(1, (T - r.T1) / FALL_S)) : 1;
      return { w: up * down, r };
    }
    return { w: 0, r: null };
  }

  busy(T0: number, T1: number): boolean {
    return this.raises.some((r) => T0 < r.T1 + FALL_S && T1 > r.T0);
  }

  pose(w: number): void {
    for (const k of Object.keys(REST) as (keyof typeof REST)[]) {
      const a = this.adr[k];
      if (a >= 0) this.qpos[a] = REST[k] + (RAISED[k] - REST[k]) * w;
    }
    this.fig.kin.compute(this.qpos, this.fig.poses);
    for (const b of this.fig.modelBodies) applyBodyPose(this.fig.bodies[b.id], this.fig.poses, b.id);
  }
}

export interface JudgeCorpsOptions {
  spots: JudgeSpot[];
  /** per entrant: its cards and lane number */
  cards: { entrant: Entrant; lane: number; cards: RedCard[] }[];
  board: { x: number; y: number; yaw: number };
}

export class JudgeCorps {
  readonly group = new Group();
  private judges: Judge[] = [];
  private readonly disposables: { dispose(): void }[] = [];
  private paddleMats: Record<'contact' | 'knee' | 'red', Material[]> | null = null;
  private board: PostingBoard | null = null;

  constructor(private readonly opts: JudgeCorpsOptions) {
    this.group.name = 'race_walk:judges';
  }

  async build(ctx: StageContext, source: Entrant): Promise<void> {
    const keep = <T extends { dispose(): void }>(o: T) => (this.disposables.push(o), o);
    const assets = await loadRobotAssets(ctx);
    const factory = keep(new GeomFactory());
    const mats = {
      blazer: keep(new MeshStandardNodeMaterial({ color: new Color('#16305e'), roughness: 0.78, metalness: 0.05 })),
      trousers: keep(new MeshStandardNodeMaterial({ color: new Color('#26282d'), roughness: 0.7, metalness: 0.1 })),
      gloves: keep(new MeshStandardNodeMaterial({ color: new Color('#d9d9d6'), roughness: 0.6, metalness: 0 })),
      visor: keep(new MeshPhysicalNodeMaterial({ color: new Color('#08090b'), roughness: 0.12, metalness: 0.3, clearcoat: 1 })),
      vest: keep(new MeshStandardNodeMaterial({ color: new Color('#d8e21c'), roughness: 0.55, metalness: 0 })),
    };
    const pick = (body: string, mesh: string): Material => {
      if (/head|logo|visor|camera/.test(mesh)) return mats.visor;
      if (/hand|wrist/.test(body)) return mats.gloves;
      if (/torso/.test(body)) return mats.vest;
      if (/shoulder|elbow/.test(body)) return mats.blazer;
      return mats.trousers;
    };
    const tex = {
      contact: keep(paddleTexture('~', '#f5cf12', '#141414')),
      knee: keep(paddleTexture('>', '#f5cf12', '#141414')),
      red: keep(paddleTexture('', '#d4161a', '#ffffff')),
    };
    const capMat = (t: CanvasTexture) => keep(new MeshStandardNodeMaterial({ map: t, roughness: 0.45 }));
    const rim = kitMaterial('plastic');
    this.paddleMats = {
      contact: [rim, capMat(tex.contact), capMat(tex.contact)],
      knee: [rim, capMat(tex.knee), capMat(tex.knee)],
      red: [rim, capMat(tex.red), capMat(tex.red)],
    };
    const discGeo = keep(new CylinderGeometry(0.1, 0.1, 0.008, 40).rotateX(Math.PI / 2));
    const handle = tube([0.05, 0, 0], [0.17, 0, 0], 0.011, 10);
    const handleGeo = keep(handle.geo.applyQuaternion(handle.rot).translate(...handle.pos));

    // stations: platform + numbered sign
    const platform = new GeoBatch<KitMaterialId>();
    const base = source.replay.frames.subarray(0, source.replay.nq);
    const platformH = 0.1;
    this.opts.spots.forEach((spot, i) => {
      platform.add('anodBlue', new BoxGeometry(0.62, 0.62, platformH), [spot.x, spot.y, platformH / 2]);
      // non-slip rubber mat on top: a bare metal plate turns into a mirror for the floodlights
      platform.add('rubber', new BoxGeometry(0.64, 0.64, 0.012), [spot.x, spot.y, platformH + 0.006]);
      const sx = spot.x - 0.42 * Math.cos(spot.yaw) + 0.38 * Math.sin(spot.yaw);
      const sy = spot.y - 0.42 * Math.sin(spot.yaw) - 0.38 * Math.cos(spot.yaw);
      const pole = tube([sx, sy, 0], [sx, sy, 1.05], 0.014, 10);
      platform.add('steel', pole.geo, pole.pos, pole.rot);
      const signTex = keep(signTexture(spot.chief ? 'CHIEF' : `J${i + 1}`, { w: 256, h: 160, bg: spot.chief ? '#b8121a' : '#0f2a5c', fg: '#fff', font: 96 }));
      const signMat = keep(new MeshStandardNodeMaterial({ map: signTex, roughness: 0.5 }));
      signMat.emissiveNode = texture(signTex, uv()).rgb.mul(0.25);
      const sign = new Mesh(keep(facingMinusX(new PlaneGeometry(0.3, 0.19))), signMat);
      sign.position.set(sx, sy, 1.12);
      sign.rotation.z = spot.yaw + Math.PI;
      this.group.add(sign);

      const fig = new Entrant({ replay: source.replay, team: BASELINE_TEAM, displayName: 'Judge', lane: -1, bib: 0 });
      fig.root.name = `judge:${i + 1}`;
      buildRobot(fig, assets, factory);
      fig.root.traverse((o) => {
        const m = o as Mesh;
        if (!m.isMesh) return;
        const bodyName = (m.parent?.name ?? '').toString();
        m.material = pick(bodyName, m.name);
      });
      const hand = fig.bodies[fig.kin.bodyIndex('right_wrist_yaw_link')];
      const paddle = new Mesh(discGeo, this.paddleMats![spot.chief ? 'red' : 'contact']);
      paddle.position.set(0.27, 0, 0);
      paddle.castShadow = true;
      const stick = new Mesh(handleGeo, kitMaterial('plastic'));
      stick.castShadow = true;
      const grip = new Group();
      grip.add(paddle, stick);
      grip.position.set(0.0, 0.0, -0.01);
      if (hand) hand.add(grip);
      const judge = new Judge(spot, fig, paddle, base, platformH + 0.012);
      judge.pose(0);
      this.judges.push(judge);
      this.group.add(fig.root);
    });
    for (const [key, geo] of platform.build()) {
      const mesh = new Mesh(keep(geo), kitMaterial(key));
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.group.add(mesh);
    }
    this.assignCards();
    this.board = new PostingBoard(this.opts.cards.map((c) => c.lane));
    this.disposables.push(this.board);
    this.board.group.position.set(this.opts.board.x, this.opts.board.y, 0);
    this.board.group.rotation.z = this.opts.board.yaw;
    this.group.add(this.board.group);
    ctx.scene.add(this.group);
  }

  /** Nearest free judge raises the paddle 0.15 s after each card; the chief shows red on DQ. */
  private assignCards(): void {
    const tmp = new Vector3();
    const officials = this.judges.filter((j) => !j.spot.chief);
    const chief = this.judges.find((j) => j.spot.chief);
    for (const { entrant, cards } of this.opts.cards) {
      for (const c of cards) {
        const T = c.t - entrant.anchor;
        const wx = entrant.rootPosAt(T, tmp).x;
        const T0 = T + 0.15;
        const T1 = T0 + 1.7;
        const ranked = [...officials].sort((a, b) => Math.abs(a.spot.x - wx) - Math.abs(b.spot.x - wx));
        const j = ranked.find((jj) => !jj.busy(T0, T1)) ?? ranked[0];
        j?.raises.push({ T0, T1, reason: c.reason });
        if (c.dq && chief) chief.raises.push({ T0: T + 0.45, T1: T + 3.6, reason: 'dq' });
      }
    }
    this.judges.forEach((j) => j.raises.sort((a, b) => a.T0 - b.T0));
  }

  update(T: number): void {
    for (const j of this.judges) {
      const { w, r } = j.weight(T);
      if (r && this.paddleMats && !j.spot.chief) j.paddle.material = this.paddleMats[r.reason === 'bent_knee' ? 'knee' : 'contact'];
      j.pose(w);
    }
    this.board?.update(
      T,
      this.opts.cards.map(({ entrant, cards }) => {
        const shown = cards.filter((c) => c.t - entrant.anchor <= T);
        return { cards: shown.length, dq: shown.some((c) => c.dq) };
      }),
    );
  }

  dispose(): void {
    for (const j of this.judges) j.fig.root.removeFromParent();
    this.judges = [];
    this.disposables.forEach((d) => d.dispose());
    this.group.removeFromParent();
  }
}

/** LED posting board: one row per lane, three card lamps, DQ flag. */
class PostingBoard {
  readonly group = new Group();
  private readonly tex: CanvasTexture;
  private readonly ctx: CanvasRenderingContext2D;
  private sig = '';
  private readonly geos: { dispose(): void }[] = [];
  private readonly mat: MeshStandardNodeMaterial;

  constructor(private readonly lanes: number[]) {
    const [c, ctx] = makeCanvas(512, 640);
    this.ctx = ctx;
    this.tex = new CanvasTexture(c);
    this.tex.colorSpace = SRGBColorSpace;
    this.tex.anisotropy = 4;
    const W = 0.92;
    const H = 1.15;
    const z0 = 0.55;
    const b = new GeoBatch<KitMaterialId>();
    b.add('plastic', new BoxGeometry(0.1, W + 0.06, H + 0.06), [0.06, 0, z0 + H / 2]);
    for (const s of [-1, 1]) {
      const leg = tube([0.08, s * (W / 2 - 0.08), 0], [0.08, s * (W / 2 - 0.08), z0], 0.025, 10);
      b.add('steel', leg.geo, leg.pos, leg.rot);
    }
    for (const [key, geo] of b.build()) {
      const mesh = new Mesh(geo, kitMaterial(key));
      mesh.castShadow = true;
      this.geos.push(geo);
      this.group.add(mesh);
    }
    this.mat = new MeshStandardNodeMaterial({ color: 0x000000, roughness: 0.3 });
    const t = texture(this.tex, uv());
    this.mat.colorNode = t.rgb.mul(0.05);
    this.mat.emissiveNode = t.rgb.mul(3.2);
    const faceGeo = facingMinusX(new PlaneGeometry(W, H));
    this.geos.push(faceGeo);
    const face = new Mesh(faceGeo, this.mat);
    face.position.set(0.005, 0, z0 + H / 2);
    this.group.add(face);
    this.group.name = 'race_walk:posting-board';
    this.draw(this.lanes.map(() => ({ cards: 0, dq: false })));
  }

  update(_T: number, rows: { cards: number; dq: boolean }[]): void {
    const sig = rows.map((r) => `${r.cards}${r.dq ? 'D' : ''}`).join(',');
    if (sig !== this.sig) this.draw(rows);
  }

  private draw(rows: { cards: number; dq: boolean }[]): void {
    this.sig = rows.map((r) => `${r.cards}${r.dq ? 'D' : ''}`).join(',');
    const { ctx } = this;
    const W = 512;
    const H = 640;
    ctx.fillStyle = '#020203';
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = '#e8e8e8';
    ctx.font = `700 46px ${FONT_STACK}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('RED CARDS', W / 2, 46);
    ctx.fillStyle = '#d01c1c';
    ctx.fillRect(40, 80, W - 80, 4);
    const n = Math.max(1, this.lanes.length);
    const rowH = Math.min(66, (H - 110) / n);
    this.lanes.forEach((lane, i) => {
      const y = 110 + rowH * (i + 0.5);
      ctx.fillStyle = '#ffffff';
      ctx.font = `700 ${Math.round(rowH * 0.62)}px ${FONT_STACK}`;
      ctx.textAlign = 'left';
      ctx.fillText(`LANE ${lane}`, 36, y);
      const r = rows[i] ?? { cards: 0, dq: false };
      for (let k = 0; k < 3; k++) {
        ctx.beginPath();
        ctx.arc(300 + k * 56, y, rowH * 0.27, 0, Math.PI * 2);
        ctx.fillStyle = k < r.cards ? '#ff2a1c' : 'rgba(255,60,40,0.10)';
        ctx.fill();
      }
      if (r.dq) {
        ctx.fillStyle = '#ff2a1c';
        ctx.font = `800 ${Math.round(rowH * 0.5)}px ${FONT_STACK}`;
        ctx.textAlign = 'right';
        ctx.fillText('DQ', W - 22, y);
      }
    });
    this.tex.needsUpdate = true;
  }

  dispose(): void {
    this.tex.dispose();
    this.mat.dispose();
    this.geos.forEach((g) => g.dispose());
  }
}

export type { Object3D };
