// High jump: one fan apron across all lanes, and per entrant a quilted landing mat, two
// anodised standards on cast-iron bases with cm scales and the FK crossbar (falls exactly
// as recorded when knocked), an LED bar-height board (O / X once the attempt is judged).
// The entrant's clearance (lowest body height over the bar plane) and the WR anchor are
// glowing virtual lines in the bar plane with camera-facing captions; a flag shows valid
// (team colour) or foul, and a foul also prints its reason on the apron.
import { CylinderGeometry, Group, Mesh, type Material, type Object3D, Shape, ShapeGeometry } from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import type { EventScene, OlyrBody, StageContext } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { buildCrossbar, isCrossbarBody } from '../../equipment/crossbar';
import { MarkFlag } from '../long_jump/flags';
import { LedBoard, boardOnPosts, tallyMaterial, tvCamera } from '../long_jump/hardware';
import { HeightLine } from '../long_jump/heightline';
import { JumpScene, WR_ANCHOR, boxRect, easeOut, foulTime, legible, markTime, runwayColor, slab } from '../long_jump/jumpscene';
import { scaleTexture } from '../long_jump/labels';
import { buildMat } from '../long_jump/mat';
import { anodisedMaterial, castIronMaterial, paintMaterial, powderCoatMaterial, rubberMaterial, trackMaterial } from '../long_jump/materials';
import type { uniform } from 'three/tsl';

const KNOWN = /^(stadium_floor$|approach_apron$|bar_plane_line$|approach_mark_|landing_mat$|mat_trim_|upright_|support_peg_|peg_bracket_)/;

interface LaneFx {
  entrant: Entrant;
  line: HeightLine | null;
  lineT: number;
  flag: MarkFlag | null;
  flagT: number;
  board: LedBoard;
  judgedT: number;
  foulT: number;
  foulTab: { reveal: ReturnType<typeof uniform> } | null;
}

export interface StandardKit {
  alu: Material;
  iron: Material;
  rubber: Material;
  red: Material;
  dark: Material;
  bolt: Material;
  scale: Material;
}

export class HighJumpScene extends JumpScene {
  private fx: LaneFx[] = [];
  private barHeight = 0;

  constructor(id = 'high_jump') {
    super(id, 4.4);
    this.laneExtent = { x0: -6.2, x1: 2.9, y0: -2.6, y1: 2.6 };
    this.topZ = 2.4;
  }

  protected override starterSpot(): [number, number] {
    return [-0.7, 0.2];
  }

  protected override poolRects() {
    return [{ x0: -4.8, x1: 2.7, y0: -2.15, y1: 2.15 }];
  }

  /** The wide leads along the line of standards, from behind the approach fans. */
  protected override establishing(rig: 'wide' | 'overhead') {
    return rig === 'wide' ? { az: -138, pitch: 12, fov: 30, span: 0.74, y: -0.28 } : { az: -150, pitch: 33, fov: 34, span: 0.8, y: -0.06 };
  }

  protected override shaftX(): number {
    return 1.2;
  }

  protected override actionRange(): [number, number] {
    return [-1.2, 2.4];
  }

  protected override captionStandard(): { x: number; y: number } {
    return { x: this.barX(), y: this.postY() };
  }

  equipmentFactory(body: OlyrBody): Object3D | null {
    return isCrossbarBody(body) ? buildCrossbar(body) : null;
  }

  protected async dress(ctx: StageContext): Promise<void> {
    void ctx;
    this.barHeight = ((this.header?.physics ?? {}) as { bar_height?: number }).bar_height ?? 0;
    const apronG = this.geom('approach_apron');
    const apronCol = runwayColor(apronG);
    const apronMat = this.track(trackMaterial(apronCol, { scuff: [-1.2, 0.05], dew: 0.5, wetRough: 0.045, roughness: 0.76 }));
    const lineMat = this.track(paintMaterial('#f3f3f1', apronCol, { wear: 0.12 }));
    // one continuous fan across all lanes: header rectangle, rounded back corners,
    // extended to the mat front edge
    if (apronG) {
      const a = boxRect(apronG);
      const ys = this.lanes.map((l) => l.position.y);
      const y0 = Math.min(...ys) + a.y0;
      const y1 = Math.max(...ys) + a.y1;
      const matG = this.geom('landing_mat');
      const x1 = matG ? boxRect(matG).x0 : a.x1;
      const R = Math.min(2.4, (y1 - y0) / 2);
      const s = new Shape();
      s.moveTo(a.x0 + R, y0);
      s.lineTo(x1, y0);
      s.lineTo(x1, y1);
      s.lineTo(a.x0 + R, y1);
      s.quadraticCurveTo(a.x0, y1, a.x0, y1 - R);
      s.lineTo(a.x0, y0 + R);
      s.quadraticCurveTo(a.x0, y0, a.x0 + R, y0);
      const apron = new Mesh(new ShapeGeometry(s, 24).translate(0, 0, a.top), apronMat);
      apron.receiveShadow = true;
      apron.name = 'apron';
      this.dressing.add(apron);
    }
    const post = this.geom('upright_post_left');
    const postH = post ? 2 * (post.size[1] ?? 0.9) : 1.8;
    // off-white enamel: a pure white tape under the back lights blooms into a light column
    const scale = this.track(powderCoatMaterial('#c9c6bf', 0.55));
    scale.colorNode = null;
    scale.color.set('#c9c6bf');
    scale.map = scaleTexture(postH, this.disposables);
    const kit: StandardKit = {
      alu: this.track(anodisedMaterial('#b4bac1', { roughness: 0.45, axis: 'z', anisotropy: 0.35 })),
      iron: this.track(castIronMaterial('#2a2d32')),
      rubber: this.track(rubberMaterial()),
      red: this.track(powderCoatMaterial('#d0281f', 0.4)),
      dark: this.track(powderCoatMaterial('#2c3138', 0.42)),
      bolt: this.track(anodisedMaterial('#9aa1a9', { roughness: 0.35 })),
      scale,
    };
    const hw = this.hardware();

    this.lanes.forEach((lane, i) => {
      const e = this.entrants[i];
      for (const g of [this.geom('bar_plane_line'), ...this.geoms('approach_mark_')]) {
        if (g) lane.add(slab(boxRect(g), boxRect(g).top + 0.0006, lineMat, g.name));
      }
      const matG = this.geom('landing_mat');
      if (matG) lane.add(buildMat(matG, { color: '#1b4bb0', print: 'OLYMPICBENCH', lane: e ? e.info.lane + 1 : i + 1, accent: e ? legible(e.info.team.primary, 0.45) : undefined }, this.materials));
      for (const side of ['left', 'right']) this.standard(lane, side, kit);
      // bar-height board beyond the far standard, facing the camera side
      const board = new LedBoard({ w: 0.52, h: 0.24, cols: 52, rows: 24, intensity: 3.4, housing: hw.dark });
      this.disposables.push(board);
      const stand = boardOnPosts(board, hw, 1.05, 0.2);
      stand.position.set(this.barX() - 0.55, this.postY() + 0.62, 0);
      stand.rotation.z = 0.25;
      lane.add(stand);
      // WR anchor line (gold) in every lane; its caption only on the lane nearest the camera
      const wr = new HeightLine({ x: this.barX(), halfSpan: this.halfSpan(), z: WR_ANCHOR.high_jump, color: '#ffb52e', intensity: 4 });
      wr.set(1);
      lane.add(wr.group);
      this.disposables.push(wr);
      this.caption(i, WR_ANCHOR.high_jump, `WR  ${WR_ANCHOR.high_jump.toFixed(2)} m`, '#ffc04a', true, wr);
      if (e) {
        lane.add(this.nameGraphic(e, { x0: -2.7, x1: -1.0, y0: -0.75, y1: -0.43 }, 0.0045));
        this.fx.push(this.laneFx(e, i, lane, board));
      }
    });
    // broadcast camera behind the mats, looking back down the fan
    const n = this.lanes.length;
    const cam = tvCamera(hw, this.track(tallyMaterial()));
    cam.position.set(3.4, this.laneY(0, n) + 2.9, 0);
    cam.rotation.z = Math.PI + 0.55;
    this.dressing.add(cam);
    this.dressUnknown((g) => KNOWN.test(g.name));
  }

  private barX(): number {
    const p = (this.header?.physics ?? {}) as { bar_x?: number };
    return p.bar_x ?? 0;
  }

  private postY(): number {
    const post = this.geom('upright_post_right');
    return post ? Math.abs(post.pos[1]) : 1.48;
  }

  private halfSpan(): number {
    return this.postY() - 0.035;
  }

  private standard(lane: Group, side: string, k: StandardKit): void {
    const base = this.geom(`upright_base_${side}`);
    const post = this.geom(`upright_post_${side}`);
    const out = side === 'left' ? 1 : -1;
    if (base) {
      const s = base.size;
      const top = base.pos[2] + s[2];
      // rubber foot pad, cast-iron plate, boss around the post, four bolts
      const pad = new Mesh(new RoundedBoxGeometry(2 * s[0] + 0.006, 2 * s[1] + 0.006, 0.008, 1, 0.003), k.rubber);
      pad.position.set(base.pos[0], base.pos[1], 0.004);
      pad.receiveShadow = true;
      lane.add(pad);
      const plate = new Mesh(new RoundedBoxGeometry(2 * s[0], 2 * s[1], top - 0.008, 2, 0.006), k.iron);
      plate.position.set(base.pos[0], base.pos[1], 0.008 + (top - 0.008) / 2);
      plate.castShadow = plate.receiveShadow = true;
      lane.add(plate);
      const boss = new Mesh(new CylinderGeometry(0.045, 0.05, 0.05, 24).rotateX(Math.PI / 2), k.iron);
      boss.position.set(base.pos[0], base.pos[1], top + 0.025);
      boss.castShadow = true;
      lane.add(boss);
      for (const [bx, by] of [
        [1, 1],
        [1, -1],
        [-1, 1],
        [-1, -1],
      ]) {
        const bolt = new Mesh(new CylinderGeometry(0.009, 0.009, 0.007, 6).rotateX(Math.PI / 2), k.bolt);
        bolt.position.set(base.pos[0] + bx * (s[0] - 0.03), base.pos[1] + by * (s[1] - 0.03), top + 0.0035);
        lane.add(bolt);
      }
    }
    if (post) {
      const r = post.size[0];
      const h = post.size[1] ?? 0.9;
      const p = new Mesh(new CylinderGeometry(r, r, 2 * h, 32).rotateX(Math.PI / 2), k.alu);
      p.position.set(post.pos[0], post.pos[1], post.pos[2]);
      p.castShadow = p.receiveShadow = true;
      lane.add(p);
      const cap = new Mesh(new CylinderGeometry(r * 1.12, r * 1.12, 0.022, 24).rotateX(Math.PI / 2), k.dark);
      cap.position.set(post.pos[0], post.pos[1], post.pos[2] + h + 0.011);
      lane.add(cap);
      // cm scale wrapped round the approach (-x) face of the post
      const span = 1.9;
      const tape = new Mesh(new CylinderGeometry(r + 0.0007, r + 0.0007, 2 * h - 0.02, 16, 1, true, (3 * Math.PI) / 2 - span / 2, span).rotateX(Math.PI / 2), k.scale);
      tape.position.set(post.pos[0], post.pos[1], post.pos[2] - 0.01);
      tape.receiveShadow = true;
      tape.name = 'scale-tape';
      lane.add(tape);
    }
    for (const t of this.geoms(`upright_tick_${side}_`)) {
      const ring = new Mesh(new CylinderGeometry(t.size[0], t.size[0], 2 * (t.size[1] ?? 0.006), 24).rotateX(Math.PI / 2), k.red);
      ring.position.set(t.pos[0], t.pos[1], t.pos[2]);
      lane.add(ring);
    }
    const peg = this.geom(`support_peg_${side}`);
    const bracket = this.geom(`peg_bracket_${side}`);
    for (const g of [peg, bracket]) {
      if (!g) continue;
      const b = new Mesh(new RoundedBoxGeometry(2 * g.size[0], 2 * g.size[1], 2 * g.size[2], 1, 0.002), k.dark);
      b.position.set(g.pos[0], g.pos[1], g.pos[2]);
      b.castShadow = true;
      lane.add(b);
    }
    // sliding carriage on the post: bolted clamp with a T-handle on the outside
    if (peg && post) {
      const z = peg.pos[2] + 0.01;
      const c = new Mesh(new RoundedBoxGeometry(0.072, 0.072, 0.09, 2, 0.008), k.dark);
      c.position.set(post.pos[0], post.pos[1], z);
      c.castShadow = true;
      lane.add(c);
      for (const dz of [-0.026, 0.026]) {
        const bolt = new Mesh(new CylinderGeometry(0.0065, 0.0065, 0.006, 6), k.bolt);
        bolt.rotation.z = Math.PI / 2;
        bolt.position.set(post.pos[0] - 0.039, post.pos[1], z + dz);
        lane.add(bolt);
      }
      const stem = new Mesh(new CylinderGeometry(0.006, 0.006, 0.05, 8), k.bolt);
      stem.position.set(post.pos[0], post.pos[1] + out * 0.06, z);
      lane.add(stem);
      const handle = new Mesh(new CylinderGeometry(0.008, 0.008, 0.07, 10).rotateX(Math.PI / 2), k.rubber);
      handle.position.set(post.pos[0], post.pos[1] + out * 0.088, z);
      lane.add(handle);
    }
  }

  private laneFx(e: Entrant, i: number, lane: Group, board: LedBoard): LaneFx {
    const res = e.replay.header.result;
    const team = e.info.team;
    const clear = e.replay.header.marks.find((m) => m.kind === 'clearance');
    const landing = e.replay.header.marks.find((m) => m.kind === 'landing');
    const fT = foulTime(e);
    let line: HeightLine | null = null;
    let lineT = Infinity;
    if (clear && res.valid) {
      const v = clear.value ?? res.raw_score;
      line = new HeightLine({ x: this.barX(), halfSpan: this.halfSpan(), z: v, color: legible(team.primary), intensity: 3.6 });
      lineT = markTime(e, clear);
      lane.add(line.group);
      this.disposables.push(line);
      this.caption(i, v, `${v.toFixed(2)} m`, legible(team.primary, 0.68), false, line);
    }
    // flag beside the camera-side standard: team flag + height when valid, red when foul
    const flag = new MarkFlag({ team, value: res.valid ? res.raw_score.toFixed(2) : 'FOUL', name: e.info.displayName, foul: !res.valid, height: 0.72 });
    flag.group.position.set(this.barX() - 0.45, -this.postY() - 0.35, 0.004);
    lane.add(flag.group);
    this.disposables.push(flag);
    // a foul flag is fully up at the foul time (the broadcast clock may end right there)
    const flagT = !res.valid && fT !== null ? fT - 0.45 : landing ? markTime(e, landing) + 0.2 : clear ? markTime(e, clear) + 0.6 : Infinity;
    let foulTab: LaneFx['foulTab'] = null;
    if (!res.valid && fT !== null) {
      const t = this.foulTab(res.fouls[0]?.code, { x0: -2.7, x1: -0.9, y0: -1.2, y1: -0.9 }, 0.0045);
      lane.add(t.mesh);
      foulTab = t;
    }
    const judgedT = !res.valid && fT !== null ? fT - 0.45 : landing ? markTime(e, landing) : clear ? markTime(e, clear) + 0.4 : Infinity;
    return { entrant: e, line, lineT, flag, flagT, board, judgedT, foulT: fT ?? Infinity, foulTab };
  }

  override update(T: number, _dt: number): void {
    const bar = this.barHeight.toFixed(2);
    for (const f of this.fx) {
      if (f.line) f.line.set(T >= f.lineT ? easeOut((T - f.lineT) / 0.5) : 0);
      if (f.flag) f.flag.set(Math.max(0, Math.min(1, (T - f.flagT) / 0.45)), T);
      if (f.foulTab) f.foulTab.reveal.value = Math.max(0, Math.min(1, (T - (f.foulT - 0.45)) / 0.3));
      const res = f.entrant.replay.header.result;
      if (T < f.judgedT) f.board.set([{ text: `BAR ${bar}`, color: '#ffb02e' }, { text: `${f.entrant.info.lane + 1}`, color: '#6f7680' }]);
      else if (res.valid) f.board.set([{ text: `BAR ${bar}`, color: '#ffb02e' }, { text: `O  ${res.raw_score.toFixed(2)}`, color: '#38e07a' }]);
      else f.board.set([{ text: `BAR ${bar}`, color: '#ffb02e' }, { text: 'X', color: '#ff2a1e' }]);
    }
    this.updateCaptions();
    super.update(T, _dt);
  }

  override dispose(): void {
    this.fx = [];
    super.dispose();
  }
}

export default function createHighJump(id: string): EventScene {
  return new HighJumpScene(id);
}
