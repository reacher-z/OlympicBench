// Pole vault: per entrant a runway with lines, the sunk planting box (galvanised ramp, side
// walls and stop board with its rubber pad, exactly as in the header), box flanks, a
// quilted landing mat, two tall anodised standards on cast-iron bases with cm scales and
// bolted peg carriages, the FK crossbar, an LED bar-height board, and the vaulting pole as
// one smooth bending fibreglass tube through the 7 recorded segment poses. Clearance + WR
// virtual lines with camera-facing captions and a valid/foul flag as in high jump.
import { BoxGeometry, CylinderGeometry, Group, type Material, Mesh, type Object3D } from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import type { uniform } from 'three/tsl';
import type { EventScene, OlyrBody, StageContext } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { buildCrossbar, isCrossbarBody } from '../../equipment/crossbar';
import { PoleTube, isPoleBody } from '../../equipment/pole';
import { scaleTexture } from '../long_jump/labels';
import { MarkFlag } from '../long_jump/flags';
import { LedBoard, boardOnPosts, tallyMaterial, tvCamera } from '../long_jump/hardware';
import { HeightLine } from '../long_jump/heightline';
import { JumpScene, WR_ANCHOR, boxRect, easeOut, foulTime, geomBox, legible, markTime, runwayColor, scaleTape, slab } from '../long_jump/jumpscene';
import { buildMat } from '../long_jump/mat';
import {
  anodisedMaterial,
  castIronMaterial,
  galvanisedMaterial,
  paintMaterial,
  powderCoatMaterial,
  recessDepth,
  rubberMaterial,
  trackMaterial,
} from '../long_jump/materials';

const KNOWN = /^(base_ground$|runway$|runway_line_|box_flank_|plant_box_|mat_base_ground$|landing_mat$|standard_|peg_)/;

interface LaneFx {
  entrant: Entrant;
  pole: PoleTube | null;
  line: HeightLine | null;
  lineT: number;
  flag: MarkFlag;
  flagT: number;
  board: LedBoard;
  judgedT: number;
  foulT: number;
  foulTab: { reveal: ReturnType<typeof uniform> } | null;
}

export class PoleVaultScene extends JumpScene {
  private fx: LaneFx[] = [];
  private barHeight = 0;

  constructor(id = 'pole_vault') {
    super(id, 4.4);
    this.laneExtent = { x0: -10.2, x1: 3.6, y0: -2.2, y1: 2.2 };
    this.topZ = 3.2;
  }

  protected override starterSpot(): [number, number] {
    return [-0.9, 0.0];
  }

  protected override poolRects() {
    return [{ x0: -9.5, x1: 3.4, y0: -1.9, y1: 1.9 }];
  }

  protected override shaftX(): number {
    return 1.6;
  }

  protected override actionRange(): [number, number] {
    return [-1.6, 2.2];
  }

  protected override landingKinds = ['landing'];

  protected override captionStandard(): { x: number; y: number } {
    const s = this.geom('standard_right');
    return { x: this.barX(), y: s ? Math.abs(s.pos[1]) : 1.4 };
  }

  equipmentFactory(body: OlyrBody): Object3D | null {
    if (isCrossbarBody(body)) return buildCrossbar(body);
    if (isPoleBody(body)) {
      // drawn as one continuous tube by the scene (see PoleTube); hide the capsules
      const holder = new Group();
      holder.name = `${body.name}:tube-driven`;
      return holder;
    }
    return null;
  }

  protected async dress(ctx: StageContext): Promise<void> {
    void ctx;
    this.barHeight = ((this.header?.physics ?? {}) as { bar_height?: number }).bar_height ?? 0;
    const ramp = this.geom('plant_box_ramp');
    const holeY = ramp ? ramp.size[1] : 0.35;
    const runG = this.geom('runway');
    const runCol = runwayColor(runG);
    const runMat = this.track(trackMaterial(runCol, { scuff: [-2.2, -0.25], dew: 0.55, wetRough: 0.045, roughness: 0.76 }));
    const lineMat = this.track(paintMaterial('#f3f3f1', runCol));
    const galv = this.track(galvanisedMaterial('#7f858c'));
    galv.depthNode = recessDepth(0);
    const stopMat = this.track(galvanisedMaterial('#767c83'));
    stopMat.depthNode = recessDepth(0);
    const pad = this.track(rubberMaterial('#1a1c1f', 0.8));
    const alu = this.track(anodisedMaterial('#4a5059', { roughness: 0.5, axis: 'z', anisotropy: 0.3 }));
    const iron = this.track(castIronMaterial('#2a2d32'));
    const rubber = this.track(rubberMaterial());
    const pegMat = this.track(powderCoatMaterial('#2c3138', 0.42));
    const bolt = this.track(anodisedMaterial('#9aa1a9', { roughness: 0.35 }));
    // off-white enamel: a pure white tape under the back lights blooms into a light column
    const scale = this.track(powderCoatMaterial('#c9c6bf', 0.55));
    const std = this.geom('standard_right');
    const stdH = std ? 2 * std.size[2] : 3;
    scale.colorNode = null;
    scale.color.set('#c9c6bf');
    scale.map = scaleTexture(stdH, this.disposables);
    const hw = this.hardware();

    this.lanes.forEach((lane, i) => {
      const e = this.entrants[i];
      if (runG) lane.add(slab(boxRect(runG), boxRect(runG).top, runMat, 'runway'));
      for (const g of this.geoms('runway_line_')) lane.add(slab(boxRect(g), boxRect(g).top + 0.0004, lineMat, g.name));
      for (const g of this.geoms('box_flank_')) lane.add(slab(boxRect(g), boxRect(g).top, runMat, g.name));
      // the runway surface closes behind the stop board up to the mat
      lane.add(slab({ x0: 0.13, x1: 0.45, y0: -holeY, y1: holeY }, 0, runMat, 'box-collar'));
      this.plantBox(lane, galv, stopMat, pad);
      const matG = this.geom('landing_mat');
      if (matG) lane.add(buildMat(matG, { color: '#1a48aa', print: 'OLYMPICBENCH', panel: [0.62, 0.75], lane: e ? e.info.lane + 1 : i + 1, accent: e ? legible(e.info.team.primary, 0.45) : undefined }, this.materials));
      for (const side of ['left', 'right']) this.standard(lane, side, { alu, iron, rubber, pegMat, bolt, scale });
      // bar-height board beyond the far standard
      const board = new LedBoard({ w: 0.52, h: 0.24, cols: 52, rows: 24, intensity: 3.4, housing: hw.dark });
      this.disposables.push(board);
      const stand = boardOnPosts(board, hw, 1.1, 0.2);
      stand.position.set(this.barX() - 0.75, this.captionStandard().y + 0.7, 0);
      stand.rotation.z = 0.25;
      lane.add(stand);
      const wr = new HeightLine({ x: this.barX(), halfSpan: this.halfSpan(), z: WR_ANCHOR.pole_vault, color: '#ffb52e', intensity: 4 });
      wr.set(1);
      lane.add(wr.group);
      this.disposables.push(wr);
      this.caption(i, WR_ANCHOR.pole_vault, `WR  ${WR_ANCHOR.pole_vault.toFixed(2)} m`, '#ffc04a', true, wr);
      if (e) {
        lane.add(this.nameGraphic(e, { x0: -3.4, x1: -1.7, y0: -1.05, y1: -0.73 }, 0.0012));
        this.fx.push(this.laneFx(e, i, lane, board));
      }
    });
    const n = this.lanes.length;
    const cam = tvCamera(hw, this.track(tallyMaterial()));
    cam.position.set(2.2, this.laneY(0, n) + 3.0, 0);
    cam.rotation.z = -Math.PI / 2 - 0.5;
    this.dressing.add(cam);
    this.dressUnknown((g) => KNOWN.test(g.name));
  }

  /**
   * Sunk box: galvanised ramp at its exact (tilted) pose, side walls and back lip down to the
   * ramp, the stop board with a rubber top pad. Everything below the runway level writes
   * recess depth so the venue turf under the runway never shows through.
   */
  private plantBox(lane: Group, galv: Material, stopMat: Material, pad: Material): void {
    const ramp = this.geom('plant_box_ramp');
    const stop = this.geom('plant_box_stopper');
    if (ramp) {
      const m = geomBox(ramp, galv, undefined, 0.004);
      m.castShadow = false;
      lane.add(m);
    }
    if (stop) {
      const m = geomBox(stop, stopMat, undefined, 0.01);
      lane.add(m);
      const top = new Mesh(new RoundedBoxGeometry(2 * stop.size[0] + 0.01, 2 * stop.size[1], 0.024, 2, 0.008), pad);
      top.position.set(0, 0, stop.size[2] - 0.006);
      top.castShadow = true;
      m.add(top);
    }
    const hy = ramp ? ramp.size[1] : 0.35;
    for (const sgn of [-1, 1]) {
      const wall = new Mesh(new BoxGeometry(0.4, 0.012, 0.2), galv);
      wall.position.set(-0.065, sgn * (hy + 0.006), -0.1);
      wall.receiveShadow = true;
      lane.add(wall);
    }
    const back = new Mesh(new BoxGeometry(0.012, 2 * hy, 0.03), galv);
    back.position.set(-0.262, 0, -0.015);
    lane.add(back);
  }

  private standard(lane: Group, side: string, k: Record<string, Material>): void {
    const s = this.geom(`standard_${side}`);
    const out = Math.sign(s?.pos[1] ?? (side === 'left' ? 1 : -1));
    if (s) {
      const post = new Mesh(new RoundedBoxGeometry(2 * s.size[0], 2 * s.size[1], 2 * s.size[2], 2, 0.006), k.alu);
      post.position.set(s.pos[0], s.pos[1], s.pos[2]);
      post.castShadow = post.receiveShadow = true;
      lane.add(post);
      const tape = scaleTape(2 * s.size[2] - 0.04, 0.026, k.scale);
      tape.position.set(s.pos[0] - s.size[0] - 0.0012, s.pos[1], s.pos[2] - s.size[2] + 0.02);
      lane.add(tape);
      const cap = new Mesh(new RoundedBoxGeometry(2 * s.size[0] + 0.01, 2 * s.size[1] + 0.01, 0.03, 2, 0.005), k.pegMat);
      cap.position.set(s.pos[0], s.pos[1], s.pos[2] + s.size[2] + 0.015);
      lane.add(cap);
      // base: rubber pad, cast-iron plate, gusset block and bolts
      const bx = s.pos[0] - 0.02;
      const by = s.pos[1] + out * 0.08;
      const padM = new Mesh(new RoundedBoxGeometry(0.21, 0.35, 0.01, 1, 0.003), k.rubber);
      padM.position.set(bx, by, 0.005);
      padM.receiveShadow = true;
      lane.add(padM);
      const plate = new Mesh(new RoundedBoxGeometry(0.2, 0.34, 0.04, 2, 0.008), k.iron);
      plate.position.set(bx, by, 0.03);
      plate.castShadow = plate.receiveShadow = true;
      lane.add(plate);
      const gusset = new Mesh(new RoundedBoxGeometry(0.11, 0.11, 0.08, 2, 0.01), k.iron);
      gusset.position.set(s.pos[0], s.pos[1], 0.09);
      gusset.castShadow = true;
      lane.add(gusset);
      for (const [dx, dy] of [
        [0.07, 0.13],
        [-0.07, 0.13],
        [0.07, -0.13],
        [-0.07, -0.13],
      ]) {
        const b = new Mesh(new CylinderGeometry(0.01, 0.01, 0.008, 6).rotateX(Math.PI / 2), k.bolt);
        b.position.set(bx + dx, by + dy, 0.054);
        lane.add(b);
      }
    }
    const peg = this.geom(`peg_${side}`);
    if (peg) {
      const p = new Mesh(new RoundedBoxGeometry(2 * peg.size[0], 2 * peg.size[1], 2 * peg.size[2], 1, 0.003), k.pegMat);
      p.position.set(peg.pos[0], peg.pos[1], peg.pos[2]);
      p.castShadow = true;
      lane.add(p);
      if (s) {
        const z = peg.pos[2] + 0.02;
        const carriage = new Mesh(new RoundedBoxGeometry(0.09, 0.09, 0.1, 2, 0.008), k.pegMat);
        carriage.position.set(s.pos[0], s.pos[1], z);
        carriage.castShadow = true;
        lane.add(carriage);
        for (const dz of [-0.03, 0.03]) {
          const b = new Mesh(new CylinderGeometry(0.007, 0.007, 0.006, 6), k.bolt);
          b.rotation.z = Math.PI / 2;
          b.position.set(s.pos[0] - 0.048, s.pos[1], z + dz);
          lane.add(b);
        }
        const handle = new Mesh(new CylinderGeometry(0.009, 0.009, 0.08, 10).rotateX(Math.PI / 2), k.rubber);
        handle.position.set(s.pos[0], s.pos[1] + out * 0.075, z);
        lane.add(handle);
      }
    }
  }

  private barX(): number {
    const p = (this.header?.physics ?? {}) as { bar_x?: number };
    return p.bar_x ?? 0.35;
  }

  private halfSpan(): number {
    const s = this.geom('standard_right');
    return s ? Math.abs(s.pos[1]) - s.size[1] - 0.005 : 1.36;
  }

  private laneFx(e: Entrant, i: number, lane: Group, board: LedBoard): LaneFx {
    const res = e.replay.header.result;
    const team = e.info.team;
    const segs = e.modelBodies.filter(isPoleBody).sort((a, b) => Number(a.name.split('_').pop()) - Number(b.name.split('_').pop()));
    let pole: PoleTube | null = null;
    if (segs.length >= 2) {
      pole = new PoleTube(segs, team, e.info.displayName);
      e.root.add(pole.group);
      this.disposables.push(pole);
    }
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
    const flag = new MarkFlag({ team, value: res.valid ? res.raw_score.toFixed(2) : 'FOUL', name: e.info.displayName, foul: !res.valid, height: 0.72 });
    const s = this.geom('standard_right');
    flag.group.position.set(this.barX() - 0.5, (s?.pos[1] ?? -1.4) - 0.42, 0.002);
    lane.add(flag.group);
    this.disposables.push(flag);
    // a foul flag is fully up at the foul time (the broadcast clock may end right there)
    const flagT = !res.valid && fT !== null ? fT - 0.45 : landing ? markTime(e, landing) + 0.2 : clear ? markTime(e, clear) + 0.6 : Infinity;
    let foulTab: LaneFx['foulTab'] = null;
    if (!res.valid && fT !== null) {
      const t = this.foulTab(res.fouls[0]?.code, { x0: -3.4, x1: -1.5, y0: -1.42, y1: -1.12 }, 0.0013);
      lane.add(t.mesh);
      foulTab = t;
    }
    const judgedT = !res.valid && fT !== null ? fT - 0.45 : landing ? markTime(e, landing) : clear ? markTime(e, clear) + 0.4 : Infinity;
    return { entrant: e, pole, line, lineT, flag, flagT, board, judgedT, foulT: fT ?? Infinity, foulTab };
  }

  override update(T: number, _dt: number): void {
    const bar = this.barHeight.toFixed(2);
    for (const f of this.fx) {
      f.pole?.update(f.entrant.poses);
      if (f.line) f.line.set(T >= f.lineT ? easeOut((T - f.lineT) / 0.5) : 0);
      f.flag.set(Math.max(0, Math.min(1, (T - f.flagT) / 0.45)), T);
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

export default function createPoleVault(id: string): EventScene {
  return new PoleVaultScene(id);
}
