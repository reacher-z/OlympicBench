// Long jump: parallel runways and sand pits (one per entrant) dressed from the header
// static_geoms at their exact positions: polyurethane runway with lines, painted takeoff
// board, plasticine indicator, aluminium pit edging, distance markers, and a deformable sand
// pit that takes footprints and the landing crater from the recorded contacts, sprays sand
// on impact, and carries the projected WR line and each entrant's mark. Field hardware:
// an LED distance board at the end of each pit, an ultrasonic wind gauge beside each runway
// reading the attempt's recorded wind, and a broadcast camera past the pits. A foul raises
// the red flag, lights the plasticine and prints its reason beside the runway.
import { BoxGeometry, Color, Mesh, type MeshStandardNodeMaterial } from 'three/webgpu';
import { float, uniform, vec3 } from 'three/tsl';
import type { EventScene, OlyrGeom, StageContext } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { analyzeContacts } from './contacts';
import { MarkFlag } from './flags';
import { LedBoard, boardOnPosts, tallyMaterial, tvCamera, windGauge } from './hardware';
import { JumpScene, WR_ANCHOR, boxRect, easeOut, foulTime, geomBox, legible, markTime, runwayColor, slab } from './jumpscene';
import { canvasTexture, font, graphicLabel } from './labels';
import { boardMaterial, clayMaterial, paintMaterial, powderCoatMaterial, trackMaterial } from './materials';
import { SandPit } from './sand';
import { type Burst, SandSpray, mergeBursts } from './spray';

const KNOWN = /^(ground_|sand_pit$|safety_subfloor$|runway_|takeoff_board$|foul_strip$|pit_curb_|dist_line_|dist_marker_)/;

interface LaneFx {
  entrant: Entrant;
  sand: SandPit;
  flag: MarkFlag | null;
  markT: number;
  foulFlag: MarkFlag | null;
  foulT: number;
  board: LedBoard;
  clayGlow: ReturnType<typeof uniform>;
  foulTab: { reveal: ReturnType<typeof uniform> } | null;
}

export class LongJumpScene extends JumpScene {
  private fx: LaneFx[] = [];
  private spray: SandSpray | null = null;

  constructor(id = 'long_jump') {
    super(id, 4.0);
    this.laneExtent = { x0: -6.3, x1: 8.4, y0: -1.75, y1: 1.75 };
    this.topZ = 2.2;
  }

  protected override starterSpot(): [number, number] {
    return [-0.75, -0.35];
  }

  protected override poolRects() {
    const e = this.laneExtent;
    return [{ x0: e.x0 + 0.3, x1: e.x1 - 0.2, y0: -1.5, y1: 1.5 }];
  }

  protected override shaftX(): number {
    return 2.1;
  }

  protected override actionRange(): [number, number] {
    return [-0.6, (WR_ANCHOR.long_jump ?? 2.4) + 0.6];
  }

  protected async dress(ctx: StageContext): Promise<void> {
    const tier = ctx.tier;
    const pitG = this.geom('sand_pit');
    const pit = pitG ? boxRect(pitG) : { x0: 0.2, x1: 8, y0: -1.4, y1: 1.4, top: 0, bottom: -0.2 };
    const physics = (this.header?.physics ?? {}) as { takeoff_line_x?: number };
    const takeoffX = physics.takeoff_line_x ?? 0;
    const wrX = takeoffX + (WR_ANCHOR.long_jump ?? 2.4);


    const runwayG = this.geom('runway_track');
    const runCol = runwayColor(runwayG);
    const runMat = this.track(trackMaterial(runCol, { scuff: [-1.4, 0.0], dew: 0.55, wetRough: 0.045, roughness: 0.76 }));
    const lineMat = this.track(paintMaterial('#f4f4f2', runCol));
    const boardMat = this.track(boardMaterial('#f2f2ef'));
    const curbMat = this.track(powderCoatMaterial('#d2d2cc', 0.55));
    const markerWhite = this.track(powderCoatMaterial('#f2f2f2', 0.5));
    const markerYellow = this.track(powderCoatMaterial('#f2c21b', 0.45));
    const wrLabel = graphicLabel([{ text: `WR  ${(WR_ANCHOR.long_jump ?? 2.4).toFixed(2)} m`, size: 112, weight: 900 }], 640, 160);
    this.disposables.push(wrLabel);
    const numberTex = new Map<number, ReturnType<typeof canvasTexture>>();

    const density = tier === 'ultra' ? 1.3 : tier === 'high' ? 1 : tier === 'medium' ? 0.7 : 0.35;
    const meshStep = tier === 'ultra' ? 0.012 : tier === 'high' ? 0.015 : tier === 'medium' ? 0.02 : 0.032;
    const texel = tier === 'low' ? 0.016 : tier === 'ultra' ? 0.01 : 0.012;
    const bursts: Burst[] = [];
    const hw = this.hardware();

    this.lanes.forEach((lane, i) => {
      const e = this.entrants[i];
      // runway, lines, board, plasticine
      if (runwayG) lane.add(slab(boxRect(runwayG), boxRect(runwayG).top, runMat, 'runway'));
      for (const g of this.geoms('runway_line_')) lane.add(slab(boxRect(g), boxRect(g).top + 0.0004, lineMat, g.name));
      const board = this.geom('takeoff_board');
      if (board) lane.add(geomBox(board, boardMat));
      // plasticine per lane: it lights up red when the attempt is a foul
      const clayMat = this.track(clayMaterial(new Color().setRGB(0.62, 0.13, 0.1)));
      const clayGlow = uniform(0);
      (clayMat as MeshStandardNodeMaterial).emissiveNode = vec3(1.0, 0.06, 0.03).mul(float(3.5)).mul(clayGlow);
      const strip = this.geom('foul_strip');
      if (strip) lane.add(geomBox(strip, clayMat));
      for (const g of this.geoms('pit_curb_')) lane.add(geomBox(g, curbMat));
      // distance markers beside the pit (exact header positions), numbered at full meters
      for (const g of this.geoms('dist_marker_')) {
        const full = Math.abs(((g.pos[0] - takeoffX) % 1) + 1) % 1 < 0.01 || Math.abs((((g.pos[0] - takeoffX) % 1) + 1) % 1 - 1) < 0.01;
        const blk = geomBox(g, full ? markerYellow : markerWhite);
        lane.add(blk);
        if (full && g.name.endsWith('_right')) {
          const meters = Math.round(g.pos[0] - takeoffX);
          lane.add(this.numberPlate(meters, g, numberTex));
        }
      }
      // sand
      const sand = new SandPit(pit, { texel, meshStep, fineUntil: Math.min(pit.x1, wrX + 1.6), wrX, wrLabel, originX: takeoffX, seed: 7 + i * 13 });
      lane.add(sand.mesh);
      this.disposables.push(sand);
      if (e) {
        lane.add(this.nameGraphic(e, { x0: -2.45, x1: -0.75, y0: -0.62, y1: -0.3 }, 0.003));
        const res = analyzeContacts(e, { x0: pit.x0, x1: pit.x1, y0: pit.y0, y1: pit.y1, z: 0 });
        sand.setStamps(res.stamps);
        res.impacts.forEach((im, k) => bursts.push({ ...im, offset: lane.position.clone(), surface: -0.004, seed: 1000 * (i + 1) + k }));
        // LED distance board past the pit, angled back toward the runway and the camera side
        const board = new LedBoard({ w: 0.62, h: 0.26, cols: 62, rows: 26, intensity: 3.4, housing: hw.dark });
        this.disposables.push(board);
        const stand = boardOnPosts(board, hw, 1.0, 0.24);
        stand.position.set(pit.x1 + 0.55, 0.95, 0);
        stand.rotation.z = -0.96;
        lane.add(stand);
        // wind gauge on the far side of the runway, reading this attempt's recorded wind
        const wind = (e.replay.header.physics as { wind?: number[] }).wind ?? [0, 0, 0];
        const disp = new LedBoard({ w: 0.2, h: 0.075, cols: 40, rows: 15, intensity: 3.0, housing: hw.dark });
        this.disposables.push(disp);
        const w = wind[0] ?? 0;
        disp.set([{ text: `${w >= 0 ? '+' : '−'}${Math.abs(w).toFixed(1)}`, color: Math.abs(w) > 2 ? '#ff3a24' : '#3cff8a' }]);
        const gauge = windGauge(hw, disp);
        gauge.position.set(-1.6, 1.05, 0);
        lane.add(gauge);
        this.fx.push(this.laneFx(e, sand, board, clayGlow, lane));
      }
    });
    if (bursts.length) {
      this.spray = new SandSpray(mergeBursts(bursts), { density, puffBudget: 12 });
      this.dressing.add(this.spray.grains, this.spray.dust);
    }
    // broadcast camera past the pits, looking back down the lanes
    const n = this.lanes.length;
    const cam = tvCamera(hw, this.track(tallyMaterial()));
    cam.position.set(pit.x1 + 1.9, this.laneY(0, n) + 1.9, 0);
    cam.rotation.z = Math.PI + 0.35;
    this.dressing.add(cam);
    this.dressUnknown((g) => KNOWN.test(g.name));
  }

  private laneFx(e: Entrant, sand: SandPit, board: LedBoard, clayGlow: ReturnType<typeof uniform>, lane: import('three/webgpu').Group): LaneFx {
    const team = e.info.team;
    const res = e.replay.header.result;
    const mark = e.replay.header.marks.find((m) => m.kind === 'landing_mark');
    const foul = e.replay.header.marks.find((m) => m.kind === 'foul');
    let flag: MarkFlag | null = null;
    let markT = Infinity;
    if (mark?.pos) {
      const value = mark.value ?? res.raw_score;
      const label = res.valid ? `${value.toFixed(2)}` : 'FOUL';
      flag = new MarkFlag({ team, value: label, name: e.info.displayName, foul: !res.valid });
      // planted in the turf outside the distance markers, level with the mark
      flag.group.position.set(mark.pos[0], sand.rect.y0 - 0.32, 0);
      flag.group.userData.baseZ = 0;
      sand.markX.value = mark.pos[0];
      sand.markY.value = mark.pos[1];
      // one label per entrant: the flag beside the pit and the broadcast tags carry the
      // value and name; the sand keeps only the mark line (and its touch ring briefly)
      sand.markColor.value = new Color(res.valid ? legible(team.primary, 0.5) : '#e0261b');
      markT = markTime(e, mark);
      sand.mesh.parent?.add(flag.group);
      this.disposables.push(flag);
    }
    let foulFlag: MarkFlag | null = null;
    let foulT = Infinity;
    let foulTab: LaneFx['foulTab'] = null;
    const fT = foulTime(e);
    if (!res.valid && fT !== null) {
      foulT = fT;
      if (!mark) {
        foulFlag = new MarkFlag({ team, value: 'FOUL', name: e.info.displayName, foul: true, height: 0.7 });
        foulFlag.group.position.set(-0.1, -0.92, 0);
        lane.add(foulFlag.group);
        this.disposables.push(foulFlag);
      }
      const t = this.foulTab(res.fouls[0]?.code ?? (foul ? 'FOUL' : undefined), { x0: -2.5, x1: -0.55, y0: -1.22, y1: -0.92 }, 0.002);
      lane.add(t.mesh);
      foulTab = t;
    }
    return { entrant: e, sand, flag, markT, foulFlag, foulT, board, clayGlow, foulTab };
  }

  private numberPlate(meters: number, g: OlyrGeom, cache: Map<number, ReturnType<typeof canvasTexture>>): Mesh {
    let tex = cache.get(meters);
    if (!tex) {
      tex = canvasTexture(256, 256, (ctx, w, h) => {
        ctx.fillStyle = '#f2c21b';
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = '#111317';
        ctx.font = font(200, 900);
        ctx.textAlign = 'center';
        ctx.fillText(String(meters), w / 2, h * 0.82);
      });
      cache.set(meters, tex);
      this.disposables.push(tex);
    }
    const mat = this.track(powderCoatMaterial('#ffffff', 0.5));
    mat.colorNode = null;
    mat.map = tex;
    // angled plate facing the camera side (-y), standing just outside the marker block
    const plate = new Mesh(new BoxGeometry(0.075, 0.01, 0.075), mat);
    plate.position.set(g.pos[0], g.pos[1] - 0.075, 0.042);
    plate.rotation.x = -0.35;
    plate.castShadow = true;
    plate.receiveShadow = true;
    plate.name = `dist_plate_${meters}`;
    return plate;
  }

  override update(T: number, _dt: number): void {
    for (const f of this.fx) {
      f.sand.update(T);
      if (f.flag) {
        const k = (T - f.markT - 0.25) / 0.45;
        f.flag.set(Math.max(0, Math.min(1, k)), T);
        f.flag.group.position.z += f.flag.group.userData.baseZ ?? 0;
        f.sand.markReveal.value = T >= f.markT ? easeOut((T - f.markT) / 0.55) : 0;
        f.sand.markAge.value = Math.max(0, T - f.markT);
      }
      // foul graphics finish at the foul time: the broadcast clock may end right there
      const fk = Math.max(0, Math.min(1, (T - (f.foulT - 0.4)) / 0.4));
      if (f.foulFlag) f.foulFlag.set(fk, T);
      if (f.foulTab) f.foulTab.reveal.value = fk;
      const since = T - (f.foulT - 0.4);
      f.clayGlow.value = since < 0 ? 0 : 0.55 + 0.45 * Math.cos(Math.min(since, 0.6) * Math.PI * 2 / 0.3);
      const res = f.entrant.replay.header.result;
      const lane = `LANE ${f.entrant.info.lane + 1}`;
      if (T >= f.foulT - 0.4) f.board.set([{ text: lane, color: '#8a93a0' }, { text: 'FOUL', color: '#ff2a1e' }]);
      else if (T >= f.markT) f.board.set([{ text: lane, color: '#8a93a0' }, res.valid ? { text: (res.raw_score ?? 0).toFixed(2), color: '#fff3d6' } : { text: 'X', color: '#ff2a1e' }]);
      else f.board.set([{ text: lane, color: '#8a93a0' }, { text: '-.--', color: '#5a4a2a' }]);
    }
    this.spray?.update(T, this.ctx?.camera);
    super.update(T, _dt);
  }

  override dispose(): void {
    this.spray?.dispose();
    this.spray = null;
    this.fx = [];
    super.dispose();
  }
}

export default function createLongJump(id: string): EventScene {
  return new LongJumpScene(id);
}

