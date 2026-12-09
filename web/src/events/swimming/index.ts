// Swimming EventScene: a 25 m, 8-lane competition pool built to the replay's physics
// (water surface at physics.water_z, floor z = 0, start wall face at start_wall_x, touch
// pads at the finish_touch_pad face) with the shared water module (reflection/refraction,
// GPU ripples driven by the robots' FK, caustics, splashes, bubbles, underwater look),
// lane ropes, numbered blocks, touch pads, backstroke flags and the aquatics hall.
// Entrants swim in the centre lanes; each replay's lane (y = 0) is offset to its pool lane.
import {
  Box3,
  Color,
  type Material,
  Matrix4,
  type Mesh,
  type MeshPhysicalNodeMaterial,
  type MeshStandardMaterial,
  MathUtils,
  type Object3D,
  type PerspectiveCamera,
  Vector3,
} from 'three/webgpu';
import type { EventScene, FieldBounds, KeyMoment, ShotPlan, StageContext, StarterAnchor } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { postState, setMotionBlur } from '../../postfx';
import type { PostLook } from '../../postfx/pipeline';
import { stageRuntime } from '../../stage/plugin';
import type { Stage } from '../../stage/renderer';
import { type DirectedShot, Water, type WaterHost, type WaterLook } from '../../water';
import { GenericEventScene } from '../generic';
import { SWIM_RIGS, SwimCameras } from './cameras';
import { type Caps, buildCaps } from './caps';
import { type HallEnvironment, buildHallEnvironment } from './environment';
import { hallFogNode } from './fog';
import { deckMaterial } from './materials';
import { type Furniture, buildFurniture, placeTouches } from './furniture';
import { type PoolLayout, POOL_LANES, entrantSlot, poolLayout, ropeYs, slotLabel, slotY } from './layout';
import { type PoolShell, buildPoolShell } from './pool';
import { type LaneRopes, buildLaneRopes } from './ropes';
import { type DiveTower, buildDiveTower } from './tower';
import { type Venue, buildVenue, venueBounds } from './venue';

interface SavedLighting {
  sunColor?: Color;
  sunIntensity?: number;
  hemiSky?: Color;
  hemiGround?: Color;
  hemiIntensity?: number;
  background: StageContext['scene']['background'];
  fog: StageContext['scene']['fog'];
  fogNode: StageContext['scene']['fogNode'];
  environment: StageContext['scene']['environment'];
  environmentIntensity: number;
}

/** Key light (shadows) from straight above the pool, between the light-rig rows. */
const KEY_DIR = new Vector3(0.12, -0.22, 1).normalize();
/** light colour multiplier while the camera is under water (red absorbed first) */
const UNDER_TINT = new Color(0.42, 0.78, 0.92);
/**
 * Competition pool under broadcast lights: deeper azure than the module's default (green is
 * absorbed a little faster), so the lanes read blue rather than cyan.
 */
const POOL_NIGHT_LOOK: Partial<WaterLook> = { absorption: [0.78, 0.4, 0.13], scatter: [0.002, 0.03, 0.1] };
/** fill (hemisphere) and key intensity inside the stage's aquatics hall at a night final */
const HALL_FILL = 0.07;
/** light bounced up from the white pool floor onto the swimmers, seen from under water */
const POOL_BOUNCE = new Color(0.3, 0.62, 0.72);
const POOL_BOUNCE_INTENSITY = 1.1;
const HALL_KEY = 0.45;
/** image-based light in the stage hall: low, so the stands fall back and the rig shapes the pool */
const HALL_ENV = 0.24;
/**
 * Night-final grade inside the stage hall: the broadcast 'night' LUT (contrast, cool
 * shadows, warm highlights), a touch less exposure and a heavier vignette, so the hall is an
 * inky volume around the lit pool.
 */
const SWIM_LOOK: Partial<PostLook> = { grade: 'night', exposure: 0.86, vignette: 0.55, bloomThreshold: 1.2, bloomStrength: 0.42 };
/** the stage's hall haze: thinner, darker air (the beams and lamp halos carry the atmosphere) */
const SWIM_HAZE = { density: 0.0018, glow: 0.07, color: new Color(0.003, 0.005, 0.009) };
/**
 * Motion-blur strength for the pool: sports cameras shoot with a short shutter, and the
 * water's fine detail (foam cells, lamp glints) smears into soft blobs under a long one.
 */
const SWIM_SHUTTER = 0.45;
/** closest a camera may come to the stage hall's walls (m) */
const HALL_CAM_MARGIN = 1.2;

export class SwimmingScene extends GenericEventScene implements WaterHost {
  override maxLanes = POOL_LANES;
  override environment: EventScene['environment'] = 'aquatics';
  water: Water | null = null;
  readonly ownRigs: readonly string[] = SWIM_RIGS;
  layout: PoolLayout = poolLayout();
  cameras: SwimCameras | null = null;
  private shell: PoolShell | null = null;
  private ropes: LaneRopes | null = null;
  private furniture: Furniture | null = null;
  private venue: Venue | null = null;
  private caps: Caps | null = null;
  private ctx: StageContext | null = null;
  private saved: SavedLighting | null = null;
  private hallEnv: HallEnvironment | null = null;
  private ownHall = true;
  private spotBase: Color[] = [];
  private finishT = Number.POSITIVE_INFINITY;
  private readonly tmpV = new Vector3();
  private readonly tmpDir = new Vector3();
  /** interior of the stage's aquatics hall (walls), when it provides one */
  private hallBox: Box3 | null = null;
  /** the stage hall's deck while it wears the pool's wet tile, with its own material */
  private deckSwap: { mesh: Mesh; material: Material } | null = null;
  private deckMat: MeshPhysicalNodeMaterial | null = null;
  private savedMotionBlur: number | null = null;
  private savedLook: Partial<PostLook> | null = null;
  private savedHaze: { density: number; glow: number; color: Color } | null = null;
  private savedEnvIntensity: number | null = null;
  /** the stage's plain platform tower, hidden while ours stands in its place */
  private stageTower: Object3D | null = null;
  /** the stage hall's own volumetric beam cones: our rig draws its own shafts */
  private stageBeams: Object3D[] = [];
  private tower: DiveTower | null = null;
  /** fill light before the camera went under water */
  private bounceSaved: { ground: Color; intensity: number } | null = null;

  constructor(id = 'swimming') {
    super(id);
    this.laneSpacing = this.layout.laneWidth;
  }

  override laneTransform(index: number, count: number): Matrix4 {
    const y = slotY(entrantSlot(index, Math.min(count, POOL_LANES)), this.layout.laneWidth);
    return new Matrix4().makeTranslation(0, y, 0);
  }

  /** Lane number of entrant `index`: the one on its bib and in the broadcast graphics. */
  laneNumber(index: number): number {
    const e = this.entrants[index];
    return (e ? e.info.lane : index) + 1;
  }

  override async build(ctx: StageContext, entrants: Entrant[]): Promise<void> {
    this.entrants = entrants;
    this.ctx = ctx;
    const header = entrants[0]?.replay.header;
    this.layout = poolLayout(header);
    this.laneSpacing = this.layout.laneWidth;
    entrants.forEach((e, i) => e.setLaneTransform(this.laneTransform(i, entrants.length)));
    const L = this.layout;

    this.applyLighting(ctx);

    const rect = { minX: L.startX, maxX: L.padX, minY: -L.halfWidth, maxY: L.halfWidth };
    this.water = new Water(ctx, {
      level: L.waterZ,
      floorZ: L.floorZ,
      rect,
      tier: ctx.tier,
      dampLinesY: ropeYs(L.laneWidth),
      windowEnv: this.hallEnv?.texture ?? null,
      look: POOL_NIGHT_LOOK,
    });
    this.water.bind(entrants);
    // metal robot parts need some environment light to read under water
    this.water.underwater.envScale = 0.8;
    this.water.attachFog();
    this.water.surface.skyColor.value.setRGB(0.01, 0.014, 0.024);
    this.water.surface.scatterGain.value = 1.0;

    const V = venueBounds(L);
    this.shell = buildPoolShell(L, { x0: V.x0, x1: V.x1, y: V.deckY });
    this.ropes = buildLaneRopes(L, this.water);
    const touches = placeTouches(
      entrants.map((e, i) => {
        const m = e.replay.header.marks.find((k) => k.kind === 'finish');
        return { slot: entrantSlot(i, Math.min(entrants.length, POOL_LANES)), t: m ? m.t - e.anchor : Number.POSITIVE_INFINITY };
      }),
    );
    this.furniture = buildFurniture(L, Array.from({ length: POOL_LANES }, (_, s) => slotLabel(s, entrants.length)), touches);
    this.caps = buildCaps(entrants);
    this.venue = buildVenue(L, entrants, (i) => this.laneNumber(i), ctx.tier);
    this.dressing.add(this.shell.group, this.ropes.group, this.furniture.group, this.venue.group, this.water.group);
    // until we know whether the stage brings its own hall (adoptEnvironment), only the deck
    // dressing and the light rig stand: the stage captures its environment map before that,
    // and must not capture it from inside our smaller hall
    for (const c of this.venue.group.children) c.visible = c === this.venue.deck.group || c === this.venue.rig.group;
    if (this.hallEnv) {
      // the basin sits under water: it sees the hall only faintly, through the surface
      const tiles = this.shell.group.getObjectByName('swim:basin') as Mesh | undefined;
      const mat = tiles?.material as MeshStandardMaterial | undefined;
      if (mat) {
        mat.envMap = this.hallEnv.texture;
        mat.envMapIntensity = 0.12;
      }
    }
    ctx.scene.add(this.dressing);
    this.cameras = new SwimCameras(L, entrants);
    this.spotBase = this.venue.rig.spots.map((sp) => sp.color.clone());
    this.finishT = Math.min(
      ...entrants.map((e) => {
        const m = e.replay.header.marks.find((k) => k.kind === 'finish');
        return m ? m.t - e.anchor : Number.POSITIVE_INFINITY;
      }),
      Number.POSITIVE_INFINITY,
    );
  }

  /**
   * Night-final natatorium light: the venue's light rig (spot banks) does the lighting; a
   * dim near-vertical key keeps contact shadows, the fill is almost off so the stands fall
   * into darkness, and a height haze settles over the hall.
   */
  private applyLighting(ctx: StageContext): void {
    const stage = ctx as Partial<Stage> & StageContext;
    const scene = ctx.scene;
    this.saved = {
      sunColor: stage.sun?.color.clone(),
      sunIntensity: stage.sun?.intensity,
      hemiSky: stage.hemi?.color.clone(),
      hemiGround: stage.hemi?.groundColor.clone(),
      hemiIntensity: stage.hemi?.intensity,
      background: scene.background,
      fog: scene.fog,
      fogNode: scene.fogNode,
      environment: scene.environment,
      environmentIntensity: scene.environmentIntensity,
    };
    if (stage.sun) {
      stage.sun.color.setRGB(0.92, 0.95, 1.0);
      stage.sun.intensity = 0.55;
    }
    if (stage.hemi) {
      stage.hemi.color.setRGB(0.35, 0.45, 0.65);
      stage.hemi.groundColor.setRGB(0.02, 0.05, 0.07);
      stage.hemi.intensity = 0.1;
    }
    scene.background = new Color(0.004, 0.006, 0.011);
    // hall haze, unless the stage already provides an atmosphere
    if (!scene.fogNode) {
      scene.fogNode = hallFogNode({ density: 0.0045, baseZ: this.layout.deckZ, falloff: 8, color: [0.022, 0.03, 0.045] }).node;
      scene.fog = null;
    }
    // reflections for the wet deck, blocks and robots unless the stage lights the hall itself
    if (!scene.environment) {
      try {
        this.hallEnv = buildHallEnvironment(ctx.renderer, this.layout);
        scene.environment = this.hallEnv.texture;
        scene.environmentIntensity = 0.32;
      } catch {
        this.hallEnv = null;
      }
    }
  }

  /** Hides the built-in hall when the stage provides its own aquatics shell. */
  adoptEnvironment(scene: StageContext['scene']): void {
    let hall: Object3D | null = null;
    scene.traverse((o) => {
      if (!hall && (o.userData.environmentShell === 'aquatics' || o.name === 'venue:aquatics')) hall = o;
    });
    const found = hall !== null;
    this.ownHall = !found;
    if (this.venue) {
      // the stage hall replaces stands, roof, walls and crowd; the pool's broadcast light rig
      // (banks, downlights, shafts) and the deck dressing stay
      const keep = new Set<Object3D>([this.venue.deck.group, this.venue.rig.group, ...this.venue.ends.map((e) => e.obj)]);
      for (const c of this.venue.group.children) c.visible = !found || keep.has(c);
    }
    if (hall) this.dressStageHall(hall);
    if (this.savedMotionBlur === null) {
      this.savedMotionBlur = postState.motionBlur;
      setMotionBlur(Math.min(postState.motionBlur, SWIM_SHUTTER));
    }
    // liveries are final once every plugin has seen the scene (livery=demo swaps teams)
    this.caps?.refresh();
  }

  /**
   * Night-final look inside the stage's aquatics hall: its deck becomes the pool's wet tile
   * (one continuous wet floor that mirrors the lamps), the fill light drops so the stands
   * fall back into the dark, and the water's foam and spray follow the key light level.
   */
  private dressStageHall(hall: Object3D): void {
    hall.updateWorldMatrix(true, true);
    this.hallBox = new Box3().setFromObject(hall);
    const deck = hall.getObjectByName('deck') as Mesh | undefined;
    if (deck && !this.deckSwap) {
      this.deckSwap = { mesh: deck, material: deck.material as Material };
      this.deckMat ??= deckMaterial(this.layout);
      deck.material = this.deckMat;
    }
    this.dressEndWalls(this.hallBox);
    // the diving pool's platform tower: a detailed lit tower in the stage's footprint
    const st = hall.getObjectByName('dive-tower');
    if (st && !this.tower) {
      const b = new Box3().setFromObject(st);
      if (!b.isEmpty()) {
        st.visible = false;
        this.stageTower = st;
        this.tower = buildDiveTower({ backX: b.max.x, tipX: b.min.x, y: (b.min.y + b.max.y) / 2, z: b.min.z });
        this.dressing.add(this.tower.group);
      }
    }
    // one set of light shafts: the rig's banks carry them, the hall's generic cones would double the haze
    hall.traverse((o) => {
      if (o.name === 'beams' && o.visible && !this.stageBeams.includes(o)) {
        o.visible = false;
        this.stageBeams.push(o);
      }
    });
    const stage = this.ctx as (Partial<Stage> & StageContext) | null;
    if (stage?.hemi) stage.hemi.intensity = Math.min(stage.hemi.intensity, HALL_FILL);
    if (stage?.sun) stage.sun.intensity = Math.min(stage.sun.intensity, HALL_KEY);
    if (this.ctx && this.savedEnvIntensity === null) {
      this.savedEnvIntensity = this.ctx.scene.environmentIntensity;
      this.ctx.scene.environmentIntensity = Math.min(this.ctx.scene.environmentIntensity, HALL_ENV);
    }
    this.applyNightGrade();
    const key = stage?.sun ? stage.sun.intensity : 1;
    if (this.water) {
      this.water.surface.foamGain.value = 0.45 + 0.35 * key;
      this.water.surface.glintGain.value = 0.25;
      this.water.particles.setLight(0.55 + 0.3 * key);
    }
  }

  /** The stage's post look and hall haze for the night final (restored on dispose). */
  private applyNightGrade(): void {
    const rt = stageRuntime();
    if (!rt) return;
    if (!this.savedLook) {
      const L = rt.post.look;
      this.savedLook = Object.fromEntries(Object.keys(SWIM_LOOK).map((k) => [k, L[k as keyof PostLook]])) as Partial<PostLook>;
      const a = rt.atmosphere;
      this.savedHaze = { density: a.density.value as number, glow: a.glow.value as number, color: (a.color.value as Color).clone() };
    }
    rt.post.setLook(SWIM_LOOK);
    rt.atmosphere.set(SWIM_HAZE);
  }

  private restoreGrade(): void {
    const rt = stageRuntime();
    if (rt && this.savedLook) rt.post.setLook(this.savedLook);
    if (rt && this.savedHaze) rt.atmosphere.set(this.savedHaze);
    this.savedLook = null;
    this.savedHaze = null;
  }

  /**
   * Moves the pool's end-wall dressing onto the stage hall's end walls: acoustic panelling
   * with lit strips up to below the stage's own video board, the LED ribbon at deck height,
   * and the results video wall on the far wall only (the stage's board hangs on the start wall).
   */
  private dressEndWalls(b: Box3): void {
    if (!this.venue || b.isEmpty()) return;
    const L = this.layout;
    const D = L.deckZ;
    const V = venueBounds(L);
    const panelTop = 8.6;
    for (const e of this.venue.ends) {
      const o = e.obj;
      const wallX = e.side < 0 ? b.min.x : b.max.x;
      const inward = -e.side;
      if (e.kind === 'wall') {
        const geo = o.geometry;
        geo.computeBoundingBox();
        const gb = geo.boundingBox!;
        o.scale.set(1, (b.max.y - b.min.y) / (gb.max.y - gb.min.y), panelTop / (gb.max.z - gb.min.z));
        o.position.set(wallX + inward * 0.22, (b.min.y + b.max.y) / 2, D + panelTop / 2);
      } else if (e.kind === 'ribbon') {
        o.position.x = wallX + inward * 0.45;
      } else {
        o.visible = e.side > 0;
        const dx = o.position.x - (e.side < 0 ? V.x0 : V.x1);
        o.position.x = wallX + inward * 0.45 + dx;
        o.position.z = D + 5.0;
      }
    }
  }

  /** After the director and the scene rigs placed the camera (water plugin). */
  lateUpdate(T: number, _dt: number, camera: PerspectiveCamera): void {
    this.keepInsideHall(camera);
    const stage = this.ctx as (Partial<Stage> & StageContext) | null;
    const under = this.water ? camera.position.z < this.water.level - 0.005 : false;
    // the lit cap band carries the team colour through the blue water
    if (this.caps) this.caps.glow.value = under ? 1.8 : 1;
    this.setPoolBounce(stage, under);
    if (this.venue) {
      this.venue.rig.under.value = under ? 1 : 0;
      this.venue.rig.spots.forEach((sp, i) => {
        sp.color.copy(this.spotBase[i]);
        if (under) sp.color.multiply(UNDER_TINT);
      });
    }
    if (this.venue && this.ownHall) {
      if (stage?.sun) {
        stage.sun.position.copy(stage.sun.target.position).addScaledVector(KEY_DIR, 40);
        stage.sun.updateMatrixWorld();
      }
    }
    if (this.venue && this.cameras) {
      const i = this.cameras.featuredIndex;
      const e = this.entrants[i];
      if (e) this.venue.deck.setDollyX(e.rootPosAt(T, this.tmpV).x - 0.4);
    }
  }

  /**
   * Under water the swimmers are seen from below, where the hall lights never reach: the
   * white pool floor bounces the light back up at them. The fill light's ground colour
   * stands in for that bounce while the camera is under the surface.
   */
  private setPoolBounce(stage: (Partial<Stage> & StageContext) | null, under: boolean): void {
    const hemi = stage?.hemi;
    if (!hemi) return;
    if (under && !this.bounceSaved) {
      this.bounceSaved = { ground: hemi.groundColor.clone(), intensity: hemi.intensity };
      hemi.groundColor.copy(POOL_BOUNCE);
      hemi.intensity = Math.max(hemi.intensity, POOL_BOUNCE_INTENSITY);
    } else if (!under && this.bounceSaved) {
      hemi.groundColor.copy(this.bounceSaved.ground);
      hemi.intensity = this.bounceSaved.intensity;
      this.bounceSaved = null;
    }
  }

  override update(T: number, dt: number): void {
    this.water?.update(T, dt);
    if (this.ropes) this.ropes.time.value = T;
    if (this.furniture) this.furniture.time.value = T;
    if (this.venue) {
      const v = this.venue;
      v.time.value = T;
      v.rig.time.value = T;
      v.crowd.time.value = T;
      v.deck.time.value = T;
      // the hall builds toward the touch, roars, then settles
      const f = this.finishT;
      const build = Number.isFinite(f) ? MathUtils.smoothstep(T, f - 4, f + 0.3) * (1 - 0.5 * MathUtils.smoothstep(T, f + 6, f + 12)) : 0;
      v.crowd.excitement.value = 0.15 + 0.85 * build;
    }
  }

  directedShot(shot: DirectedShot | null): void {
    this.cameras?.setShot(shot);
  }

  cameraRig(rig: string, T: number, _dt: number, camera: PerspectiveCamera): boolean {
    return this.cameras?.update(rig, T, camera) ?? false;
  }

  override shots(): ShotPlan {
    const keyMoments: KeyMoment[] = [{ T: 0, kind: 'start' }];
    this.entrants.forEach((e, i) => {
      for (const m of e.replay.header.marks) {
        if (m.kind === 'gun') continue;
        keyMoments.push({ T: m.t - e.anchor, kind: m.kind, entrant: i, pos: m.pos });
      }
    });
    keyMoments.sort((a, b) => a.T - b.T);
    return { keyMoments, preferred: ['low_start', 'rail', 'underwater', 'wide', 'photo_finish'], trackLength: [this.layout.startX, this.layout.padX] };
  }

  starterAnchor(): StarterAnchor {
    const L = this.layout;
    // the hall's 8-lane deck: the replay's static geoms model a narrower pool
    return { pos: [L.startX - 2.2, -(L.halfWidth + 1.6), L.deckZ], yaw: Math.PI / 4, signal: 'horn', venueGround: true };
  }

  fieldBounds(): FieldBounds {
    const L = this.layout;
    return { min: [L.startX - 1.6, -L.halfWidth - 0.8, L.floorZ], max: [L.endX + 0.6, L.halfWidth + 0.8, L.flagWireZ + 0.2] };
  }

  /**
   * The high wide rigs sit ~19 m behind the pack, so early in the race they would be behind
   * the hall's start wall: such a camera dollies forward along its view until it is inside.
   */
  private keepInsideHall(camera: PerspectiveCamera): void {
    const b = this.hallBox;
    if (!b) return;
    const p = camera.position;
    const m = HALL_CAM_MARGIN;
    const lo = [b.min.x + m, b.min.y + m];
    const hi = [b.max.x - m, b.max.y - m];
    const xy = [p.x, p.y];
    if (xy[0] >= lo[0] && xy[0] <= hi[0] && xy[1] >= lo[1] && xy[1] <= hi[1]) return;
    camera.updateMatrixWorld();
    const d = camera.getWorldDirection(this.tmpDir);
    const dd = [d.x, d.y];
    let s = 0;
    for (let k = 0; k < 2; k++) {
      if (xy[k] < lo[k] && dd[k] > 0.15) s = Math.max(s, (lo[k] - xy[k]) / dd[k]);
      else if (xy[k] > hi[k] && dd[k] < -0.15) s = Math.max(s, (hi[k] - xy[k]) / dd[k]);
    }
    p.addScaledVector(d, s);
    p.x = MathUtils.clamp(p.x, lo[0], hi[0]);
    p.y = MathUtils.clamp(p.y, lo[1], hi[1]);
    camera.updateMatrixWorld();
  }

  override dispose(): void {
    const scene = this.ctx?.scene;
    this.setPoolBounce(this.ctx as (Partial<Stage> & StageContext) | null, false);
    this.hallBox = null;
    this.restoreGrade();
    if (scene && this.savedEnvIntensity !== null) scene.environmentIntensity = this.savedEnvIntensity;
    this.savedEnvIntensity = null;
    this.tower?.dispose();
    this.tower = null;
    if (this.stageTower) this.stageTower.visible = true;
    this.stageTower = null;
    for (const b of this.stageBeams) b.visible = true;
    this.stageBeams = [];
    if (this.savedMotionBlur !== null) {
      setMotionBlur(this.savedMotionBlur);
      this.savedMotionBlur = null;
    }
    this.water?.dispose();
    this.water = null;
    this.shell?.dispose();
    this.ropes?.dispose();
    this.furniture?.dispose();
    this.venue?.dispose();
    this.caps?.dispose();
    this.caps = null;
    this.shell = this.ropes = this.furniture = this.venue = null;
    if (this.deckSwap) {
      this.deckSwap.mesh.material = this.deckSwap.material;
      this.deckSwap = null;
    }
    this.deckMat?.dispose();
    this.deckMat = null;
    if (scene && this.saved) {
      const stage = this.ctx as Partial<Stage> | null;
      const s = this.saved;
      if (stage?.sun && s.sunColor && s.sunIntensity !== undefined) {
        stage.sun.color.copy(s.sunColor);
        stage.sun.intensity = s.sunIntensity;
      }
      if (stage?.hemi && s.hemiSky && s.hemiGround && s.hemiIntensity !== undefined) {
        stage.hemi.color.copy(s.hemiSky);
        stage.hemi.groundColor.copy(s.hemiGround);
        stage.hemi.intensity = s.hemiIntensity;
      }
      scene.background = s.background;
      scene.fog = s.fog;
      scene.fogNode = s.fogNode;
      if (this.hallEnv && scene.environment === this.hallEnv.texture) {
        scene.environment = s.environment;
        scene.environmentIntensity = s.environmentIntensity;
      }
    }
    this.hallEnv?.dispose();
    this.hallEnv = null;
    this.saved = null;
    this.cameras = null;
    this.ctx = null;
    super.dispose();
  }
}

export default function createSwimmingScene(id: string): EventScene {
  return new SwimmingScene(id);
}

