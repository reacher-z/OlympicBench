// Track Cycling time trial: an indoor velodrome around the exact G1 course. Up to six
// entrants ride side by side in copies of the recorded 3 m lane on the flat home straight;
// the turns, back straight, stands, roof and lighting are venue styling around it. Bikes
// are the detailed equipment/bike.ts model driven by the replay FK.
//
// Under the stage runtime (src/stage) the scene hands the stage its own venue description
// (lights, haze, glow, post look) instead of letting it wrap a second velodrome around the
// course; without a runtime it lights itself and installs a minimal post chain.
import { Color, DirectionalLight, Fog, Group, Matrix4, type Object3D, type PerspectiveCamera, SpotLight, type Texture, Vector3 } from 'three/webgpu';
import type { FieldBounds, KeyMoment, OlyrBody, OlyrHeader, ShotPlan, StageContext, StarterAnchor } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { BikeDrive, BikeKit } from '../../equipment/bike';
import { setDof, setFocus, setLetterbox } from '../../postfx';
import { MAX_GLOW } from '../../stage/kit/atmosphere';
import { stageRuntime } from '../../stage/plugin';
import type { Stage } from '../../stage/renderer';
import type { CameraPreset, Venue as StageVenue } from '../../stage/venue/types';
import { GenericEventScene } from '../generic';
import { cyclingRigId, placeCyclingCamera, type RigContext, rigCinema, rigFocus, smoothPack } from './cameras';
import { Fixtures } from './fixtures';
import { SpeedLines } from './fx';
import { type Course, LANE_SLOTS, type Oval, courseFromHeader, laneSlot, ovalForCourse, slotY } from './layout';
import { AfterMotion } from './motion';
import { provideVelodrome } from './stagevenue';
import { DnfTag } from './tags';
import { buildTrack } from './track';
import { type LightRig, Venue, lightRig } from './venue';
import { Infield } from './infield';
import { distinctLiveries } from './livery';

/** Default course when no replay is loaded (matches the recorded cycling course). */
const DEFAULT_PITCH = 3.0;
const COTE = 1.0;

interface Saved {
  fog: Fog | null;
  background: unknown;
  environment: Texture | null;
  environmentIntensity: number;
  sun: { intensity: number; castShadow: boolean; color: Color };
  hemi: { intensity: number; color: Color; ground: Color };
}

export class CyclingScene extends GenericEventScene {
  readonly kit = new BikeKit();
  course: Course | null = null;
  oval: Oval | null = null;
  private stage: Stage | null = null;
  private track: ReturnType<typeof buildTrack> | null = null;
  private venue: Venue | null = null;
  private infield: Infield | null = null;
  private rig: LightRig | null = null;
  private fixtures: Fixtures | null = null;
  private drives: BikeDrive[] = [];
  private lines: SpeedLines | null = null;
  private key: DirectionalLight | null = null;
  private rim: DirectionalLight | null = null;
  /** 6500 K back-light spots on the stand-side catwalk (high / ultra; shadowed on ultra) */
  private spots: SpotLight[] = [];
  /** 3200 K key spot from the infield catwalk following the leading group (the riders, not the boards) */
  private keySpot: SpotLight | null = null;
  private readonly vKey = new Vector3();
  private saved: Saved | null = null;
  private rigCtx: RigContext | null = null;
  private laneYs: number[] = [];
  /** motion past each entrant's recording (coast, fall, hold) */
  private after: AfterMotion[] = [];
  /** lane matrix currently applied to each entrant, and its inverse */
  private applied: Matrix4[] = [];
  private appliedInv: Matrix4[] = [];
  private tags: (DnfTag | null)[] = [];
  private readonly mTmp = new Matrix4();
  private readonly mTmp2 = new Matrix4();
  private readonly vTmp = new Vector3();
  /** post requests this scene made (letterbox / depth of field), released on rig change */
  private readonly cine = { rig: '', letterbox: false, dof: '' };
  private readonly focusPoint = new Vector3();
  private rigSeen = false;
  private managed = false;

  constructor(id: string) {
    super(id);
    this.maxLanes = LANE_SLOTS;
    this.environment = 'velodrome';
    this.laneSpacing = DEFAULT_PITCH;
  }

  /** Lanes are copies of the recorded 3 m course lane, centred on a fixed six-lane track. */
  override laneTransform(index: number, count: number): Matrix4 {
    const y = slotY(laneSlot(index, count), this.laneSpacing);
    return new Matrix4().makeTranslation(0, y, 0);
  }

  equipmentFactory(body: OlyrBody): Object3D | null {
    return this.kit.part(body);
  }

  override async build(ctx: StageContext, entrants: Entrant[]): Promise<void> {
    this.entrants = entrants;
    const stage = ctx as Stage;
    this.stage = stage;
    // the stage runtime lights the venue from the description this scene hands it
    this.managed = stageRuntime() !== null;
    const header = entrants[0]?.replay.header;
    const course = header ? courseFromHeader(header) : defaultCourse();
    this.course = course;
    if (Math.abs(course.pitch - this.laneSpacing) > 1e-6) {
      // a course with another lane width: re-space the lanes to its painted width
      this.laneSpacing = course.pitch;
      entrants.forEach((e, i) => e.setLaneTransform(this.laneTransform(i, entrants.length)));
    }
    const oval = ovalForCourse(course);
    this.oval = oval;
    this.laneYs = entrants.map((_, i) => slotY(laneSlot(i, entrants.length), course.pitch));
    const tier = ctx.tier;

    // track surface (exact course lines in every lane), venue, fixtures
    const rig = lightRig(oval);
    this.rig = rig;
    const pools = rig.beams.map((i) => rig.aims[i]);
    this.track = buildTrack(oval, course, { tier, x0: oval.p.x0, straight: oval.straight, cote: COTE, pools });
    this.dressing.add(this.track.group);
    const venue = new Venue(oval, { rig, tier, teamColors: [...new Set(entrants.map((e) => e.info.team.primary))] });
    venue.build();
    this.venue = venue;
    this.dressing.add(venue.group);
    const teams = [...new Map(entrants.map((e) => [e.info.team.name, { name: e.info.team.name, primary: e.info.team.primary }])).values()];
    const infield = new Infield(oval, { tier, teams, startX: course.startX, finishX: course.finishX, inset: COTE + 3.2 });
    infield.build();
    this.infield = infield;
    this.dressing.add(infield.group);
    const fixtures = new Fixtures(course, oval);
    fixtures.build(
      entrants.map((e, i) => {
        const start = bikeStart(e.replay.header, e.replay.frames);
        return { x: start[0], y: this.laneYs[i] + start[1], number: i + 1, color: e.info.team.primary };
      }),
      entrants.flatMap((e) => e.replay.header.marks.filter((m) => m.kind === 'finish').map((m) => m.t - e.anchor)),
    );
    this.fixtures = fixtures;
    this.dressing.add(fixtures.group);

    // bikes: team livery + drivetrain animation
    const liveries = distinctLiveries(entrants.map((e) => e.info.team));
    this.drives = entrants.map((e, i) => {
      this.kit.applyLivery(e.root, liveries[i]);
      return new BikeDrive(e, this.kit);
    });
    this.lines = new SpeedLines(this.drives.map((d) => ({ entrant: d.entrant, speed: () => d.speed, color: d.entrant.info.team.primary })));
    this.dressing.add(this.lines.mesh);

    // what each rider does once its recording ends
    this.after = entrants.map((e, i) => new AfterMotion(e, this.laneYs[i], oval));
    this.applied = entrants.map((e) => e.root.matrix.clone());
    // overlays laid in the lane (the record pacer) stay on the boards when a rider crashes or
    // rolls on past the line
    entrants.forEach((e, i) => (e.root.userData.laneFrame = this.applied[i].clone()));
    this.appliedInv = this.applied.map((m) => m.clone().invert());
    this.tags = this.after.map((a) => {
      if (!a.dnf) return null;
      const tag = new DnfTag(a.dnf);
      this.dressing.add(tag.sprite);
      return tag;
    });
    this.rigCtx = {
      entrants,
      course,
      oval,
      laneY: this.laneYs,
      posAt: (i, T, out) => this.riderPosAt(i, T, out),
      // racing, or rolling on past the finish (not down, not stopped)
      moving: (i, T) => {
        const a = this.after[i];
        return !a || T < a.tEnd || a.kind === 'coast';
      },
      finishT: entrants.map((e) => {
        const m = e.replay.header.marks.find((k) => k.kind === 'finish');
        return m ? m.t - e.anchor : null;
      }),
    };

    this.addRim();
    if (tier === 'high' || tier === 'ultra') this.addBackSpots(oval, course, tier);
    this.addKeySpot(tier);
    if (!this.managed) this.light(stage, venue);
    // the floor takes the overhead key and the sky fill only (see TrackBuild.setLights)
    this.track.setLights(this.key ? [stage.sun, stage.hemi, this.key] : [stage.sun, stage.hemi]);
    ctx.scene.add(this.dressing);
    provideVelodrome(() => this.stageVenue());
  }

  /** Cool rim from the LED ring on the outer side, against the warm overhead key. */
  private addRim(): void {
    const rim = new DirectionalLight(0xa9c6ff, 1.5);
    rim.name = 'velodrome:rim';
    rim.castShadow = false;
    rim.position.set(-0.32, -0.88, 0.36).multiplyScalar(50);
    rim.target.position.set(0, 0, 0);
    this.rim = rim;
    this.dressing.add(rim, rim.target);
  }

  /**
   * Two cool spots high on the stand-side catwalk, grazing along the home straight
   * from behind the riders as the infield cameras see them: they rim helmets, shoulders and
   * wheel rims against the dark stands. The boards do not take them (no second pool).
   */
  private addBackSpots(oval: Oval, course: Course, tier: string): void {
    const yC = oval.p.yIn - oval.p.width - 9;
    const yMid = this.laneYs.length ? (Math.max(...this.laneYs) + Math.min(...this.laneYs)) / 2 : 0;
    const len = course.finishX - course.startX;
    for (const f of [0.2, 0.68]) {
      const x = course.startX + f * len;
      const sp = new SpotLight(0xe6eeff, 3900, 0, Math.PI / 7.5, 0.6, 2);
      sp.name = 'velodrome:backspot';
      sp.position.set(x - 6, yC, 18);
      sp.target.position.set(x + 9, yMid + 3, 0.9);
      // shadowed on ultra only: a rim light barely needs them, and each map re-renders the riders
      sp.castShadow = tier === 'ultra';
      const size = 2048;
      sp.shadow.mapSize.set(size, size);
      sp.shadow.bias = -0.0004;
      sp.shadow.normalBias = 0.03;
      sp.shadow.camera.near = 8;
      sp.shadow.camera.far = 60;
      this.spots.push(sp);
      this.dressing.add(sp, sp.target);
    }
  }

  /**
   * The riders' key: a warm (3200 K) follow spot on the infield catwalk, ahead of and above the
   * leading group, so the faces the infield cameras see are the brightest thing in frame. The
   * boards do not take it (TrackBuild.setLights), so the floor keeps its pools and dark gaps.
   */
  private addKeySpot(tier: string): void {
    const sp = new SpotLight(0xffc999, 2600, 0, (18 * Math.PI) / 180, 0.6, 2);
    sp.name = 'velodrome:keyspot';
    sp.castShadow = tier === 'high' || tier === 'ultra';
    const size = tier === 'ultra' ? 2048 : 1024;
    sp.shadow.mapSize.set(size, size);
    sp.shadow.bias = -0.0004;
    sp.shadow.normalBias = 0.025;
    sp.shadow.camera.near = 12;
    sp.shadow.camera.far = 45;
    this.keySpot = sp;
    this.dressing.add(sp, sp.target);
  }

  /** The venue description the stage runtime installs (lights, haze, glow, post look). */
  private stageVenue(): StageVenue | null {
    const oval = this.oval;
    const course = this.course;
    const rig = this.rig;
    const venue = this.venue;
    if (!oval || !course || !rig || !venue) return null;
    const midX = (course.startX + course.finishX) / 2;
    const yIn = oval.p.yIn;
    const W = oval.p.width;
    // airlight sources: the catwalk floodlights over the home straight (every slot filled,
    // a faint veil around each lens; the shafts themselves are geometry, see venue.ts)
    const lamps = rig.beams.map((i) => rig.fixtures[i]);
    const nGlow = Math.min(MAX_GLOW, lamps.length);
    const glow = Array.from({ length: nGlow }, (_, k) => lamps[Math.floor((k * lamps.length) / nGlow)]).map((p) => ({
      pos: p.clone(),
      color: new Color('#ffeedd'),
      intensity: 0.4,
      radius: 1.0,
    }));
    const preset = (pos: [number, number, number], target: [number, number, number], fov: number, focus?: number): CameraPreset => ({
      pos: new Vector3(...pos),
      target: new Vector3(...target),
      fov,
      focus,
    });
    return {
      kind: 'velodrome',
      group: new Group(),
      lights: {
        keyDir: new Vector3(0.12, 0.3, 1).normalize(),
        keyColor: new Color('#fff2e2'),
        keyIntensity: 2.5,
        fills: [],
        hemiSky: new Color('#2c3c5c'),
        hemiGround: new Color('#3a2c22'),
        hemiIntensity: 0.32,
        envIntensity: 0.85,
        background: new Color('#030508'),
      },
      // cool, low airlight: the shafts carry the light, the roof between them stays black
      // cool airlight banded low (dense to ~10 m, thin under the roof) so level shots separate
      // the barrier, lower tier and upper tier into planes, plus a forward-scatter veil when the
      // lens looks toward the catwalk floods
      haze: { color: new Color('#1c2639'), density: 0.018, falloff: 9, baseZ: 0, glow: 0.022 },
      glow,
      look: {
        exposure: 0.92,
        bloomStrength: 0.42,
        bloomThreshold: 1.15,
        bloomRadius: 0.4,
        flare: 0.2,
        streaks: 0.55,
        vignette: 0.5,
        grain: 0.03,
        chromatic: 0.5,
        aoStrength: 0.8,
        ssrIntensity: 0.3,
        grade: 'night',
      },
      envProbe: new Vector3(midX, yIn - W / 2, 3),
      crowdCount: venue.crowdCount,
      cameras: {
        establish: preset([course.startX - 14, yIn + 10, 13], [midX, yIn - W / 2, 0], 48),
        lowstraight: preset([midX, yIn + 1.35, 0.32], [course.finishX, yIn - W / 2, 0.8], 30, 12),
        finish: preset([course.finishX + 5.2, yIn + 1.5, 0.82], [course.finishX - 2, yIn - W / 2, 1.0], 40),
        banking: preset([oval.p.x1 + 20, yIn + 16, 6], [midX, yIn - W / 2, 1], 50),
        overhead: preset([midX, yIn + 2, 16], [midX, yIn - W / 2, 0], 50),
      },
      update() {},
      dispose() {},
    };
  }

  private light(stage: Stage, venue: Venue): void {
    const scene = stage.scene;
    this.saved = {
      fog: scene.fog as Fog | null,
      background: scene.background,
      environment: scene.environment,
      environmentIntensity: scene.environmentIntensity,
      sun: { intensity: stage.sun.intensity, castShadow: stage.sun.castShadow, color: stage.sun.color.clone() },
      hemi: { intensity: stage.hemi.intensity, color: stage.hemi.color.clone(), ground: stage.hemi.groundColor.clone() },
    };
    scene.fog = new Fog(0x0d121b, 28, 210);
    scene.background = new Color(0x05070b);
    if (!scene.environment) {
      const env = venue.buildEnvironment(stage.renderer);
      if (env) {
        scene.environment = env;
        scene.environmentIntensity = 0.85;
      }
    }
    // overhead LED key (near vertical, follows the action), warm low fill from the stage sun
    stage.sun.intensity = 0.45;
    stage.sun.castShadow = false;
    stage.sun.color.set(0xffc78f);
    stage.hemi.intensity = 0.26;
    stage.hemi.color.set(0x92a8d8);
    stage.hemi.groundColor.set(0x6a4524);
    const key = new DirectionalLight(0xf2f5ff, 2.1);
    key.name = 'velodrome:key';
    key.castShadow = stage.tier !== 'low';
    const size = stage.tier === 'ultra' ? 4096 : 2048;
    key.shadow.mapSize.set(size, size);
    key.shadow.bias = -0.0003;
    key.shadow.normalBias = 0.02;
    key.shadow.camera.near = 1;
    key.shadow.camera.far = 80;
    this.key = key;
    this.dressing.add(key, key.target);
  }

  /**
   * World root position of entrant i at broadcast time T, including its motion past the end
   * of the recording (a pure function of T, unlike the entrant's current lane matrix).
   */
  riderPosAt(i: number, T: number, out: Vector3): Vector3 {
    const e = this.entrants[i];
    const a = this.after[i];
    if (!e || !a) return out.set(0, 0, 0.8);
    e.rootPosAt(T, out).applyMatrix4(this.appliedInv[i]);
    return out.applyMatrix4(a.matrixAt(T, this.mTmp2));
  }

  override update(T: number, dt: number): void {
    // per-frame resets: the photo-finish rig hides the finish furniture again when it runs,
    // and post requests are released when the director stopped consulting our rigs
    this.fixtures?.hideFinish(false);
    if (this.stage) this.fixtures?.hideNear(this.stage.camera.position, 3.2);
    if (!this.rigSeen) this.applyCinema(null);
    this.rigSeen = false;
    this.entrants.forEach((e, i) => {
      const a = this.after[i];
      if (!a) return;
      a.matrixAt(T, this.mTmp);
      if (!this.mTmp.equals(this.applied[i])) {
        this.applied[i].copy(this.mTmp);
        this.appliedInv[i].copy(this.mTmp).invert();
        e.setLaneTransform(this.mTmp);
      }
      const past = a.past(T);
      const moved = a.pose(T);
      const d = this.drives[i];
      if (d) d.wheelRate = moved ? a.wheelRateAt(T) : null;
      const tag = this.tags[i];
      if (tag) {
        const show = past > 0 ? Math.min(1, Math.max(0, (past - 0.25) / 0.35)) : 0;
        tag.set(this.vTmp.copy(a.tagPoint).applyMatrix4(this.baseLane(i)), show);
      }
    });
    for (const d of this.drives) d.update();
    this.fixtures?.update(T);
    if (this.stage) this.venue?.update(T, this.stage.camera, this.stage.container.clientHeight || 1080);
    else this.venue?.update(T);
    const stage = this.stage;
    if (stage && this.lines) this.lines.update(stage.camera.position);
    if (stage && this.key) {
      // follow the director's shadow focus (set on the stage sun target)
      const c = stage.sun.target.position;
      const spread = this.entrants.length ? Math.max(...this.laneYs) - Math.min(...this.laneYs) : 0;
      const r = Math.max(10, spread / 2 + 8);
      this.key.target.position.copy(c);
      this.key.position.set(c.x + 5, c.y + 7, c.z + 40);
      const cam = this.key.shadow.camera;
      if (cam.right !== r) {
        cam.left = -r;
        cam.right = r;
        cam.top = r;
        cam.bottom = -r;
        cam.updateProjectionMatrix();
      }
      this.key.target.updateMatrixWorld();
    }
    if (this.keySpot && this.rigCtx && this.oval) {
      const p = smoothPack(this.rigCtx, T, 0.6, this.vKey, 12);
      this.keySpot.target.position.set(p.x + 0.3, p.y, 0.85);
      this.keySpot.position.set(p.x + 7, this.oval.p.yIn + 9, 17.5);
      this.keySpot.target.updateMatrixWorld();
    }
    if (stage && this.rim) {
      // keep the rim light's direction fixed while it follows the action
      const c = stage.sun.target.position;
      this.rim.target.position.copy(c);
      this.rim.position.set(c.x - 16, c.y - 44, c.z + 18);
      this.rim.target.updateMatrixWorld();
    }
    void dt;
  }

  private baseLane(i: number): Matrix4 {
    return this.mTmp2.makeTranslation(0, this.laneYs[i] ?? 0, 0);
  }

  /** Letterbox / depth-of-field requests for the rig on air (sent only on change). */
  private applyCinema(rig: string | null, T = 0): void {
    const want = rig ? rigCinema(rig, T, this.rigCtx) : { letterbox: false, dof: null };
    // a portrait or near-square screen keeps the full frame (2.39:1 bars would leave a strip)
    // and the subject sharp (the blur is sized for a landscape frame)
    const aspect = this.stage?.camera.aspect ?? 16 / 9;
    if (aspect < 1.3) want.letterbox = false;
    if (aspect < 1) want.dof = null;
    const id = rig ? (cyclingRigId(rig) ?? '') : '';
    if (want.letterbox !== this.cine.letterbox) {
      setLetterbox(want.letterbox);
      this.cine.letterbox = want.letterbox;
    }
    const dofKey = want.dof ? `${want.dof.aperture}/${want.dof.range}` : '';
    if (dofKey !== this.cine.dof) {
      if (want.dof) {
        setFocus(this.focusPoint);
        setDof(true, want.dof);
      } else {
        setDof(false);
        setFocus(null);
      }
      this.cine.dof = dofKey;
    }
    this.cine.rig = id;
  }

  /** Cycling camera rigs (see cameras.ts); consulted by the director before its own rigs. */
  cameraRig(rig: string, T: number, _dt: number, camera: PerspectiveCamera): boolean {
    this.rigSeen = true;
    const ctx = this.rigCtx;
    const placed = ctx ? placeCyclingCamera(rig, T, camera, ctx) : false;
    this.applyCinema(placed ? rig : null, T);
    if (!placed || !ctx) return false;
    const id = cyclingRigId(rig);
    if (id === 'photo_finish') this.fixtures?.hideFinish(true);
    // a spider-cam over the line would look down through the gantry beam onto the riders
    if (id === 'overhead' && Math.abs(camera.position.x - ctx.course.finishX) < 10) this.fixtures?.hideBeam(true);
    // distance boards right in front of a low lens are taken out of the shot
    this.fixtures?.hideNear(camera.position, 3.2);
    if (this.cine.dof) rigFocus(rig, T, ctx, this.focusPoint);
    return true;
  }

  override shots(): ShotPlan {
    const base = super.shots();
    const c = this.course;
    const keyMoments: KeyMoment[] = [{ T: 0, kind: 'start' }, ...base.keyMoments.filter((k) => k.kind !== 'gun')];
    // the leader passing mid-course: the low trackside camera's moment
    const mid = c ? c.startX + (c.finishX - c.startX) / 2 : 30;
    const pass = this.leaderPassT(mid);
    if (pass !== null) keyMoments.push({ T: pass, kind: 'split', pos: [mid, this.oval ? this.oval.p.yIn : 0, 0] });
    keyMoments.sort((a, b) => a.T - b.T);
    return {
      keyMoments,
      // start gate -> rail at speed -> low trackside (cycling rig 'trackside') -> finish line;
      // 'trackside' and 'finish' are cycling rig ids served through cameraRig()
      preferred: ['low_start', 'rail', 'photo_finish', 'wide'],
      trackLength: c ? [c.startX, c.finishX] : [0, 60],
    };
  }

  /** First broadcast time at which any entrant's root reaches x (sampled at 20 Hz). */
  private leaderPassT(x: number): number | null {
    if (!this.entrants.length) return null;
    const end = Math.max(...this.entrants.map((e) => e.span.end));
    const p = new Vector3();
    for (let T = 0; T <= end; T += 0.05) {
      if (this.entrants.some((_, i) => this.riderPosAt(i, T, p).x >= x)) return T;
    }
    return null;
  }

  /** Horn official on the infield apron beside the start line, facing the riders. */
  starterAnchor(): StarterAnchor | null {
    const c = this.course;
    const o = this.oval;
    if (!c || !o) return null;
    return { pos: [c.startX - 0.6, o.p.yIn + COTE + 0.9, 0], yaw: -Math.PI / 2, signal: 'horn' };
  }

  fieldBounds(): FieldBounds {
    const c = this.course ?? defaultCourse();
    const ys = this.laneYs.length ? this.laneYs : [0];
    const h = c.laneHalfWidth;
    return { min: [c.deckMinX, Math.min(...ys) - h, 0], max: [c.deckMaxX, Math.max(...ys) + h, (c.gantry?.z ?? 2.75) + (c.gantry?.halfZ ?? 0.22)] };
  }

  override dispose(): void {
    const stage = this.stage;
    for (const e of this.entrants) delete e.root.userData.laneFrame;
    provideVelodrome(null);
    this.applyCinema(null);
    if (stage && this.saved) {
      const s = this.saved;
      stage.scene.fog = s.fog;
      stage.scene.background = s.background as Color;
      if (stage.scene.environment === this.venue?.envTexture) {
        stage.scene.environment = s.environment;
        stage.scene.environmentIntensity = s.environmentIntensity;
      }
      stage.sun.intensity = s.sun.intensity;
      stage.sun.castShadow = s.sun.castShadow;
      stage.sun.color.copy(s.sun.color);
      stage.hemi.intensity = s.hemi.intensity;
      stage.hemi.color.copy(s.hemi.color);
      stage.hemi.groundColor.copy(s.hemi.ground);
    }
    this.key?.shadow.dispose();
    for (const sp of this.spots) sp.shadow.dispose();
    this.spots = [];
    this.keySpot?.shadow.dispose();
    this.keySpot = null;
    this.lines?.dispose();
    this.fixtures?.dispose();
    this.venue?.dispose();
    this.infield?.dispose();
    this.infield = null;
    for (const t of this.tags) t?.dispose();
    for (const m of this.track?.materials ?? []) m.dispose();
    this.track?.group.traverse((o) => (o as { geometry?: { dispose(): void } }).geometry?.dispose());
    this.kit.dispose();
    this.drives = [];
    this.after = [];
    this.tags = [];
    this.rigCtx = null;
    this.saved = null;
    this.key = null;
    this.rim = null;
    super.dispose();
  }
}

/** Bike frame (x, y) at frame 0 in lane coordinates. */
function bikeStart(h: OlyrHeader, frames: Float32Array): [number, number] {
  const b = h.model.bodies.find((x) => x.name === 'bike_frame');
  const j = b?.joints[0];
  if (!b || !j || j.type !== 'free') return [0, 0];
  return [frames[j.qposadr], frames[j.qposadr + 1]];
}

function defaultCourse(): Course {
  return {
    laneHalfWidth: DEFAULT_PITCH / 2,
    pitch: DEFAULT_PITCH,
    startX: 0,
    finishX: 60,
    deckMinX: -4,
    deckMaxX: 72,
    lines: [],
    marks: [],
    posts: [],
    gantry: null,
    checker: null,
  };
}

export default function createCyclingScene(id: string): CyclingScene {
  return new CyclingScene(id);
}
