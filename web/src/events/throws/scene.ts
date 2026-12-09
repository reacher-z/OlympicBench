// Shared EventScene for javelin, discus, hammer and shot put. Builds one throwing area per
// entrant (parallel field of play) from the header geometry, spaces the lanes so every
// recorded flight stays in its own strip, and drives trails, landing FX and measurement
// graphics from the replay clock.
import { Box3, Color, Group, type Material, MathUtils, Matrix4, Mesh, type Object3D, type PerspectiveCamera, Quaternion, SpotLight, type UniformNode, Vector3 } from 'three/webgpu';
import { uniform } from 'three/tsl';
import type {
  FieldBounds,
  ImplementHint,
  KeyMoment,
  OlyrBody,
  ShotPlan,
  StageContext,
  StarterAnchor,
  Vec3,
} from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { buildDiscus } from '../../equipment/discus';
import { buildHammerPart } from '../../equipment/hammer';
import { buildJavelin } from '../../equipment/javelin';
import { buildShot } from '../../equipment/shot';
import { GenericEventScene } from '../generic';
import { THROWS, type ThrowsConfig, type ThrowsEventId } from './config';
import {
  FieldMaterials,
  type FieldSpec,
  NumeralSink,
  buildCage,
  buildCircle,
  buildGround,
  buildRails,
  buildRunway,
  cagePanels,
  cagePosts,
  paintFullSector,
  paintStubs,
  paintedReach,
  parseField,
} from './field';
import { type Flight, STRIP_GAP, type Vec2, analyzeFlight, laneSpacing, trackHitsPanel } from './flight';
import { mergeStatic } from './merge';
import { ImpactFX } from './impact';
import { type TurfHoles, type TurfPool, featuredPool, nightTurfMaterial, paintMaterial, pixelScale, sight } from './materials';
import { type ThrowCamContext, placeFollowCam, placeThrowCam, placeWideCam } from './camera';
import { type LabelRect, Measure, type Zone, declutter } from './measure';
import { parseHashState } from '../../core/hashstate';
import { postState, setExposureBias } from '../../postfx';
import { LabelLayer } from './labels';
import { RibbonBuilder } from './ribbon';
import { Trail } from './trail';
import { type HazeRig, type HardwareMaterials, buildHardware, buildHaze, hardwareMaterials } from './night';

export class ThrowsEventScene extends GenericEventScene {
  readonly cfg: ThrowsConfig;
  private ctx: StageContext | null = null;
  private spec: FieldSpec | null = null;
  private mats: FieldMaterials | null = null;
  flights: Flight[] = [];
  laneYs: number[] = [];
  /** strip half width (Infinity with one entrant) */
  halfW = Infinity;
  private trails: (Trail | null)[] = [];
  private impacts: ImpactFX | null = null;
  private measures: (Measure | null)[] = [];
  private readonly owned: Material[] = [];
  private readonly camPos = new Vector3();
  private readonly camQuat = new Quaternion();
  /** open (omitted) cage panels per lane, for tests and debugging */
  openPanels: number[][] = [];
  /** painted sector reach (m past the rim / foul line) */
  reach = 0;
  /** per-lane graphic colour (model accent, lifted for night and kept apart from neighbours) */
  colors: string[] = [];
  /** world-y band the field of play (and every painted sector) stays inside */
  band: [number, number] = [-Infinity, Infinity];
  private readonly rects: LabelRect[] = [];
  /** DOM layer of the mark labels (inside the broadcast graphics) */
  private labels = new LabelLayer();
  /** broadcast panels the labels keep clear of (CSS px in the canvas), refreshed every few frames */
  private zones: Zone[] = [];
  private zoneAge = 0;
  /** the broadcast layer's per-robot name tags are on (they carry every lane's mark) */
  private tagsOn = false;
  /** the camera the viewer picked (hash `cam`), '' under the auto director */
  private heldRig = '';
  private ground: Mesh | null = null;
  /** night turf drawn on the venue's infield geometry (once the venue is up) */
  private turf: Mesh | null = null;
  /** the venue infield this scene hid under its turf (shown again on dispose) */
  private hiddenInfield: Mesh | null = null;
  private turfTries = 0;
  /** back/rim light on the featured throwing area */
  private rim: SpotLight | null = null;
  /** exposure bias this scene set (restored on dispose), null when it left the bias alone */
  private exposure: number | null = null;
  /**
   * per-lane full sector layers and their emphasis (0..1): `group` reaches across the field band
   * (close rigs), `strip` stays inside the lane's own strip (overviews, several lanes)
   */
  private sectors: { group: Group; strip: Group | null; level: UniformNode<'float', number> }[] = [];
  /**
   * crossing[i][f]: lane i's distance arc or tape crosses lane f's painted sector, as the full
   * layer (0) or the strip layer (1); such an arc is left out while f is featured
   */
  private crossing: [boolean, boolean][][] = [];
  /** director state, from the bus and the cameraRig heartbeat */
  private subject = -1;
  private shotRig = '';
  private rigSeen = false;
  private framesSeen = 0;
  /** true while the director's end-of-event mark comparison is on air */
  comparing = false;
  private offBus: (() => void) | null = null;
  private hwMats: HardwareMaterials | null = null;
  private haze: HazeRig | null = null;
  /** half-width (m) of the subject's sight box through the cage; 0 = no cage */
  private sightHalf = 0;

  constructor(id: ThrowsEventId) {
    super(id);
    this.cfg = THROWS[id];
    this.maxLanes = 8;
    this.environment = 'stadium';
    this.laneSpacing = this.cfg.spacing.min;
  }

  equipmentFactory(body: OlyrBody): Object3D | null {
    switch (this.cfg.id) {
      case 'javelin_throw':
        return body.name === 'javelin' ? buildJavelin(body) : null;
      case 'discus_throw':
        return body.name === 'discus' ? buildDiscus(body) : null;
      case 'hammer_throw':
        return buildHammerPart(body);
      case 'shot_put':
        return body.name === 'shot_ball' ? buildShot(body) : null;
      default:
        return null;
    }
  }

  /** Lane pitch from the recorded flights (call before placing entrants). */
  layout(entrants: Entrant[]): void {
    this.flights = entrants.map((e) => analyzeFlight(e.replay, this.cfg.implement));
    const n = entrants.length;
    this.laneSpacing = n > 1 ? laneSpacing(this.flights.map((f) => f.maxAbsY), this.cfg.spacing, n) : this.cfg.spacing.min;
    this.halfW = n > 1 ? this.laneSpacing / 2 : Infinity;
    this.laneYs = entrants.map((_, i) => this.laneTransform(i, n).elements[13]);
    entrants.forEach((e, i) => e.setLaneTransform(this.laneTransform(i, n)));
  }

  override async build(ctx: StageContext, entrants: Entrant[]): Promise<void> {
    this.entrants = entrants;
    this.ctx = ctx;
    const header = entrants[0]?.replay.header;
    if (!header) {
      ctx.scene.add(this.dressing);
      return;
    }
    this.layout(entrants);
    const spec = parseField(header);
    this.spec = spec;
    const cfg = this.cfg;
    const mats = new FieldMaterials(cfg.stripe, cfg.apron);
    this.mats = mats;
    const n = entrants.length;
    const lowTier = ctx.tier === 'low';
    const spanY = n * this.laneSpacing;
    const isRunway = cfg.layout === 'runway';
    const R0 = isRunway ? 0 : (spec.circleR ?? 1);
    const longest = this.flights.reduce((m, f) => {
      const p = f.landing?.pos;
      if (!p) return m;
      return Math.max(m, isRunway ? p[0] : Math.hypot(p[0], p[1]) - R0);
    }, 0);
    this.reach = paintedReach(longest, spec.sectorEnd - R0);
    {
      // one lane: its whole sector; several: the strips plus a short margin (the infield)
      const sectorHalf = isRunway ? this.reach * Math.tan(spec.sectorHalf) : (R0 + this.reach) * Math.sin(spec.sectorHalf);
      const lo = Math.min(...this.laneYs);
      const hi = Math.max(...this.laneYs);
      const m = n > 1 ? Math.min(sectorHalf, this.laneSpacing / 2 + 3) : sectorHalf + 1;
      this.band = [lo - m, hi + m];
    }
    const groundReach = Math.max(spec.sectorEnd + 4, ...this.flights.map((f) => f.maxX + 6));
    this.ground = buildGround(spec, mats, [groundReach + 80, spanY / 2 + 80]);
    this.dressing.add(this.ground);

    const paint = new RibbonBuilder();
    const posts = cfg.cage ? cagePosts(spec, cfg.cage.extraPostAngles, cfg.cage.height) : [];
    const panels = cagePanels(posts);
    const cageTop = posts.reduce((m, p) => Math.max(m, p.h), cfg.cage?.height ?? 0);
    // the hammer's wire sweeps ~2 m around the thrower; a discus thrower is narrower
    this.sightHalf = posts.length ? (cfg.implement.body === 'hammer_head' ? 1.05 : 0.8) : 0;
    this.openPanels = [];
    const lanes = new Group();
    this.dressing.add(lanes);
    entrants.forEach((_e, i) => {
      const oy = this.laneYs[i];
      const lane = new Group();
      lane.name = `throws:lane:${i}`;
      lane.position.set(0, oy, 0);
      paintStubs(paint, spec, oy, this.halfW, isRunway);
      if (isRunway) lane.add(buildRunway(spec, mats, paint, oy));
      else lane.add(buildCircle(spec, mats, paint, oy, (spec.circleR ?? 1) + 0.6));
      if (posts.length) {
        const f = this.flights[i];
        const open = new Set<number>();
        panels.forEach((p, k) => {
          const a: Vec2 = [p.a.x, p.a.y];
          const b: Vec2 = [p.b.x, p.b.y];
          for (const tr of f.tracks) {
            const clearance = tr.role === 'equipment' ? 0.075 : 0.11;
            if (trackHitsPanel(tr.xyz, a, b, cageTop, clearance)) {
              open.add(k);
              break;
            }
          }
        });
        this.openPanels.push([...open]);
        lane.add(buildCage(posts, panels, open, mats, cageTop));
        const openMids: Vec2[] = [...open].map((k) => [(panels[k].a.x + panels[k].b.x) / 2, (panels[k].a.y + panels[k].b.y) / 2]);
        lane.add(buildRails(spec.rails, openMids, mats));
      }
      for (const g of spec.unknown) {
        const mesh = this.factory.mesh(g, { roughness: 0.8 });
        if (mesh) lane.add(mesh);
      }
      lanes.add(lane);
    });
    this.dressing.add(mergeStatic(lanes, 'throws:static'));
    lanes.removeFromParent();
    const paintMat = paintMaterial();
    this.owned.push(paintMat);
    const paintMesh = new Mesh(paint.build(), paintMat);
    paintMesh.name = 'throws:paint';
    paintMesh.receiveShadow = true;
    paintMesh.renderOrder = 1;
    this.dressing.add(paintMesh);
    // the featured lane's full sector: one layer per lane, faded in by the director's subject
    this.sectors = entrants.map((_e, i) => {
      const level = uniform(0);
      const layer = (name: string, band: [number, number]): Group => {
        const g = new Group();
        g.name = name;
        const b = new RibbonBuilder();
        const nums = new NumeralSink();
        paintFullSector(b, spec, this.laneYs[i], isRunway, this.reach, nums, band);
        const mat = paintMaterial(level);
        this.owned.push(mat);
        const mesh = new Mesh(b.build(), mat);
        mesh.name = 'throws:sector-paint';
        mesh.receiveShadow = true;
        mesh.renderOrder = 2;
        g.add(mesh);
        const nm = nums.build(level);
        if (nm) g.add(nm);
        this.hwMats ??= hardwareMaterials();
        g.add(buildHardware(spec, this.laneYs[i], isRunway, this.reach, cfg.boardStep, band, this.hwMats));
        g.visible = false;
        this.dressing.add(g);
        return g;
      };
      const group = layer(`throws:sector:${i}`, this.band);
      // overviews of several lanes: the featured sector stays inside its own strip, so no
      // painted arc or line runs across a neighbour's throwing area or its marks
      const strip = n > 1 ? layer(`throws:sector-strip:${i}`, this.stripOf(i)) : null;
      return { group, strip, level };
    });
    this.colors = laneColors(entrants.map((e) => (e.info.team as { accent?: string }).accent ?? e.info.team.primary));
    this.applyTeamAccents(entrants);

    // flight trails, landing FX, measurement graphics
    this.trails = entrants.map((_e, i) => {
      const f = this.flights[i];
      if (f.trailStart === null) return null;
      const t = new Trail(f, { color: this.colors[i], width: cfg.trailWidth, tau: 0.4, persist: 0.2, preTail: cfg.implement.preReleaseTail ?? 0 }, this.laneYs[i]);
      this.dressing.add(t.mesh);
      return t;
    });
    this.impacts = new ImpactFX(
      this.flights.map((flight, i) => ({ flight, laneY: this.laneYs[i] })),
      {
        divot: cfg.divot,
        debris: lowTier ? Math.round(cfg.debris / 3) : cfg.debris,
        soft: (ctx.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend === true,
      },
    );
    this.dressing.add(this.impacts.group);
    const cageR = posts.length ? posts.reduce((m, p) => Math.max(m, Math.hypot(p.x, p.y)), 0) : 0;
    this.measures = entrants.map((e, i) => {
      const f = this.flights[i];
      const foulMark = e.replay.header.marks.find((m) => m.kind === 'foul');
      if (!f.landing?.pos && f.valid) return null;
      const showAt = f.landing?.pos ? f.landing.t : (foulMark?.t ?? f.t0 + (f.nFrames - 1) * f.dt);
      const m = new Measure({
        flight: f,
        laneY: this.laneYs[i],
        halfW: this.halfW,
        color: this.colors[i],
        name: e.info.displayName,
        lane: e.info.lane + 1,
        circleR: isRunway ? null : (spec.circleR ?? 1),
        cageR,
        sectorHalf: spec.sectorHalf,
        labelHeight: cfg.labelHeight,
        showAt,
        layer: this.labels,
      });
      this.dressing.add(m.group);
      return m;
    });
    this.crossing = this.measures.map((m) =>
      entrants.map((_e, f) => {
        if (!m) return [false, false] as [boolean, boolean];
        const inFull = m.samples.some(([x, y]) => this.inSector(f, x, y, this.band));
        const inStrip = n > 1 && m.samples.some(([x, y]) => this.inSector(f, x, y, this.stripOf(f)));
        return [inFull, inStrip] as [boolean, boolean];
      }),
    );
    // night grade: the throws sit a little under the venue's exposure so the floodlights,
    // the trails and the boards carry the frame (left alone when look-dev set a bias)
    if (Math.abs(postState.exposureBias - 1) < 1e-6) {
      this.exposure = 0.76;
      setExposureBias(this.exposure);
    }
    // back/rim light on the featured throwing area: silhouettes the thrower and the cage posts
    // against the darker turf and lays a dew glint toward the main-stand cameras
    {
      const rim = new SpotLight(new Color('#fff1e4'), 0, 0, 0.3, 0.65, 2);
      rim.castShadow = false;
      rim.name = 'throws:rim';
      this.rim = rim;
      this.dressing.add(rim, rim.target);
    }
    if (ctx.tier !== 'low') {
      const webgpu = (ctx.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend === true;
      this.haze = buildHaze(this.fieldBounds(entrants), ctx.tier, webgpu);
      this.dressing.add(this.haze.sprite);
    }
    this.offBus?.();
    this.offBus = ctx.bus.on('shot', ({ rig, entrant }) => {
      this.shotRig = rig;
      this.subject = typeof entrant === 'number' ? entrant : -1;
    });
    ctx.scene.add(this.dressing);
  }

  /** World-y strip of lane i (its share of the field, less the gap kept at each edge). */
  private stripOf(i: number): [number, number] {
    const y = this.laneYs[i] ?? 0;
    const h = Number.isFinite(this.halfW) ? Math.max(0.5, this.halfW - STRIP_GAP) : Infinity;
    return [y - h, y + h];
  }

  /** True when world (x, y) lies on lane f's painted sector (inside `band`). */
  private inSector(f: number, x: number, y: number, band: [number, number]): boolean {
    const spec = this.spec;
    if (!spec || y < band[0] || y > band[1]) return false;
    const ly = y - (this.laneYs[f] ?? 0);
    const half = spec.sectorHalf + 0.01;
    if (this.cfg.layout === 'runway') return x >= 0 && x <= this.reach + 0.3 && Math.abs(ly) <= x * Math.tan(half) + 0.1;
    const R = spec.circleR ?? 1;
    const r = Math.hypot(x, ly);
    return r >= R && r <= R + this.reach + 0.3 && Math.abs(Math.atan2(ly, x)) <= half;
  }

  /** Recolours implement parts flagged `teamAccent` with each entrant's team colour. */
  private applyTeamAccents(entrants: Entrant[]): void {
    for (const [i, e] of entrants.entries()) {
      const c = new Color(this.colors[i] ?? e.info.team.primary);
      e.root.traverse((o) => {
        const mesh = o as Mesh;
        if (!mesh.isMesh || !o.userData.teamAccent) return;
        const src = mesh.material as Material & { color?: Color };
        const mat = src.clone() as Material & { color?: Color };
        mat.color?.copy(c);
        mesh.material = mat;
        o.userData.sharedMaterial = false;
      });
    }
  }

  /** Entrant with the best valid mark (the director's default hero), else 0. */
  get hero(): number {
    let best = -1;
    let bestV = -Infinity;
    this.flights.forEach((f, i) => {
      const v = f.valid && f.landing ? (f.landing.value ?? 0) : -Infinity;
      if (v > bestV) {
        bestV = v;
        best = i;
      }
    });
    return best >= 0 && Number.isFinite(bestV) ? best : 0;
  }

  /**
   * Director hook. The throws use the director's own rigs; the call is a heartbeat: the
   * director skips it while its mark comparison is on air, which hides our duplicate graphics.
   */
  cameraRig(rig: string, T: number, _dt: number, camera: PerspectiveCamera): boolean {
    this.rigSeen = true;
    const ctx = this.camContext();
    if (!ctx) return false;
    const i = this.subject >= 0 && this.subject < this.entrants.length ? this.subject : this.hero;
    if (rig === 'implement') return placeThrowCam(ctx, i, T, camera, this.heldRig === 'implement');
    if (rig === 'follow') return placeFollowCam(ctx, i, T, camera);
    if (rig === 'wide') return placeWideCam(ctx, camera, camera.aspect || 16 / 9);
    return false;
  }

  private camContext(): ThrowCamContext | null {
    if (!this.spec || !this.flights.length) return null;
    const runway = this.cfg.layout === 'runway';
    return {
      entrants: this.entrants,
      flights: this.flights,
      laneYs: this.laneYs,
      runway,
      circleR: runway ? 0 : (this.spec.circleR ?? 1),
      sectorHalf: this.spec.sectorHalf,
      bounds: this.fieldBounds(this.entrants),
    };
  }

  /**
   * Night turf: once the venue is up, its infield disc is covered by our own turf on the same
   * geometry (the venue's daylight stripes and checker never show in the throws). Without a
   * venue infield our ground plane stays.
   */
  private ensureTurf(): void {
    if (this.turf || this.turfTries > 240 || !this.ctx || !this.ground || this.ground.visible) return;
    this.turfTries++;
    const infield = this.ctx.scene.getObjectByName('infield') as Mesh | undefined;
    if (!infield?.isMesh) return;
    const box = new Box3().setFromObject(infield);
    const X0 = box.min.x;
    const Y0 = box.min.y;
    const w = box.max.x - box.min.x;
    const h = box.max.y - box.min.y;
    const pools: TurfPool[] = [
      { x: X0 + 0.2 * w, y: Y0 + 0.3 * h, sigma: 0.16 * w, amp: 0.85 },
      { x: X0 + 0.5 * w, y: Y0 + 0.2 * h, sigma: 0.13 * w, amp: 0.75 },
      { x: X0 + 0.8 * w, y: Y0 + 0.3 * h, sigma: 0.16 * w, amp: 0.85 },
      { x: X0 + 0.33 * w, y: Y0 + 0.74 * h, sigma: 0.15 * w, amp: 0.7 },
      { x: X0 + 0.67 * w, y: Y0 + 0.72 * h, sigma: 0.15 * w, amp: 0.7 },
    ];
    const spec = this.spec;
    const runway = this.cfg.layout === 'runway';
    const ys = this.laneYs;
    const holes: TurfHoles | null =
      spec && ys.length
        ? {
            kind: runway ? 'runway' : 'circle',
            y0: ys[0],
            pitch: ys.length > 1 ? ys[1] - ys[0] : 1,
            n: ys.length,
            // inside the apron's bevel (circles) / the runway surface's long edges
            r: runway ? (spec.runway?.halfW ?? 2) + 0.05 : (spec.circleR ?? 1) + 0.6 + 0.012,
            x0: (spec.runway?.x0 ?? 0) - 2.5 + 0.02,
            x1: (spec.runway?.x1 ?? 0) - 0.02,
          }
        : null;
    if (holes && runway && !spec?.runway) holes.n = 0;
    const mat = nightTurfMaterial(pools, 5.5, holes && holes.n > 0 ? holes : null);
    this.owned.push(mat);
    const turf = new Mesh(infield.geometry, mat);
    infield.updateWorldMatrix(true, false);
    turf.matrixAutoUpdate = false;
    turf.matrix.copy(infield.matrixWorld);
    // the venue's daylight infield is hidden while the night turf covers it (restored on
    // dispose): one surface, so the turf needs no depth bias to win over it
    if (infield.visible) {
      infield.visible = false;
      this.hiddenInfield = infield;
    }
    turf.receiveShadow = true;
    turf.name = 'throws:turf';
    turf.userData.sharedGeometry = true;
    this.turf = turf;
    this.dressing.add(turf);
  }

  /** Rim light and turf pool on the featured throwing area. */
  private updateRim(featured: number): void {
    const rim = this.rim;
    const e = this.entrants[featured];
    const f = this.flights[featured];
    if (!rim || !e || !f) return;
    const oy = this.laneYs[featured] ?? 0;
    const runway = this.cfg.layout === 'runway';
    // the release spot (javelin: where the thrower lets go; circles: the circle)
    let cx = 0;
    if (runway) {
      const k = f.release ? Math.min(f.nFrames - 1, Math.max(0, Math.round((f.release.t - f.t0) / f.dt))) : 0;
      cx = f.release ? f.origin[k * 3] : -1;
    }
    rim.position.set(cx + 15, oy + 11, 13);
    rim.target.position.set(cx + 0.4, oy, 0.8);
    rim.target.updateMatrixWorld();
    rim.intensity = this.comparing ? 0 : 1100;
    featuredPool.value.set(cx + 3, oy, this.comparing ? 0.2 : 0.55);
  }

  override update(T: number, dt: number): void {
    super.update(T, dt);
    this.ensureTurf();
    const cam = this.ctx?.camera;
    if (!cam) return;
    // the director updates after the scene: last frame's heartbeat tells whether it compared
    this.framesSeen++;
    this.comparing = this.framesSeen > 2 && !this.rigSeen && this.shotRig !== 'free' && this.shotRig !== '';
    this.rigSeen = false;
    const featured = this.subject >= 0 && this.subject < this.sectors.length ? this.subject : this.hero;
    const overview = this.comparing || this.shotRig === 'overhead' || this.shotRig === 'wide' || this.shotRig === 'orbit';
    // overviews of several lanes paint the featured sector inside its own strip only
    const narrow = overview && this.entrants.length > 1;
    this.sectors.forEach((s, i) => {
      const e = i === featured ? (this.comparing ? 0.5 : 1) : 0;
      s.level.value = e;
      const on = e > 0.001;
      s.group.visible = on && !(narrow && s.strip);
      if (s.strip) s.strip.visible = on && narrow;
    });
    // the other lanes' distance arcs: secondary, and left out where they would cross the
    // featured lane's painted sector
    this.measures.forEach((m, i) => {
      if (!m) return;
      const cross = i !== featured && (this.crossing[i]?.[featured]?.[narrow ? 1 : 0] ?? false);
      m.setArc(!cross, i === featured ? 1 : overview ? 0.7 : 0.45);
    });
    this.haze?.update(T);
    this.updateSight(featured, T);
    this.updateRim(featured);
    const canvas = this.ctx?.renderer.domElement;
    const devH = canvas?.height || 1080;
    pixelScale.value = (2 * Math.tan(((cam.fov * Math.PI) / 180) / 2)) / Math.max(1, devH);
    cam.getWorldPosition(this.camPos);
    cam.getWorldQuaternion(this.camQuat);
    // unclamped replay time: dust, debris and labels keep evolving after a short replay ends
    const times = this.entrants.map((e) => T + e.anchor);
    this.trails.forEach((t, i) => {
      if (!t) return;
      // close rigs: the featured flight alone carries the frame, the others are a faint hint
      t.level = i === featured ? 1 : overview ? 0.85 : 0.12;
      // the faint flight line is for the overviews; on the close rigs it would hang in the
      // frame as a thin vertical stroke once the implement is down
      t.persistK = overview ? 1.4 : 0.3;
      t.coolTau = overview ? 0.55 : 0.2;
      t.update(times[i], this.camPos);
    });
    const index = new Map(this.flights.map((f, i) => [f, i]));
    this.impacts?.update((f) => times[index.get(f) ?? 0], this.camQuat);
    // live ranking among valid marks that have landed so far
    const landed = this.flights
      .map((f, i) => ({ i, f }))
      .filter(({ f, i }) => f.valid && f.landing && times[i] >= f.landing.t + 0.1)
      .sort((a, b) => (b.f.landing!.value ?? 0) - (a.f.landing!.value ?? 0));
    const rank = new Map(landed.map((x, k) => [x.i, k + 1]));
    // broadcast labels: the featured lane's full label, chips for the others; sized in screen
    // pixels, kept clear of the broadcast panels, stacked (featured) or dropped (chips)
    const el = this.ctx?.renderer.domElement;
    const vw = el?.clientWidth || el?.width || 1920;
    const vh = el?.clientHeight || el?.height || 1080;
    // the broadcast package's 1920x1080 grid unit
    const u = Math.min(vw / 1920, vh / 1080);
    const labelPx = MathUtils.clamp(84 * u, 46, 96);
    this.rects.length = 0;
    if (this.zoneAge-- <= 0 && el) {
      const z = labelZones(el, vw, vh);
      this.zones = z.zones;
      this.tagsOn = z.tags;
      this.heldRig = z.held;
      this.zoneAge = 2;
      this.labels.sync(el);
      for (const m of this.measures) m?.setOrigin(this.labels.ox, this.labels.oy);
    }
    // the results board owns the screen at the end
    const results = this.labels.phase === 'results';
    this.measures.forEach((m, i) => {
      if (!m) return;
      if (results) {
        m.update(times[i] - m.showAt, null, cam, vw, vh, labelPx, true, true);
        return;
      }
      // other lanes: a compact chip, only when the broadcast name tags are off (clean feed);
      // on the overviews the name tags carry every lane, the featured one included
      const compact = i !== featured;
      const r = m.update(times[i] - m.showAt, rank.get(i) ?? null, cam, vw, vh, labelPx, this.comparing, compact);
      if (r && this.tagsOn && (compact || overview)) {
        m.hide();
        return;
      }
      if (r) this.rects.push(r);
    });
    const shift = declutter(this.rects, vw, vh, this.zones);
    for (const r of this.rects) {
      const d = shift.get(r.measure);
      if (d?.hide) r.measure.hide();
      else r.measure.place(d?.dx ?? 0, d?.dy ?? 0);
    }
  }

  /** Opens the cage on the line from the lens to the featured thrower (director rigs only). */
  private updateSight(featured: number, T: number): void {
    let on = 0;
    let half = this.sightHalf;
    const e = this.entrants[featured];
    const f = this.flights[featured];
    if (this.sightHalf > 0 && e && !this.comparing && this.shotRig !== 'free' && this.shotRig !== '') {
      const L = f?.arc ? f.landing?.pos : undefined;
      if (L && f && T + e.anchor > f.trailEnd + 0.2) {
        // once the implement is down the lens looks at the mark: open the cage on that line
        sight.target.value.set(L[0], L[1] + (this.laneYs[featured] ?? 0), 0.6);
        half = 1.3;
        on = 1;
      } else {
        try {
          e.worldPos('pelvis', sight.target.value);
          if (Number.isFinite(sight.target.value.x)) on = 1;
        } catch {
          on = 0;
        }
      }
    }
    sight.half.value = half;
    sight.on.value = on;
  }

  private worldOf(i: number, p: readonly number[]): Vec3 {
    return [p[0], p[1] + (this.laneYs[i] ?? 0), p[2] ?? 0];
  }

  override shots(): ShotPlan {
    const keyMoments: KeyMoment[] = [];
    const implementsHints: ImplementHint[] = [];
    let lastLanding = -Infinity;
    this.entrants.forEach((e, i) => {
      const f = this.flights[i];
      if (!f) return;
      const rel = f.release;
      const land = f.landing;
      if (rel) keyMoments.push({ T: rel.t - e.anchor, kind: 'release', entrant: i, pos: rel.pos ? this.worldOf(i, rel.pos) : undefined });
      if (land) {
        const T = land.t - e.anchor;
        lastLanding = Math.max(lastLanding, T);
        keyMoments.push({ T, kind: 'landing', entrant: i, pos: land.pos ? this.worldOf(i, land.pos) : undefined });
      }
      for (const m of e.replay.header.marks) {
        if (m.kind === 'foul') keyMoments.push({ T: m.t - e.anchor, kind: 'foul', entrant: i });
      }
      if (f.bodyId >= 0 && rel) {
        implementsHints.push({
          entrant: i,
          body: f.body,
          from: rel.t - e.anchor,
          to: (land ? land.t : f.trailEnd) - e.anchor,
          landing: land?.pos ? this.worldOf(i, land.pos) : undefined,
        });
      }
    });
    if (Number.isFinite(lastLanding)) {
      const b = this.fieldBounds(this.entrants);
      keyMoments.push({
        T: lastLanding + 0.6,
        kind: 'comparison',
        pos: [(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, 0],
      });
    }
    keyMoments.sort((a, b) => a.T - b.T);
    return { keyMoments, preferred: ['implement', 'follow', 'overhead', 'orbit', 'wide'], implements: implementsHints };
  }

  starterAnchor(entrants: Entrant[]): StarterAnchor | null {
    if (!entrants.length) return null;
    const ys = this.laneYs.length === entrants.length ? this.laneYs : entrants.map((_, i) => this.laneTransform(i, entrants.length).elements[13]);
    const yEdge = Math.min(...ys) - this.laneSpacing / 2;
    const R = this.spec?.circleR ?? 1;
    const x = this.cfg.layout === 'runway' ? 0.9 : R + 1.1;
    return { pos: [x, yEdge - 0.6, 0], yaw: Math.PI / 2, signal: 'flag' };
  }

  fieldBounds(entrants: Entrant[]): FieldBounds {
    const n = entrants.length;
    const ys = this.laneYs.length === n && n ? this.laneYs : Array.from({ length: Math.max(1, n) }, (_, i) => this.laneTransform(i, Math.max(1, n)).elements[13]);
    const half = this.laneSpacing / 2;
    const spec = this.spec;
    const runway = this.cfg.layout === 'runway';
    const R = spec?.circleR ?? 1;
    const cageR = (spec?.posts ?? []).reduce((m, p) => Math.max(m, Math.hypot(p.x, p.y) + p.r), 0);
    const back = runway ? (spec?.runway?.x0 ?? -6) - 3 : -(Math.max(R + 1.2, cageR + 0.8));
    // the painted sector, every recorded flight and every landing
    const painted = this.reach > 0 ? (runway ? this.reach : R + this.reach) : 0;
    const far = Math.max(6, painted, ...this.flights.map((f) => Math.max(f.landing?.pos?.[0] ?? 0, f.maxX))) + 2;
    // height: the 80th-percentile flight apex, so one lob does not pull the wide rig back
    const apex = this.flights.map((f) => {
      let z = 0;
      for (let k = 0; k < f.nFrames; k++) z = Math.max(z, f.origin[k * 3 + 2]);
      return z;
    });
    apex.sort((a, b) => a - b);
    const top = Math.max(3, (apex.length ? apex[Math.min(apex.length - 1, Math.floor(apex.length * 0.8))] : 0) + 0.5);
    const lo = Number.isFinite(this.band[0]) ? this.band[0] : Math.min(...ys) - half;
    const hi = Number.isFinite(this.band[1]) ? this.band[1] : Math.max(...ys) + half;
    return { min: [back, lo, 0], max: [far, hi, top] };
  }

  override dispose(): void {
    this.offBus?.();
    this.offBus = null;
    sight.on.value = 0;
    this.sectors = [];
    this.crossing = [];
    this.haze?.dispose();
    this.haze = null;
    for (const m of this.hwMats?.all ?? []) m.dispose();
    this.hwMats = null;
    for (const t of this.trails) t?.dispose();
    this.trails = [];
    this.impacts?.dispose();
    this.impacts = null;
    for (const m of this.measures) m?.dispose();
    this.measures = [];
    this.labels.dispose();
    this.labels = new LabelLayer();
    this.dressing.traverse((o) => {
      const mesh = o as Mesh;
      if (!mesh.isMesh) return;
      if (o.userData.sharedGeometry !== true) mesh.geometry.dispose();
      if (o.userData.ownMaterial === true) (mesh.material as Material).dispose();
    });
    for (const m of this.owned) m.dispose();
    this.owned.length = 0;
    this.mats?.dispose();
    this.mats = null;
    this.flights = [];
    this.laneYs = [];
    this.ground = null;
    this.turf = null;
    if (this.hiddenInfield) this.hiddenInfield.visible = true;
    this.hiddenInfield = null;
    this.rim = null;
    featuredPool.value.set(0, 0, 0);
    if (this.exposure !== null && Math.abs(postState.exposureBias - this.exposure) < 1e-6) setExposureBias(1);
    this.exposure = null;
    this.ctx = null;
    super.dispose();
  }
}

/**
 * Screen zones the floating labels keep clear of: the broadcast bugs, the standings board and
 * the lower third while they are on (read from the DOM), and the player bar when the UI shows.
 */
function labelZones(canvas: HTMLElement, vw: number, vh: number): { zones: Zone[]; tags: boolean; held: string } {
  if (typeof document === 'undefined') return { zones: [], tags: false, held: '' };
  const zones: Zone[] = [];
  const base = canvas.getBoundingClientRect();
  const root = document.querySelector('.ob-gfx');
  let tags = false;
  if (root && !root.classList.contains('ob-gfx--hidden')) {
    tags = !!root.querySelector('.ob-ar-layer.ob-on');
    for (const sel of ['.ob-bug', '.ob-chan', '.ob-marks.ob-on', '.ob-l3.ob-on', '.ob-rec.ob-on .ob-rec-plate']) {
      for (const n of Array.from(root.querySelectorAll(sel))) {
        const r = n.getBoundingClientRect();
        if (r.width < 4 || r.height < 4) continue;
        zones.push({ x0: r.left - base.left - 8, y0: r.top - base.top - 8, x1: r.right - base.left + 8, y1: r.bottom - base.top + 8 });
      }
    }
  }
  let ui = true;
  let held = '';
  try {
    const st = parseHashState(location.hash);
    ui = st.ui;
    held = st.cam && st.cam !== 'auto' ? String(st.cam).split(':')[0] : '';
  } catch {
    ui = true;
  }
  if (ui) zones.push({ x0: 0, y0: vh * 0.885, x1: vw, y1: vh });
  // the control dock (its height whenever it can come up), so a label never sits under it
  const dock = parseFloat(document.documentElement.style.getPropertyValue('--ob-dock-h')) || 0;
  if (dock > 0) zones.push({ x0: 0, y0: vh - dock - 12, x1: vw, y1: vh });
  return { zones, tags, held };
}

/**
 * Graphic colours per lane from the model accents: lifted to a readable night level
 * (lightness 0.5-0.7, saturation >= 0.6), and a lane whose hue sits within 20 degrees of an
 * earlier lane's is shifted in lightness so neighbours stay distinct.
 */
export function laneColors(hexes: string[]): string[] {
  const out: { h: number; s: number; l: number }[] = [];
  const hsl = { h: 0, s: 0, l: 0 };
  return hexes.map((hex) => {
    new Color(hex).getHSL(hsl);
    let { h, s, l } = hsl;
    s = s < 0.12 ? s : Math.max(0.62, s);
    l = Math.min(0.7, Math.max(0.52, l));
    for (let k = 0; k < 3; k++) {
      const clash = out.find((o) => Math.min(Math.abs(o.h - h), 1 - Math.abs(o.h - h)) < 20 / 360 && Math.abs(o.l - l) < 0.1 && (o.s > 0.12) === (s > 0.12));
      if (!clash) break;
      l = clash.l >= 0.6 ? clash.l - 0.16 : clash.l + 0.14;
      h = (h + 0.02) % 1;
    }
    out.push({ h, s, l });
    return `#${new Color().setHSL(h, s, l).getHexString()}`;
  });
}

/** Matrix helper for tests: lane transform y offsets. */
export function laneOffsets(scene: ThrowsEventScene, n: number): number[] {
  return Array.from({ length: n }, (_, i) => new Matrix4().copy(scene.laneTransform(i, n)).elements[13]);
}
