// Preview night stadium for the track kit, built only when the app has no stage/postfx
// plugin (the stage plugin's stadium, lighting and post pipeline replace it). A
// real-scale bowl round the 400 m oval: two-tier stands packed with spectators, roof with a
// lamp ring, four floodlight banks (spot lights + volumetric beams + lens flares), height
// haze with lamp airlight, dust motes, LED boards and a giant screen, a venue environment
// map, and a broadcast post chain (bloom, flares, grade, vignette, grain, AgX).
import {
  AgXToneMapping,
  BackSide,
  BoxGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  PMREMGenerator,
  Scene,
  SphereGeometry,
  type Sprite,
  Vector3,
} from 'three/webgpu';
import { float, floor, hash, mix, mx_noise_float, normalize, positionLocal, smoothstep, step, texture, vec2, vec3 } from 'three/tsl';
import type { StageContext } from '../../../../core/types';
import type { Entrant } from '../../../../entrants/entrant';
import { type OvalSpec, ovalDistance, ovalDisk, ovalPoint, ovalRing } from '../oval';
import { grainTextures, wetTexture } from '../textures';
import { Haze, type GlowSource, createMotes } from './atmosphere';
import { boardContent, buildBoards } from './boards';
import { createUniforms, lin, venueDebug } from './common';
import { type BankSpec, buildFloodlights } from './lights';
import { BroadcastPost } from './post';
import { type BowlLayout, buildStands } from './stands';

const LOOKDEV_PLUGINS = import.meta.glob(['../../../../stage/plugin.ts', '../../../../postfx/plugin.ts']);

/** True when a look-dev environment plugin is installed (then the preview venue stays off). */
export function hasLookdevEnvironment(): boolean {
  return Object.keys(LOOKDEV_PLUGINS).length > 0;
}

interface StageLike extends StageContext {
  sun?: import('three/webgpu').DirectionalLight;
  hemi?: import('three/webgpu').HemisphereLight;
  setRenderFn?(fn: (() => void) | null): void;
}

export interface PreviewVenueSpec {
  oval: OvalSpec;
  /** outward offset (from the kerb) of the track surface's outer edge */
  trackEdge: number;
  /** the lanes in play (the floodlights aim at them, the TV rail runs along them) */
  field: { x0: number; x1: number; y0: number; y1: number };
  eventId: string;
  entrants: readonly Entrant[];
}

export class PreviewVenue {
  readonly group = new Group();
  readonly u = createUniforms();
  readonly layout: BowlLayout;
  private post: BroadcastPost | null = null;
  private restore: (() => void)[] = [];
  private readonly disposables: { dispose(): void }[] = [];
  private readonly fieldCentre: Vector3;

  constructor(
    private readonly ctx: StageLike,
    readonly spec: PreviewVenueSpec,
  ) {
    this.group.name = 'track:preview-venue';
    this.layout = { oval: spec.oval, trackEdge: spec.trackEdge, boards: spec.trackEdge + 0.7, standFront: spec.trackEdge + 8 };
    const f = spec.field;
    this.fieldCentre = new Vector3((f.x0 + f.x1) / 2, (f.y0 + f.y1) / 2, 0.8);
  }

  build(): void {
    const { ctx, layout: L, u } = this;
    const o = L.oval;
    const scene = ctx.scene;
    const tier = ctx.tier;
    const keep = <T extends { dispose(): void }>(x: T): T => (this.disposables.push(x), x);
    const dbg = venueDebug();

    // ---- sky: deep navy, light-polluted horizon, clouds lit from below, a few stars -------
    const skyMat = keep(new MeshBasicNodeMaterial({ side: BackSide, depthWrite: false }));
    const dir = normalize(positionLocal);
    const h = dir.z.max(0);
    const cl = mx_noise_float(vec3(dir.xy.div(h.add(0.25)).mul(1.6), float(3.1))).mul(0.5).add(0.5);
    const cl2 = mx_noise_float(vec3(dir.xy.div(h.add(0.25)).mul(4.5), float(7.7))).mul(0.5).add(0.5);
    const clouds = smoothstep(0.45, 0.85, cl.mul(0.7).add(cl2.mul(0.3)));
    let sky = mix(vec3(0.028, 0.034, 0.05), vec3(0.003, 0.005, 0.011), smoothstep(0.0, 0.55, h));
    sky = sky.add(vec3(0.07, 0.055, 0.04).mul(smoothstep(0.35, 0.0, h)));
    sky = sky.add(vec3(0.04, 0.042, 0.05).mul(clouds).mul(smoothstep(0.02, 0.25, h)).mul(smoothstep(0.9, 0.3, h)));
    const star = step(0.9993, hash(floor(dir.mul(420)).dot(vec3(1, 157, 113)))).mul(smoothstep(0.25, 0.6, h)).mul(clouds.oneMinus());
    skyMat.colorNode = sky.add(vec3(0.6).mul(star));
    skyMat.fog = false;
    const skyMesh = new Mesh(keep(new SphereGeometry(900, 48, 24)), skyMat);
    skyMesh.position.set(o.cx, o.cy, 0);
    skyMesh.renderOrder = -10;
    skyMesh.name = 'venue:sky';
    this.group.add(skyMesh);

    // ---- concourse between the track and the stands --------------------------------------
    const grain = grainTextures();
    const wet = wetTexture();
    const groundMat = keep(new MeshStandardNodeMaterial());
    const pxy = positionLocal.xy;
    const gn = texture(grain.detail, pxy.div(1.3)).r;
    const gw = texture(wet, pxy.div(17)).r;
    groundMat.colorNode = lin('#2a2e36').mul(mix(float(0.8), float(1.1), gn)).mul(mix(float(1.0), float(0.8), smoothstep(0.5, 0.7, gw)));
    groundMat.roughnessNode = mix(float(0.92), float(0.7), smoothstep(0.55, 0.7, gw));
    groundMat.metalnessNode = float(0);
    const ground = new Mesh(keep(ovalRing(o, L.trackEdge - 0.02, L.standFront + 0.5, -0.004, { straightSteps: 2, arcSteps: 96 })), groundMat);
    ground.receiveShadow = true;
    ground.name = 'venue:concourse';
    this.group.add(ground);
    // TV camera rail behind the home-straight boards, with a tracking dolly parked on it
    {
      const yRail = o.cy - o.r - (L.boards + 1.9);
      const x0 = this.spec.field.x0 - 6;
      const x1 = this.spec.field.x1 + 6;
      const steel = keep(new MeshStandardNodeMaterial({ color: 0x8a9098, roughness: 0.35, metalness: 0.85 }));
      const dark = keep(new MeshStandardNodeMaterial({ color: 0x15171b, roughness: 0.55, metalness: 0.3 }));
      const railGeo = keep(new CylinderGeometry(0.022, 0.022, x1 - x0, 10).rotateZ(Math.PI / 2));
      for (const dy of [-0.31, 0.31]) {
        const rail = new Mesh(railGeo, steel);
        rail.position.set((x0 + x1) / 2, yRail + dy, 0.075);
        this.group.add(rail);
      }
      const n = Math.floor((x1 - x0) / 1.2);
      const sleepers = new InstancedMesh(keep(new BoxGeometry(0.05, 0.74, 0.05)), dark, n);
      const m = new Matrix4();
      for (let i = 0; i < n; i++) sleepers.setMatrixAt(i, m.makeTranslation(x0 + (i + 0.5) * 1.2, yRail, 0.028));
      sleepers.instanceMatrix.needsUpdate = true;
      sleepers.computeBoundingSphere();
      this.group.add(sleepers);
      const dolly = new Group();
      const base = new Mesh(keep(new BoxGeometry(1.3, 1.0, 0.28)), dark);
      base.position.z = 0.32;
      const post = new Mesh(keep(new CylinderGeometry(0.09, 0.12, 1.1, 16).rotateX(Math.PI / 2)), steel);
      post.position.z = 1.0;
      const body = new Mesh(keep(new BoxGeometry(0.55, 0.32, 0.34)), dark);
      body.position.set(0, 0.05, 1.68);
      const lensM = new Mesh(keep(new CylinderGeometry(0.11, 0.13, 0.5, 20)), dark);
      lensM.position.set(0, 0.45, 1.7);
      const hood = new Mesh(keep(new BoxGeometry(0.3, 0.12, 0.22)), dark);
      hood.position.set(0, -0.22, 1.72);
      for (const c of [base, post, body, lensM, hood]) {
        c.castShadow = true;
        dolly.add(c);
      }
      dolly.position.set(this.spec.field.x0 + (this.spec.field.x1 - this.spec.field.x0) * 0.62, yRail, 0);
      dolly.name = 'venue:dolly';
      this.group.add(dolly);
    }
    const under = new Mesh(keep(ovalDisk(o, L.standFront + 60, -0.03, 48)), keep(new MeshBasicNodeMaterial({ color: 0x07090d })));
    this.group.add(under);

    // ---- LED boards, stands, roof, screen -----------------------------------------------
    const content = boardContent(this.spec.eventId, this.spec.entrants);
    const boards = buildBoards(o, L.boards, L.trackEdge, content, u);
    this.disposables.push(boards);
    this.group.add(boards.group);
    const stands = buildStands(L, u, { ribbon: content.ribbon, screen: content.screen, ribbonLength: content.ribbonLength, lowDetail: tier === 'low' });
    this.disposables.push(stands);
    this.group.add(stands.group);
    if (dbg.has('nocrowd')) stands.group.getObjectByName('stand:crowd')!.visible = false;

    // ---- floodlight banks on the two long roofs --------------------------------------------
    const P = stands.profile;
    const f = this.spec.field;
    const span = f.x1 - f.x0;
    const fy = (f.y0 + f.y1) / 2;
    const bankZ = P.roof.zTop + 4.2;
    const dBank = P.roof.front + 1.2;
    const backS = 2 * o.a + Math.PI * o.r;
    const at = (s: number) => {
      const p = ovalPoint(o, s, dBank);
      return new Vector3(p.x, p.y, bankZ);
    };
    const xs = (x: number) => x - (o.cx - o.a);
    const bankDefs: { pos: Vector3; aim: Vector3; e: number; shadow: boolean; beam: number }[] = [
      { pos: at(xs(o.cx - 30)), aim: new Vector3(f.x0 + span * 0.2, fy - 1, 0), e: 1.55, shadow: true, beam: 0.06 },
      { pos: at(xs(o.cx + 30)), aim: new Vector3(f.x0 + span * 0.85, fy + 1.5, 0), e: 1.25, shadow: false, beam: 0.06 },
      { pos: at(backS + (o.a - 30)), aim: new Vector3(f.x0 + span * 0.72, fy - 2, 0), e: 0.85, shadow: tier === 'ultra', beam: 0.1 },
      { pos: at(backS + (o.a + 30)), aim: new Vector3(f.x0 + span * 0.12, fy - 2.5, 0), e: 0.7, shadow: false, beam: 0.09 },
    ];
    const banks: BankSpec[] = bankDefs.map((b) => ({
      pos: b.pos,
      aim: b.aim,
      intensity: b.e * b.pos.distanceToSquared(b.aim),
      castShadow: b.shadow && !dbg.has('noshadow'),
      beam: tier === 'low' || dbg.has('nobeams') ? 0 : b.beam,
    }));
    const flood = buildFloodlights(banks, u, tier);
    this.disposables.push(flood);
    this.group.add(flood.group);

    // cool back-rim from behind the far stand: separates the robots from the dark bowl
    const rim = new DirectionalLight(0x9fb8ff, 1.15);
    rim.position.set(this.fieldCentre.x + 8, o.cy + o.r + 60, 45);
    rim.target.position.copy(this.fieldCentre).setZ(0);
    if (dbg.has('norim')) rim.intensity = 0;
    this.group.add(rim, rim.target);

    // ---- haze + airlight, motes ----------------------------------------------------------
    // airlight sources per fragment: the four banks, plus roof-ring lamps on the higher tiers
    const haze = new Haze(dbg.has('noglow') ? 0 : tier === 'ultra' ? 12 : tier === 'high' ? 6 : 4);
    const glow: GlowSource[] = banks.map((b) => ({ pos: b.pos, color: new Color('#fff1dc'), intensity: 0.25, radius: 4 }));
    const ringN = Math.max(0, haze.sources - glow.length);
    const ringStep = Math.max(1, Math.floor(stands.lamps.length / Math.max(1, ringN)));
    for (let i = 0; i < ringN; i++) {
      const p = stands.lamps[(i * ringStep + Math.floor(ringStep / 2)) % stands.lamps.length];
      glow.push({ pos: p, color: new Color('#ffe8cc'), intensity: 0.04 * (8 / ringN), radius: 6 });
    }
    haze.setSources(dbg.has('noglow') ? [] : glow);
    const sceneN = scene as Scene & { fogNode?: unknown };
    const oldFogNode = sceneN.fogNode;
    if (!dbg.has('nofog')) sceneN.fogNode = haze.fogNode;
    this.restore.push(() => {
      sceneN.fogNode = oldFogNode;
    });
    const motesCount = dbg.has('nomotes') ? 0 : tier === 'ultra' ? 4000 : tier === 'high' ? 2600 : tier === 'medium' ? 1200 : 0;
    let motes: Sprite | null = null;
    if (motesCount > 0) {
      motes = createMotes(u, { count: motesCount, box: new Vector3(44, 44, 0), zMax: 16, size: 0.028, intensity: 1.6 });
      this.group.add(motes);
    }

    scene.add(this.group);

    // the planar track reflection renders layer 0 only: motes and beams (and, below ultra, the
    // crowd) live on layer 1, which the broadcast camera also sees
    const cam = ctx.camera;
    const camLayer1 = cam.layers.isEnabled(1);
    cam.layers.enable(1);
    this.restore.push(() => {
      if (!camLayer1) cam.layers.disable(1);
    });
    const reflectOff: (import('three/webgpu').Object3D | null)[] = [motes, ...flood.group.children.filter((c) => c.name.startsWith('flood:beam'))];
    // below ultra the puddles mirror the bright things only (robots, kit, boards, LED fascia,
    // lamps, screen, sky): the dark terraces, crowd, roof and concourse would cost a second full
    // stadium pass for a few percent of reflected light. They stay in the environment map.
    const reflectLite: (import('three/webgpu').Object3D | null)[] = [];
    if (tier !== 'ultra') {
      reflectLite.push(ground, under);
      for (const c of stands.group.children) if (!/fascia|lamp|screen/i.test(c.name)) reflectLite.push(c);
    }
    for (const o of reflectOff) o?.layers.set(1);

    // ---- stage lights: night re-light --------------------------------------------------------
    if (ctx.sun) {
      const s = ctx.sun;
      const old = { i: s.intensity, cs: s.castShadow };
      s.intensity = 0;
      s.castShadow = false;
      this.restore.push(() => {
        s.intensity = old.i;
        s.castShadow = old.cs;
      });
    }
    if (ctx.hemi) {
      const hl = ctx.hemi;
      const old = { c: hl.color.clone(), g: hl.groundColor.clone(), i: hl.intensity };
      hl.color.set(0x5a6f99);
      hl.groundColor.set(0x1a1410);
      hl.intensity = 0.12;
      this.restore.push(() => {
        hl.color.copy(old.c);
        hl.groundColor.copy(old.g);
        hl.intensity = old.i;
      });
    }
    const r = ctx.renderer;
    const oldTM = { tm: r.toneMapping, ex: r.toneMappingExposure };
    r.toneMapping = AgXToneMapping;
    r.toneMappingExposure = 1.12;
    const oldBg = scene.background;
    const oldFog = scene.fog;
    const oldEnv = scene.environment;
    const oldEnvI = scene.environmentIntensity;
    scene.background = new Color(0x03050a);
    scene.fog = null;
    this.restore.push(() => {
      r.toneMapping = oldTM.tm;
      r.toneMappingExposure = oldTM.ex;
      scene.background = oldBg;
      scene.fog = oldFog;
      scene.environment = oldEnv;
      scene.environmentIntensity = oldEnvI;
    });

    // ---- environment map of the venue itself (lamps, boards, crowd reflect in robots/track)
    if (!dbg.has('noenv')) {
      try {
        const envScene = new Scene() as Scene & { fogNode?: unknown };
        envScene.background = new Color(0x03050a);
        if (motes) motes.visible = false;
        flood.group.children.forEach((c) => {
          if (c.name.startsWith('flood:beam')) c.visible = false;
        });
        envScene.add(this.group);
        const pm = new PMREMGenerator(ctx.renderer);
        const rt = pm.fromScene(envScene, 0.015, 0.5, 1500, { size: 256, position: new Vector3(this.fieldCentre.x, this.fieldCentre.y - 2, 2.5) });
        scene.environment = rt.texture;
        scene.environmentIntensity = 0.55;
        this.disposables.push(rt, pm);
      } catch (err) {
        console.warn('[track] preview venue: environment map unavailable', err);
      } finally {
        scene.add(this.group);
        if (motes) motes.visible = true;
        flood.group.children.forEach((c) => {
          if (c.name.startsWith('flood:beam')) c.visible = true;
        });
      }
    }

    // the environment map above still saw the whole bowl; from here on the planar reflection
    // skips it
    for (const o of reflectLite) o?.layers.set(1);

    // ---- broadcast post -------------------------------------------------------------------
    if (ctx.setRenderFn && !dbg.has('nopost')) {
      try {
        const post = new BroadcastPost(ctx.renderer, scene, ctx.camera, tier, u);
        post.setFlareSources(banks.map((b, i) => ({ pos: b.pos, intensity: dbg.has('noflare') ? 0 : i >= 2 ? 1.0 : 0.8 })));
        this.post = post;
        ctx.setRenderFn(() => {
          this.preRender();
          post.render();
        });
        this.restore.push(() => ctx.setRenderFn?.(null));
      } catch (err) {
        console.warn('[track] preview venue: post pipeline unavailable', err);
      }
    }
    void vec2;
  }

  /** Broadcast time drives every animated venue effect. */
  update(T: number): void {
    this.u.T.value = T;
  }

  /** The occlusion cut runs while the camera is anywhere outside the track. */
  private preRender(): void {
    const cam = this.ctx.camera;
    const d = ovalDistance(this.layout.oval, cam.position.x, cam.position.y);
    this.u.tunnel.value = d > this.layout.trackEdge + 1.0 ? 1 : 0;
  }

  dispose(): void {
    this.restore.reverse().forEach((f) => f());
    this.restore = [];
    this.post?.dispose();
    this.post = null;
    this.disposables.forEach((d) => d.dispose());
    this.group.removeFromParent();
  }
}
