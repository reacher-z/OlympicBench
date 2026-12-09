// The swim: one above-ground glass tank per lane, built to the recorded geometry (tile floor
// with lane line and T-bars, glass side walls, coping, start wall with lane plate and touch
// pad, buoy lines on cables, exit end and ramp), a water volume per tank so swimmers read as
// in the water from outside, and one shared water surface (shared water module) over every
// tank, with GPU ripples from the swimmers, splashes, caustics and the underwater look.
import {
  Color,
  CylinderGeometry,
  Group,
  InstancedMesh,
  type Material,
  Matrix4,
  Mesh,
  Object3D,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  SphereGeometry,
  Vector3,
} from 'three/webgpu';
import { float, fract, mix, positionWorld, smoothstep, step, vec3 } from 'three/tsl';
import type { StageContext } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { concreteMaterial, emissiveMaterial, steelMaterial } from '../../stage/kit/materials';
import { Water } from '../../water';
import { Batch, boxGeo, chamferProfile, prismX, tubeGeo } from './geo';
import type { LegTimeline } from './legs';
import type { Course } from './layout';
import { glassEdgeMaterial, poolTileMaterial, tankGlassMaterial, wallTileMaterial, waterVolumeMaterial } from './materials';
import { lanePlate } from './textures';

export interface TankOptions {
  course: Course;
  ys: number[];
  colors: string[];
  tier: StageContext['tier'];
}

export class Tanks {
  readonly group = new Group();
  water: Water | null = null;
  private readonly materials: Material[] = [];
  private readonly disposables: { dispose(): void }[] = [];

  constructor(private readonly o: TankOptions) {
    this.group.name = 'tri:tanks';
  }

  build(ctx: StageContext, entrants: Entrant[], timelines: readonly LegTimeline[] = []): void {
    const { course: c, ys } = this.o;
    const t = c.tank;
    const keep = <M extends Material>(m: M): M => (this.materials.push(m), m);
    const tile = keep(poolTileMaterial());
    const lineMat = keep(new MeshStandardNodeMaterial({ color: new Color('#0b2a66'), roughness: 0.3 }));
    const glass = keep(tankGlassMaterial());
    const edge = keep(glassEdgeMaterial());
    const coping = keep(concreteMaterial({ color: '#d4d6d8', roughness: 0.38, scale: 2.6, stain: 0.12 }));
    const frame = keep(steelMaterial({ color: '#2b3038', roughness: 0.32, metalness: 0.85 }));
    const wallMat = keep(wallTileMaterial('#e6ebf0', '#8e98a3', 0.15));
    const stainless = keep(steelMaterial({ color: '#c9ced4', roughness: 0.18, metalness: 1.0 }));
    const grille = keep(new MeshStandardNodeMaterial({ metalness: 0.95, roughness: 0.28 }));
    {
      const slot = smoothstep(0.32, 0.38, fract(positionWorld.x.div(0.022)).sub(0.5).abs());
      grille.colorNode = mix(vec3(0.02, 0.025, 0.03), vec3(0.74, 0.77, 0.8), slot);
      grille.metalnessNode = mix(float(0.2), float(0.95), slot);
    }
    const lipLed = keep(emissiveMaterial('#4fdcff', 6));
    const pad = keep(new MeshStandardNodeMaterial({ color: new Color('#f2c200'), roughness: 0.45 }));
    const ramp = keep(new MeshStandardNodeMaterial({ color: new Color('#173f6b'), roughness: 0.8 }));
    const led = keep(emissiveMaterial('#39d6ff', 9));
    const lamp = keep(emissiveMaterial('#d8f6ff', 26));
    const b = new Batch();
    const x0 = t.x0;
    const x1 = t.x1;
    const gy = c.glassY;
    const gh = c.glassHalf;
    const cz0 = c.copingZ - c.copingHalfH;
    const cz1 = c.copingZ + c.copingHalfH;
    const cy0 = c.copingY - c.copingHalfW;
    const cy1 = c.copingY + c.copingHalfW;
    const plates: Mesh[] = [];

    ys.forEach((ly, i) => {
      // floor tiles, lane line and T-bars (recorded positions)
      b.add('floor', tile, new PlaneGeometry(x1 - x0, t.y1 - t.y0).translate((x0 + x1) / 2, ly, t.z0 + 0.002), false);
      b.add('line', lineMat, boxGeo(1.0, 11.0, ly - 0.11, ly + 0.11, 0.002, 0.008), false);
      for (const x of c.tbarX) b.add('line', lineMat, boxGeo(x - 0.11, x + 0.11, ly - 0.46, ly + 0.46, 0.002, 0.008), false);
      for (const s of [-1, 1]) {
        const y = ly + s * gy;
        // glass side wall (the pane) and its visible edge on top
        b.add('glass', glass, boxGeo(x0, x1, y - gh, y + gh, 0.02, c.glassTop), false);
        b.add('edge', edge, boxGeo(x0, x1, y - gh, y + gh, c.glassTop - 0.03, c.glassTop), false);
        // coping: precast with chamfered top edges, an overflow grille on its water face and a
        // recessed LED strip under the outer lip
        const ca = ly + s * cy0;
        const cb = ly + s * cy1;
        b.add('coping', coping, prismX(x0 - 0.02, x1 + 0.1, chamferProfile(Math.min(ca, cb), Math.max(ca, cb), cz0, cz1, 0.03)));
        b.add('grille', grille, boxGeo(x0, x1, ca - s * 0.004 - 0.002, ca - s * 0.004 + 0.002, c.waterZ - 0.01, cz0), false);
        b.add('lipled', lipLed, boxGeo(x0, x1 + 0.08, cb - s * 0.035 - 0.006, cb - s * 0.035 + 0.006, cz0 - 0.014, cz0 - 0.004), false);
        // steel frame: base channel, mullion posts outside the glass, top rail under the coping
        const yo = y + s * (gh + 0.035);
        b.add('frame', frame, boxGeo(x0 - 0.05, x1 + 0.1, yo - 0.05, yo + 0.05, 0, 0.12));
        for (let x = x0; x <= x1 + 1e-6; x += (x1 - x0) / 6) b.add('frame', frame, boxGeo(x - 0.035, x + 0.035, yo - 0.03, yo + 0.03, 0.12, cz0));
        // LED strip along the base, and pool lights behind the glass
        b.add('led', led, boxGeo(x0, x1 + 0.08, yo + s * 0.05 - 0.006, yo + s * 0.05 + 0.006, 0.05, 0.075), false);
        for (let x = x0 + 1.6; x < x1 - 1; x += 3.0) {
          const disc = new CylinderGeometry(0.09, 0.09, 0.01, 18);
          disc.translate(x, y - s * (gh + 0.006), 0.62);
          b.add('lamp', lamp, disc, false);
        }
      }
      // start wall (glazed tiles, chamfered top) with touch pad and grab handles at the water
      const sw = c.startWall;
      b.add('wall', wallMat, boxGeo(sw.x0, sw.x1, ly + sw.y0, ly + sw.y1, sw.z0, sw.z1 - 0.04));
      b.add('coping', coping, prismX(sw.x0, sw.x1, chamferProfile(ly + sw.y0, ly + sw.y1, sw.z1 - 0.04, sw.z1, 0.02)));
      b.add('pad', pad, boxGeo(sw.x1, sw.x1 + 0.02, ly - 0.9, ly + 0.9, 0.55, 1.5), false);
      for (const hy of [-0.45, 0.45]) {
        const xh = sw.x1 - 0.06;
        const a = new Vector3(xh, ly + hy - 0.12, sw.z1);
        const bb = new Vector3(xh, ly + hy + 0.12, sw.z1);
        b.add('stainless', stainless, tubeGeo(a, a.clone().setZ(sw.z1 + 0.16), 0.016));
        b.add('stainless', stainless, tubeGeo(bb, bb.clone().setZ(sw.z1 + 0.16), 0.016));
        b.add('stainless', stainless, tubeGeo(a.clone().setZ(sw.z1 + 0.16), bb.clone().setZ(sw.z1 + 0.16), 0.016));
      }
      // exit end wall (steel, under the ramp) with coping
      b.add('frame', frame, boxGeo(x1, x1 + 0.08, ly + t.y0 - 0.04, ly + t.y1 + 0.04, 0, cz0));
      b.add('coping', coping, boxGeo(x1 + 0.02, x1 + 0.12, ly + t.y0, ly + t.y1, cz0, cz1));
      // exit ramp, as recorded (pitched slab)
      {
        const r = c.ramp;
        const g = boxGeo(-r.hx, r.hx, -r.hy, r.hy, -r.hz, r.hz);
        g.rotateY(r.pitch);
        g.translate(r.x, ly, r.z);
        b.add('ramp', ramp, g);
        // stainless handrails down both sides of the ramp
        const ux = Math.cos(r.pitch);
        const uz = -Math.sin(r.pitch);
        for (const sy of [-1, 1]) {
          const y = ly + sy * (r.hy - 0.12);
          const top = new Vector3(r.x - ux * (r.hx - 0.06), y, r.z - uz * (r.hx - 0.06) + r.hz);
          const bot = new Vector3(r.x + ux * (r.hx - 0.06), y, r.z + uz * (r.hx - 0.06) + r.hz);
          const h = 0.9;
          b.add('stainless', stainless, tubeGeo(top.clone().setZ(top.z + h), bot.clone().setZ(bot.z + h), 0.022));
          b.add('stainless', stainless, tubeGeo(top, top.clone().setZ(top.z + h), 0.02));
          b.add('stainless', stainless, tubeGeo(bot, bot.clone().setZ(bot.z + h), 0.02));
          b.add('stainless', stainless, tubeGeo(top.clone().setZ(top.z + h * 0.5), bot.clone().setZ(bot.z + h * 0.5), 0.014));
        }
      }
      // lane number painted on the start wall's outer face
      const plateMat = keep(new MeshStandardNodeMaterial({ transparent: true, roughness: 0.45, metalness: 0 }));
      const tex = lanePlate(i + 1, this.o.colors[i] ?? '#ffffff');
      this.disposables.push(tex);
      plateMat.map = tex;
      plateMat.polygonOffset = true;
      plateMat.polygonOffsetFactor = -2;
      plateMat.polygonOffsetUnits = -2;
      const plate = new Mesh(new PlaneGeometry(1.0, 1.0).rotateX(Math.PI / 2).rotateZ(-Math.PI / 2), plateMat);
      plate.position.set(sw.x0 - 0.002, ly, 0.8);
      plate.name = 'tri:lane-plate';
      plates.push(plate);
    });
    this.group.add(...b.build('tri:tank'), ...plates);

    // buoy lines: cables and buoys (instanced), floating on the recorded lines
    const cableMat = keep(new MeshStandardNodeMaterial({ color: new Color('#e8ecef'), roughness: 0.4, metalness: 0.2 }));
    const cable = new CylinderGeometry(0.012, 0.012, x1 - x0, 6).rotateZ(Math.PI / 2).translate((x0 + x1) / 2, 0, 0);
    const buoyGeo = new SphereGeometry(1, 14, 8).scale(0.17, 0.062, 0.062);
    this.disposables.push(cable, buoyGeo);
    const buoyMat = keep(new MeshStandardNodeMaterial({ roughness: 0.35, metalness: 0 }));
    const buoys = c.buoys.length ? c.buoys : [];
    const nB = buoys.length * ys.length;
    const inst = new InstancedMesh(buoyGeo, buoyMat, Math.max(1, nB));
    const m4 = new Matrix4();
    const red = new Color('#e3262b');
    const white = new Color('#f2f4f7');
    let k = 0;
    for (const ly of ys) {
      for (const s of [-1, 1]) {
        const cm = new Mesh(cable, cableMat);
        cm.position.set(0, ly + s * c.buoyY, c.waterZ + 0.005);
        cm.name = 'tri:cable';
        this.group.add(cm);
      }
      for (const bu of buoys) {
        m4.makeTranslation(bu.x, ly + bu.y, c.waterZ + 0.012);
        inst.setMatrixAt(k, m4);
        inst.setColorAt(k, bu.red ? red : white);
        k++;
      }
    }
    inst.count = k;
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    inst.computeBoundingSphere();
    inst.name = 'tri:buoys';
    inst.castShadow = true;
    this.group.add(inst);

    // water volumes (from outside the glass)
    for (const ly of ys) {
      const min = new Vector3(x0, ly + t.y0, t.z0);
      const max = new Vector3(x1, ly + t.y1, c.waterZ - 0.004);
      const vm = keep(waterVolumeMaterial({ min, max }));
      const parts: PlaneGeometry[] = [];
      const len = x1 - x0;
      const h = max.z - min.z;
      const w = max.y - min.y;
      // y faces (behind the glass), x faces (start wall side and exit end), outward normals
      parts.push(new PlaneGeometry(len, h).rotateX(Math.PI / 2).translate((x0 + x1) / 2, max.y, (min.z + max.z) / 2));
      parts.push(new PlaneGeometry(len, h).rotateX(-Math.PI / 2).translate((x0 + x1) / 2, min.y, (min.z + max.z) / 2));
      parts.push(new PlaneGeometry(w, h).rotateX(Math.PI / 2).rotateZ(-Math.PI / 2).translate(max.x, (min.y + max.y) / 2, (min.z + max.z) / 2));
      parts.push(new PlaneGeometry(w, h).rotateX(Math.PI / 2).rotateZ(Math.PI / 2).translate(min.x, (min.y + max.y) / 2, (min.z + max.z) / 2));
      const b2 = new Batch();
      for (const p of parts) b2.add('v', vm, p, false);
      const [mesh] = b2.build('tri:water-volume');
      mesh.receiveShadow = false;
      mesh.renderOrder = 2;
      this.group.add(mesh);
    }

    // the shared water surface over every tank
    const yMin = Math.min(...ys) + t.y0;
    const yMax = Math.max(...ys) + t.y1;
    const rect = { minX: x0, maxX: x1, minY: yMin, maxY: yMax };
    const damp: number[] = [];
    for (const ly of ys) damp.push(ly - c.buoyY, ly + c.buoyY, ly + t.y1 + 0.02, ly + t.y0 - 0.02);
    const water = new Water(ctx, { level: c.waterZ, floorZ: t.z0, rect, tier: this.o.tier, dampLinesY: damp });
    // only swimmers disturb the water: a robot on the course is below the water line too
    water.bind(entrants.map((e, i) => (timelines[i] ? swimmerOnly(e, timelines[i]) : e)));
    // three's reflectors share one placeholder target that each reflector's setup resizes to its
    // own scale; two scales flip it back and forth (a destroyed texture in a queued submit), so
    // the underside mirror renders at the same scale as the top one
    type Refl = { reflector?: { resolutionScale: number } } | null;
    const above = water.surface.reflectorNode as Refl;
    const below = water.surface.reflectorBelow as Refl;
    if (above?.reflector && below?.reflector) below.reflector.resolutionScale = above.reflector.resolutionScale;
    water.surface.skyColor.value.setRGB(0.02, 0.035, 0.07);
    water.surface.scatterGain.value = 0.9;
    // caustics only inside the tanks (the course outside is below the water line too)
    type Vec = ReturnType<typeof vec3>;
    const light = water.causticsLight.light as unknown as { colorNode?: Vec };
    if (light.colorNode) {
      const p = positionWorld;
      const inY = ys.map((ly) => step(ly + t.y0, p.y).mul(step(p.y, ly + t.y1))).reduce((a, b) => a.add(b));
      const inX = step(x0, p.x).mul(step(p.x, x1));
      light.colorNode = light.colorNode.mul(inX.mul(inY.min(1))) as unknown as Vec;
    }
    this.water = water;
    this.group.add(water.group);
  }

  update(T: number, dt: number): void {
    this.water?.update(T, dt);
  }

  dispose(): void {
    this.water?.dispose();
    this.water = null;
    this.group.traverse((o) => {
      const m = o as Mesh;
      if (m.isMesh) m.geometry?.dispose();
    });
    for (const m of this.materials) m.dispose();
    for (const d of this.disposables) d.dispose();
    this.group.removeFromParent();
  }
}

/**
 * The water interactor's view of an entrant: poses snap to their side of a teleport, and once
 * the swim is over the robot is lifted far above the surface, so the bike and the run never
 * make ripples, splashes or bubbles (the teleport itself reads as a discontinuity).
 */
function swimmerOnly(e: Entrant, tl: LegTimeline): Entrant {
  e.root.updateMatrixWorld(true);
  const lane = e.root.matrixWorld.clone();
  const lifted = new Matrix4().makeTranslation(0, 0, 500).multiply(lane);
  const swimEnd = tl.disc[0] ?? Number.POSITIVE_INFINITY;
  const root = new Object3D();
  root.matrixAutoUpdate = false;
  root.matrixWorldAutoUpdate = false;
  root.matrixWorld.copy(lane);
  const proxy = {
    kin: e.kin,
    replay: e.replay,
    root,
    localTime(T: number): number {
      root.matrixWorld.copy(T >= swimEnd ? lifted : lane);
      return tl.snapLocal(e.localTime(T));
    },
  };
  return proxy as unknown as Entrant;
}
