// Night-final light for the jumps field (long jump, high jump, pole vault).
//
// The venue lights the whole infield evenly; a floodlit final reads as pools of light on the
// competition areas, athletes carved out by hard back light, and floodlit air. This rig,
// local to the jumps field:
//   - a light balance while the field is on air: the venue's flat fill (sky light, the
//     environment, the bowl front light) drops to a fraction so the athletes keep a real
//     key-to-fill ratio (restored on dispose);
//   - a ground falloff decal: darkens the venue ground outside each lane's pool (soft
//     rounded-rect edges, dark seams between lanes, brightest where the lane's lamp is aimed)
//     and fades back to the venue's own level far away; its strength adapts to the venue's
//     measured light level;
//   - practical lights from the roof ring: a warm key from the main-stand side and two cool
//     back lights over the far side that rim heads, shoulders and limbs; their cones stop
//     short of the camera side so they never mirror into the main-stand cameras;
//   - floodlit air: a haze volume integrated along each view ray to the scene depth (veils
//     the far stands, thins with height), one shaft per lane from a roof lamp on a far
//     diagonal landing on that lane's landing area, a bank of soft haze between the field
//     and the far stand, and dust motes drifting in the pools (faded near the lens).
// Everything is additive or alpha-blended and runs on both backends.
import {
  BackSide,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Group,
  HemisphereLight,
  type Light,
  InstancedBufferAttribute,
  type InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  type Object3D,
  PlaneGeometry,
  type Scene,
  SpotLight,
  SphereGeometry,
  Sprite,
  SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import {
  abs,
  atan,
  cameraFar,
  cameraNear,
  cameraPosition,
  dot,
  exp,
  float,
  instancedBufferAttribute,
  length,
  max,
  min,
  mx_noise_float,
  normalView,
  normalize,
  positionLocal,
  positionView,
  positionWorld,
  perspectiveDepthToViewZ,
  pow,
  select,
  smoothstep,
  time,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  viewportDepthTexture,
} from 'three/tsl';
import { softParticles } from 'three/examples/jsm/tsl/utils/SoftParticles.js';
import type { QualityTier } from '../../core/types';
import { createMotes } from '../../stage/kit/atmosphere';
import { makeAdditive } from '../../stage/kit/materials';
import type { N } from './materials';

export interface PoolRect {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  /** world x the pool's shaft lands on (default: a little past the pool centre) */
  ax?: number;
}

export interface NightRigOptions {
  /** world rect of the whole field of play */
  field: PoolRect;
  /** world rects of the lit competition areas (one or more per lane) */
  pools: PoolRect[];
  tier: QualityTier;
  /** height the athletes' action happens at (aim point) */
  actionZ?: number;
  /** soft edge of a pool (m) */
  soft?: number;
  /** ground irradiance the dark infield settles at (venue light units) */
  darkLevel?: number;
  /** strongest darkening the decal may apply (0..1) */
  maxDark?: number;
}

const MAX_POOLS = 16;

/** Look-dev switch: `#...&jn=decal,lights,beams,haze,motes` hides those parts of the rig. */
function hidden(): Set<string> {
  try {
    const m = /[#&]jn=([^&]*)/.exec(globalThis.location?.hash ?? '');
    return new Set(m ? decodeURIComponent(m[1]).split(',') : []);
  } catch {
    return new Set();
  }
}
const KEY_COLOR = new Color('#ffe2bd');
const RIM_COLOR = new Color('#dce8ff');
const _m = new Matrix4();
const _p = new Vector3();
const _a = new Vector3();
const _b = new Vector3();

/** Rounded-rect signed distance (negative inside) of world xy to a pool. */
function poolSdf(p: N, r: PoolRect, round: number): N {
  const cx = (r.x0 + r.x1) / 2;
  const cy = (r.y0 + r.y1) / 2;
  const hx = Math.max(0.01, (r.x1 - r.x0) / 2 - round);
  const hy = Math.max(0.01, (r.y1 - r.y0) / 2 - round);
  const q = abs(p.sub(vec2(cx, cy))).sub(vec2(hx, hy));
  return length(max(q, vec2(0, 0))).add(min(max(q.x, q.y), float(0))).sub(round);
}

export class NightRig {
  readonly group = new Group();
  /** 0..1 darkening outside the pools (set from the venue's light level) */
  readonly dark = uniform(0);
  /** key / rim light multipliers (look tuning) */
  readonly key: SpotLight;
  readonly rim: SpotLight[] = [];
  private readonly owned: { dispose(): void }[] = [];
  private readonly beams: Mesh[] = [];
  private readonly fieldCenter: Vector3;
  private readonly opts: Required<Omit<NightRigOptions, 'tier'>> & { tier: QualityTier };
  private placed = false;
  private tries = 0;
  private lastMeasure = -1;
  private readonly off: Set<string>;

  constructor(o: NightRigOptions) {
    this.opts = { actionZ: 1, soft: 1.7, darkLevel: 0.75, maxDark: 0.8, ...o };
    const f = o.field;
    this.fieldCenter = new Vector3((f.x0 + f.x1) / 2, (f.y0 + f.y1) / 2, 0);
    this.group.name = 'jumps:night-rig';
    this.off = hidden();
    const decal = this.falloffDecal();
    decal.visible = !this.off.has('decal');
    this.group.add(decal);

    // practical lights (placed on the venue's roof lamps in update(); defaults until then)
    this.key = new SpotLight(KEY_COLOR, 0.85, 0, 0.3, 0.75, 0);
    this.key.castShadow = false;
    this.key.name = 'jumps:key';
    this.group.add(this.key, this.key.target);
    // back lights low over the far side: a bright cool edge on heads, shoulders and limbs
    // for every camera on the main-stand side (about twice the key on the athlete)
    const rims = o.tier === 'low' ? 1 : 2;
    for (let i = 0; i < rims; i++) {
      const s = new SpotLight(RIM_COLOR, (i === 0 ? 1.6 : 1.15) * (rims === 1 ? 1.4 : 1), 0, 0.3, 0.6, 0);
      s.castShadow = false;
      s.name = `jumps:rim:${i}`;
      this.rim.push(s);
      this.group.add(s, s.target);
    }
    for (const l of [this.key, ...this.rim]) l.visible = !this.off.has('lights');
    this.placeLights(null);

    if (!this.off.has('volume')) this.group.add(this.hazeVolume());
    if (o.tier !== 'low') {
      if (!this.off.has('haze')) this.group.add(this.hazeBank());
      const motes = createMotes({
        count: o.tier === 'ultra' ? 900 : o.tier === 'high' ? 600 : 300,
        min: new Vector3(f.x0 - 4, f.y0 - 3, 0.15),
        max: new Vector3(f.x1 + 4, f.y1 + 8, 7),
        color: new Color('#fff1dc'),
        size: 0.035,
        intensity: 3.2,
      });
      // a mote drifting past the lens would bloom into a big bokeh disc: fade it out
      const mm = motes.material as SpriteNodeMaterial;
      mm.colorNode = (mm.colorNode as N).mul(smoothstep(2.0, 5.0, positionWorld.sub(cameraPosition).length()));
      motes.name = 'jumps:motes';
      motes.visible = !this.off.has('motes');
      this.owned.push(motes.material as SpriteNodeMaterial);
      this.group.add(motes);
    }
  }

  // ---------------------------------------------------------------------- decal

  /** Ground falloff: black, alpha = darkening; pools cut out with soft rounded edges. */
  private falloffDecal(): Mesh {
    const { field, pools, soft } = this.opts;
    const margin = 140;
    const w = field.x1 - field.x0 + 2 * margin;
    const h = field.y1 - field.y0 + 2 * margin;
    const geo = new PlaneGeometry(w, h).translate(this.fieldCenter.x, this.fieldCenter.y, 0.0035);
    const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    const p: N = positionWorld.xy;
    let lit: N = float(0);
    for (const r of pools.slice(0, MAX_POOLS)) {
      const d = poolSdf(p, r, 0.9);
      // brightest where the lane's lamp is aimed (its landing area), a third down at the
      // pool's ends, so the turf inside a pool still reads as a pool of light up close
      const ax = r.ax ?? (r.x0 + r.x1) / 2;
      const cy = (r.y0 + r.y1) / 2;
      const rx = Math.max(ax - r.x0, r.x1 - ax) * 1.05;
      const ry = ((r.y1 - r.y0) / 2) * 1.7;
      const e = length(p.sub(vec2(ax, cy)).div(vec2(rx, ry)));
      const centre = float(1).sub(smoothstep(0.15, 1.0, e).mul(0.34));
      lit = max(lit, float(1).sub(smoothstep(-0.25, soft, d)).mul(centre));
    }
    // the field as a whole sits in a softer, wider spill of light
    const spill = float(1).sub(smoothstep(-2, 9, poolSdf(p, field, 3))).mul(0.22);
    lit = max(lit, spill);
    // radial return to the venue's own level far from the field
    const halfDiag = Math.hypot(field.x1 - field.x0, field.y1 - field.y0) / 2;
    const r = length(p.sub(vec2(this.fieldCenter.x, this.fieldCenter.y)));
    const far = float(1).sub(smoothstep(halfDiag + 48, halfDiag + 115, r));
    // light falloff is never perfectly smooth: broad mottling from overlapping lamp beams
    const mottle = mx_noise_float(vec3(p.mul(0.11), 3.7)).mul(0.16).add(1);
    const a = this.dark.mul(float(1).sub(lit)).mul(far).mul(mottle).clamp(0, 0.9);
    m.colorNode = vec3(0, 0, 0);
    m.opacityNode = a;
    m.polygonOffset = true;
    m.polygonOffsetFactor = -1;
    m.polygonOffsetUnits = -2;
    m.name = 'jumps:falloff';
    this.owned.push(m, geo);
    const mesh = new Mesh(geo, m);
    mesh.name = 'jumps:falloff';
    mesh.renderOrder = -2;
    mesh.frustumCulled = false;
    mesh.receiveShadow = false;
    mesh.castShadow = false;
    mesh.userData.noShadow = true;
    return mesh;
  }

  // ---------------------------------------------------------------------- lights

  /** Roof lamps of the venue on the near (camera, -y) and far (+y) side of the field. */
  private findRoofLamps(scene: Scene): { near: Vector3[]; far: Vector3[]; ring: Vector3[] } | null {
    let lens: InstancedMesh | null = null;
    scene.traverse((o: Object3D) => {
      if (!lens && o.name === 'lamps:lens' && (o as InstancedMesh).isInstancedMesh) lens = o as InstancedMesh;
    });
    if (!lens) return null;
    const L = lens as InstancedMesh;
    L.updateMatrixWorld();
    const f = this.opts.field;
    const near: Vector3[] = [];
    const far: Vector3[] = [];
    const ring: Vector3[] = [];
    for (let i = 0; i < L.count; i++) {
      L.getMatrixAt(i, _m);
      _p.setFromMatrixPosition(_m).applyMatrix4(L.matrixWorld);
      // roof ring lamps only (the towers are far higher)
      if (_p.z < 18 || _p.z > 70) continue;
      ring.push(_p.clone());
      if (Math.abs(_p.x - this.fieldCenter.x) > 45) continue;
      if (_p.y > f.y1 + 20) far.push(_p.clone());
      else if (_p.y < f.y0 - 8) near.push(_p.clone());
    }
    if (!far.length) return null;
    return { near, far, ring };
  }

  /** Lamp of `list` nearest to world x `x` (averaged with its neighbours). */
  private lampNear(list: Vector3[], x: number, out: Vector3, k = 4): Vector3 | null {
    if (!list.length) return null;
    const sorted = [...list].sort((a, b) => Math.abs(a.x - x) - Math.abs(b.x - x)).slice(0, k);
    out.set(0, 0, 0);
    for (const v of sorted) out.add(v);
    return out.divideScalar(sorted.length);
  }

  private placeLights(lamps: { near: Vector3[]; far: Vector3[]; ring: Vector3[] } | null): void {
    const f = this.opts.field;
    const c = this.fieldCenter;
    const az = this.opts.actionZ;
    const span = Math.hypot(f.x1 - f.x0, f.y1 - f.y0) / 2;
    // key: main-stand roof, aimed into the middle of the field
    const kp = (lamps && this.lampNear(lamps.near, c.x - 6, _a)) ?? _a.set(c.x - 8, f.y0 - 34, 38);
    this.key.position.copy(kp);
    this.key.target.position.set(c.x, c.y, 0);
    this.key.angle = Math.min(0.6, Math.atan((span + 6) / kp.distanceTo(this.key.target.position)));
    // back lights over the far side (~28 deg above the field centre), either side of it, so
    // they rim heads, shoulders and limbs for the main-stand cameras; high enough that their
    // mirror image on the ground stays below the low broadcast cameras' frames
    const xs = [c.x - (f.x1 - f.x0) * 0.35, c.x + (f.x1 - f.x0) * 0.45];
    this.rim.forEach((s, i) => {
      const back = f.y1 - c.y + 20;
      s.position.set(xs[i] ?? c.x, c.y + back, back * Math.tan(0.49));
      s.target.position.set(c.x + (i === 0 ? -1 : 2), c.y - 2, az * 0.6);
      // the cone covers the field's x span but stops short of the ground on the camera
      // side (a low back light there mirrors straight into the main-stand cameras)
      _a.copy(s.target.position).sub(s.position).normalize();
      const off = (x: number, y: number, z: number) => _a.angleTo(_b.set(x, y, z).sub(s.position));
      s.angle = Math.min(0.8, Math.max(off(f.x0 - 1, c.y, 1), off(f.x1 + 1, c.y, 1), off(c.x, f.y0 - 1.5, 0)));
      s.penumbra = 0.5;
      // and its reach ends well short of the track's kerb on the camera side (a white face
      // turned straight at it): a smooth distance cutoff past the near lanes
      s.distance = s.position.distanceTo(_b.set(c.x, Math.max(f.y0 - 18, c.y - 33), 0));
    });
    for (const l of [this.key, ...this.rim]) l.target.updateMatrixWorld();
    // one shaft per lane from a roof lamp toward the far ends of the roof (alternating east
    // and west, fanned per lane): the main-stand cameras see every shaft side-on instead of
    // end-on, and each lands on its lane's landing area
    const shafts: { apex: Vector3; tgt: Vector3 }[] = [];
    this.opts.pools.forEach((r, i) => {
      const px = r.ax ?? (r.x0 + r.x1) / 2 + (r.x1 - r.x0) * 0.12;
      const py = (r.y0 + r.y1) / 2;
      const k = Math.floor(i / 2);
      const phi = ((i % 2 === 0 ? 30 + 8 * k : 150 - 8 * k) * Math.PI) / 180;
      let apex: Vector3 | null = null;
      let best = Infinity;
      for (const q of lamps?.ring ?? []) {
        const d = Math.abs(Math.atan2(Math.sin(Math.atan2(q.y - c.y, q.x - c.x) - phi), Math.cos(Math.atan2(q.y - c.y, q.x - c.x) - phi)));
        if (d < best) {
          best = d;
          apex = q;
        }
      }
      apex ??= new Vector3(c.x + Math.cos(phi) * 80, c.y + Math.sin(phi) * 80, 37);
      shafts.push({ apex: apex.clone(), tgt: new Vector3(px, py, 0) });
    });
    this.buildBeams(shafts);
  }

  /** Visible shafts through the haze: thin at the lamp, soft against the ground. */
  private buildBeams(shafts: { apex: Vector3; tgt: Vector3 }[]): void {
    for (const b of this.beams.splice(0)) {
      b.removeFromParent();
      b.geometry.dispose();
      (b.material as MeshBasicNodeMaterial).dispose();
    }
    if (this.opts.tier === 'low' || this.off.has('beams')) return;
    shafts.forEach(({ apex, tgt }, i) => {
      const dir = tgt.clone().sub(apex);
      const len = dir.length() * 1.03;
      dir.normalize();
      const r0 = 0.3;
      const r1 = 2.2;
      const geo = new CylinderGeometry(r0, r1, len, 40, 1, true).translate(0, -len / 2, 0);
      const mat = makeAdditive(new MeshBasicNodeMaterial());
      const k = uniform(this.opts.tier === 'ultra' ? 0.12 : 0.105);
      const col = uniform(RIM_COLOR.clone().lerp(new Color('#fff4e2'), 0.5));
      const t: N = positionLocal.y.negate().div(len).clamp(0, 1);
      const ang = atan(positionLocal.z, positionLocal.x);
      const viewDir = normalize(positionView.negate());
      const facing = abs(dot(normalize(normalView), viewDir));
      const s1 = mx_noise_float(vec3(ang.mul(3.0), t.mul(3.0).sub(time.mul(0.03)), float(i * 3.1))).mul(0.5).add(0.5);
      const s2 = mx_noise_float(vec3(ang.mul(9.0), t.mul(6.0).add(time.mul(0.02)), float(i * 1.7 + 5))).mul(0.5).add(0.5);
      const streaks = s1.mul(0.6).add(s2.mul(0.4)).mul(1.4).add(0.2);
      // faint high up (thin haze), densest in the low haze over the field
      const along = smoothstep(0.05, 0.7, t);
      const low = smoothstep(16, 1, positionWorld.z).mul(0.85).add(0.15);
      const ground = softParticles({ opacity: float(1), distance: 1.8, contrast: 1.2 });
      // a shaft never washes over a camera standing in or beside it
      const toCam = positionWorld.sub(cameraPosition);
      const nearCam = smoothstep(2.5, 9, length(toCam));
      // looking up or down the shaft's axis would stack its whole length into one bright
      // column: it fades out toward that view
      const along2 = abs(dot(normalize(toCam), vec3(dir.x, dir.y, dir.z)));
      const axial = float(1).sub(smoothstep(0.55, 0.9, along2));
      // a camera standing in or right beside the cone sees its walls as hard bright columns:
      // the whole shaft fades out while the lens is within a few meters of it
      const A = vec3(apex.x, apex.y, apex.z);
      const D = vec3(dir.x, dir.y, dir.z);
      const rel = cameraPosition.sub(A);
      const tc = dot(rel, D).clamp(0, len);
      const dAxis = length(rel.sub(D.mul(tc)));
      const rc = float(r0).add(tc.div(len).mul(r1 - r0));
      const inside = smoothstep(rc.add(1.5), rc.add(7), dAxis);
      mat.colorNode = vec4(col.mul(k).mul(pow(facing, float(2.0))).mul(along).mul(low).mul(streaks).mul(ground).mul(nearCam).mul(axial).mul(inside), 1);
      const mesh = new Mesh(geo, mat);
      mesh.position.copy(apex);
      mesh.quaternion.setFromUnitVectors(new Vector3(0, -1, 0), dir);
      mesh.renderOrder = 9;
      mesh.frustumCulled = false;
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      mesh.userData.noShadow = true;
      mesh.name = `jumps:shaft:${i}`;
      this.beams.push(mesh);
      this.group.add(mesh);
    });
  }

  // ---------------------------------------------------------------------- haze

  /** Big soft haze puffs between the field and the far stand (camera-facing, additive). */
  private hazeBank(): Sprite {
    const f = this.opts.field;
    const n = this.opts.tier === 'ultra' ? 40 : 28;
    const data = new Float32Array(n * 4);
    let s = 1234567;
    const rnd = () => {
      s = (Math.imul(s, 1103515245) + 12345) >>> 0;
      return s / 4294967296;
    };
    for (let i = 0; i < n; i++) {
      data[i * 4] = f.x0 - 14 + rnd() * (f.x1 - f.x0 + 28);
      data[i * 4 + 1] = f.y1 + 5 + rnd() * 30;
      data[i * 4 + 2] = 1.8 + rnd() * 4.5;
      data[i * 4 + 3] = 7 + rnd() * 7;
    }
    const attr = new InstancedBufferAttribute(data, 4);
    const p = instancedBufferAttribute(attr) as N;
    const mat = makeAdditive(new SpriteNodeMaterial());
    mat.positionNode = p.xyz;
    mat.scaleNode = vec2(p.w.mul(1.6), p.w);
    const q: N = uv().sub(0.5).mul(2);
    const radial = smoothstep(1.0, 0.15, length(q));
    const seed = p.x.mul(0.37).add(p.y.mul(0.11));
    const wisp = mx_noise_float(vec3(q.mul(1.6).add(vec2(seed, time.mul(0.015))), time.mul(0.02).add(seed))).mul(0.5).add(0.5);
    const wisp2 = mx_noise_float(vec3(q.mul(4.0).sub(vec2(time.mul(0.03), seed)), seed.add(7))).mul(0.5).add(0.5);
    const dens = radial.mul(radial).mul(wisp.mul(0.75).add(wisp2.mul(0.25)));
    const soft = softParticles({ opacity: float(1), distance: 3.5, contrast: 1.2 });
    const k = uniform(this.opts.tier === 'ultra' ? 0.022 : 0.02);
    const c = uniform(new Color('#cfd8ea'));
    mat.colorNode = vec4(c.mul(k).mul(dens).mul(soft), 1);
    this.owned.push(mat);
    const sprite = new Sprite(mat);
    sprite.count = n;
    sprite.frustumCulled = false;
    sprite.renderOrder = 8;
    sprite.name = 'jumps:haze';
    sprite.userData.noShadow = true;
    return sprite;
  }

  /**
   * Floodlit air over the whole venue: exponential height haze integrated along each view
   * ray up to the opaque scene depth, starting a few meters past the lens so close-ups stay
   * crisp. It veils the far stands in the key lamps' warm-grey light (they lose about a
   * third of their contrast), thins with height so the roof and the sky stay dark, and
   * breaks up into slow drifting wisps. One back-face sphere, alpha-blended after the
   * opaque pass; works on both backends.
   */
  private hazeVolume(): Mesh {
    const R = 700;
    const geo = new SphereGeometry(R, 32, 16);
    const mat = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false, side: BackSide });
    mat.fog = false;
    const sceneZ: N = perspectiveDepthToViewZ(viewportDepthTexture(), cameraNear, cameraFar);
    const toFrag: N = positionWorld.sub(cameraPosition);
    const fragD: N = length(toFrag);
    const dir: N = toFrag.div(fragD);
    // distance to the opaque surface along this ray (the sky ends at the sphere)
    const L: N = fragD.mul(sceneZ.div(positionView.z)).min(R * 0.9);
    const t0 = this.hazeStart;
    const H = this.hazeHeight;
    const run: N = max(L.sub(t0), float(0));
    const z0: N = cameraPosition.z.add(dir.z.mul(t0));
    // integral of exp(-z/H) along the ray from t0 to L (closed form, guarded near dz = 0)
    const a: N = dir.z.div(H).mul(run);
    const aS: N = select(abs(a).lessThan(1e-3), float(1e-3), a);
    const g: N = select(abs(a).lessThan(1e-3), float(1).sub(a.mul(0.5)), float(1).sub(exp(aS.negate())).div(aS));
    const optical: N = exp(z0.div(H).negate()).mul(run).mul(g);
    // wisps: density varies with a slow 3D noise sampled part-way down the ray
    const probe: N = cameraPosition.add(dir.mul(min(L, float(36)).mul(0.7)));
    const wisp: N = mx_noise_float(probe.mul(vec3(0.05, 0.05, 0.11)).add(vec3(time.mul(0.012), time.mul(-0.007), 0))).mul(0.45).add(1);
    const alpha: N = float(1).sub(exp(this.hazeDensity.mul(optical).mul(wisp).negate())).min(this.hazeMax);
    // warmer and brighter low down where the floodlights cross, cooler above
    const low: N = smoothstep(26, 2, cameraPosition.z.add(dir.z.mul(min(L, float(80)).mul(0.6))));
    const col: N = (this.hazeCool as N).mul(float(1).sub(low)).add((this.hazeWarm as N).mul(low));
    mat.colorNode = col;
    mat.opacityNode = alpha;
    mat.name = 'jumps:haze-volume';
    this.owned.push(mat, geo);
    const mesh = new Mesh(geo, mat);
    mesh.name = 'jumps:haze-volume';
    mesh.renderOrder = 2;
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.userData.noShadow = true;
    mesh.position.copy(this.fieldCenter);
    return mesh;
  }

  /** haze volume look */
  readonly hazeDensity = uniform(0.0035);
  readonly hazeHeight = uniform(14);
  readonly hazeStart = uniform(12);
  readonly hazeMax = uniform(0.22);
  readonly hazeWarm = uniform(new Color('#66625b'));
  readonly hazeCool = uniform(new Color('#3a4256'));

  // ---------------------------------------------------------------------- balance

  private balanced: { light: Light | null; orig: number; k: number }[] | null = null;
  private balanceScene: Scene | null = null;

  /**
   * Night-final light balance while the jumps field is on air: the venue's flat fill (sky
   * light, environment, the bowl front light) drops to a fraction so the athletes carry a
   * real key-to-fill ratio, the shadow-casting back key (from the far roof) gains a little.
   * Intensities are restored when the scene is disposed.
   */
  private balance(scene: Scene): void {
    if (this.balanced || this.off.has('balance')) return;
    const list: { light: Light | null; orig: number; k: number }[] = [];
    let found = false;
    scene.traverse((o: Object3D) => {
      const l = o as Light;
      if (!l.isLight || o.name.startsWith('jumps:')) return;
      if ((l as HemisphereLight).isHemisphereLight) list.push({ light: l, orig: l.intensity, k: 0.4 });
      else if ((l as DirectionalLight).isDirectionalLight) {
        // the stage key (a direct child of the scene, its shadows follow the action) vs the
        // venue's bowl / fill lights
        if (o.parent === scene) list.push({ light: l, orig: l.intensity, k: 1.0 });
        else {
          list.push({ light: l, orig: l.intensity, k: 0.4 });
          found = true;
        }
      }
    });
    if (!found) return; // the venue is not built yet
    list.push({ light: null, orig: scene.environmentIntensity, k: 0.72 });
    for (const b of list) {
      if (b.light) b.light.intensity = b.orig * b.k;
      else scene.environmentIntensity = b.orig * b.k;
    }
    this.balanced = list;
    this.balanceScene = scene;
  }

  private restoreBalance(): void {
    for (const b of this.balanced ?? []) {
      if (b.light) b.light.intensity = b.orig;
      else if (this.balanceScene) this.balanceScene.environmentIntensity = b.orig;
    }
    this.balanced = null;
    this.balanceScene = null;
  }

  // ---------------------------------------------------------------------- per frame

  /** Ground irradiance of the venue lights at the field centre (excluding this rig). */
  private measure(scene: Scene): number {
    let E = 0;
    const c = this.fieldCenter;
    scene.traverse((o: Object3D) => {
      if (!o.visible) return;
      if ((o as DirectionalLight).isDirectionalLight) {
        const l = o as DirectionalLight;
        _a.copy(l.position).sub(l.target.position).normalize();
        E += l.intensity * Math.max(0, _a.z);
      } else if ((o as HemisphereLight).isHemisphereLight) {
        const l = o as HemisphereLight;
        const sky = 0.2126 * l.color.r + 0.7152 * l.color.g + 0.0722 * l.color.b;
        E += l.intensity * sky;
      } else if ((o as SpotLight).isSpotLight && !o.name.startsWith('jumps:')) {
        const l = o as SpotLight;
        _a.copy(c).sub(l.position).normalize();
        _b.copy(l.target.position).sub(l.position).normalize();
        const inCone = _a.dot(_b) >= Math.cos(l.angle) ? 1 : 0;
        const d = l.position.distanceTo(c);
        const fall = l.decay > 0 && d > 0 ? 1 / Math.max(1, d * d) : 1;
        E += l.intensity * inCone * fall * Math.max(0, -_a.z);
      }
    });
    return E;
  }

  update(scene: Scene, realTime: number): void {
    this.balance(scene);
    if (!this.placed && this.tries < 240) {
      this.tries++;
      const lamps = this.findRoofLamps(scene);
      if (lamps) {
        this.placeLights(lamps);
        this.placed = true;
      }
    }
    if (this.lastMeasure < 0 || realTime - this.lastMeasure > 1.0) {
      this.lastMeasure = realTime;
      const E = this.measure(scene);
      const k = E > 1e-3 ? 1 - this.opts.darkLevel / E : 0;
      this.dark.value = Math.min(this.opts.maxDark, Math.max(0, k));
    }
  }

  dispose(): void {
    this.restoreBalance();
    for (const b of this.beams.splice(0)) {
      b.geometry.dispose();
      (b.material as MeshBasicNodeMaterial).dispose();
    }
    for (const d of this.owned.splice(0)) d.dispose();
    this.group.traverse((o) => {
      const m = o as Mesh;
      if (m.isMesh) m.geometry?.dispose();
    });
    this.group.removeFromParent();
  }
}
