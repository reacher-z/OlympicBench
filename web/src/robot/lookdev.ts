// Robot look-dev: framing presets for close-ups of one robot or the whole line-up, driven
// from the URL hash so a screenshot can capture them. Active only when the hash carries
// `look=<preset>`; the broadcast director owns the camera otherwise.
//
//   look=hero|macro|lineup|side|back|feet  lane=<i>  az=<deg> el=<deg> dist=<m> fov=<deg>
//   tx/ty/tz=<m> (target offset in the robot's heading frame)
import {
  BackSide,
  Color,
  DirectionalLight,
  Fog,
  MathUtils,
  Mesh,
  MeshBasicNodeMaterial,
  type PerspectiveCamera,
  PointLight,
  Quaternion,
  RenderPipeline,
  SphereGeometry,
  SpotLight,
  type Texture,
  Vector3,
} from 'three/webgpu';
import { atan, color, floor, fract, hash, length, mix, mx_noise_float, pass, positionLocal, screenUV, sin, smoothstep, step, vec2, vec3, vec4 } from 'three/tsl';
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js';
import type { Entrant } from '../entrants/entrant';
import type { Stage } from '../stage/renderer';

export type LookPreset = 'hero' | 'macro' | 'lineup' | 'side' | 'back' | 'feet' | 'bib';

export interface LookParams {
  preset: LookPreset;
  lane: number;
  az?: number;
  el?: number;
  dist?: number;
  fov?: number;
  tx?: number;
  ty?: number;
  tz?: number;
}

const PRESETS: readonly LookPreset[] = ['hero', 'macro', 'lineup', 'side', 'back', 'feet', 'bib'];

export function parseLook(hash: string): LookParams | null {
  const kv = new Map<string, string>();
  for (const part of hash.replace(/^#/, '').split('&')) {
    const eq = part.indexOf('=');
    if (eq > 0) kv.set(part.slice(0, eq), decodeURIComponent(part.slice(eq + 1)));
  }
  const preset = kv.get('look') as LookPreset | undefined;
  if (!preset || !PRESETS.includes(preset)) return null;
  const num = (k: string) => {
    const v = kv.get(k);
    if (v === undefined || v === '') return undefined;
    const n = Number(v);
    return Number.isFinite(n) ? n : undefined;
  };
  return {
    preset,
    lane: Math.max(0, Math.floor(num('lane') ?? 0)),
    az: num('az'),
    el: num('el'),
    dist: num('dist'),
    fov: num('fov'),
    tx: num('tx'),
    ty: num('ty'),
    tz: num('tz'),
  };
}

interface Framing {
  body: string;
  az: number;
  el: number;
  dist: number;
  fov: number;
  offset: [number, number, number];
}

const FRAMING: Record<Exclude<LookPreset, 'lineup'>, Framing> = {
  hero: { body: 'torso_link', az: 35, el: 4, dist: 2.55, fov: 30, offset: [0, 0, -0.14] },
  macro: { body: 'torso_link', az: 24, el: 4, dist: 0.95, fov: 30, offset: [0.02, 0, 0.26] },
  bib: { body: 'torso_link', az: 12, el: 3, dist: 0.7, fov: 30, offset: [0.04, 0, 0.2] },
  side: { body: 'pelvis', az: 90, el: 4, dist: 2.7, fov: 32, offset: [0, 0, 0.0] },
  back: { body: 'torso_link', az: 160, el: 8, dist: 1.6, fov: 32, offset: [0, 0, 0.1] },
  feet: { body: 'pelvis', az: 35, el: 2, dist: 1.4, fov: 32, offset: [0.05, 0, -0.55] },
};

const tmpQ = new Quaternion();
const tmpV = new Vector3();
const target = new Vector3();
const fwd = new Vector3();

/** Heading (yaw about +Z) of a body from its world quaternion. */
function headingOf(e: Entrant, bodyId: number): number {
  const q = e.poses.quat;
  tmpQ.set(q[bodyId * 4 + 1], q[bodyId * 4 + 2], q[bodyId * 4 + 3], q[bodyId * 4]).premultiply(e.root.quaternion);
  fwd.set(1, 0, 0).applyQuaternion(tmpQ);
  return Math.atan2(fwd.y, fwd.x);
}

/** Places the camera for a look preset. Returns false when there is nothing to frame. */
export function applyLook(cam: PerspectiveCamera, look: LookParams, entrants: Entrant[]): boolean {
  if (!entrants.length) return false;
  if (look.preset === 'lineup') return applyLineup(cam, look, entrants);
  const e = entrants[Math.min(look.lane, entrants.length - 1)];
  const f = FRAMING[look.preset];
  const id = Math.max(0, e.kin.bodyIndex(f.body));
  e.worldPosById(id, target);
  const pelvisId = Math.max(0, e.kin.bodyIndex('pelvis'));
  const heading = headingOf(e, pelvisId);
  const [ox, oy, oz] = [look.tx ?? f.offset[0], look.ty ?? f.offset[1], look.tz ?? f.offset[2]];
  target.x += ox * Math.cos(heading) - oy * Math.sin(heading);
  target.y += ox * Math.sin(heading) + oy * Math.cos(heading);
  target.z += oz;
  const az = MathUtils.degToRad(look.az ?? f.az) + heading;
  const el = MathUtils.degToRad(look.el ?? f.el);
  const dist = look.dist ?? f.dist;
  cam.position.set(
    target.x + dist * Math.cos(el) * Math.cos(az),
    target.y + dist * Math.cos(el) * Math.sin(az),
    target.z + dist * Math.sin(el),
  );
  cam.up.set(0, 0, 1);
  cam.lookAt(target);
  setFov(cam, look.fov ?? f.fov);
  return true;
}

function applyLineup(cam: PerspectiveCamera, look: LookParams, entrants: Entrant[]): boolean {
  const c = new Vector3();
  let minY = Infinity;
  let maxY = -Infinity;
  for (const e of entrants) {
    e.worldPos('torso_link', tmpV);
    c.add(tmpV);
    minY = Math.min(minY, tmpV.y);
    maxY = Math.max(maxY, tmpV.y);
  }
  c.divideScalar(entrants.length);
  const span = Math.max(1.5, maxY - minY);
  const heading = headingOf(entrants[0], Math.max(0, entrants[0].kin.bodyIndex('pelvis')));
  const az = MathUtils.degToRad(look.az ?? 24) + heading;
  const el = MathUtils.degToRad(look.el ?? 3);
  const fov = look.fov ?? 30;
  const dist = look.dist ?? (span * 0.62) / Math.tan(MathUtils.degToRad(fov) / 2) + 0.8;
  target.set(c.x + (look.tx ?? 0), c.y + (look.ty ?? 0), c.z + (look.tz ?? -0.2));
  cam.position.set(
    target.x + dist * Math.cos(el) * Math.cos(az),
    target.y + dist * Math.cos(el) * Math.sin(az),
    target.z + dist * Math.sin(el),
  );
  cam.up.set(0, 0, 1);
  cam.lookAt(target);
  setFov(cam, fov);
  return true;
}

function setFov(cam: PerspectiveCamera, fov: number): void {
  if (Math.abs(cam.fov - fov) > 1e-3) {
    cam.fov = fov;
    cam.updateProjectionMatrix();
  }
}

// ---------------------------------------------------------------------------
// Look-dev lighting: night-final floodlight key, cool/warm rims and bloom for robot
// close-ups. Installed only with look=...; the stage/postfx kits own the broadcast look.

export class LookStage {
  private readonly key: DirectionalLight;
  private readonly rimA: SpotLight;
  private readonly rimB: SpotLight;
  private readonly fill: PointLight;
  private pipeline: RenderPipeline | null = null;
  private readonly focus = new Vector3();
  private readonly backdrop: Mesh;

  constructor(stage: Stage, look: LookParams) {
    const { scene, renderer } = stage;
    stage.hemi.intensity = 0.22;
    stage.hemi.color.set('#9fb4ff');
    stage.hemi.groundColor.set('#3a1d16');
    stage.sun.intensity = 0.7;
    stage.sun.color.set('#cfdcff');
    scene.background = new Color('#04060c');
    scene.fog = new Fog('#070a14', 30, 260);
    this.backdrop = new Mesh(new SphereGeometry(90, 64, 32), backdropMaterial());
    this.backdrop.name = 'robot-lookdev-backdrop';
    this.backdrop.renderOrder = -1;
    this.backdrop.frustumCulled = false;
    scene.add(this.backdrop);

    this.key = new DirectionalLight('#fff3e4', 2.4);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.bias = -0.0003;
    this.key.shadow.normalBias = 0.015;
    const sc = this.key.shadow.camera;
    sc.left = -4;
    sc.right = 4;
    sc.top = 4;
    sc.bottom = -4;
    sc.near = 1;
    sc.far = 60;
    this.rimA = new SpotLight('#8fb2ff', 18, 30, 0.5, 0.6, 2);
    this.rimB = new SpotLight('#ffc48a', 16, 30, 0.5, 0.6, 2);
    this.fill = new PointLight('#ffb28a', 1.4, 8, 1.6);
    scene.add(this.key, this.key.target, this.rimA, this.rimA.target, this.rimB, this.rimB.target, this.fill);

    const others = (stage as Stage & { __postOwned?: boolean }).__postOwned;
    if (!others && look.preset) {
      try {
        const p = new RenderPipeline(renderer);
        const scenePass = pass(scene, stage.camera);
        const col = scenePass.getTextureNode('output');
        const b = bloom(col, 0.22, 0.12, 1.2);
        // gentle vignette
        const v = screenUV.sub(0.5).length().mul(1.25).clamp(0, 1).pow(2.2).oneMinus().mul(0.28).add(0.72);
        p.outputNode = col.add(b).mul(vec4(v, v, v, 1));
        this.pipeline = p;
        stage.setRenderFn(() => p.render());
      } catch (err) {
        console.warn('[robot] look-dev bloom unavailable', err);
      }
    }
  }

  /** Unused: the backdrop sphere replaces the probe as background (kept for stages without one). */
  setBackdrop(_tex: Texture): void {}

  onScene(entrants: Entrant[]): void {
    this.update(0, 0, entrants);
  }

  update(_T: number, _dt: number, entrants: Entrant[]): void {
    if (!entrants.length) return;
    this.focus.set(0, 0, 0);
    for (const e of entrants) this.focus.add(e.worldPos('torso_link', tmpV));
    this.focus.divideScalar(entrants.length);
    const f = this.focus;
    this.backdrop.position.set(f.x, f.y, 0);
    const heading = headingOf(entrants[0], Math.max(0, entrants[0].kin.bodyIndex('pelvis')));
    const at = (az: number, el: number, d: number, out: Vector3) =>
      out.set(
        f.x + d * Math.cos(el) * Math.cos(heading + az),
        f.y + d * Math.cos(el) * Math.sin(heading + az),
        f.z + d * Math.sin(el),
      );
    at(0.75, 0.75, 18, this.key.position);
    this.key.target.position.copy(f);
    at(2.5, 0.35, 6, this.rimA.position);
    this.rimA.target.position.copy(f);
    at(-2.4, 0.45, 6, this.rimB.position);
    this.rimB.target.position.copy(f);
    at(-0.6, -0.1, 2.2, this.fill.position);
    for (const l of [this.key, this.rimA, this.rimB]) l.target.updateMatrixWorld();
  }

  dispose(): void {
    this.pipeline?.dispose();
    this.key.removeFromParent();
    this.rimA.removeFromParent();
    this.rimB.removeFromParent();
    this.fill.removeFromParent();
    this.backdrop.removeFromParent();
  }
}

/**
 * Night-stadium backdrop for close-ups: dark sky over a haze glow, lit seating tiers with
 * phone-light sparkle, an LED ribbon board along the tier front and a soft floodlight row.
 */
function backdropMaterial(): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ side: BackSide, fog: false, depthWrite: false });
  const d = positionLocal.normalize();
  const z = d.z;
  const az = atan(d.y, d.x);
  const sky = mix(color('#1a2133'), color('#04060b'), smoothstep(0.34, 0.75, z));
  // seating tiers seen through a long lens: soft, defocused crowd colour
  const people = mx_noise_float(vec3(d.x.mul(55), d.y.mul(55), z.mul(150)));
  const hue = mx_noise_float(vec3(d.x.mul(40), d.y.mul(40), z.mul(90)).add(3.1));
  const cloth = mix(color('#2c3142'), mix(color('#5a3f35'), color('#34506b'), smoothstep(-0.35, 0.35, hue)), people.abs().mul(0.7).min(1));
  const rows = sin(z.mul(420)).mul(0.08).add(0.92);
  const aisles = smoothstep(0.985, 0.998, sin(az.mul(18)).abs()).oneMinus().mul(0.3).add(0.7);
  const crowd = cloth.mul(rows).mul(aisles).mul(smoothstep(0.3, 0.05, z).mul(0.5).add(0.5)).mul(0.62);
  // bokeh: phone lights and camera flashes as soft discs on a jittered grid
  const uv = vec2(az.add(Math.PI).mul(58), z.mul(58));
  const cell = floor(uv);
  const seed = cell.x.add(cell.y.mul(613)).add(9e4);
  const h1 = hash(seed);
  const h2 = hash(seed.add(17));
  const h3 = hash(seed.add(41));
  const f = fract(uv).sub(0.5).sub(vec2(h2, h3).sub(0.5).mul(0.45));
  const rad = h3.mul(0.1).add(0.22);
  const disc = smoothstep(rad, rad.mul(0.72), length(f)).mul(step(0.86, h1)).mul(smoothstep(0.32, 0.12, z).mul(0.6).add(0.4));
  const bokehCol = mix(vec3(1, 0.78, 0.52), vec3(0.85, 0.9, 1), step(0.97, h1)).mul(h2.mul(0.45).add(0.12));
  const standsCol = crowd.add(bokehCol.mul(disc));
  const inStands = smoothstep(0.035, 0.045, z).mul(smoothstep(0.33, 0.3, z));
  // LED ribbon board on the tier front: segmented panels
  const ribbonBand = smoothstep(0.018, 0.021, z).mul(smoothstep(0.034, 0.031, z));
  const seg = smoothstep(0.1, 0.25, sin(az.mul(60)).mul(0.5).add(0.5));
  const ribbon = mix(color('#2b5cff'), color('#d8e6ff'), seg).mul(0.7).mul(ribbonBand);
  // perimeter wall, roof fascia and a floodlight row over the stands
  const wall = color('#0b0d12').mul(smoothstep(0.0, 0.018, z));
  const fascia = smoothstep(0.33, 0.34, z).mul(smoothstep(0.4, 0.39, z));
  const flood = smoothstep(0.355, 0.362, z).mul(smoothstep(0.376, 0.369, z)).mul(smoothstep(0.6, 0.95, sin(az.mul(22)).mul(0.5).add(0.5))).mul(14);
  let base = mix(wall, standsCol, inStands);
  base = mix(base, color('#0e1016'), fascia);
  base = mix(base, sky, smoothstep(0.39, 0.4, z));
  // atmospheric haze lit by the floodlights: strongest over the bowl rim
  const haze = smoothstep(0.0, 0.3, z).mul(smoothstep(0.7, 0.3, z)).mul(0.4);
  base = mix(base, color('#2a3348'), haze);
  m.colorNode = base.add(ribbon).add(vec3(1, 0.97, 0.9).mul(flood));
  return m;
}
