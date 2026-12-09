// Virtual height graphics for the vertical jumps.
//
// HeightLine: a glowing line in the bar plane between the standards at a given height (WR
// anchor, an entrant's clearance), drawn in from the centre when revealed. HDR additive
// (One/One, alpha 0) so the bloom catches it and the post G-buffers stay clean.
//
// ScreenLabel: the line's caption as a camera-facing broadcast tag (dark plate, a bar in the
// caption colour) beside the camera-side standard, drawn over the field hardware (no depth
// test) but faded where a robot stands in front of it, kept between `minPx` and `maxPx` tall
// on screen, hidden when its natural size falls below `hidePx`. Colours are uniforms, so
// every line and every caption of a scene share one program each.
import {
  type Camera,
  Color,
  CylinderGeometry,
  DoubleSide,
  Group,
  Mesh,
  MeshBasicNodeMaterial,
  PlaneGeometry,
  type PerspectiveCamera,
  type Texture,
  Vector3,
} from 'three/webgpu';
import { abs, cameraPosition, exp, float, mix, positionLocal, positionWorld, smoothstep, step, texture, uniform, uv, vec3 } from 'three/tsl';
import { makeAdditive } from '../../stage/kit/materials';
import type { Entrant } from '../../entrants/entrant';
import { font, graphicLabel } from './labels';
import type { N } from './materials';

export interface HeightLineOptions {
  /** bar plane x (lane-local) */
  x: number;
  /** standards' inner y extent */
  halfSpan: number;
  z: number;
  color: string;
  intensity?: number;
  /**
   * Record lines stay quiet in a close-up: within `far` m of the lens the line dims toward
   * `level` of its full glow (it reads as a reference, not as the subject).
   */
  close?: { far: number; level: number };
}

export class HeightLine {
  readonly group = new Group();
  readonly reveal = uniform(0);
  readonly opts: HeightLineOptions;
  private readonly mats: MeshBasicNodeMaterial[] = [];

  /** HDR colour of the line (colour x intensity); a uniform, so every line shares one program */
  readonly color = uniform(new Color());
  /** half length of the line (m) */
  readonly half = uniform(1);
  /** distance (m) inside which the line dims toward `closeLevel` (a record line in a close-up) */
  readonly closeFar = uniform(0);
  readonly closeLevel = uniform(1);

  constructor(o: HeightLineOptions) {
    this.opts = o;
    this.color.value.set(o.color).multiplyScalar(o.intensity ?? 4);
    this.half.value = o.halfSpan;
    if (o.close) {
      this.closeFar.value = o.close.far;
      this.closeLevel.value = o.close.level;
    }
    const half = o.halfSpan;
    const rv: N = this.reveal;
    const col: N = this.color;
    const drawn = step(abs(positionLocal.y), rv.mul(this.half));
    // a line passing right by the lens would smear into a bloom streak: fade it out up close
    const dist: N = positionWorld.sub(cameraPosition).length();
    const close: N = mix(this.closeLevel, float(1), smoothstep(this.closeFar.mul(0.35), this.closeFar.max(0.001), dist));
    const near: N = smoothstep(2.5, 7, dist).mul(close);
    const rodMat = makeAdditive(new MeshBasicNodeMaterial({ toneMapped: false }));
    rodMat.colorNode = col.mul(drawn).mul(near);
    const rod = new Mesh(new CylinderGeometry(0.0045, 0.0045, 2 * half, 10, 1, true), rodMat);
    rod.position.set(o.x, 0, o.z);
    rod.name = 'height-line';
    const glowMat = makeAdditive(new MeshBasicNodeMaterial({ toneMapped: false }));
    glowMat.side = DoubleSide;
    const gy: N = uv().y.sub(0.5).mul(2);
    const gx: N = uv().x.sub(0.5).mul(2);
    const halo = exp(abs(gy).mul(-7)).mul(step(abs(gx), rv));
    glowMat.colorNode = col.mul(halo.mul(0.22)).mul(near);
    const glow = new Mesh(new PlaneGeometry(2 * half, 0.07).rotateX(Math.PI / 2).rotateZ(Math.PI / 2), glowMat);
    glow.position.set(o.x, 0, o.z);
    this.mats.push(rodMat, glowMat);
    this.group.add(rod, glow);
    this.group.visible = false;
  }

  set(k: number): void {
    this.reveal.value = k;
    this.group.visible = k > 0.001;
  }

  dispose(): void {
    this.group.traverse((o) => (o as Mesh).geometry?.dispose());
    this.mats.forEach((m) => m.dispose());
    this.group.removeFromParent();
  }
}

export interface ScreenLabelOptions {
  text: string;
  color: string;
  /** world height of the label (m) at its natural size */
  height?: number;
  intensity?: number;
  /** minimum on-screen height (px) */
  minPx?: number;
  /** hide when the natural on-screen height is below this (px); 0 = never */
  hidePx?: number;
  /** maximum on-screen height (px at a 1080-line viewport) */
  maxPx?: number;
}

const _v = new Vector3();
const _a = new Vector3();
const _b = new Vector3();
const CORNERS: readonly (readonly [number, number])[] = [
  [-0.5, -0.5],
  [0.5, -0.5],
  [-0.5, 0.5],
  [0.5, 0.5],
];

/** Camera-facing caption, placed in world space each frame by its owner. */
export class ScreenLabel {
  readonly mesh: Mesh;
  readonly opacity = uniform(1);
  readonly anchor = new Vector3();
  /** world height (m) at natural size */
  readonly height: number;
  /** text colour x intensity (a uniform: every caption shares one program) */
  readonly color = uniform(new Color());
  /** accent edge colour (the plate's left bar) */
  readonly accent = uniform(new Color());
  private readonly aspect: number;
  private readonly tex: Texture;
  private readonly mat: MeshBasicNodeMaterial;
  private readonly r: ScreenRect = { x0: 0, x1: 0, y0: 0, y1: 0, depth: 0 };
  private fade = 1;
  enabled = true;

  constructor(private readonly o: ScreenLabelOptions) {
    // the backing plate hugs the text: canvas width from the measured glyphs
    let w = 512;
    try {
      const probe = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
      if (probe) {
        probe.font = font(104, 900);
        w = Math.min(512, Math.max(160, Math.ceil(probe.measureText(o.text).width + 44)));
      }
    } catch {
      w = 512;
    }
    this.tex = graphicLabel([{ text: o.text, size: 104, weight: 900 }], w, 128, 22);
    this.aspect = w / 128;
    this.height = o.height ?? 0.13;
    this.color.value.set(o.color).multiplyScalar(o.intensity ?? 2.2);
    this.accent.value.set(o.color).multiplyScalar(1.4);
    const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false, toneMapped: false });
    const a: N = texture(this.tex, uv()).a;
    // broadcast tag: a dark, nearly opaque plate with a thin bar in the caption colour on its
    // left edge, so the text reads over bright stands, lit turf and the standard's bloom
    const ux: N = uv().x;
    const bar: N = step(ux, float(10 / w));
    const plate: N = vec3(0.012, 0.014, 0.02);
    const text: N = this.color as N;
    m.colorNode = mix(mix(plate, this.accent as N, bar), text, a);
    m.opacityNode = mix(float(0.84), float(1), a.max(bar)).mul(this.opacity);
    m.fog = false;
    m.name = 'jumps:screen-label';
    this.mat = m;
    this.mesh = new Mesh(new PlaneGeometry(1, 1), m);
    this.mesh.renderOrder = 10;
    this.mesh.frustumCulled = false;
    this.mesh.name = 'screen-label';
    this.mesh.visible = false;
  }

  /** Screen rect (NDC) of the label as placed by the last update (a reused object). */
  rect(cam: Camera): ScreenRect {
    return rectOf(cam, this.mesh, this.r);
  }

  /** Natural on-screen height (px) of the label at `pos` for this camera. */
  static pixelHeight(cam: PerspectiveCamera, pos: Vector3, worldH: number, viewportH: number): number {
    const d = _v.copy(pos).applyMatrix4(cam.matrixWorldInverse).z;
    if (d >= -cam.near) return 0;
    const frust = 2 * Math.tan((cam.fov * Math.PI) / 360) * -d;
    return (worldH / frust) * viewportH;
  }

  /**
   * Orients and scales the label for this frame. `occluders` are screen rects (NDC,
   * with depth) of robots; a robot nearer than the label that overlaps it fades it.
   */
  update(cam: PerspectiveCamera, viewportH: number, occluders: readonly ScreenRect[], dt: number): void {
    if (!this.enabled) {
      this.mesh.visible = false;
      return;
    }
    const px = ScreenLabel.pixelHeight(cam, this.anchor, this.height, viewportH);
    const hide = this.o.hidePx ?? 0;
    if (px <= 0 || px < hide) {
      this.mesh.visible = false;
      return;
    }
    const vs = viewportH / 1080;
    const k = Math.min(Math.max(1, ((this.o.minPx ?? 18) * vs) / px), ((this.o.maxPx ?? 30) * vs) / px);
    const h = this.height * k;
    this.mesh.visible = true;
    this.mesh.position.copy(this.anchor);
    this.mesh.quaternion.copy(cam.quaternion);
    this.mesh.scale.set(h * this.aspect, h, 1);
    this.mesh.updateMatrixWorld();
    // screen rect of the label
    const r = rectOf(cam, this.mesh, this.r);
    let target = 1;
    for (const o of occluders) {
      if (o.depth < r.depth && o.x0 < r.x1 && o.x1 > r.x0 && o.y0 < r.y1 && o.y1 > r.y0) {
        target = 0.18;
        break;
      }
    }
    const rate = dt > 0 ? Math.min(1, dt * 10) : 1;
    this.fade += (target - this.fade) * rate;
    this.opacity.value = this.fade;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.mat.dispose();
    this.tex.dispose();
    this.mesh.removeFromParent();
  }
}

export interface ScreenRect {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  /** view distance of the nearest point */
  depth: number;
}

function rectOf(cam: Camera, mesh: Mesh, r: ScreenRect): ScreenRect {
  r.x0 = Infinity;
  r.x1 = -Infinity;
  r.y0 = Infinity;
  r.y1 = -Infinity;
  r.depth = Infinity;
  for (const [x, y] of CORNERS) {
    _a.set(x, y, 0).applyMatrix4(mesh.matrixWorld);
    r.depth = Math.min(r.depth, -_b.copy(_a).applyMatrix4(cam.matrixWorldInverse).z);
    _a.project(cam);
    r.x0 = Math.min(r.x0, _a.x);
    r.x1 = Math.max(r.x1, _a.x);
    r.y0 = Math.min(r.y0, _a.y);
    r.y1 = Math.max(r.y1, _a.y);
  }
  return r;
}

/**
 * Screen rect (NDC) of an entrant's robot from its body origins, padded by ~0.18 m, written
 * into `r`; false when no body is in front of the camera.
 */
export function robotRect(cam: PerspectiveCamera, e: Entrant, r: ScreenRect): boolean {
  r.x0 = Infinity;
  r.x1 = -Infinity;
  r.y0 = Infinity;
  r.y1 = -Infinity;
  r.depth = Infinity;
  let n = 0;
  for (const b of e.modelBodies) {
    if (b.role !== 'robot') continue;
    e.worldPosById(b.id, _a);
    const d = -_b.copy(_a).applyMatrix4(cam.matrixWorldInverse).z;
    if (d <= cam.near) continue;
    r.depth = Math.min(r.depth, d);
    _a.project(cam);
    r.x0 = Math.min(r.x0, _a.x);
    r.x1 = Math.max(r.x1, _a.x);
    r.y0 = Math.min(r.y0, _a.y);
    r.y1 = Math.max(r.y1, _a.y);
    n++;
  }
  if (!n) return false;
  const pad = 0.18 / Math.max(0.5, r.depth) / Math.tan((cam.fov * Math.PI) / 360);
  r.x0 -= pad / cam.aspect;
  r.x1 += pad / cam.aspect;
  r.y0 -= pad;
  r.y1 += pad;
  return true;
}
