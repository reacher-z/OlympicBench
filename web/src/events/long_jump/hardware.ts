// Field hardware with practical light sources for the jumps venues: LED dot-matrix boards
// (pit distance board, bar-height board, wind-gauge readout), the ultrasonic wind gauge on
// its tripod, and broadcast TV cameras with a red tally lamp. The LED panels are HDR
// emissive (well above the bloom threshold) so the night grade picks them up.
import { CanvasTexture, Color, CylinderGeometry, Group, LinearFilter, type Material, Mesh, MeshBasicNodeMaterial, NearestFilter, PlaneGeometry, SRGBColorSpace, SphereGeometry, BoxGeometry, Vector3 } from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { float, floor, fract, fwidth, length, max, mix, smoothstep, texture, uniform, uv, vec2, vec3 } from 'three/tsl';
import { font } from './labels';
import { type N, anodisedMaterial, powderCoatMaterial, rubberMaterial } from './materials';

export interface LedLine {
  text: string;
  color: string;
  /** 0..1 font size as a fraction of the panel height (default fits the line count) */
  size?: number;
  align?: 'left' | 'center' | 'right';
}

export interface LedOptions {
  /** screen size (m) */
  w: number;
  h: number;
  /** LED matrix resolution (cells) */
  cols: number;
  rows: number;
  /** HDR intensity of a lit LED */
  intensity?: number;
  /** housing depth (m) */
  depth?: number;
  /** housing material (shared) */
  housing?: Material;
}

/**
 * Dot-matrix LED panel in a powder-coated housing. The screen lies in the housing's XZ plane
 * and faces -y; text is drawn into a cols x rows canvas and shown one lamp per cell.
 */
export class LedBoard {
  readonly group = new Group();
  readonly intensity = uniform(3.2);
  private readonly canvas: HTMLCanvasElement;
  private readonly tex: CanvasTexture;
  private readonly owned: { dispose(): void }[] = [];
  private key = '';

  constructor(private readonly o: LedOptions) {
    this.canvas = document.createElement('canvas');
    this.canvas.width = o.cols;
    this.canvas.height = o.rows;
    // a canvas without a drawing context has no pixels to upload: start dark
    const ctx0 = this.canvas.getContext('2d', { willReadFrequently: true });
    if (ctx0) {
      ctx0.fillStyle = '#000000';
      ctx0.fillRect(0, 0, o.cols, o.rows);
    }
    this.tex = new CanvasTexture(this.canvas);
    this.tex.colorSpace = SRGBColorSpace;
    this.tex.magFilter = NearestFilter;
    this.tex.minFilter = LinearFilter;
    this.tex.generateMipmaps = false;
    this.intensity.value = o.intensity ?? 3.2;
    const depth = o.depth ?? 0.06;
    const housing = o.housing ?? powderCoatMaterial('#15171b', 0.5);
    if (!o.housing) this.owned.push(housing);
    const box = new Mesh(new RoundedBoxGeometry(o.w + 0.05, depth, o.h + 0.05, 2, 0.012), housing);
    box.position.y = depth / 2;
    box.castShadow = true;
    box.receiveShadow = true;
    this.group.add(box);
    // screen: one lamp per cell, round with a soft halo, dark lens between lamps
    const m = new MeshBasicNodeMaterial();
    const res = vec2(o.cols, o.rows);
    const cell: N = uv().mul(res);
    // lamps smaller than ~2 px (distance, grazing angles) blend to their average glow
    // instead of beating against the pixel grid
    const px: N = max(fwidth(cell.x), fwidth(cell.y));
    const aa: N = smoothstep(0.3, 0.8, px);
    const centre = floor(cell).add(0.5).div(res);
    const c: N = texture(this.tex, mix(centre, uv(), aa));
    const d = length(fract(cell).sub(0.5));
    const lamp = mix(float(1).sub(smoothstep(0.28, 0.42, d)), float(0.4), aa);
    const lens = vec3(0.012, 0.013, 0.016);
    m.colorNode = lens.add(c.rgb.mul(lamp).mul(this.intensity));
    m.name = 'jumps:led';
    this.owned.push(m, this.tex);
    const screen = new Mesh(new PlaneGeometry(o.w, o.h).rotateX(Math.PI / 2), m);
    screen.position.y = -0.0015;
    screen.name = 'led-screen';
    this.group.add(screen);
  }

  /** Redraws the panel when the content changes. */
  set(lines: LedLine[]): void {
    const key = JSON.stringify(lines);
    if (key === this.key) return;
    this.key = key;
    const { cols, rows } = this.o;
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, cols, rows);
    const n = Math.max(1, lines.length);
    lines.forEach((l, i) => {
      const px = Math.round((l.size ?? 0.86 / n) * rows);
      ctx.font = font(px, 800);
      ctx.fillStyle = l.color;
      ctx.textBaseline = 'middle';
      ctx.textAlign = l.align ?? 'center';
      const x = l.align === 'left' ? 1 : l.align === 'right' ? cols - 1 : cols / 2;
      ctx.fillText(l.text, x, ((i + 0.5) / n) * rows + 0.5, cols - 2);
    });
    this.tex.needsUpdate = true;
  }

  dispose(): void {
    this.group.traverse((o) => (o as Mesh).geometry?.dispose());
    for (const d of this.owned) d.dispose();
    this.group.removeFromParent();
  }
}

/** Shared materials for the field hardware of one scene. */
export interface HardwareKit {
  alu: Material;
  dark: Material;
  rubber: Material;
  white: Material;
  dispose(): void;
}

export function hardwareKit(): HardwareKit {
  const alu = anodisedMaterial('#30353c', { roughness: 0.38, axis: 'z' });
  const dark = powderCoatMaterial('#17191d', 0.45);
  const rubber = rubberMaterial();
  const white = powderCoatMaterial('#e9eaec', 0.4);
  return { alu, dark, rubber, white, dispose: () => [alu, dark, rubber, white].forEach((m) => m.dispose()) };
}

function leg(kit: HardwareKit, x0: number, y0: number, x1: number, y1: number, z1: number, r = 0.012): Mesh {
  const a = new Vector3(x0, y0, 0);
  const b = new Vector3(x1, y1, z1);
  const m = new Mesh(new CylinderGeometry(r, r * 0.8, a.distanceTo(b), 8), kit.alu);
  m.position.copy(a).add(b).multiplyScalar(0.5);
  m.quaternion.setFromUnitVectors(new Vector3(0, 1, 0), b.sub(a).normalize());
  m.castShadow = true;
  return m;
}

/** Board on two posts at `height` (screen centre), facing -y in its own frame. */
export function boardOnPosts(board: LedBoard, kit: HardwareKit, height: number, spread: number): Group {
  const g = new Group();
  board.group.position.set(0, 0, height);
  g.add(board.group);
  for (const s of [-1, 1]) {
    const post = new Mesh(new CylinderGeometry(0.02, 0.02, height, 10).rotateX(Math.PI / 2), kit.dark);
    post.position.set(s * spread, 0.04, height / 2);
    post.castShadow = true;
    g.add(post);
    const foot = new Mesh(new RoundedBoxGeometry(0.18, 0.3, 0.025, 1, 0.006), kit.rubber);
    foot.position.set(s * spread, 0.04, 0.0125);
    foot.receiveShadow = true;
    g.add(foot);
  }
  return g;
}

/**
 * Ultrasonic wind gauge on a surveying tripod with its LED readout: four transducer arms
 * on a head at 1.22 m (the rules' height), a cable down the mast, the display at chest
 * height facing -y.
 */
export function windGauge(kit: HardwareKit, display: LedBoard): Group {
  const g = new Group();
  g.name = 'wind-gauge';
  const H = 1.22;
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + 0.4;
    g.add(leg(kit, Math.cos(a) * 0.32, Math.sin(a) * 0.32, 0, 0, 0.9));
    const tip = new Mesh(new CylinderGeometry(0.008, 0.004, 0.05, 6).rotateX(Math.PI / 2), kit.rubber);
    tip.position.set(Math.cos(a) * 0.32, Math.sin(a) * 0.32, 0.02);
    g.add(tip);
  }
  const mast = new Mesh(new CylinderGeometry(0.016, 0.016, H - 0.9 + 0.04, 10).rotateX(Math.PI / 2), kit.alu);
  mast.position.set(0, 0, 0.9 + (H - 0.9) / 2);
  mast.castShadow = true;
  g.add(mast);
  const hub = new Mesh(new CylinderGeometry(0.05, 0.05, 0.05, 16).rotateX(Math.PI / 2), kit.white);
  hub.position.set(0, 0, H);
  hub.castShadow = true;
  g.add(hub);
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
    const arm = new Mesh(new CylinderGeometry(0.007, 0.007, 0.13, 6).rotateZ(Math.PI / 2), kit.white);
    arm.position.set(Math.cos(a) * 0.08, Math.sin(a) * 0.08, H + 0.05);
    arm.rotation.z = a;
    g.add(arm);
    const tx = new Mesh(new CylinderGeometry(0.018, 0.018, 0.03, 12).rotateX(Math.PI / 2), kit.dark);
    tx.position.set(Math.cos(a) * 0.15, Math.sin(a) * 0.15, H + 0.05);
    g.add(tx);
  }
  const cap = new Mesh(new SphereGeometry(0.035, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2), kit.white);
  cap.position.set(0, 0, H + 0.1);
  g.add(cap);
  display.group.position.set(0, -0.03, 0.98);
  g.add(display.group);
  return g;
}

/**
 * Broadcast camera on a tripod: legs, fluid head, body with viewfinder, long zoom lens with a
 * lens hood, pan bar and a red tally lamp (HDR) on top. Points along +x in its own frame.
 */
export function tvCamera(kit: HardwareKit, tally: Material): Group {
  const g = new Group();
  g.name = 'tv-camera';
  const H = 1.32;
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + Math.PI / 6;
    g.add(leg(kit, Math.cos(a) * 0.48, Math.sin(a) * 0.48, 0, 0, H - 0.12, 0.016));
  }
  const head = new Mesh(new CylinderGeometry(0.07, 0.08, 0.12, 16).rotateX(Math.PI / 2), kit.dark);
  head.position.set(0, 0, H - 0.06);
  g.add(head);
  const body = new Mesh(new RoundedBoxGeometry(0.42, 0.16, 0.24, 2, 0.02), kit.white);
  body.position.set(-0.05, 0, H + 0.12);
  body.castShadow = true;
  g.add(body);
  const lens = new Mesh(new CylinderGeometry(0.075, 0.068, 0.62, 20).rotateZ(Math.PI / 2), kit.dark);
  lens.position.set(0.46, 0, H + 0.1);
  lens.castShadow = true;
  g.add(lens);
  const hood = new Mesh(new BoxGeometry(0.12, 0.2, 0.17), kit.dark);
  hood.position.set(0.82, 0, H + 0.1);
  g.add(hood);
  const vf = new Mesh(new RoundedBoxGeometry(0.18, 0.12, 0.1, 2, 0.015), kit.dark);
  vf.position.set(-0.18, 0.1, H + 0.29);
  g.add(vf);
  const bar = new Mesh(new CylinderGeometry(0.012, 0.012, 0.7, 8).rotateZ(Math.PI / 2), kit.alu);
  bar.position.set(-0.55, -0.08, H - 0.02);
  bar.rotation.z = -0.35;
  g.add(bar);
  const lamp = new Mesh(new RoundedBoxGeometry(0.05, 0.035, 0.025, 1, 0.006), tally);
  lamp.position.set(0.05, 0, H + 0.255);
  g.add(lamp);
  const back = new Mesh(new PlaneGeometry(0.05, 0.03).rotateY(-Math.PI / 2), tally);
  back.position.set(-0.265, 0, H + 0.2);
  g.add(back);
  return g;
}

/** Red tally lamp (HDR emissive). */
export function tallyMaterial(): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial();
  m.colorNode = vec3(new Color('#ff1a12').r, 0.02, 0.01).mul(6);
  m.name = 'jumps:tally';
  return m;
}
