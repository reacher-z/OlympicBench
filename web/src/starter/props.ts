// Hand props and the starter's stand. Every prop is built in a local frame whose origin is
// the top of its grip (the hand closes round local -z), so one socket in the hand serves all.
//   pistol: classic starter's revolver, barrel along +x; `muzzle` marks the bore exit.
//   horn:   handheld electronic start unit (mic head, trigger, strobe LED) for pool/velodrome.
//   flag:   white official's flag on a short stick, cloth fluttering in a vertex shader.
//   stand:  powder-coated aluminium platform, studded rubber deck, START fascia, rails, steps.
import {
  BoxGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  DoubleSide,
  Group,
  type Material,
  Mesh,
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  Object3D,
  PlaneGeometry,
  SRGBColorSpace,
  SphereGeometry,
  TorusGeometry,
} from 'three/webgpu';
import { color, float, mix, positionLocal, sin, smoothstep, uniform, uv, vec3 } from 'three/tsl';
import { cottonMaterial, deckMaterial, frameMaterial, gripMaterial, gunSteelMaterial, rubberMaterial } from './materials';

function box(w: number, d: number, h: number, mat: Material, x: number, y: number, z: number): Mesh {
  const m = new Mesh(new BoxGeometry(w, d, h), mat);
  m.position.set(x, y, z);
  return m;
}

function cylX(r: number, len: number, mat: Material, x: number, y: number, z: number, seg = 20): Mesh {
  const g = new CylinderGeometry(r, r, len, seg);
  g.rotateZ(-Math.PI / 2); // along +x
  const m = new Mesh(g, mat);
  m.position.set(x, y, z);
  return m;
}

function cylZ(r: number, len: number, mat: Material, x: number, y: number, z: number, seg = 16): Mesh {
  const g = new CylinderGeometry(r, r, len, seg);
  g.rotateX(Math.PI / 2); // along +z
  const m = new Mesh(g, mat);
  m.position.set(x, y, z);
  return m;
}

function shadowed(o: Object3D): Object3D {
  o.traverse((c) => {
    c.castShadow = true;
    c.receiveShadow = true;
  });
  return o;
}

// ---------------------------------------------------------------------------------- pistol

export interface Prop {
  group: Group;
  /** bore exit / strobe / flag tip in the prop frame */
  muzzle: Object3D;
  /** uniform 0..1 driving any emissive element of the prop (LED, hot muzzle) */
  glow: { value: number };
  dispose(): void;
}

function disposer(group: Group, mats: Material[]): () => void {
  return () => {
    group.traverse((o) => (o as Mesh).geometry?.dispose());
    mats.forEach((m) => m.dispose());
    group.removeFromParent();
  };
}

export function createPistol(): Prop {
  const steel = gunSteelMaterial();
  const grip = gripMaterial();
  const g = new Group();
  g.name = 'starter:pistol';
  // grip, raked back
  const gripMesh = box(0.023, 0.018, 0.064, grip, -0.006, 0, -0.03);
  gripMesh.rotation.y = 0.22;
  const butt = box(0.025, 0.019, 0.006, steel, -0.013, 0, -0.062);
  butt.rotation.y = 0.22;
  // frame and top strap
  const frame = box(0.05, 0.013, 0.02, steel, 0.012, 0, 0.006);
  const strap = box(0.034, 0.009, 0.006, steel, 0.008, 0, 0.026);
  // cylinder drum with flutes
  const drumGeo = new CylinderGeometry(0.0128, 0.0128, 0.027, 24, 1);
  const p = drumGeo.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    const z = p.getZ(i);
    const a = Math.atan2(z, x);
    const k = 1 - 0.1 * Math.pow(Math.max(0, Math.cos(a * 6)), 8);
    p.setX(i, x * k);
    p.setZ(i, z * k);
  }
  drumGeo.computeVertexNormals();
  drumGeo.rotateZ(-Math.PI / 2);
  const drum = new Mesh(drumGeo, steel);
  drum.position.set(0.017, 0, 0.013);
  // barrel, rib and front sight
  const barrel = cylX(0.0056, 0.056, steel, 0.058, 0, 0.017);
  const rib = box(0.054, 0.004, 0.004, steel, 0.058, 0, 0.0235);
  const sight = box(0.004, 0.002, 0.006, steel, 0.082, 0, 0.026);
  const bore = cylX(0.0032, 0.002, rubberMaterial('#050505', 0.9), 0.0865, 0, 0.017, 12);
  // hammer, trigger guard, trigger
  const hammer = box(0.006, 0.005, 0.012, steel, -0.016, 0, 0.026);
  hammer.rotation.y = -0.5;
  const guardGeo = new TorusGeometry(0.0105, 0.0017, 6, 18, Math.PI * 1.15);
  guardGeo.rotateX(Math.PI / 2);
  const guard = new Mesh(guardGeo, steel);
  guard.position.set(0.013, 0, -0.004);
  guard.rotation.y = Math.PI * 0.95;
  const trigger = box(0.003, 0.004, 0.012, steel, 0.009, 0, -0.006);
  trigger.rotation.y = 0.3;
  // electronic start pistols carry a lead from the butt to the timing system
  const lead = cylZ(0.0035, 0.018, rubberMaterial('#0c0c0d', 0.55), -0.016, 0, -0.072);
  g.add(gripMesh, butt, frame, strap, drum, barrel, rib, sight, bore, hammer, guard, trigger, lead);
  const muzzle = new Object3D();
  muzzle.name = 'muzzle';
  muzzle.position.set(0.088, 0, 0.017);
  g.add(muzzle);
  g.scale.setScalar(1.3);
  shadowed(g);
  return { group: g, muzzle, glow: { value: 0 }, dispose: disposer(g, [steel, grip]) };
}

// ------------------------------------------------------------------------------ horn unit

export function createHornUnit(): Prop {
  const body = new MeshPhysicalNodeMaterial({ color: new Color('#16181c'), roughness: 0.45, metalness: 0.2, clearcoat: 0.6, clearcoatRoughness: 0.25 });
  const grille = frameMaterial('#3a3f47');
  const glow = uniform(0);
  const led = new MeshBasicNodeMaterial();
  led.colorNode = mix(color(new Color('#3a0b0b')), color(new Color('#ffffff')).mul(9), glow);
  const button = new MeshStandardNodeMaterial({ color: new Color('#d1121b'), roughness: 0.35 });
  const g = new Group();
  g.name = 'starter:horn-unit';
  const handle = cylZ(0.0125, 0.075, body, 0, 0, -0.025, 20);
  const collar = cylZ(0.0155, 0.012, grille, 0, 0, 0.018, 20);
  const headGeo = new SphereGeometry(0.019, 22, 14);
  headGeo.scale(1, 1, 0.9);
  const head = new Mesh(headGeo, grille);
  head.position.set(0, 0, 0.036);
  const trig = box(0.008, 0.012, 0.016, button, 0.013, 0, -0.002);
  const strip = box(0.003, 0.008, 0.03, led, 0.0122, 0, -0.03);
  const ring = new Mesh(new TorusGeometry(0.0158, 0.0018, 6, 24), led);
  ring.position.set(0, 0, 0.025);
  g.add(handle, collar, head, trig, strip, ring);
  const muzzle = new Object3D();
  muzzle.name = 'strobe';
  muzzle.position.set(0, 0, 0.04);
  g.add(muzzle);
  shadowed(g);
  return { group: g, muzzle, glow, dispose: disposer(g, [body, grille, led, button]) };
}

// ----------------------------------------------------------------------------------- flag

export interface FlagProp extends Prop {
  /** broadcast time driving the flutter (set every frame) */
  time: { value: number };
}

export function createFlag(hex = '#f7f7f2'): FlagProp {
  const stickMat = new MeshPhysicalNodeMaterial({ color: new Color('#e8e6df'), roughness: 0.35, clearcoat: 0.6 });
  const tipMat = rubberMaterial('#111214', 0.6);
  const cloth = cottonMaterial(hex);
  cloth.side = DoubleSide;
  const time = uniform(0);
  // flutter: travelling wave along the cloth, amplitude growing away from the stick
  const W = 0.2;
  const H = 0.15;
  const u = positionLocal.x.div(W);
  const wave = sin(u.mul(9).sub(time.mul(11))).mul(0.018).add(sin(u.mul(17).sub(time.mul(19)).add(positionLocal.y.mul(30))).mul(0.006));
  const droop = u.mul(u).mul(-0.02);
  cloth.positionNode = positionLocal.add(vec3(0, 0, wave.mul(u.add(0.05)))).add(vec3(0, droop, 0));
  // a faint fold shading so the flutter reads
  cloth.colorNode = color(new Color(hex)).mul(float(0.88).add(sin(u.mul(9).sub(time.mul(11))).mul(0.08)));
  const g = new Group();
  g.name = 'starter:flag';
  const stick = cylZ(0.0055, 0.36, stickMat, 0, 0, 0.12, 12);
  const tip = cylZ(0.0065, 0.012, tipMat, 0, 0, 0.306, 12);
  const knob = cylZ(0.0075, 0.014, tipMat, 0, 0, -0.058, 12);
  const clothGeo = new PlaneGeometry(W, H, 16, 10);
  clothGeo.translate(W / 2, -H / 2, 0);
  const clothMesh = new Mesh(clothGeo, cloth);
  clothMesh.rotation.x = Math.PI / 2; // plane in local x-z, hanging from the top of the stick
  clothMesh.position.set(0.004, 0, 0);
  // turned about the stick so the flag shows its face to the field, not its edge
  const clothPivot = new Group();
  clothPivot.position.z = 0.3;
  clothPivot.rotation.z = Math.PI / 2;
  clothPivot.add(clothMesh);
  g.add(stick, tip, knob, clothPivot);
  const muzzle = new Object3D();
  muzzle.name = 'flag-tip';
  muzzle.position.set(0, 0, 0.31);
  g.add(muzzle);
  shadowed(g);
  return { group: g, muzzle, glow: { value: 0 }, time, dispose: disposer(g, [stickMat, tipMat, cloth]) };
}

// ---------------------------------------------------------------------------------- stand

function fasciaTexture(text: string): CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 128;
  const x = c.getContext('2d', { willReadFrequently: true });
  if (!x) return null;
  const grad = x.createLinearGradient(0, 0, 0, 128);
  grad.addColorStop(0, '#13265a');
  grad.addColorStop(1, '#0a1838');
  x.fillStyle = grad;
  x.fillRect(0, 0, 512, 128);
  x.fillStyle = '#c8102e';
  x.fillRect(0, 104, 512, 8);
  x.fillStyle = '#f4f1ea';
  x.font = '700 64px "Arial Narrow", "Helvetica Neue", Arial, sans-serif';
  x.textAlign = 'center';
  x.textBaseline = 'middle';
  if ('letterSpacing' in x) (x as CanvasRenderingContext2D & { letterSpacing: string }).letterSpacing = '18px';
  x.fillText(text, 256, 56);
  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export interface Stand {
  group: Group;
  /** deck height (m) */
  height: number;
  /** emissive strip uniform (0..1) */
  glow: { value: number };
  dispose(): void;
}

export function createStand(height: number, label = 'START'): Stand {
  const g = new Group();
  g.name = 'starter:stand';
  const frame = frameMaterial();
  const alu = new MeshPhysicalNodeMaterial({ color: new Color('#b9bec6'), metalness: 0.9, roughness: 0.32 });
  const deck = deckMaterial();
  const panel = new MeshStandardNodeMaterial({ color: new Color('#0e1d44'), roughness: 0.55 });
  const tex = fasciaTexture(label);
  const fascia = new MeshStandardNodeMaterial({ color: new Color('#ffffff'), roughness: 0.5, map: tex ?? undefined });
  const glow = uniform(1);
  const ledMat = new MeshBasicNodeMaterial();
  // LED strip: warm white with a subtle running pulse
  ledMat.colorNode = color(new Color('#ffd9a0')).mul(glow.mul(3.2)).mul(float(0.85).add(smoothstep(0.7, 1.0, sin(uv().x.mul(40)).mul(0.5).add(0.5)).mul(0.15)));
  const mats: Material[] = [frame, alu, deck, panel, fascia, ledMat];
  const W = 0.9; // along x (facing direction)
  const D = 0.84; // along y
  const h = Math.max(0.12, height);
  const deckT = 0.035;
  g.add(box(W, D, deckT, deck, 0, 0, h - deckT / 2));
  // deck edge trim
  for (const s of [1, -1]) {
    g.add(box(W + 0.01, 0.012, 0.012, alu, 0, s * (D / 2 + 0.004), h - 0.004));
    g.add(box(0.012, D + 0.01, 0.012, alu, s * (W / 2 + 0.004), 0, h - 0.004));
  }
  // legs + braces
  const legH = h - deckT;
  for (const sx of [1, -1]) {
    for (const sy of [1, -1]) g.add(box(0.04, 0.04, legH, frame, sx * (W / 2 - 0.04), sy * (D / 2 - 0.04), legH / 2));
  }
  if (h > 0.25) {
    for (const sy of [1, -1]) {
      const br = box(Math.hypot(W - 0.1, legH * 0.7), 0.012, 0.022, frame, 0, sy * (D / 2 - 0.04), legH * 0.5);
      br.rotation.y = Math.atan2(legH * 0.7, W - 0.1);
      g.add(br);
    }
  }
  // fascia toward the field (+x) with START, plain side skirts
  const fH = Math.max(0.08, h - 0.06);
  const front = new Mesh(new PlaneGeometry(D - 0.02, fH), fascia);
  front.rotation.set(Math.PI / 2, Math.PI / 2, 0);
  front.position.set(W / 2 + 0.002, 0, h - deckT - fH / 2);
  g.add(front);
  for (const s of [1, -1]) g.add(box(W - 0.06, 0.008, fH, panel, 0, s * (D / 2 - 0.002), h - deckT - fH / 2));
  // LED strip under the deck lip, front and sides
  g.add(box(0.006, D - 0.04, 0.008, ledMat, W / 2 + 0.006, 0, h - deckT - 0.008));
  for (const s of [1, -1]) g.add(box(W - 0.06, 0.006, 0.008, ledMat, 0, s * (D / 2 + 0.006), h - deckT - 0.008));
  if (h > 0.3) {
    // rails: front and both sides, open at the back
    const railH = 0.44;
    const posts: [number, number][] = [
      [W / 2 - 0.03, D / 2 - 0.03],
      [W / 2 - 0.03, -(D / 2 - 0.03)],
      [-W / 2 + 0.12, D / 2 - 0.03],
      [-W / 2 + 0.12, -(D / 2 - 0.03)],
    ];
    for (const [x, y] of posts) g.add(cylZ(0.012, railH, alu, x, y, h + railH / 2));
    for (const z of [h + railH, h + railH * 0.55]) {
      const r = z === h + railH ? 0.013 : 0.009;
      const fr = new Mesh(new CylinderGeometry(r, r, D - 0.06, 14), alu);
      fr.position.set(W / 2 - 0.03, 0, z);
      g.add(fr);
      for (const s of [1, -1]) g.add(cylX(r, W - 0.15, alu, 0.045, s * (D / 2 - 0.03), z, 14));
    }
    // steps at the back
    const nSteps = Math.max(1, Math.round(h / 0.17) - 1);
    for (let i = 0; i < nSteps; i++) {
      const z = (h * (i + 1)) / (nSteps + 1);
      g.add(box(0.2, D * 0.6, 0.03, deck, -W / 2 - 0.1 - (nSteps - 1 - i) * 0.2, 0, z - 0.015));
      g.add(box(0.03, D * 0.6, z, frame, -W / 2 - 0.1 - (nSteps - 1 - i) * 0.2 - 0.085, 0, z / 2));
    }
  }
  shadowed(g);
  return {
    group: g,
    height: h,
    glow,
    dispose: () => {
      g.traverse((o) => (o as Mesh).geometry?.dispose());
      tex?.dispose();
      mats.forEach((m) => m.dispose());
      g.removeFromParent();
    },
  };
}

