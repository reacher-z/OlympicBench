// Finish furniture: live trackside timing clock (seven-segment LED, canvas emissive map),
// photo-finish camera tower on the finish-line extension, photocell posts with beacons,
// and for road-style finishes (race walk) a full-width gantry carrying the clock.
import {
  BoxGeometry,
  CanvasTexture,
  CylinderGeometry,
  Group,
  Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  SRGBColorSpace,
  SphereGeometry,
} from 'three/webgpu';
import { texture, uv, vec3 } from 'three/tsl';
import { GeoBatch, tube } from './geo';
import { type KitMaterialId, kitMaterial } from './materials';
import { makeCanvas, signTexture } from './textures';

// seven-segment glyphs: a b c d e f g
const SEGS: Record<string, string> = {
  '0': 'abcdef', '1': 'bc', '2': 'abged', '3': 'abgcd', '4': 'fgbc', '5': 'afgcd', '6': 'afgedc',
  '7': 'abc', '8': 'abcdefg', '9': 'abcdfg', '-': 'g', ' ': '',
};

/** Canvas-backed LED display; redraws only when the text changes. */
export class LedDisplay {
  readonly texture: CanvasTexture;
  private readonly ctx: CanvasRenderingContext2D;
  private text = '\u0000';
  constructor(
    readonly cols: number,
    private readonly color = '#ffb01e',
    w = 640,
    h = 160,
  ) {
    const [c, ctx] = makeCanvas(w, h);
    this.ctx = ctx;
    this.texture = new CanvasTexture(c);
    this.texture.colorSpace = SRGBColorSpace;
    this.texture.anisotropy = 4;
    this.set('');
  }

  set(text: string): void {
    if (text === this.text) return;
    this.text = text;
    const { ctx } = this;
    const W = ctx.canvas.width;
    const H = ctx.canvas.height;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, W, H);
    const chars = text.padStart(this.cols, ' ').split('');
    const digits = chars.filter((c) => c !== '.' && c !== ':').length || 1;
    const cellW = (W * 0.92) / Math.max(digits, this.cols - 1);
    const dh = H * 0.74;
    const t = Math.max(4, cellW * 0.13);
    let x = W - W * 0.04 - cellW * Math.max(digits, this.cols - 1);
    const y = (H - dh) / 2;
    const seg = (on: boolean, x0: number, y0: number, w: number, h: number) => {
      ctx.fillStyle = on ? this.color : 'rgba(255,190,90,0.06)';
      ctx.beginPath();
      const r = Math.min(w, h) / 2;
      ctx.roundRect(x0, y0, w, h, r);
      ctx.fill();
    };
    for (const ch of chars) {
      if (ch === '.' || ch === ':') {
        ctx.fillStyle = this.color;
        if (ch === '.') ctx.fillRect(x - cellW * 0.16, y + dh - t, t, t);
        else {
          ctx.fillRect(x - cellW * 0.16, y + dh * 0.28, t, t);
          ctx.fillRect(x - cellW * 0.16, y + dh * 0.66, t, t);
        }
        continue;
      }
      const s = SEGS[ch] ?? '';
      const w = cellW * 0.66;
      const x0 = x + cellW * 0.12;
      const sk = cellW * 0.06; // italic skew
      const hh = dh / 2;
      seg(s.includes('a'), x0 + t * 0.6 + sk, y, w - t * 1.2, t);
      seg(s.includes('b'), x0 + w - t + sk * 0.7, y + t * 0.6, t, hh - t * 0.8);
      seg(s.includes('c'), x0 + w - t + sk * 0.2, y + hh + t * 0.2, t, hh - t * 0.8);
      seg(s.includes('d'), x0 + t * 0.6, y + dh - t, w - t * 1.2, t);
      seg(s.includes('e'), x0, y + hh + t * 0.2, t, hh - t * 0.8);
      seg(s.includes('f'), x0 + sk * 0.5, y + t * 0.6, t, hh - t * 0.8);
      seg(s.includes('g'), x0 + t * 0.6 + sk * 0.4, y + hh - t / 2, w - t * 1.2, t);
      x += cellW;
    }
    this.texture.needsUpdate = true;
  }

  dispose(): void {
    this.texture.dispose();
  }
}

/** Turns an XY plane (text up +y) to face -x with text upright (+z) and reading toward -y. */
export function facingMinusX<T extends import('three/webgpu').BufferGeometry>(g: T): T {
  g.rotateX(Math.PI / 2);
  g.rotateZ(-Math.PI / 2);
  return g;
}

/** LED face material: emissive from the display texture. */
function ledFaceMaterial(display: LedDisplay, intensity: number): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ color: 0x000000, roughness: 0.25, metalness: 0 });
  const t = texture(display.texture, uv());
  m.colorNode = t.rgb.mul(0.05);
  m.emissiveNode = t.rgb.mul(intensity);
  return m;
}

/** Race-clock text for broadcast time T: running from the gun, frozen on the winner. */
export function clockText(T: number, winner: { T: number; value: number } | null, end: number): string {
  if (T <= 0) return '0.00';
  if (winner && T >= winner.T) return winner.value.toFixed(2);
  const t = Math.min(T, end);
  return t.toFixed(2);
}

function addMeshes(group: Group, geos: Map<string, import('three/webgpu').BufferGeometry>, disposables: { dispose(): void }[]): void {
  for (const [key, geo] of geos) {
    const mesh = new Mesh(geo, kitMaterial(key as KitMaterialId));
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData.sharedMaterial = true;
    mesh.name = `finish:${key}`;
    group.add(mesh);
    disposables.push(geo);
  }
}

export interface FinishBuild {
  group: Group;
  displays: LedDisplay[];
  dispose(): void;
}

export interface FinishSpec {
  finishX: number;
  inner: number;
  outer: number;
  /** road-style gantry (race walk) instead of the trackside clock */
  gantry?: boolean;
  /** photo-finish tower and infield tripod (default true) */
  photoTowers?: boolean;
  /** y of the photo-finish tower (default 2.35 m outside lane 8) */
  towerY?: number;
  /** the infield tripod camera (default true) */
  tripod?: boolean;
}

/** Trackside clock on legs; front face looks along local -x. */
function trackClock(display: LedDisplay, disposables: { dispose(): void }[]): Group {
  const g = new Group();
  g.name = 'finish:clock';
  const b = new GeoBatch<KitMaterialId>();
  const W = 1.25;
  const H = 0.36;
  const top = 1.55;
  b.add('plastic', new BoxGeometry(0.16, W, H), [0, 0, top - H / 2]);
  b.add('aluDark', new BoxGeometry(0.17, W + 0.02, 0.02), [0, 0, top]);
  b.add('aluDark', new BoxGeometry(0.17, W + 0.02, 0.02), [0, 0, top - H]);
  for (const s of [-1, 1]) {
    const leg = tube([0.02, s * (W / 2 - 0.12), 0], [0.02, s * (W / 2 - 0.12), top - H], 0.028, 14);
    b.add('steel', leg.geo, leg.pos, leg.rot);
    b.add('steel', new BoxGeometry(0.5, 0.08, 0.025), [0.02, s * (W / 2 - 0.12), 0.0125]);
  }
  addMeshes(g, b.build(), disposables);
  const faceGeo = facingMinusX(new PlaneGeometry(W - 0.08, H - 0.07));
  const face = new Mesh(faceGeo, ledFaceMaterial(display, 5.5));
  face.position.set(-0.081, 0, top - H / 2);
  face.name = 'finish:clock-face';
  disposables.push(faceGeo, face.material as MeshStandardNodeMaterial);
  g.add(face);
  return g;
}

/** Photo-finish tower: lattice mast, platform, camera head looking across the finish line (+y). */
function photoTower(disposables: { dispose(): void }[], height: number): Group {
  const g = new Group();
  g.name = 'finish:photo-tower';
  const b = new GeoBatch<KitMaterialId>();
  const r = 0.16;
  const legs: [number, number][] = [
    [-r, -r],
    [r, -r],
    [r, r],
    [-r, r],
  ];
  for (const [x, y] of legs) {
    const leg = tube([x * 1.25, y * 1.25, 0], [x, y, height], 0.018, 10);
    b.add('alu', leg.geo, leg.pos, leg.rot);
    b.add('steel', new BoxGeometry(0.12, 0.12, 0.02), [x * 1.25, y * 1.25, 0.01]);
  }
  const bays = 6;
  for (let i = 0; i < bays; i++) {
    const z0 = (i / bays) * height;
    const z1 = ((i + 1) / bays) * height;
    const k0 = 1.25 - 0.25 * (z0 / height);
    const k1 = 1.25 - 0.25 * (z1 / height);
    for (let s = 0; s < 4; s++) {
      const [ax, ay] = legs[s];
      const [bx, by] = legs[(s + 1) % 4];
      const d = tube([ax * k0, ay * k0, z0], [bx * k1, by * k1, z1], 0.007, 6);
      b.add('aluDark', d.geo, d.pos, d.rot);
      const h = tube([ax * k1, ay * k1, z1], [bx * k1, by * k1, z1], 0.008, 6);
      b.add('alu', h.geo, h.pos, h.rot);
    }
  }
  // platform + railing
  b.add('steel', new BoxGeometry(0.62, 0.62, 0.035), [0, 0, height + 0.0175]);
  for (const [x, y] of legs) {
    const post = tube([x * 1.7, y * 1.7, height], [x * 1.7, y * 1.7, height + 0.42], 0.012, 8);
    b.add('alu', post.geo, post.pos, post.rot);
  }
  for (let s = 0; s < 4; s++) {
    const [ax, ay] = legs[s];
    const [bx, by] = legs[(s + 1) % 4];
    const rail = tube([ax * 1.7, ay * 1.7, height + 0.42], [bx * 1.7, by * 1.7, height + 0.42], 0.012, 8);
    b.add('alu', rail.geo, rail.pos, rail.rot);
  }
  // camera head: pan/tilt yoke, body, lens barrel + hood, viewfinder, tally
  const ch = height + 0.035;
  b.add('steel', new CylinderGeometry(0.05, 0.07, 0.16, 16).rotateX(Math.PI / 2), [0, -0.05, ch + 0.08]);
  b.add('plastic', new BoxGeometry(0.2, 0.3, 0.17), [0, -0.02, ch + 0.25]);
  b.add('aluDark', new BoxGeometry(0.205, 0.04, 0.175), [0, -0.19, ch + 0.25]);
  const lens = new CylinderGeometry(0.06, 0.068, 0.26, 24);
  b.add('plastic', lens, [0, 0.25, ch + 0.25], [0, 0, 0]);
  b.add('glass', new CylinderGeometry(0.052, 0.052, 0.01, 24), [0, 0.385, ch + 0.25]);
  b.add('plastic', new BoxGeometry(0.16, 0.08, 0.13), [0, 0.43, ch + 0.25]);
  b.add('plastic', new BoxGeometry(0.1, 0.12, 0.08), [-0.12, -0.1, ch + 0.33]);
  b.add('ledRed', new SphereGeometry(0.012, 10, 8), [0.06, -0.06, ch + 0.345]);
  // cable down a leg
  const cable = tube([r * 1.25 + 0.03, -r * 1.25, 0.02], [r + 0.03, -r, height], 0.009, 6);
  b.add('rubber', cable.geo, cable.pos, cable.rot);
  addMeshes(g, b.build(), disposables);
  return g;
}

/** Photocell post with a beacon on top (header finish posts/beacons, moved to the track edges). */
function photocellPost(disposables: { dispose(): void }[], facing: 1 | -1): Group {
  const g = new Group();
  const b = new GeoBatch<KitMaterialId>();
  b.add('steel', new CylinderGeometry(0.11, 0.13, 0.03, 20).rotateX(Math.PI / 2), [0, 0, 0.015]);
  const post = tube([0, 0, 0.03], [0, 0, 1.42], 0.03, 16);
  b.add('plastic', post.geo, post.pos, post.rot);
  for (const z of [0.55, 1.0]) {
    b.add('aluDark', new BoxGeometry(0.07, 0.06, 0.09), [0, facing * 0.04, z]);
    b.add('glass', new CylinderGeometry(0.018, 0.018, 0.01, 16), [0, facing * 0.072, z]);
  }
  b.add('ledRed', new SphereGeometry(0.055, 18, 12), [0, 0, 1.48]);
  b.add('aluDark', new CylinderGeometry(0.05, 0.05, 0.03, 18).rotateX(Math.PI / 2), [0, 0, 1.43]);
  addMeshes(g, b.build(), disposables);
  return g;
}

export function buildFinish(spec: FinishSpec): FinishBuild {
  const group = new Group();
  group.name = 'track:finish';
  const disposables: { dispose(): void }[] = [];
  const displays: LedDisplay[] = [];
  const { finishX: fx, inner, outer } = spec;

  // photo-finish tower on the outer apron, on the finish-line extension
  if (spec.photoTowers !== false) {
    const tower = photoTower(disposables, 3.1);
    tower.position.set(fx, spec.towerY ?? outer - 2.35, 0);
    group.add(tower);
    if (spec.tripod !== false) {
      // second (infield) photo-finish camera on a short tripod, looking -y
      const tri = photoTower(disposables, 1.05);
      tri.scale.setScalar(0.75);
      tri.rotation.z = Math.PI;
      tri.position.set(fx, inner + 1.25, 0);
      group.add(tri);
    }
  }

  // photocell posts at both edges with faint beams across the line
  const pIn = photocellPost(disposables, -1);
  pIn.position.set(fx, inner + 0.32, 0);
  const pOut = photocellPost(disposables, 1);
  pOut.position.set(fx, outer - 0.32, 0);
  group.add(pIn, pOut);
  const beamMat = new MeshStandardNodeMaterial({ color: 0x000000, transparent: true, opacity: 0.55, depthWrite: false });
  beamMat.emissiveNode = vec3(0.2, 1.0, 0.95).mul(1.6);
  disposables.push(beamMat);
  for (const z of [0.55, 1.0]) {
    const len = inner - outer + 0.64 - 0.15;
    const geo = new CylinderGeometry(0.0016, 0.0016, len, 6, 1, true);
    disposables.push(geo);
    const beam = new Mesh(geo, beamMat);
    beam.position.set(fx, (inner + outer) / 2, z);
    beam.name = 'finish:beam';
    group.add(beam);
  }

  if (spec.gantry) {
    const display = new LedDisplay(5);
    displays.push(display);
    const b = new GeoBatch<KitMaterialId>();
    const H = 2.35;
    const yA = inner + 0.45;
    const yB = outer - 0.45;
    for (const y of [yA, yB]) {
      b.add('red', new BoxGeometry(0.16, 0.16, H), [fx, y, H / 2]);
      b.add('steel', new BoxGeometry(0.5, 0.4, 0.04), [fx, y, 0.02]);
    }
    for (const z of [H - 0.05, H - 0.42]) {
      const chord = tube([fx, yB, z], [fx, yA, z], 0.035, 12);
      b.add('alu', chord.geo, chord.pos, chord.rot);
    }
    const span = yA - yB;
    const bays = Math.round(span / 0.45);
    for (let i = 0; i < bays; i++) {
      const ya = yB + (i / bays) * span;
      const yb = yB + ((i + 1) / bays) * span;
      const d = tube([fx, ya, H - 0.42], [fx, yb, H - 0.05], 0.012, 6);
      b.add('aluDark', d.geo, d.pos, d.rot);
    }
    b.add('plastic', new BoxGeometry(0.14, 1.6, 0.42), [fx - 0.06, (yA + yB) / 2, H - 0.23 - 0.5]);
    addMeshes(group, b.build(), disposables);
    const face = new Mesh(facingMinusX(new PlaneGeometry(1.5, 0.34)), ledFaceMaterial(display, 5.5));
    face.position.set(fx - 0.131, (yA + yB) / 2, H - 0.73);
    disposables.push(face.geometry, face.material as MeshStandardNodeMaterial);
    group.add(face);
    const signTex = signTexture('FINISH', { w: 1024, h: 128, bg: '#0c1b3a', fg: '#ffffff' });
    const signMat = new MeshStandardNodeMaterial({ map: signTex, roughness: 0.5 });
    signMat.emissiveNode = texture(signTex, uv()).rgb.mul(0.6);
    const sign = new Mesh(facingMinusX(new PlaneGeometry(span - 0.3, 0.32)), signMat);
    sign.position.set(fx - 0.04, (yA + yB) / 2, H - 0.23);
    disposables.push(sign.geometry, signMat, signTex);
    group.add(sign);
  } else {
    const display = new LedDisplay(5);
    displays.push(display);
    const clock = trackClock(display, disposables);
    // infield, just past the line, angled toward the runners and the main stand
    clock.position.set(fx + 2.4, inner + 1.15, 0);
    clock.rotation.z = Math.atan2(0.9, 1);
    group.add(clock);
  }
  return {
    group,
    displays,
    dispose() {
      disposables.forEach((d) => d.dispose());
      displays.forEach((d) => d.dispose());
      group.removeFromParent();
    },
  };
}
