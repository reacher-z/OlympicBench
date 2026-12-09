// Pool furniture: numbered starting blocks (physics start_block pose), finish touch pads
// (physics finish_touch_pad), backstroke flags (physics flag lines) and deck distance marks.
import {
  BoxGeometry,
  BufferGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  DoubleSide,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  type Material,
  type Texture,
  PlaneGeometry,
  Quaternion,
  SRGBColorSpace,
  TorusGeometry,
  Vector3,
} from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import type { Node } from 'three/webgpu';
import {
  abs,
  bumpMap,
  clamp,
  cos,
  exp,
  float,
  floor,
  instancedBufferAttribute,
  int,
  fract,
  fwidth,
  instanceColor,
  max,
  mix,
  mx_noise_float,
  positionGeometry,
  positionLocal,
  positionWorld,
  sin,
  smoothstep,
  texture,
  uniform,
  uniformArray,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import type { PoolLayout } from './layout';
import { POOL_LANES, slotY } from './layout';

/** cells in the lane-number atlas: digits 0..9 */
const DIGITS = 10;

/** Canvas with the digits 0..9 side by side (white on transparent), for lane plates. */
function digitAtlas(): CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = 128 * DIGITS;
  c.height = 128;
  const g = c.getContext('2d', { willReadFrequently: true });
  if (!g) return null;
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = '#ffffff';
  g.font = '700 104px "Helvetica Neue", Arial, sans-serif';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  for (let i = 0; i < DIGITS; i++) g.fillText(String(i), 128 * i + 64, 70);
  const t = new CanvasTexture(c);
  t.colorSpace = SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/** Pennant geometry: a triangle hanging from the wire (z = 0) to its tip at z = -PENNANT_LEN. */
/**
 * Lit lane digit on a block's dark panel. The digit is a uniform, so every lane's plate
 * shares one shader program; a flat plate cannot cover itself, so both faces draw in one pass.
 */
export function laneDigitMaterial(atlas: Texture, label: number): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ transparent: true, side: DoubleSide, depthWrite: false });
  m.forceSinglePass = true;
  const u = uv();
  const t = texture(atlas, vec2(u.x.add(uniform(label)).div(DIGITS), u.y));
  m.colorNode = vec3(2.2, 2.3, 2.5).mul(t.a);
  m.opacityNode = t.a;
  return m;
}

export const PENNANT_LEN = 0.22;

/**
 * Swing about the wire (the y axis through each pennant's top edge). three r187 applies
 * the instance matrix before positionNode, so the rotation is computed from the
 * pre-instance geometry and added as a delta; the top edge never leaves the wire.
 */
export function pennantSway(time: Node<'float'>) {
  // per-vertex: positionLocal + pennantOffset(positionGeometry.z, a)
  const g = positionGeometry;
  const hang = clamp(g.z.negate().div(PENNANT_LEN), 0, 1);
  // phase travels along the wire (world y after instancing); the tip flutters a little more
  const a = sin(time.mul(2.1).add(positionLocal.y.mul(0.9))).mul(0.22).add(sin(time.mul(5.3).add(positionLocal.y.mul(2.3))).mul(0.06).mul(hang));
  const delta = vec3(g.z.mul(sin(a)), 0, g.z.mul(cos(a)).sub(g.z));
  return positionLocal.add(delta);
}

/** One pennant: top edge on the wire (z = 0), tip PENNANT_LEN below. */
export function pennantGeometry(): BufferGeometry {
  const geo = new BufferGeometry();
  geo.setFromPoints([new Vector3(0, -0.12, 0), new Vector3(0, 0.12, 0), new Vector3(0, 0, -PENNANT_LEN)]);
  geo.computeVertexNormals();
  return geo;
}

/** CPU mirror of the sway delta in pennantSway, for a vertex at geometry height gz and swing a. */
export function pennantOffset(gz: number, a: number): [number, number, number] {
  return [gz * Math.sin(a), 0, gz * Math.cos(a) - gz];
}

export interface Furniture {
  group: Group;
  time: ReturnType<typeof uniform>;
  dispose(): void;
}

/** A timed touch at the finish: pool slot, broadcast time and finishing place (1-based). */
export interface Touch {
  slot: number;
  t: number;
  place: number;
}

/** Finishing places (1-based, by time) of touches given as broadcast times per slot. */
export function placeTouches(times: readonly { slot: number; t: number }[]): Touch[] {
  const done = times.filter((x) => Number.isFinite(x.t)).sort((a, b) => a.t - b.t);
  return done.map((x, i) => ({ slot: x.slot, t: x.t, place: i + 1 }));
}

/**
 * `labels`: the lane number shown on each slot's block (slot 0 = +y), null for none;
 * defaults to 1..8. `touches`: timed finishes; the pad's sensor band flashes on the touch
 * and the lane's place light at the wall shows the place from then on.
 */
export function buildFurniture(
  L: PoolLayout,
  labels: readonly (number | null)[] = Array.from({ length: POOL_LANES }, (_, s) => s + 1),
  touches: readonly Touch[] = [],
): Furniture {
  const group = new Group();
  group.name = 'swim:furniture';
  const time = uniform(0);
  const disposables: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);

  // ---- starting blocks ---------------------------------------------------------
  // A competition block on the physics start_block footprint: brushed-steel side frames on
  // a base plate, a lit lane-number panel facing the pool and the deck, a 10-degree wedge
  // platform with a grippy tread and bevelled edges, an adjustable kick plate on rails, side
  // grab handles, a backstroke bar under the front edge and reaction-light strips along the
  // platform sides.
  const B = L.block;
  const topZ = B.z + B.hz;
  const baseZ = L.deckZ;
  const H = topZ - baseZ;
  const steel = keep(new MeshPhysicalNodeMaterial({ color: new Color(0.62, 0.65, 0.69), roughness: 0.26, metalness: 1 }));
  steel.name = 'swim:block-steel';
  {
    // brushed grain along the frame
    const g = mx_noise_float(vec3(positionWorld.x.mul(3), positionWorld.y.mul(3), positionWorld.z.mul(260)));
    steel.roughnessNode = float(0.24).add(g.mul(0.05));
  }
  const shellMat = keep(new MeshPhysicalNodeMaterial({ color: new Color(0.86, 0.88, 0.9), roughness: 0.3, clearcoat: 0.5, clearcoatRoughness: 0.15 }));
  shellMat.name = 'swim:block-shell';
  const panelMat = keep(new MeshPhysicalNodeMaterial({ color: new Color(0.02, 0.025, 0.035), roughness: 0.2, clearcoat: 0.6 }));
  panelMat.name = 'swim:block-panel';
  const tread = keep(new MeshStandardNodeMaterial({ roughness: 0.85, metalness: 0 }));
  tread.name = 'swim:block-tread';
  {
    // moulded anti-slip diamonds, darker grooves
    const p = positionWorld.xy.mul(55);
    const dmd = abs(fract(p.x.add(p.y)).sub(0.5)).add(abs(fract(p.x.sub(p.y)).sub(0.5)));
    const groove = smoothstep(0.42, 0.5, dmd);
    tread.colorNode = mix(vec3(0.1, 0.105, 0.115), vec3(0.035, 0.038, 0.042), groove);
    tread.normalNode = bumpMap(float(1).sub(groove).mul(0.0007));
  }
  const ledMat = keep(new MeshBasicNodeMaterial());
  ledMat.name = 'swim:block-leds';
  ledMat.colorNode = vec3(0.35, 0.85, 2.2);
  const slope = (10 * Math.PI) / 180;
  const platLen = B.hx * 2;
  const platW = B.hy * 1.85;
  const frameY = B.hy * 0.8;
  const blockGeos = {
    base: keep(new RoundedBoxGeometry(platLen * 1.12, platW * 1.05, 0.025, 2, 0.008)),
    side: keep(new RoundedBoxGeometry(platLen * 0.82, 0.045, H - 0.05, 2, 0.012)),
    front: keep(new RoundedBoxGeometry(0.03, frameY * 2 - 0.05, H * 0.56, 2, 0.008)),
    platform: keep(new RoundedBoxGeometry(platLen, platW, 0.05, 3, 0.014)),
    treadTop: keep(new PlaneGeometry(platLen - 0.04, platW - 0.04)),
    rail: keep(new BoxGeometry(platLen * 0.55, 0.018, 0.014)),
    kick: keep(new RoundedBoxGeometry(0.05, platW * 0.86, 0.16, 2, 0.012)),
    handle: keep(new TorusGeometry(0.075, 0.011, 8, 16, Math.PI).rotateX(Math.PI / 2)),
    bar: keep(new CylinderGeometry(0.013, 0.013, platW * 0.92, 10).rotateX(Math.PI / 2)),
    led: keep(new BoxGeometry(platLen * 0.8, 0.006, 0.012)),
  };
  const atlas = digitAtlas();
  if (atlas) keep(atlas);
  const digitMats: MeshBasicNodeMaterial[] = [];
  for (let s = 0; s < POOL_LANES; s++) {
    const y = slotY(s, L.laneWidth);
    const lane = new Group();
    const label = labels[s] ?? null;
    lane.name = `swim:block:${label ?? `slot${s}`}`;
    lane.position.set(B.x, y, 0);
    const parts: Mesh[] = [];
    const add = (geo: BufferGeometry, mat: Material, x: number, yy: number, z: number, ry = 0) => {
      const m = new Mesh(geo, mat);
      m.position.set(x, yy, z);
      m.rotation.y = ry;
      parts.push(m);
      return m;
    };
    add(blockGeos.base, steel, -0.02, 0, baseZ + 0.0125);
    for (const sy of [1, -1]) add(blockGeos.side, steel, -0.03, sy * frameY, baseZ + (H - 0.05) / 2 + 0.02);
    add(blockGeos.front, panelMat, B.hx * 0.62, 0, baseZ + H * 0.42);
    add(blockGeos.front, panelMat, -B.hx * 0.7, 0, baseZ + H * 0.42);
    // the wedge platform: its top face runs 10 degrees down toward the water
    const platZ = topZ - 0.025;
    add(blockGeos.platform, shellMat, 0, 0, platZ, slope);
    const top = add(blockGeos.treadTop, tread, 0, 0, platZ + 0.0255, slope);
    top.receiveShadow = true;
    // kick plate on two rails at the back of the platform
    const backX = -B.hx * 0.48;
    const backZ = platZ + Math.sin(slope) * B.hx * 0.48 + 0.03;
    for (const sy of [1, -1]) add(blockGeos.rail, steel, backX + 0.02, sy * platW * 0.3, backZ, slope);
    add(blockGeos.kick, tread, backX, 0, backZ + 0.07, -0.55);
    // side grab handles at the front corners and the backstroke bar under the front edge
    for (const sy of [1, -1]) {
      const h = add(blockGeos.handle, steel, B.hx * 0.55, sy * (platW / 2 + 0.012), platZ - 0.06);
      h.rotation.set(Math.PI / 2, 0, 0);
    }
    add(blockGeos.bar, steel, B.hx + 0.025, 0, platZ - 0.12);
    // reaction-light strips along both platform sides
    for (const sy of [1, -1]) add(blockGeos.led, ledMat, 0, sy * (platW / 2 + 0.004), platZ - 0.012, slope);
    for (const o of parts) {
      o.castShadow = true;
      o.receiveShadow = true;
      o.userData.sharedGeometry = true;
      o.userData.sharedMaterial = true;
      lane.add(o);
    }
    if (atlas && label !== null) {
      const m = laneDigitMaterial(atlas, label);
      digitMats.push(m);
      const geo = new PlaneGeometry(0.2, 0.2);
      for (const side of [1, -1]) {
        const d = new Mesh(geo, m);
        // faces +x (toward the pool) and -x (toward the deck)
        d.rotation.set(Math.PI / 2, side > 0 ? Math.PI / 2 : -Math.PI / 2, 0);
        d.position.set(side > 0 ? B.hx * 0.62 + 0.017 : -B.hx * 0.7 - 0.017, 0, baseZ + H * 0.42);
        lane.add(d);
      }
      keep(geo);
    }
    group.add(lane);
  }
  digitMats.forEach((m) => keep(m));

  // ---- touch pads ----------------------------------------------------------------
  const P = L.pad;
  // Satin charcoal plate with horizontal grip ridges and a yellow sensor band along the top
  // (above the water, where the broadcast reads it). No clear coat: a glossy pad mirrors the
  // pool through half-resolution SSR as a jagged image.
  const padMat = keep(new MeshStandardNodeMaterial({ roughness: 0.5, metalness: 0 }));
  padMat.name = 'swim:touch-pad';
  {
    const lp = positionLocal; // pad-local: y across, z up
    const w = max(fwidth(lp.z), 0.0008);
    const wy = max(fwidth(lp.y), 0.0008);
    const above = (e: number, x: Node<'float'>, ww: Node<'float'>) => smoothstep(float(e).sub(ww), float(e).add(ww), x);
    const frame = max(above(P.hy - 0.025, abs(lp.y), wy), above(P.hz - 0.02, abs(lp.z), w));
    const band = above(P.hz - 0.11, lp.z, w).mul(float(1).sub(frame));
    // 8 mm grip ridges across the plate
    const ridge = fract(lp.z.mul(1 / 0.008)).sub(0.5).abs().mul(2);
    const ridgeFade = float(1).sub(smoothstep(0.15, 0.4, w.mul(125)));
    const plate = vec3(0.045, 0.05, 0.058).mul(mix(float(0.82), float(1.08), ridge.mul(ridgeFade).add(float(1).sub(ridgeFade).mul(0.5))));
    const yellow = vec3(0.88, 0.66, 0.04);
    padMat.colorNode = mix(mix(plate, yellow, band), vec3(0.012, 0.012, 0.014), frame);
    // the touch: the sensor band flashes white-hot for a few tenths of a second
    const touchT = uniformArray(
      Array.from({ length: POOL_LANES }, (_, k) => touches.find((x) => x.slot === k)?.t ?? 1e9),
      'float',
    );
    const slot = clamp(floor(float((POOL_LANES / 2) * L.laneWidth).sub(positionWorld.y).div(L.laneWidth)), 0, POOL_LANES - 1);
    const dt = time.sub(touchT.element(int(slot)) as unknown as Node<'float'>);
    const flash = exp(max(dt, 0).mul(-6.5)).mul(smoothstep(-0.02, 0.0, dt));
    padMat.emissiveNode = vec3(1.0, 0.92, 0.7).mul(flash.mul(2.8)).mul(band);
    padMat.roughnessNode = mix(mix(float(0.42), float(0.34), band), float(0.6), frame).add(ridge.mul(0.08));
    padMat.normalNode = bumpMap(ridge.mul(ridgeFade).mul(0.0006).mul(float(1).sub(band)));
  }
  const padGeo = keep(new BoxGeometry(P.hx * 2, P.hy * 2, P.hz * 2));
  for (let s = 0; s < POOL_LANES; s++) {
    const pad = new Mesh(padGeo, padMat);
    pad.position.set(L.padX + P.hx, slotY(s, L.laneWidth), P.z);
    pad.receiveShadow = true;
    pad.name = `swim:pad:${s + 1}`;
    group.add(pad);
  }

  // ---- lane place lights ---------------------------------------------------------
  // A small lit box on the coping at the end of each lane, facing the pool: dark until the
  // lane's touch, then its place (gold, silver, bronze, then white).
  if (atlas && touches.length) {
    const n = touches.length;
    const data = new Float32Array(n * 2);
    touches.forEach((x, i) => data.set([Math.min(9, x.place), x.t], i * 2));
    const A = instancedBufferAttribute<'vec2'>(new InstancedBufferAttribute(data, 2), 'vec2');
    const lightMat = keep(new MeshBasicNodeMaterial());
    lightMat.name = 'swim:place-lights';
    const u = uv();
    const digit = texture(atlas, vec2(u.x.add(A.x).div(DIGITS), u.y)).a;
    const on = smoothstep(0.0, 0.12, time.sub(A.y));
    const place = A.x;
    const tint = mix(
      mix(vec3(1.0, 0.72, 0.18), vec3(0.85, 0.9, 1.0), smoothstep(1.5, 1.6, place)),
      mix(vec3(1.0, 0.5, 0.22), vec3(0.9, 0.92, 0.95), smoothstep(3.5, 3.6, place)),
      smoothstep(2.5, 2.6, place),
    );
    lightMat.colorNode = mix(vec3(0.01, 0.011, 0.014), tint.mul(3.2), digit.mul(on));
    const faceGeo = keep(new PlaneGeometry(0.17, 0.17).rotateY(-Math.PI / 2).rotateX(0));
    const lights = new InstancedMesh(faceGeo, lightMat, n);
    const caseGeo = keep(new BoxGeometry(0.1, 0.24, 0.2));
    const caseMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.02, 0.021, 0.025), roughness: 0.4, metalness: 0.6 }));
    const cases = new InstancedMesh(caseGeo, caseMat, n);
    const mm = new Matrix4();
    const qq = new Quaternion();
    const one1 = new Vector3(1, 1, 1);
    const x0 = L.endX + 0.16;
    touches.forEach((x, i) => {
      const y = slotY(x.slot, L.laneWidth) - 0.55;
      cases.setMatrixAt(i, mm.compose(new Vector3(x0 + 0.05, y, L.deckZ + 0.1), qq, one1));
      // face toward -x (the pool), upright: the plane's +u runs along +y seen from -x
      qq.setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 2);
      lights.setMatrixAt(i, mm.compose(new Vector3(x0 - 0.002, y, L.deckZ + 0.1), qq, one1));
      qq.identity();
    });
    lights.name = 'swim:place-lights';
    cases.name = 'swim:place-light-cases';
    cases.castShadow = true;
    group.add(cases, lights);
    disposables.push(lights, cases);
  }

  // ---- backstroke flags ----------------------------------------------------------
  const poleY = L.halfWidth + 0.55;
  const poleGeo = keep(new CylinderGeometry(0.035, 0.04, L.flagWireZ + 0.15 - L.deckZ, 12).rotateX(Math.PI / 2));
  const footGeo = keep(new CylinderGeometry(0.12, 0.14, 0.04, 16).rotateX(Math.PI / 2));
  const wireMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.25, 0.27, 0.3), roughness: 0.4, metalness: 0.8 }));
  const pennantGeo = keep(pennantGeometry());
  const pennantMat = keep(new MeshStandardNodeMaterial({ roughness: 0.85, side: DoubleSide }));
  pennantMat.name = 'swim:pennants';
  // thin nylon: the hall lights glow through it a little
  pennantMat.emissiveNode = instanceColor.mul(0.07);
  pennantMat.positionNode = pennantSway(time as unknown as Node<'float'>);
  const colors = [new Color(0.85, 0.06, 0.06), new Color(0.95, 0.95, 0.96), new Color(0.05, 0.2, 0.75)];
  const spacing = 0.27;
  const nPer = Math.floor((2 * poleY) / spacing) - 1;
  const pennants = new InstancedMesh(pennantGeo, pennantMat, nPer * L.flagX.length);
  pennants.name = 'swim:pennants';
  const m = new Matrix4();
  const one = new Vector3(1, 1, 1);
  const q = new Quaternion();
  let k = 0;
  for (const fx of L.flagX) {
    for (const sy of [poleY, -poleY]) {
      const pole = new Mesh(poleGeo, steel);
      pole.position.set(fx, sy, (L.deckZ + L.flagWireZ + 0.15) / 2);
      pole.castShadow = true;
      const foot = new Mesh(footGeo, steel);
      foot.position.set(fx, sy, L.deckZ + 0.02);
      group.add(pole, foot);
    }
    const wire = new Mesh(keep(new CylinderGeometry(0.006, 0.006, 2 * poleY, 6)), wireMat);
    wire.position.set(fx, 0, L.flagWireZ);
    group.add(wire);
    for (let i = 0; i < nPer; i++) {
      const y = -poleY + spacing * (i + 1);
      pennants.setMatrixAt(k, m.compose(new Vector3(fx, y, L.flagWireZ - 0.005), q, one));
      pennants.setColorAt(k, colors[i % colors.length]);
      k++;
    }
  }
  pennants.castShadow = true;
  group.add(pennants);

  // ---- deck distance marks -------------------------------------------------------
  const markGeo = keep(new BoxGeometry(0.16, 0.7, 0.012));
  for (const mk of L.deckMarks) {
    const mat = keep(new MeshStandardNodeMaterial({ color: new Color(mk.rgba[0], mk.rgba[1], mk.rgba[2]), roughness: 0.5 }));
    for (const sy of [1, -1]) {
      const mark = new Mesh(markGeo, mat);
      mark.position.set(mk.x, sy * (L.halfWidth + 0.62), L.deckZ + 0.006);
      mark.receiveShadow = true;
      group.add(mark);
    }
  }

  return {
    group,
    time,
    dispose() {
      disposables.forEach((d) => d.dispose());
      pennants.dispose();
      group.removeFromParent();
    },
  };
}
