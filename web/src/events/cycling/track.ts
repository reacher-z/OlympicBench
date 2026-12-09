// Velodrome track surface: waxed pine boards laid along the riding direction with the
// course's painted lines computed in the shader (exact lane-local offsets from the header),
// a cote d'azur band at the inner edge, a safety apron and the infield. The boards carry a
// clear coat, so the post pipeline's SSR reflects riders and lamps in them. The flat home
// straight is the recorded course; turns and the back straight are banked styling built
// from the same (s, u) parameterisation.
import {
  BufferGeometry,
  Float32BufferAttribute,
  Group,
  type Light,
  Mesh,
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Shape,
  ShapeGeometry,
  Vector3,
} from 'three/webgpu';
import {
  abs,
  clamp,
  cross,
  dot,
  exp,
  float,
  floor,
  fract,
  fwidth,
  hash,
  inverseSqrt,
  lights,
  max,
  mix,
  mod,
  mx_noise_float,
  normalView,
  positionView,
  positionWorld,
  sin,
  smoothstep,
  step,
  texture,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import type { QualityTier } from '../../core/types';
import type { Course, Oval } from './layout';
import { infieldGraphicTexture } from './textures';

/** sRGB hex -> linear rgb tuple */
export function lin(hex: number): [number, number, number] {
  const c = [(hex >> 16) & 255, (hex >> 8) & 255, hex & 255].map((v) => {
    const s = v / 255;
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return [c[0], c[1], c[2]];
}

const v3 = (c: [number, number, number]) => vec3(c[0], c[1], c[2]);

/** Grid over (s, u) mapped through the oval. uv = (s, u) in metres. */
/**
 * Ray tests (the director's stand-clearance probes) run against a coarse stand-in of the same
 * surface; the rendered mesh keeps its detail. Returns the stand-in geometry (caller disposes).
 */
export function coarseRaycast(mesh: Mesh, proxy: BufferGeometry): BufferGeometry {
  const stand = new Mesh(proxy, mesh.material);
  mesh.raycast = (raycaster, hits) => {
    stand.matrixWorld.copy(mesh.matrixWorld);
    const n = hits.length;
    stand.raycast(raycaster, hits);
    for (let i = n; i < hits.length; i++) hits[i].object = mesh;
  };
  return proxy;
}

export function ovalStrip(oval: Oval, s0: number, s1: number, ds: number, us: number[]): BufferGeometry {
  const ns = Math.max(1, Math.ceil((s1 - s0) / ds));
  const nu = us.length;
  const pos = new Float32Array((ns + 1) * nu * 3);
  const uvs = new Float32Array((ns + 1) * nu * 2);
  const p = { x: 0, y: 0, z: 0 };
  let k = 0;
  for (let i = 0; i <= ns; i++) {
    const s = s0 + ((s1 - s0) * i) / ns;
    for (let j = 0; j < nu; j++) {
      oval.at(s, us[j], p);
      pos[k * 3] = p.x;
      pos[k * 3 + 1] = p.y;
      pos[k * 3 + 2] = p.z;
      uvs[k * 2] = s;
      uvs[k * 2 + 1] = us[j];
      k++;
    }
  }
  const index: number[] = [];
  for (let i = 0; i < ns; i++) {
    for (let j = 0; j < nu - 1; j++) {
      const a = i * nu + j;
      const b = (i + 1) * nu + j;
      // winding so the face normal points up (+z) for increasing s along +x and u toward -y
      index.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  g.setIndex(index);
  g.computeVertexNormals();
  return g;
}

const range = (a: number, b: number, step: number) => {
  const out: number[] = [];
  const n = Math.max(1, Math.ceil((b - a) / step));
  for (let i = 0; i <= n; i++) out.push(a + ((b - a) * i) / n);
  return out;
};

export interface TrackOptions {
  tier: QualityTier;
  /** first x of the oval's home straight (s = 0) */
  x0: number;
  /** x range where transverse marks are painted (home straight) */
  straight: number;
  /** cote d'azur width inside the inner edge */
  cote: number;
  /** floodlight aim points on the deck: each lays a soft pool of light on the boards */
  pools?: Vector3[];
}

/** Sum of soft floodlight pools at the given aim points (world xy), 0..~1.5. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function lightPools(aims: Vector3[]): any {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let acc: any = float(0);
  const p = positionWorld.xy;
  // each pool is stretched across the track (the floods hang to the sides of it) and narrow
  // along it, so pools and darker gaps alternate down the straight
  const k = vec2(1 / 1.5, 1 / 4.2);
  for (const a of aims) {
    const d = p.sub(vec2(a.x, a.y)).mul(k);
    acc = acc.add(exp(dot(d, d).mul(-0.5)));
  }
  return acc;
}

/** View-space normal tilted by slopes (ds along the boards, du across them) in uv metres. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function tiltedNormal(ds: any, du: any): any {
  // cotangent frame from screen derivatives (works on the flat straight and the banking)
  const N = normalView;
  const p = positionView;
  const dp1 = p.dFdx();
  const dp2 = p.dFdy();
  const st = uv();
  const duv1 = st.dFdx();
  const duv2 = st.dFdy();
  const dp2perp = cross(dp2, N);
  const dp1perp = cross(N, dp1);
  const T = dp2perp.mul(duv1.x).add(dp1perp.mul(duv2.x));
  const B = dp2perp.mul(duv1.y).add(dp1perp.mul(duv2.y));
  const inv = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-12));
  return N.sub(T.mul(inv).mul(ds)).sub(B.mul(inv).mul(du)).normalize();
}

/** Board/paint shading for the track: waxed pine boards under a clear coat (SSR reflects it). */
function trackMaterial(course: Course, oval: Oval, opts: TrackOptions): MeshPhysicalNodeMaterial {
  const mat = new MeshPhysicalNodeMaterial({ name: 'velodrome:boards', clearcoat: 1, clearcoatRoughness: 0.12, metalness: 0, roughness: 0.42 });
  const st = uv();
  const s = st.x;
  const u = st.y;
  const W = oval.p.width;
  const P = course.pitch;

  // boards: 4.5 cm wide, ~4 m long with staggered butt joints
  const bw = 0.045;
  const bi = floor(u.div(bw));
  const bu = fract(u.div(bw));
  const rowOff = hash(bi.add(7)).mul(9.7);
  const segLen = 4.1;
  const along = s.add(rowOff).div(segLen);
  const seg = floor(along);
  const sf = fract(along);
  const id = bi.mul(131).add(seg.mul(17)).add(1000);
  // fine detail fades out where a board is narrower than ~4 px: distant boards average to one
  // satin tone (no barcode, no crawl), only seams and the wax carry texture up close
  const detail = clamp(float(1).sub(fwidth(u).mul(20)), 0, 1);
  const tint = mix(float(0.5), hash(id), detail);
  const tint2 = mix(float(0.5), hash(id.add(53)), detail);
  // even Siberian pine: +-8 % luminance board to board around one honey tone, a little ruddier
  // on some boards
  const pine = v3(lin(0xb08a5f));
  const ruddy = v3(lin(0xa87650));
  const grainN = mx_noise_float(vec2(s.mul(0.9).add(rowOff), u.mul(70).add(tint.mul(13))));
  const rings = sin(u.mul(260).add(grainN.mul(7)).add(tint2.mul(40))).mul(0.5).add(0.5);
  const grain = mix(float(0.5), rings.mul(0.75).add(grainN.mul(0.25).add(0.25)), detail);
  let wood = pine.mul(tint.sub(0.5).mul(0.16).add(1));
  wood = mix(wood, ruddy, tint2.mul(0.15));
  wood = wood.mul(grain.mul(0.16).add(0.92));
  // seams between boards and at butt joints (dark hairlines)
  const seamU = smoothstep(0.0, 0.07, bu).mul(smoothstep(1.0, 0.93, bu));
  const seamS = smoothstep(0.0, 0.0025, sf).mul(smoothstep(1.0, 0.9975, sf));
  const seam = mix(float(1), seamU.mul(seamS), detail.mul(0.65));
  wood = wood.mul(seam);
  // rubber line where riders ride: lane centres, darker and duller
  const lc = abs(mod(u, P).sub(P / 2));
  const rubberN = mx_noise_float(vec2(s.mul(0.35), u.mul(3)));
  const rubber = smoothstep(0.32, 0.0, lc).mul(rubberN.mul(0.3).add(0.5)).mul(step(0, u)).mul(step(u, W));
  wood = mix(wood, wood.mul(vec3(0.62, 0.6, 0.6)), rubber);

  // cote d'azur (inner band) and paint: the grain and seams read through the blue
  const coteCol = v3(lin(0x2a86c8)).mul(grain.mul(0.16).add(0.9)).mul(seam).mul(tint.mul(0.08).add(0.96));
  let col = mix(wood, coteCol, step(u, 0));
  const inLanes = step(-0.06, u).mul(step(u, W + 0.06));
  const aaU = fwidth(u).mul(0.8).add(0.0005);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let paint: any = float(0);
  for (const line of course.lines) {
    const d = abs(mod(u.add(line.at), P).sub(P / 2));
    const cov = smoothstep(aaU.add(line.halfWidth), aaU.negate().add(line.halfWidth), d).mul(inLanes).mul(line.alpha);
    col = mix(col, v3(lin(rgbHex(line.rgb))).mul(seam), cov);
    paint = max(paint, cov);
  }
  // transverse marks only on the home straight
  const x = s.add(opts.x0);
  const onStraight = step(0, s).mul(step(s, opts.straight)).mul(step(0, u)).mul(step(u, W));
  const aaS = fwidth(s).mul(0.8).add(0.0005);
  for (const mark of course.marks) {
    const d = abs(x.sub(mark.at));
    const cov = smoothstep(aaS.add(mark.halfWidth), aaS.negate().add(mark.halfWidth), d).mul(onStraight).mul(mark.alpha);
    col = mix(col, v3(lin(rgbHex(mark.rgb))).mul(seam), cov);
    paint = max(paint, cov);
  }
  if (opts.pools?.length) {
    // floodlit pools on the boards; between them the boards fall off toward the arena dark
    // (capped: pool + key never exceed ~1.05x albedo, so nothing clips from above)
    const pool = clamp(lightPools(opts.pools), 0, 1);
    col = col.mul(pool.mul(0.76).add(0.3));
  }
  mat.colorNode = col;
  mat.roughnessNode = mix(float(0.55), float(0.72), rubber).add(tint2.mul(0.08));
  // wax: a satin clear coat whose gloss varies board to board, dull on the rubber line and paint
  // (reflections of the ad boards smear into colour, the lettering does not read)
  const gloss = mix(float(0.34), float(0.44), tint).add(rubber.mul(0.14)).add(paint.mul(0.1)).add(float(1).sub(seam).mul(0.2));
  mat.clearcoatRoughnessNode = gloss;
  mat.clearcoatNode = mix(float(0.6), float(0.35), rubber);
  // every board sits a hair off true: reflections of the lamps break up board by board
  const tiltU = hash(id.add(31)).sub(0.5).mul(0.035).mul(detail);
  const tiltS = hash(id.add(77)).sub(0.5).mul(0.012).mul(detail);
  mat.normalNode = tiltedNormal(tiltS, tiltU);
  return mat;
}

function rgbHex(c: [number, number, number]): number {
  // header rgba are linear-ish 0..1 display colours; treat them as sRGB values
  const to = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 255);
  return (to(c[0]) << 16) | (to(c[1]) << 8) | to(c[2]);
}

function apronMaterial(): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ name: 'velodrome:apron', roughness: 0.62, metalness: 0 });
  const p = positionWorld;
  const n = mx_noise_float(p.xy.mul(3.1)).mul(0.5).add(0.5);
  const speck = step(0.82, hash(floor(p.x.mul(180)).add(floor(p.y.mul(180)).mul(733))));
  m.colorNode = mix(v3(lin(0x2f4a66)), v3(lin(0x3a5878)), n).mul(float(0.92).add(speck.mul(0.12)));
  return m;
}

function infieldMaterial(oval: Oval): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ name: 'velodrome:infield', roughness: 0.5, metalness: 0 });
  const p = positionWorld;
  const n = mx_noise_float(p.xy.mul(0.35)).mul(0.5).add(0.5);
  // sports-floor court lines
  const lx = abs(fract(p.x.div(12)).sub(0.5));
  const lineX = smoothstep(0.004, 0.0, abs(lx.sub(0.5)).sub(0.0));
  // work lights over the team pens (home side) and the warm-up row (back side)
  const { x0, x1, yIn, radius: R } = oval.p;
  const aims: Vector3[] = [];
  for (let k = 0; k < 4; k++) {
    const x = x0 + ((k + 0.5) * (x1 - x0)) / 4;
    aims.push(new Vector3(x, yIn + 7, 0), new Vector3(x, yIn + 2 * R - 6, 0));
  }
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let pool: any = float(0);
  for (const a of aims) {
    const d = p.xy.sub(vec2(a.x, a.y)).mul(vec2(1 / 9, 1 / 5));
    pool = pool.add(exp(dot(d, d).mul(-0.5)));
  }
  const lit = clamp(pool, 0, 1).mul(0.9).add(0.45);
  m.colorNode = mix(v3(lin(0x1a3150)), v3(lin(0x22405f)), n).add(vec3(0.03, 0.04, 0.05).mul(lineX)).mul(lit);
  m.roughnessNode = mix(float(0.35), float(0.6), n);
  return m;
}

export interface TrackBuild {
  group: Group;
  materials: { dispose(): void }[];
  /**
   * Restricts the lights the floor surfaces respond to (the riders' low rim light would
   * otherwise mirror in the clear coat as a broad glare across the boards).
   */
  setLights(list: Light[]): void;
}

export function buildTrack(oval: Oval, course: Course, opts: TrackOptions): TrackBuild {
  const group = new Group();
  group.name = 'velodrome:track';
  const W = oval.p.width;
  const S = oval.straight;
  const L = oval.length;
  const outer = oval.p.outer;
  const cote = opts.cote;
  const boards = trackMaterial(course, oval, opts);
  const apron = apronMaterial();
  const infield = infieldMaterial(oval);
  const textures: { dispose(): void }[] = [];

  const add = (geo: BufferGeometry, mat: MeshStandardNodeMaterial, name: string) => {
    const m = new Mesh(geo, mat);
    m.name = name;
    m.receiveShadow = true;
    group.add(m);
    return m;
  };
  // flat home straight incl. cote d'azur (the recorded course)
  add(ovalStrip(oval, 0, S, S / 24, range(-cote, W, W / 8)), boards, 'track:home');
  // home straight outer banking strip
  add(ovalStrip(oval, 0, S, 1.0, range(W, W + outer, outer / 4)), boards, 'track:home-outer');
  // turns + back straight
  const us = [...range(-cote, 0, cote), ...range(0, W + outer, 0.75).slice(1)];
  const coarse = [-cote, 0, W / 2, W, W + outer];
  const t1 = add(ovalStrip(oval, S, S + oval.turn, 0.5, us), boards, 'track:turn1');
  add(ovalStrip(oval, S + oval.turn, 2 * S + oval.turn, 2.0, us), boards, 'track:back');
  const t2 = add(ovalStrip(oval, 2 * S + oval.turn, L, 0.5, us), boards, 'track:turn2');
  textures.push(coarseRaycast(t1, ovalStrip(oval, S, S + oval.turn, 3, coarse)));
  textures.push(coarseRaycast(t2, ovalStrip(oval, 2 * S + oval.turn, L, 3, coarse)));
  // safety apron all round
  const apronW = 3.2;
  add(ovalStrip(oval, 0, L, 0.75, [-cote - apronW, -cote]), apron, 'track:apron');
  // infield: rounded rectangle inside the apron
  const inset = cote + apronW;
  const p = { x: 0, y: 0, z: 0 };
  // denser sampling in the turns keeps the edge round
  const fine = new Shape();
  const M = 400;
  for (let i = 0; i < M; i++) {
    oval.at((L * i) / M, -inset + 0.02, p);
    if (i === 0) fine.moveTo(p.x, p.y);
    else fine.lineTo(p.x, p.y);
  }
  const inf = add(new ShapeGeometry(fine, 1), infield, 'track:infield');
  inf.position.z = -0.001;
  // floor graphic in the middle of the infield, reading from the home straight
  const gTex = infieldGraphicTexture();
  const gMat = new MeshBasicNodeMaterial({ name: 'velodrome:infield-graphic', transparent: true, depthWrite: false });
  gMat.colorNode = vec3(0.32, 0.55, 0.85).mul(0.5);
  gMat.opacityNode = texture(gTex, uv()).a.mul(0.75);
  const gw = Math.min(oval.straight * 0.8, 44);
  const graphic = new Mesh(new PlaneGeometry(gw, gw * (640 / 2048)), gMat);
  graphic.name = 'track:infield-graphic';
  graphic.position.set((oval.p.x0 + oval.p.x1) / 2, oval.p.yIn + oval.p.radius, 0.002);
  group.add(graphic);
  textures.push(gTex);
  return {
    group,
    materials: [boards, apron, infield, gMat, ...textures],
    setLights(list: Light[]) {
      for (const m of [boards, apron, infield]) {
        m.lightsNode = lights(list);
        m.needsUpdate = true;
      }
    },
  };
}
