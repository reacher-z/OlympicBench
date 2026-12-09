// Detailed javelin driven by the FK of the header's `javelin` body: a tapered lathe shaft
// (thickest at the centre of mass, thin tail), polished steel tip, cord-wound grip with
// helical grooves, and team-colour bands. Lengths come from the body's capsule geoms, so
// the visual spans exactly the simulated implement (body x axis, grip at the origin).
import {
  type BufferGeometry,
  Color,
  CylinderGeometry,
  Group,
  LatheGeometry,
  type Material,
  Mesh,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  Vector2,
} from 'three/webgpu';
import { abs, bumpMap, float, fract, materialColor, mix, smoothstep, uv } from 'three/tsl';
import type { OlyrBody } from '../core/types';

export interface JavelinDims {
  /** x of the tail end and the tip end (body frame) */
  x0: number;
  x1: number;
  /** grip centre and half length */
  gripX: number;
  gripHalf: number;
  /** max shaft radius */
  r: number;
}

/** Extents of the javelin from its capsule geoms (capsules lie along body x). */
export function javelinDims(body: OlyrBody): JavelinDims {
  let x0 = Infinity;
  let x1 = -Infinity;
  let gripX = 0;
  let gripHalf = 0.08;
  let r = 0.012;
  for (const g of body.geoms) {
    if (g.type !== 'capsule' && g.type !== 'cylinder') continue;
    const rad = g.size[0];
    const half = g.size[1] ?? 0;
    const ext = half + (g.type === 'capsule' ? rad : 0);
    x0 = Math.min(x0, g.pos[0] - ext);
    x1 = Math.max(x1, g.pos[0] + ext);
    if (g.name.includes('grip')) {
      gripX = g.pos[0];
      gripHalf = half;
      r = rad * 0.95;
    }
  }
  if (!Number.isFinite(x0)) {
    x0 = -0.81;
    x1 = 0.81;
  }
  return { x0, x1, gripX, gripHalf, r };
}

interface Kit {
  shaft: Material;
  tip: Material;
  cord: Material;
  band: Material;
  tail: Material;
}

let kit: Kit | null = null;

function materials(): Kit {
  if (kit) return kit;
  const shaft = new MeshPhysicalNodeMaterial({ color: new Color('#e9edf2'), metalness: 0.35, roughness: 0.24, clearcoat: 1, clearcoatRoughness: 0.08 });
  shaft.name = 'javelin-shaft';
  const tip = new MeshStandardNodeMaterial({ color: new Color('#d9dde2'), metalness: 1, roughness: 0.16 });
  tip.name = 'javelin-tip';
  // cord binding: tight helical wraps (uv.y along the grip, uv.x around)
  const cord = new MeshStandardNodeMaterial({ color: new Color('#d8d2c4'), roughness: 0.9 });
  const p = uv();
  const turns = float(56);
  const wrap = abs(fract(p.y.mul(turns).add(p.x)).sub(0.5)).mul(2); // 0 in the groove
  const groove = smoothstep(0.0, 0.55, wrap);
  cord.colorNode = mix(materialColor.mul(0.45), materialColor, groove);
  cord.normalNode = bumpMap(groove, float(1.2));
  cord.name = 'javelin-cord';
  const band = new MeshStandardNodeMaterial({ color: new Color('#3a7bd5'), metalness: 0.3, roughness: 0.22 });
  band.name = 'javelin-band';
  const tail = new MeshStandardNodeMaterial({ color: new Color('#22262c'), metalness: 0.4, roughness: 0.4 });
  tail.name = 'javelin-tail';
  kit = { shaft, tip, cord, band, tail };
  return kit;
}

const geoCache = new Map<string, BufferGeometry>();

function lathe(key: string, pts: [number, number][], seg = 20): BufferGeometry {
  let g = geoCache.get(key);
  if (g) return g;
  // lathe around +Y, then rotate so the axis is body +X
  g = new LatheGeometry(
    pts.map(([s, r]) => new Vector2(r, s)),
    seg,
  ).rotateZ(-Math.PI / 2);
  geoCache.set(key, g);
  return g;
}

function shared(m: Mesh, accent = false): Mesh {
  m.castShadow = true;
  m.receiveShadow = true;
  m.userData.sharedGeometry = true;
  m.userData.sharedMaterial = true;
  if (accent) m.userData.teamAccent = true;
  return m;
}

/** Shaft radius along the javelin (s in body x), max r at the grip, thin tail, tapered nose. */
export function shaftRadius(d: JavelinDims, s: number): number {
  const L = d.x1 - d.x0;
  const u = (s - d.x0) / L; // 0 tail .. 1 tip
  const g = (d.gripX - d.x0) / L;
  if (u < g) {
    const k = u / g;
    return d.r * (0.36 + 0.64 * Math.sin((k * Math.PI) / 2) ** 0.8);
  }
  const k = (u - g) / (1 - g);
  return d.r * (1 - 0.32 * k * k);
}

export function buildJavelin(body: OlyrBody): Group {
  const d = javelinDims(body);
  const m = materials();
  const L = d.x1 - d.x0;
  const key = `${d.x0.toFixed(4)}:${d.x1.toFixed(4)}:${d.r.toFixed(4)}`;
  const tipLen = L * 0.068;
  const tipStart = d.x1 - tipLen;
  const shaftPts: [number, number][] = [];
  shaftPts.push([d.x0 + 0.004, 0]);
  for (let i = 0; i <= 24; i++) {
    const s = d.x0 + 0.004 + ((tipStart - d.x0 - 0.004) * i) / 24;
    shaftPts.push([s, shaftRadius(d, s)]);
  }
  const g = new Group();
  g.name = 'javelin';
  g.add(shared(new Mesh(lathe(`shaft:${key}`, shaftPts, 18), m.shaft)));
  const rt = shaftRadius(d, tipStart);
  const tipPts: [number, number][] = [
    [tipStart - 0.004, rt * 0.98],
    [tipStart, rt * 1.04],
    [tipStart + tipLen * 0.18, rt * 1.0],
    [tipStart + tipLen * 0.55, rt * 0.72],
    [tipStart + tipLen * 0.85, rt * 0.3],
    [d.x1, 0],
  ];
  g.add(shared(new Mesh(lathe(`tip:${key}`, tipPts, 18), m.tip)));
  const tailPts: [number, number][] = [
    [d.x0, 0],
    [d.x0 + 0.002, shaftRadius(d, d.x0 + 0.02) * 0.8],
    [d.x0 + 0.022, shaftRadius(d, d.x0 + 0.022) * 1.06],
    [d.x0 + 0.026, shaftRadius(d, d.x0 + 0.026) * 0.98],
  ];
  g.add(shared(new Mesh(lathe(`tail:${key}`, tailPts, 14), m.tail)));
  // cord grip (cylinder so uv runs evenly along the binding)
  const gr = d.r * 1.13;
  let cordGeo = geoCache.get(`cord:${key}`);
  if (!cordGeo) {
    cordGeo = new CylinderGeometry(gr, gr, 2 * d.gripHalf, 24, 1, true).rotateZ(-Math.PI / 2).translate(d.gripX, 0, 0);
    geoCache.set(`cord:${key}`, cordGeo);
  }
  g.add(shared(new Mesh(cordGeo, m.cord)));
  const lip = (x: number) =>
    shared(new Mesh(lathe(`lip:${key}:${x.toFixed(3)}`, [[x - 0.004, d.r * 1.0], [x - 0.002, gr * 1.02], [x + 0.002, gr * 1.02], [x + 0.004, d.r * 1.0]], 18), m.tail));
  g.add(lip(d.gripX - d.gripHalf), lip(d.gripX + d.gripHalf));
  // team colour bands: one behind the grip, two thin ones toward the nose
  const band = (s0: number, s1: number) =>
    shared(
      new Mesh(
        lathe(`band:${key}:${s0.toFixed(3)}`, [[s0, shaftRadius(d, s0) * 1.012], [s0 + 0.001, shaftRadius(d, s0) * 1.03], [s1 - 0.001, shaftRadius(d, s1) * 1.03], [s1, shaftRadius(d, s1) * 1.012]], 18),
        m.band,
      ),
      true,
    );
  g.add(band(d.x0 + L * 0.2, d.x0 + L * 0.27), band(d.x0 + L * 0.64, d.x0 + L * 0.665), band(d.x0 + L * 0.68, d.x0 + L * 0.69));
  return g;
}
