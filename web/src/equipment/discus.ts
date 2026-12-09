// Detailed discus on the header's `discus` body (disc plane = body xy, axis = body z):
// lens-shaped carbon body with a team-colour printed ring and a white stripe that make the
// spin readable, polished steel rim with a rounded edge, brushed centre plates with screws.
// Radius and thickness come from the body's cylinder geoms.
import {
  type BufferGeometry,
  Color,
  CylinderGeometry,
  Group,
  LatheGeometry,
  type Material,
  Mesh,
  MeshStandardNodeMaterial,
  Vector2,
} from 'three/webgpu';
import { abs, atan, float, length, materialColor, max, mix, positionLocal, smoothstep, vec3 } from 'three/tsl';
import type { OlyrBody } from '../core/types';

export interface DiscusDims {
  /** outer radius and half thickness at the rim */
  R: number;
  rimHalf: number;
  /** half thickness at the centre */
  coreHalf: number;
}

export function discusDims(body: OlyrBody): DiscusDims {
  let R = 0.085;
  let rimHalf = 0.01;
  let coreHalf = 0.014;
  for (const g of body.geoms) {
    if (g.type !== 'cylinder') continue;
    if (g.name.includes('rim')) {
      R = g.size[0];
      rimHalf = g.size[1];
    } else if (g.name.includes('core')) coreHalf = g.size[1];
  }
  return { R, rimHalf, coreHalf };
}

interface Kit {
  body: Material;
  rim: Material;
  plate: Material;
  screw: Material;
}

let kit: Kit | null = null;

function materials(): Kit {
  if (kit) return kit;
  // lacquered body: team colour (material colour) with a white printed stripe + ring
  const body = new MeshStandardNodeMaterial({ color: new Color('#d0342c'), roughness: 0.26, metalness: 0.05 });
  const p = positionLocal;
  const r = length(p.xy);
  const stripe = smoothstep(0.0105, 0.0085, abs(p.y)).mul(smoothstep(0.03, 0.034, r));
  const ring = smoothstep(0.0025, 0.0012, abs(r.sub(0.068)));
  const chevron = smoothstep(0.004, 0.002, abs(atan(p.y, p.x).sub(1.2)).mul(r)).mul(smoothstep(0.036, 0.04, r)).mul(smoothstep(0.066, 0.06, r));
  const print = max(max(stripe, ring), chevron);
  // carbon body (fine twill weave), the team colour only in the printed ring and chevron
  const weave = smoothstep(0.35, 0.65, abs(p.x.add(p.y).mul(900).sin()).mul(abs(p.x.sub(p.y).mul(900).sin())));
  const carbon = mix(vec3(0.012, 0.013, 0.016), vec3(0.03, 0.032, 0.038), weave);
  const band = smoothstep(0.045, 0.048, r).mul(smoothstep(0.064, 0.061, r));
  const team = max(band, chevron);
  body.colorNode = mix(mix(carbon, materialColor, team), vec3(0.96, 0.96, 0.94), max(stripe, ring));
  body.roughnessNode = float(0.34).sub(weave.mul(0.06)).add(print.mul(0.12));
  body.name = 'discus-body';
  const rim = new MeshStandardNodeMaterial({ color: new Color('#e3e6ea'), metalness: 1, roughness: 0.18 });
  rim.name = 'discus-rim';
  const plate = new MeshStandardNodeMaterial({ color: new Color('#c9ced4'), metalness: 1, roughness: 0.25 });
  plate.name = 'discus-plate';
  const screw = new MeshStandardNodeMaterial({ color: new Color('#6c737c'), metalness: 1, roughness: 0.3 });
  kit = { body, rim, plate, screw };
  return kit;
}

const geoCache = new Map<string, BufferGeometry>();

function cached(key: string, make: () => BufferGeometry): BufferGeometry {
  let g = geoCache.get(key);
  if (!g) {
    g = make();
    geoCache.set(key, g);
  }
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

/** Lathe (around +Y) baked so the axis is body +Z. */
function lathe(pts: [number, number][], seg: number): BufferGeometry {
  return new LatheGeometry(
    pts.map(([r, z]) => new Vector2(r, z)),
    seg,
  ).rotateX(Math.PI / 2);
}

export function buildDiscus(body: OlyrBody): Group {
  const d = discusDims(body);
  const m = materials();
  const { R, coreHalf: c } = d;
  const edge = d.rimHalf * 0.72;
  const hubR = R * 0.3;
  const rimIn = R * 0.87;
  const key = `${R.toFixed(4)}:${c.toFixed(4)}:${edge.toFixed(4)}`;
  const zAt = (r: number) => {
    // lens profile from the hub (half thickness c) to the rim (half thickness ~edge)
    const u = Math.min(1, Math.max(0, (r - hubR) / (rimIn - hubR)));
    return c * 0.95 - (c * 0.95 - edge * 1.02) * (u * (0.55 + 0.45 * u));
  };
  const g = new Group();
  g.name = 'discus';
  const bodyPts: [number, number][] = [];
  for (let i = 0; i <= 10; i++) {
    const r = hubR + ((rimIn - hubR) * i) / 10;
    bodyPts.push([r, zAt(r)]);
  }
  // counter-clockwise in (r, z): out along the underside, back in along the top, so the lathe faces outward
  const ordered: [number, number][] = [...bodyPts.map(([r, z]) => [r, -z] as [number, number]), ...bodyPts.slice().reverse()];
  g.add(shared(new Mesh(cached(`body:${key}`, () => lathe(ordered, 64)), m.body), true));
  const rimPts: [number, number][] = [
    [rimIn - 0.002, -zAt(rimIn) - 0.0003],
    [R * 0.93, -edge * 0.98],
    [R * 0.975, -edge * 0.82],
    [R * 0.995, -edge * 0.5],
    [R, 0],
    [R * 0.995, edge * 0.5],
    [R * 0.975, edge * 0.82],
    [R * 0.93, edge * 0.98],
    [rimIn - 0.002, zAt(rimIn) + 0.0003],
  ];
  g.add(shared(new Mesh(cached(`rim:${key}`, () => lathe(rimPts, 72)), m.rim)));
  const plate = cached(`plate:${key}`, () => new CylinderGeometry(hubR * 1.02, hubR * 1.02, 2 * c, 40).rotateX(Math.PI / 2));
  g.add(shared(new Mesh(plate, m.plate)));
  const screwGeo = cached('screw', () => new CylinderGeometry(0.0028, 0.0028, 0.0012, 10).rotateX(Math.PI / 2));
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
    for (const s of [1, -1]) {
      const sc = shared(new Mesh(screwGeo, m.screw));
      sc.position.set(Math.cos(a) * hubR * 0.6, Math.sin(a) * hubR * 0.6, s * (c + 0.0004));
      g.add(sc);
    }
  }
  return g;
}
