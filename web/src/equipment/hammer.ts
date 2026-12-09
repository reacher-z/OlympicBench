// Detailed hammer, one visual per header body so each part follows its own FK pose:
//   hammer_handle   rubber-sleeved grip, bent steel stirrup wires, swivel ring
//   hammer_wire_i   stranded steel wire link with eye loops (5 ball-jointed links)
//   hammer_head     polished head with a swivel boss toward the wire, team-colour band
// Link length, wire attach point and head radius come from the header geoms.
import {
  type BufferGeometry,
  CapsuleGeometry,
  CatmullRomCurve3,
  Color,
  CylinderGeometry,
  Group,
  type Material,
  Mesh,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  SphereGeometry,
  TorusGeometry,
  TubeGeometry,
  Vector3,
} from 'three/webgpu';
import { abs, bumpMap, float, fract, materialColor, mix, smoothstep, uv } from 'three/tsl';
import type { OlyrBody } from '../core/types';

interface Kit {
  rubber: Material;
  wire: Material;
  steel: Material;
  head: Material;
  band: Material;
}

let kit: Kit | null = null;

function materials(): Kit {
  if (kit) return kit;
  const rubber = new MeshStandardNodeMaterial({ color: new Color('#16181b'), roughness: 0.82 });
  const knurl = abs(fract(uv().x.mul(28)).sub(0.5)).mul(abs(fract(uv().y.mul(22)).sub(0.5))).mul(4);
  rubber.normalNode = bumpMap(knurl, float(0.6));
  rubber.name = 'hammer-grip';
  const wire = new MeshStandardNodeMaterial({ color: new Color('#c3c8ce'), metalness: 1, roughness: 0.3 });
  const strand = smoothstep(0.0, 0.5, abs(fract(uv().y.mul(34).add(uv().x.mul(3))).sub(0.5)).mul(2));
  wire.colorNode = mix(materialColor.mul(0.55), materialColor, strand);
  wire.normalNode = bumpMap(strand, float(0.8));
  wire.name = 'hammer-wire';
  const steel = new MeshStandardNodeMaterial({ color: new Color('#d4d8dc'), metalness: 1, roughness: 0.22 });
  steel.name = 'hammer-steel';
  const head = new MeshPhysicalNodeMaterial({ color: new Color('#d9b66a'), metalness: 0.75, roughness: 0.26, clearcoat: 0.6, clearcoatRoughness: 0.1 });
  head.name = 'hammer-head';
  const band = new MeshStandardNodeMaterial({ color: new Color('#3a7bd5'), metalness: 0.2, roughness: 0.35 });
  band.name = 'hammer-band';
  kit = { rubber, wire, steel, head, band };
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

function handle(body: OlyrBody): Group {
  const m = materials();
  const g = new Group();
  const bar = body.geoms.find((x) => x.name.includes('bar'));
  const half = bar ? bar.size[1] : 0.06;
  const r = bar ? bar.size[0] : 0.011;
  // wire attach point: where the next link starts (strut ends), +x
  const attach = 0.08;
  g.add(shared(new Mesh(cached(`grip:${half}`, () => new CapsuleGeometry(r * 0.95, 2 * half * 0.92, 6, 18)), m.rubber)));
  for (const s of [1, -1]) {
    const geo = cached(`strut:${s}:${half}`, () => {
      const c = new CatmullRomCurve3([
        new Vector3(-0.002, s * (half + 0.004), 0),
        new Vector3(0.012, s * (half + 0.006), 0),
        new Vector3(attach * 0.55, s * half * 0.42, 0),
        new Vector3(attach - 0.006, s * 0.004, 0),
      ]);
      return new TubeGeometry(c, 20, 0.0034, 8, false);
    });
    g.add(shared(new Mesh(geo, m.steel)));
    const ferrule = shared(new Mesh(cached(`ferrule:${r}`, () => new CylinderGeometry(r * 1.02, r * 1.02, 0.008, 16)), m.steel));
    ferrule.position.set(0, s * (half - 0.002), 0);
    g.add(ferrule);
  }
  const ring = shared(new Mesh(cached('swivel', () => new TorusGeometry(0.0075, 0.0022, 8, 20)), m.steel));
  ring.position.set(attach, 0, 0);
  ring.rotation.x = Math.PI / 2;
  g.add(ring);
  return g;
}

function link(body: OlyrBody, index: number): Group {
  const m = materials();
  const g = new Group();
  const geom = body.geoms[0];
  const len = geom ? 2 * geom.size[1] : 0.13;
  const x0 = geom ? geom.pos[0] - geom.size[1] : 0;
  const wire = shared(new Mesh(cached(`link:${len}`, () => new CylinderGeometry(0.0023, 0.0023, len - 0.012, 8, 1, true).rotateZ(-Math.PI / 2)), m.wire));
  wire.position.x = x0 + len / 2;
  g.add(wire);
  const eye = cached('eye', () => new TorusGeometry(0.0042, 0.0014, 6, 14));
  for (const [x, rot] of [
    [x0 + 0.003, 0],
    [x0 + len - 0.003, Math.PI / 2],
  ] as const) {
    const e = shared(new Mesh(eye, m.wire));
    e.position.x = x;
    // successive eyes interlock at right angles
    e.rotation.set(rot + (index % 2) * (Math.PI / 2), Math.PI / 2, 0);
    g.add(e);
  }
  return g;
}

function head(body: OlyrBody): Group {
  const m = materials();
  const g = new Group();
  const sphere = body.geoms.find((x) => x.type === 'sphere');
  const r = sphere ? sphere.size[0] : 0.052;
  g.add(shared(new Mesh(cached(`head:${r}`, () => new SphereGeometry(r, 48, 32)), m.head)));
  const boss = shared(new Mesh(cached(`boss:${r}`, () => new CylinderGeometry(r * 0.2, r * 0.26, r * 0.28, 20).rotateZ(Math.PI / 2)), m.steel));
  boss.position.x = -r * 0.98;
  g.add(boss);
  const eye = shared(new Mesh(cached('head-eye', () => new TorusGeometry(0.0048, 0.0016, 6, 14)), m.steel));
  eye.position.x = -r * 1.16;
  eye.rotation.y = Math.PI / 2;
  g.add(eye);
  // painted band around the head, perpendicular to the wire: shows the head's spin
  const band = shared(new Mesh(cached(`band:${r}`, () => new TorusGeometry(r * 0.985, r * 0.05, 8, 64).rotateY(Math.PI / 2)), m.band), true);
  g.add(band);
  return g;
}

/** Visual for one hammer body, or null when the body is not part of the hammer. */
export function buildHammerPart(body: OlyrBody): Group | null {
  const n = body.name;
  let g: Group | null = null;
  if (n === 'hammer_handle') g = handle(body);
  else if (n.startsWith('hammer_wire_')) g = link(body, Number(n.slice('hammer_wire_'.length)) || 0);
  else if (n === 'hammer_head') g = head(body);
  if (g) g.name = n;
  return g;
}
