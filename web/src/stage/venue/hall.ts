// Indoor hall kit shared by the aquatics centre and the velodrome: straight stepped stands,
// a long-span arched roof on plane trusses with purlins, high-bay lamp rows hung under the
// trusses, clerestory glazing, hanging banners and an end-wall video board.
import {
  BufferGeometry,
  Color,
  DoubleSide,
  ExtrudeGeometry,
  Float32BufferAttribute,
  Group,
  type Material,
  Matrix4,
  Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Shape,
  Vector3,
} from 'three/webgpu';
import type { GlowSource } from '../kit/atmosphere';
import type { BeamSpec, LampSpec } from '../kit/floodlights';
import { glassMaterial } from '../kit/surfaces';
import { Struts } from '../kit/struts';
import { bannerTexture } from '../kit/textures';
import { screenMaterial } from '../kit/materials';
import { tierProfile, type TierRows } from './common';

/**
 * Stepped straight stand between x0..x1 whose front edge is at y = yFront. `facing` +1: the
 * spectators look toward +y (the stand extends toward -y); -1 the opposite.
 */
export function straightStand(x0: number, x1: number, yFront: number, facing: 1 | -1, t: TierRows, backRise = 1.2): BufferGeometry {
  const prof = tierProfile(t, backRise);
  const shape = new Shape();
  const dMax = Math.max(...prof.map((p) => p[0]));
  shape.moveTo(t.d0, 0);
  shape.lineTo(dMax, 0);
  for (const [d, z] of prof) shape.lineTo(d, z);
  shape.lineTo(t.d0, 0);
  const geo = new ExtrudeGeometry(shape, { depth: x1 - x0, bevelEnabled: false, curveSegments: 1 });
  // shape x = depth away from the field, shape y = height, extrusion = along the stand
  const c1 = new Vector3(0, -facing, 0);
  const c2 = new Vector3(0, 0, 1);
  const c3 = new Vector3(facing > 0 ? -1 : 1, 0, 0);
  const m = new Matrix4().makeBasis(c1, c2, c3).setPosition(facing > 0 ? x1 : x0, yFront, 0);
  geo.applyMatrix4(m);
  geo.computeVertexNormals();
  return geo;
}

export interface HallSpec {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  /** eave height */
  wallH: number;
  /** ridge height (arched across y) */
  ridgeH: number;
  trussEvery: number;
  trussDepth: number;
  /** lamps per truss (spread across y) */
  lampsPerTruss: number;
  lampSpanY: [number, number];
  /** where the lamps aim (ground point; each lamp aims straight down biased toward it) */
  lampAim: Vector3;
  wallColor?: string;
  roofColor?: string;
  steelColor?: string;
  glazing?: { glow?: string; height: number };
  banners?: { colors: string[]; text: string[] };
}

export interface HallParts {
  group: Group;
  lamps: LampSpec[];
  glow: GlowSource[];
  beams: BeamSpec[];
  materials: Material[];
  roofZ: (y: number) => number;
}

export function buildHall(h: HallSpec): HallParts {
  const group = new Group();
  group.name = 'hall';
  const materials: Material[] = [];
  const yc = (h.y0 + h.y1) / 2;
  const half = (h.y1 - h.y0) / 2;
  const roofZ = (y: number) => h.wallH + (h.ridgeH - h.wallH) * (1 - ((y - yc) / half) ** 2);

  // walls (inside faces): long walls at y0/y1, end walls at x0/x1
  const wallMat = new MeshStandardNodeMaterial({ color: new Color(h.wallColor ?? '#2a2f38'), roughness: 0.85, side: DoubleSide });
  materials.push(wallMat);
  const lw = h.x1 - h.x0;
  const glazH = h.glazing?.height ?? 0;
  for (const y of [h.y0, h.y1]) {
    const w = new Mesh(new PlaneGeometry(lw, h.wallH - glazH), wallMat);
    w.rotation.x = Math.PI / 2;
    w.position.set((h.x0 + h.x1) / 2, y, (h.wallH - glazH) / 2);
    w.receiveShadow = true;
    group.add(w);
  }
  // end walls follow the roof arch
  for (const x of [h.x0, h.x1]) {
    group.add(new Mesh(archWall(h.y0, h.y1, roofZ, 32).translate(x, 0, 0), wallMat));
  }
  if (h.glazing) {
    const glass = glassMaterial({ glow: h.glazing.glow ?? '#1d3150', glowIntensity: 0.3, paneW: 3, paneH: 1.5 });
    materials.push(glass);
    for (const y of [h.y0, h.y1]) {
      const g = new Mesh(new PlaneGeometry(lw, glazH).scale(1, 1, 1), glass);
      setPlaneUvMetres(g.geometry, lw, glazH);
      g.rotation.x = Math.PI / 2;
      g.position.set((h.x0 + h.x1) / 2, y, h.wallH - glazH / 2);
      group.add(g);
    }
  }

  // roof shell: arched sheet (seen from below) with ribbed panels
  const roofMat = new MeshStandardNodeMaterial({ color: new Color(h.roofColor ?? '#3a3f48'), roughness: 0.8, side: DoubleSide });
  materials.push(roofMat);
  const nx = Math.max(2, Math.round(lw / 4));
  const ny = 32;
  const rg = new PlaneGeometry(lw, h.y1 - h.y0, nx, ny);
  const pos = rg.getAttribute('position');
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i) + (h.x0 + h.x1) / 2;
    const y = pos.getY(i) + yc;
    pos.setXYZ(i, x, y, roofZ(y) + 0.05);
  }
  rg.computeVertexNormals();
  const roof = new Mesh(rg, roofMat);
  roof.name = 'hall-roof';
  roof.receiveShadow = true;
  group.add(roof);

  // plane trusses following the arch + purlins
  const st = new Struts();
  const nTruss = Math.max(2, Math.floor(lw / h.trussEvery));
  const trussXs: number[] = [];
  const panels = 24;
  for (let i = 0; i <= nTruss; i++) {
    const x = h.x0 + (lw * i) / nTruss;
    if (i === 0 || i === nTruss) continue;
    trussXs.push(x);
    for (let k = 0; k < panels; k++) {
      const ya = h.y0 + ((h.y1 - h.y0) * k) / panels;
      const yb = h.y0 + ((h.y1 - h.y0) * (k + 1)) / panels;
      const ta = new Vector3(x, ya, roofZ(ya) - 0.25);
      const tb = new Vector3(x, yb, roofZ(yb) - 0.25);
      const depthA = h.trussDepth * (0.55 + 0.45 * (1 - Math.abs(ya - yc) / half));
      const depthB = h.trussDepth * (0.55 + 0.45 * (1 - Math.abs(yb - yc) / half));
      const ba = new Vector3(x, ya, roofZ(ya) - depthA);
      const bb = new Vector3(x, yb, roofZ(yb) - depthB);
      st.add(ta, tb, 0.3, 0.34).add(ba, bb, 0.3, 0.34).add(ta, ba, 0.14);
      if (k % 2) st.add(ta, bb, 0.12);
      else st.add(ba, tb, 0.12);
      if (k === panels - 1) st.add(tb, bb, 0.14);
    }
  }
  for (let k = 0; k <= 12; k++) {
    const y = h.y0 + ((h.y1 - h.y0) * k) / 12;
    st.add(new Vector3(h.x0, y, roofZ(y) - 0.3), new Vector3(h.x1, y, roofZ(y) - 0.3), 0.16, 0.22);
  }
  const steel = new MeshStandardNodeMaterial({ color: new Color(h.steelColor ?? '#d8dce2'), roughness: 0.45, metalness: 0.5 });
  materials.push(steel);
  const trussMesh = st.build(steel);
  trussMesh.name = 'hall-truss';
  trussMesh.castShadow = false;
  group.add(trussMesh);

  // high-bay lamps under every truss, beams from a sparse subset, glow per truss row
  const lamps: LampSpec[] = [];
  const glow: GlowSource[] = [];
  const beams: BeamSpec[] = [];
  const lampColor = new Color('#f4f6ff');
  trussXs.forEach((x, ti) => {
    const centre = new Vector3();
    for (let j = 0; j < h.lampsPerTruss; j++) {
      const y = h.lampSpanY[0] + ((h.lampSpanY[1] - h.lampSpanY[0]) * (j + 0.5)) / h.lampsPerTruss;
      const depth = h.trussDepth * (0.55 + 0.45 * (1 - Math.abs(y - yc) / half));
      const p = new Vector3(x, y, roofZ(y) - depth - 0.5);
      const dir = new Vector3(h.lampAim.x - x, h.lampAim.y - y, -p.z * 3).normalize();
      lamps.push({ pos: p, dir });
      centre.add(p);
      if ((j + ti) % 3 === 0) {
        beams.push({ apex: p.clone().addScaledVector(dir, 0.6), dir, length: p.z * 1.05, angle: 0.11, radius: 0.45, intensity: 0.025, color: lampColor });
      }
    }
    centre.divideScalar(h.lampsPerTruss);
    glow.push({ pos: centre, color: lampColor, intensity: 3, radius: (h.lampSpanY[1] - h.lampSpanY[0]) / 3 });
  });

  // banners hanging between trusses
  if (h.banners) {
    const { colors, text } = h.banners;
    let n = 0;
    for (let i = 0; i < trussXs.length - 1; i++) {
      for (const side of [-1, 1]) {
        const x = (trussXs[i] + trussXs[i + 1]) / 2;
        const y = yc + side * half * 0.55;
        const top = roofZ(y) - h.trussDepth * 0.8;
        const len = Math.min(7, top - h.wallH * 0.55);
        if (len < 2) continue;
        const tex = bannerTexture(colors[n % colors.length], '#ffffff', text[n % text.length]);
        const mat = screenMaterial(tex, { intensity: 0.55, scanlines: false });
        materials.push(mat);
        // two single-sided faces so the lettering reads correctly from both sides
        for (const face of [1, -1]) {
          const b = new Mesh(new PlaneGeometry(1.8, len), mat);
          b.rotation.set(Math.PI / 2, 0, (face * Math.PI) / 2, 'ZXY');
          b.position.set(x + face * 0.01, y, top - len / 2);
          b.name = 'banner';
          group.add(b);
        }
        n++;
      }
    }
  }
  // the shell never shadows the field: the key light stands in for the lamp rows under it
  group.traverse((o) => {
    o.userData.noShadow = true;
    o.castShadow = false;
    o.receiveShadow = o.name !== 'banner';
  });
  return { group, lamps, glow: thinGlow(glow, 12), beams, materials, roofZ };
}

/** Keeps at most `max` glow sources, evenly picked. */
export function thinGlow(g: GlowSource[], max: number): GlowSource[] {
  if (g.length <= max) return g;
  return Array.from({ length: max }, (_, i) => g[Math.floor((i * g.length) / max)]);
}

function archWall(y0: number, y1: number, roofZ: (y: number) => number, n: number): BufferGeometry {
  const pos: number[] = [];
  const idx: number[] = [];
  for (let i = 0; i <= n; i++) {
    const y = y0 + ((y1 - y0) * i) / n;
    pos.push(0, y, 0, 0, y, roofZ(y));
  }
  for (let i = 0; i < n; i++) {
    const a = i * 2;
    idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Rewrites a PlaneGeometry's uv to metres so pane/mullion patterns keep their real size. */
export function setPlaneUvMetres(g: BufferGeometry, w: number, h: number): void {
  const uvA = g.getAttribute('uv');
  for (let i = 0; i < uvA.count; i++) uvA.setXY(i, uvA.getX(i) * w, uvA.getY(i) * h);
  uvA.needsUpdate = true;
}
