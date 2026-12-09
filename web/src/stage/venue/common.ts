// Helpers shared by the venue builders: seat layouts along bowls and straight stands, empty
// seat instancing, palette from the entrants' teams, scoreboard info.
import {
  BoxGeometry,
  Color,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  MeshStandardNodeMaterial,
  Quaternion,
  Vector3,
} from 'three/webgpu';
import { attribute } from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { Entrant } from '../../entrants/entrant';
import { MODELS, teamForProvider } from '../../teams/registry';
import type { SeatSpot } from '../kit/crowd';
import type { Oval } from '../kit/oval';
import type { ScoreboardInfo } from '../kit/textures';

export interface TierRows {
  /** offset of the first row's front edge */
  d0: number;
  z0: number;
  rows: number;
  depth: number;
  rise: number;
  /** where a spectator stands on the tread (m from the front edge) */
  stand?: number;
}

/** Stepped cross-section (outer/top first, so treads face up and risers face the field). */
export function tierProfile(t: TierRows, backRise = 1.2): [number, number][] {
  const pts: [number, number][] = [];
  for (let i = 0; i < t.rows; i++) {
    const d = t.d0 + i * t.depth;
    const z = t.z0 + i * t.rise;
    if (i === 0) pts.push([d, z - t.rise * 0.0]);
    pts.push([d + t.depth, z]);
    pts.push([d + t.depth, z + t.rise]);
  }
  const last = pts[pts.length - 1];
  pts.push([last[0], last[1] + backRise]);
  return pts.reverse();
}

export interface SeatLayoutOptions {
  pitch: number;
  /** base arc length between aisles */
  aisleEvery: number;
  aisleWidth: number;
  /** base arc length per crowd section */
  sectionLen: number;
  /** skip predicate (media tribune, scoreboards, gates) */
  skip?: (x: number, y: number, row: number, segment: number) => boolean;
  sectionOffset?: number;
}

/** Seat spots for every row of a tier around the oval, facing the field. */
export function ovalSeats(oval: Oval, t: TierRows, o: SeatLayoutOptions): SeatSpot[] {
  const out: SeatSpot[] = [];
  const P0 = oval.perimeter(0);
  const smp = { x: 0, y: 0, nx: 0, ny: 0, tx: 0, ty: 0, segment: 0 };
  for (let i = 0; i < t.rows; i++) {
    const d = t.d0 + i * t.depth + (t.stand ?? 0.45);
    const z = t.z0 + i * t.rise;
    const R = oval.r + d;
    // walk the base parameter so aisles stay radial on the bends
    let s = 0;
    while (s < P0) {
      oval.at(s, 0, smp);
      const onArc = smp.segment === 1 || smp.segment === 3;
      const step = onArc ? (o.pitch * oval.r) / R : o.pitch;
      const inAisle = ((s % o.aisleEvery) + o.aisleEvery) % o.aisleEvery < o.aisleWidth * (onArc ? oval.r / R : 1);
      if (!inAisle) {
        const dd = d + oval.extra(d, smp.ny);
        const x = smp.x + smp.nx * dd;
        const y = smp.y + smp.ny * dd;
        if (!o.skip?.(x, y, i, smp.segment)) {
          out.push({ x, y, z, yaw: Math.atan2(-smp.ny, -smp.nx), section: (o.sectionOffset ?? 0) + Math.floor(s / o.sectionLen) });
        }
      }
      s += step;
    }
  }
  return out;
}

/** Seat spots for a straight stand (rows along +x at y = y0 - i*depth, facing +y or -y). */
export function straightSeats(
  x0: number,
  x1: number,
  y0: number,
  facing: 1 | -1,
  t: TierRows,
  o: Omit<SeatLayoutOptions, 'sectionLen'> & { sectionLen: number },
): SeatSpot[] {
  const out: SeatSpot[] = [];
  for (let i = 0; i < t.rows; i++) {
    const y = y0 - facing * (t.d0 + i * t.depth + (t.stand ?? 0.45));
    const z = t.z0 + i * t.rise;
    for (let x = x0; x <= x1; x += o.pitch) {
      const local = x - x0;
      if (local % o.aisleEvery < o.aisleWidth) continue;
      if (o.skip?.(x, y, i, 0)) continue;
      out.push({ x, y, z, yaw: facing > 0 ? Math.PI / 2 : -Math.PI / 2, section: (o.sectionOffset ?? 0) + Math.floor(local / o.sectionLen) });
    }
  }
  return out;
}

/** Instanced stadium chairs for the seats nobody occupies. */
export function buildEmptySeats(spots: SeatSpot[], colors: Color[], seed = 11): Group {
  const g = new Group();
  g.name = 'seats';
  if (!spots.length) return g;
  const pan = new BoxGeometry(0.4, 0.42, 0.06).translate(0.02, 0, 0.42);
  const back = new BoxGeometry(0.05, 0.42, 0.42).translate(-0.2, 0, 0.66);
  const geo = mergeGeometries([pan.toNonIndexed(), back.toNonIndexed()])!;
  pan.dispose();
  back.dispose();
  const mat = new MeshStandardNodeMaterial({ roughness: 0.42, metalness: 0 });
  mat.colorNode = attribute('iColor', 'vec3');
  const bySection = new Map<number, SeatSpot[]>();
  for (const s of spots) {
    const l = bySection.get(s.section) ?? [];
    l.push(s);
    bySection.set(s.section, l);
  }
  let rs = seed;
  const rnd = () => ((rs = (rs * 16807) % 2147483647) / 2147483647);
  const m = new Matrix4();
  const q = new Quaternion();
  const up = new Vector3(0, 0, 1);
  const one = new Vector3(1, 1, 1);
  const p = new Vector3();
  for (const [section, list] of bySection) {
    const sg = geo.clone();
    const col = new Float32Array(list.length * 3);
    const mesh = new InstancedMesh(sg, mat, list.length);
    const base = colors[section % colors.length];
    list.forEach((s, i) => {
      q.setFromAxisAngle(up, s.yaw);
      m.compose(p.set(s.x, s.y, s.z), q, one);
      mesh.setMatrixAt(i, m);
      const v = 0.9 + rnd() * 0.15;
      col.set([base.r * v, base.g * v, base.b * v], i * 3);
    });
    sg.setAttribute('iColor', new InstancedBufferAttribute(col, 3));
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    mesh.name = `seats:${section}`;
    g.add(mesh);
  }
  geo.dispose();
  return g;
}

/** Team colours on the field first, then the rest of the roster (crowd shirts and flags). */
export function teamPalette(entrants: Entrant[]): Color[] {
  const seen = new Set<string>();
  const out: Color[] = [];
  const add = (hex: string) => {
    if (seen.has(hex)) return;
    seen.add(hex);
    out.push(new Color(hex));
  };
  for (const e of entrants) add(e.info.team.primary);
  for (const p of ['openai', 'google']) add(teamForProvider(p).primary);
  for (const m of Object.values(MODELS)) add(m.accent);
  return out;
}

export function scoreboardInfo(entrants: Entrant[], title: string): ScoreboardInfo {
  return {
    title,
    subtitle: 'Final',
    lines: entrants.slice(0, 8).map((e) => ({
      lane: e.info.lane + 1,
      name: e.info.displayName,
      color: e.info.team.primary,
    })),
  };
}
