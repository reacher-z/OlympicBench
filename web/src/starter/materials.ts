// Procedural TSL materials for the start official and his kit: wool twill blazer with
// satin lining, cotton cap and shirt, silk tie, gilt buttons, blued gun steel, checkered
// grips, the stand's powder-coated frame and rubber deck. No textures are downloaded.
import {
  Color,
  DoubleSide,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  type Node,
} from 'three/webgpu';
import {
  Fn,
  abs,
  color,
  faceDirection,
  float,
  fract,
  frontFacing,
  fwidth,
  mix,
  mx_fractal_noise_float,
  normalView,
  positionLocal,
  positionView,
  sin,
  smoothstep,
  uv,
  vec2,
  vec3,
} from 'three/tsl';

type FloatNode = Node<'float'>;
/** a float uniform node (TSL `uniform(0)`) */
export type FloatUniform = Node<'float'> & { value: number };

/** View-space normal perturbed by a procedural height field (screen-space derivatives). */
export function bumpedNormal(height: FloatNode, scale: number): Node<'vec3'> {
  return Fn(() => {
    const dpdx = positionView.dFdx();
    const dpdy = positionView.dFdy();
    const dhdx = height.dFdx().mul(scale);
    const dhdy = height.dFdy().mul(scale);
    const n = normalView;
    const r1 = dpdy.cross(n);
    const r2 = n.cross(dpdx);
    const det = dpdx.dot(r1).mul(faceDirection);
    const grad = det.sign().mul(dhdx.mul(r1).add(dhdy.mul(r2)));
    return det.abs().mul(n).sub(grad).normalize();
  })() as Node<'vec3'>;
}

/** Fades a high-frequency pattern out where it would alias (period under ~2 px). */
function aaFade(coord: FloatNode): FloatNode {
  return float(1).sub(smoothstep(0.25, 0.6, fwidth(coord))) as FloatNode;
}

/**
 * Anti-aliased line of physical width `w` (same units as `d`, the distance to the line):
 * a 1-pixel minimum edge from fwidth, faded out by coverage once the line is under a pixel.
 */
export function aaLine(d: FloatNode, w: number): FloatNode {
  const fw = fwidth(d).max(1e-6);
  const half = float(w * 0.5);
  const edge = float(1).sub(smoothstep(half, half.add(fw), d));
  return edge.mul(float(w).div(fw.mul(2)).clamp(0, 1)) as FloatNode;
}

export interface FabricOptions {
  color: string;
  sheen: string;
  /** satin lining seen on back faces (open front, hem, cuffs) */
  lining?: string;
  roughness?: number;
  /** threads per metre of the diagonal twill */
  twill?: number;
  /** relief of the weave (bump scale) */
  relief?: number;
  /** u (0..1 around the garment, uv1.x) positions of sewn seams */
  seams?: number[];
  /** strength of the large drape folds */
  folds?: number;
  /** sleeve creases: 0..1 bend uniform and where along the sleeve (local axis) the joint is */
  crease?: { bend: FloatUniform; axis: 'x' | 'z'; at: number; span: number; dir: 1 | -1 };
}

/**
 * Wool twill: diagonal 2/2 ridges in metric uv, slow dye mottling, a soft low sheen for the
 * brushed nap, AA seams, low-frequency drape and (sleeves) creases that deepen as the joint
 * bends; satin lining on the inside.
 */
export function fabricMaterial(o: FabricOptions): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial(o.lining ? { side: DoubleSide } : {});
  const base = color(new Color(o.color));
  const lining = color(new Color(o.lining ?? o.color));
  const p = uv().mul(o.twill ?? 520);
  const diag = p.x.add(p.y);
  const fade = aaFade(diag);
  const ridge = sin(fract(diag).mul(Math.PI * 2)).mul(0.5).add(0.5);
  const cross = sin(fract(p.x.sub(p.y).mul(0.5)).mul(Math.PI * 2)).mul(0.5).add(0.5);
  const weave = ridge.mul(0.75).add(cross.mul(0.25)).mul(fade);
  const mottle = mx_fractal_noise_float(vec3(uv().mul(9), 0.37), 3, 2, 0.5).mul(0.5).add(0.5);
  let seam: FloatNode = float(0);
  for (const sx of o.seams ?? []) {
    // distance along the surface (uv1.x is normalized round the garment, ~1 m round)
    const d = abs(fract(uv(1).x.sub(sx).add(0.5)).sub(0.5)) as FloatNode;
    seam = seam.max(aaLine(d, 0.0022)) as FloatNode;
  }
  // drape: long soft folds falling from the shoulders (~8 cycles/m across, longer down)
  const drape = mx_fractal_noise_float(positionLocal.mul(vec3(8, 8, 3.2)), 3, 2, 0.5) as FloatNode;
  const folds = mx_fractal_noise_float(positionLocal.mul(vec3(22, 22, 7)), 2, 2, 0.45) as FloatNode;
  let crease: FloatNode = float(0);
  if (o.crease) {
    const c = o.crease;
    const along = (c.axis === 'x' ? positionLocal.x : positionLocal.z) as FloatNode;
    const dist = abs(along.sub(c.at)) as FloatNode;
    const win = float(1).sub(smoothstep(0, c.span, dist));
    // inner side of the bend
    const side = (c.axis === 'x' ? positionLocal.z : positionLocal.x).mul(c.dir).mul(40).clamp(0, 1);
    const rings = sin(along.mul(2 * Math.PI * 55).add(mx_fractal_noise_float(positionLocal.mul(40), 1, 2, 0.5).mul(2.5)));
    crease = rings.mul(win).mul(side.mul(0.7).add(0.3)).mul(c.bend) as FloatNode;
  }
  const outer = base
    .mul(float(0.9).add(weave.mul(0.12)))
    .mul(float(0.9).add(mottle.mul(0.18)))
    .mul(float(0.93).add(drape.mul(0.12)))
    .mul(float(1).sub(seam.mul(0.35)))
    .mul(float(1).sub(crease.max(0).mul(0.1)));
  m.colorNode = frontFacing.select(outer, lining.mul(float(0.85).add(ridge.mul(0.15).mul(fade))));
  m.roughnessNode = frontFacing.select(float(o.roughness ?? 0.86).sub(weave.mul(0.06)), float(0.42));
  m.metalness = 0;
  // wool nap: a broad grazing-angle sheen lobe is what separates cloth from painted clay
  m.sheen = 0.55;
  m.sheenRoughness = 0.62;
  m.sheenColor = new Color(o.sheen);
  // metres of relief: sub-mm weave, mm seams, ~3 mm drape, folds and creases
  const relief = o.relief ?? 1;
  const height = weave
    .mul(0.0004 * relief)
    .sub(seam.mul(0.0012))
    .add(drape.mul(0.006 * (o.folds ?? 1)))
    .add(folds.mul(0.0016 * (o.folds ?? 1)))
    .add(crease.mul(0.0016)) as FloatNode;
  m.normalNode = bumpedNormal(height, 1);
  return m;
}

/** Cotton twill for the cap and shirt: finer weave, matte, a little sheen. */
export function cottonMaterial(
  hex: string,
  opts: { panels?: number; seamDark?: number; stitchRows?: number[]; side?: typeof DoubleSide } = {},
): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial(opts.side !== undefined ? { side: opts.side } : {});
  const p = uv().mul(900);
  const diag = p.x.add(p.y);
  const fade = aaFade(diag);
  const ridge = sin(fract(diag).mul(Math.PI * 2)).mul(0.5).add(0.5).mul(fade);
  let seam: FloatNode = float(0);
  if (opts.panels) {
    // panel seams as thin AA lines, fading out where they converge at the crown button
    const a = uv(1).x.mul(opts.panels);
    const d = abs(fract(a).sub(0.5)).mul(-1).add(0.5).div(opts.panels) as FloatNode;
    seam = aaLine(d, 0.004).mul(float(1).sub(smoothstep(0.8, 0.95, uv(1).y))) as FloatNode;
  }
  for (const r of opts.stitchRows ?? []) {
    const d = abs(uv(1).y.sub(r)) as FloatNode;
    seam = seam.max(aaLine(d, 0.012).mul(0.6)) as FloatNode;
  }
  m.colorNode = color(new Color(hex))
    .mul(float(0.94).add(ridge.mul(0.06)))
    .mul(float(1).sub(seam.mul(opts.seamDark ?? 0.18)));
  m.roughnessNode = float(0.86).sub(ridge.mul(0.05));
  m.sheen = 0.5;
  m.sheenRoughness = 0.7;
  m.sheenColor = new Color('#ffffff');
  m.normalNode = bumpedNormal(ridge.mul(0.0003).sub(seam.mul(0.0008)) as FloatNode, 1);
  return m;
}

/** Silk tie: navy with thin diagonal gold stripes, satin-ish. */
export function tieMaterial(): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ side: DoubleSide });
  const s = uv().x.add(uv().y).mul(60);
  const stripe = smoothstep(0.42, 0.5, abs(fract(s).sub(0.5))).mul(aaFade(s));
  m.colorNode = mix(color(new Color('#101a3a')), color(new Color('#c9a043')), stripe);
  m.roughness = 0.38;
  m.sheen = 0.8;
  m.sheenRoughness = 0.3;
  m.sheenColor = new Color('#7f8fd0');
  return m;
}

export function goldMaterial(): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ color: new Color('#d9aa4a'), metalness: 1, roughness: 0.28 });
  m.clearcoat = 0.4;
  m.clearcoatRoughness = 0.15;
  return m;
}

/** Blued gun steel with fine machining marks along the barrel axis (local x). */
export function gunSteelMaterial(): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0.92, roughness: 0.3 });
  const lines = sin(positionLocal.y.add(positionLocal.z).mul(2600)).mul(0.5).add(0.5);
  m.colorNode = color(new Color('#1c2028')).mul(float(0.9).add(lines.mul(0.12)));
  m.roughnessNode = float(0.26).add(lines.mul(0.08));
  m.clearcoat = 0.5;
  m.clearcoatRoughness = 0.2;
  return m;
}

/** Checkered black polymer grips. */
export function gripMaterial(): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.6 });
  const a = positionLocal.x.add(positionLocal.z).mul(900);
  const b = positionLocal.x.sub(positionLocal.z).mul(900);
  const diamond = abs(fract(a).sub(0.5)).add(abs(fract(b).sub(0.5)));
  const h = smoothstep(0.35, 0.65, diamond) as FloatNode;
  m.colorNode = color(new Color('#15120f')).mul(float(0.85).add(h.mul(0.3)));
  m.normalNode = bumpedNormal(h, 0.0006);
  return m;
}

/** Powder-coated aluminium frame (graphite). */
export function frameMaterial(hex = '#2b2f36'): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ color: new Color(hex), metalness: 0.55, roughness: 0.42 });
  const n = mx_fractal_noise_float(positionLocal.mul(220), 2, 2, 0.5);
  m.normalNode = bumpedNormal(n as FloatNode, 0.00025);
  m.clearcoat = 0.25;
  m.clearcoatRoughness = 0.5;
  return m;
}

/** Anti-slip rubber deck: raised diamond studs on dark rubber, slightly worn. */
export function deckMaterial(): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ metalness: 0 });
  const p = positionLocal.xy.mul(28);
  const cell = fract(p).sub(0.5);
  const rot = vec2(cell.x.add(cell.y), cell.x.sub(cell.y));
  const stud = float(1).sub(smoothstep(0.18, 0.26, abs(rot.x).max(abs(rot.y).mul(2.6))));
  const wear = mx_fractal_noise_float(vec3(positionLocal.xy.mul(3), 1.7), 3, 2, 0.5).mul(0.5).add(0.5);
  m.colorNode = color(new Color('#1d1f24')).mul(float(0.8).add(stud.mul(0.25)).add(wear.mul(0.15)));
  m.roughnessNode = float(0.82).sub(stud.mul(0.25)).sub(wear.mul(0.1));
  m.normalNode = bumpedNormal(stud as FloatNode, 0.0012);
  return m;
}

/** Rubber / matte plastic. */
export function rubberMaterial(hex = '#121316', roughness = 0.75): MeshStandardNodeMaterial {
  return new MeshStandardNodeMaterial({ color: new Color(hex), roughness, metalness: 0 });
}

