// Photoreal G1 materials (TSL node materials, shared by every entrant). Each robot part is
// a stack of procedural layers in the body frame (see regions.ts for the baked attributes):
// anodized aluminum with a brushed grain, machined actuator end caps with lathe rings,
// satin polymer covers, carbon twill, rubber, clear-coated team paint, printed race bibs,
// a gloss visor with the provider mark, an emissive team accent strip and status LEDs.
// Team colours and the livery atlas cell come from per-object userData:
//   oPanel/oPanel2/oInk/oGlow/oAccent (Color), oSlot (0..7), oSide (+1 left, -1 right), oSeed.
// Detail is layered by scale so something survives at every camera distance: fine grain
// (brushing, bead, flake, lathe rings) for macro shots, 40-150 cycles/m roughness breakup and
// curvature panel lines for hero shots, anisotropic brushed highlights and two-tone team
// paint for broadcast distances.
import { Color, MeshPhysicalNodeMaterial, type Node, type Texture } from 'three/webgpu';
import {
  abs,
  atan,
  attribute,
  clamp,
  float,
  floor,
  fract,
  faceDirection,
  fwidth,
  length,
  max,
  min,
  mix,
  mx_fractal_noise_float,
  mx_noise_float,
  normalView,
  positionView,
  select,
  sin,
  smoothstep,
  texture,
  time,
  userData,
  vec2,
  vec3,
} from 'three/tsl';
import type { QualityTier } from '../core/types';
import { ATLAS_COLS, ATLAS_ROWS, BIB_H, BIB_W, HIP_H, HIP_V0, HIP_W, SLOTS, VISOR_H, VISOR_W } from './livery';
import type { RobotPart } from './regions';

type F = Node<'float'>;
type V3 = Node<'vec3'>;
type V2 = Node<'vec2'>;

interface Layer {
  col: V3;
  rough: F;
  metal: F;
  cc: F;
  ccr: F;
  /** height in meters (bump) */
  h: F;
  emis: V3;
  /** anisotropic (brushed) highlight strength along the baked tangent, 0..1 */
  aniso: F;
}

const c3 = (hex: string): V3 => {
  const c = new Color(hex);
  return vec3(c.r, c.g, c.b) as unknown as V3;
};
const f = (v: number): F => float(v) as F;

function blend(a: Layer, b: Layer, m: F): Layer {
  return {
    col: mix(a.col, b.col, m) as V3,
    rough: mix(a.rough, b.rough, m) as F,
    metal: mix(a.metal, b.metal, m) as F,
    cc: mix(a.cc, b.cc, m) as F,
    ccr: mix(a.ccr, b.ccr, m) as F,
    h: mix(a.h, b.h, m) as F,
    emis: mix(a.emis, b.emis, m) as V3,
    aniso: mix(a.aniso, b.aniso, m) as F,
  };
}

const ZERO3 = (): V3 => vec3(0, 0, 0) as unknown as V3;

/** Shared shader inputs, created per material build (nodes are cheap to construct). */
class Inputs {
  readonly P = attribute('oPos', 'vec3') as unknown as V3;
  readonly Nraw = attribute('oNrm', 'vec3') as unknown as V3;
  readonly N = (attribute('oNrm', 'vec3') as unknown as V3).normalize() as V3;
  readonly ring = attribute('oRing', 'vec4') as unknown as Node<'vec4'>;
  /** in-plane coordinates about the nearest actuator axis (m), exact under interpolation */
  readonly ang = attribute('oAng', 'vec2') as unknown as V2;
  readonly theta = atan((attribute('oAng', 'vec2') as unknown as V2).y, (attribute('oAng', 'vec2') as unknown as V2).x) as unknown as F;
  readonly rad = length(attribute('oAng', 'vec2') as unknown as V2) as unknown as F;
  readonly curv = attribute('oCurv', 'float') as unknown as F;
  /** convex edges (wear highlights) and cavities (dirt / occlusion), 0..1 */
  readonly edge = smoothstep(10, 90, attribute('oCurv', 'float') as unknown as F) as F;
  readonly cavity = smoothstep(-6, -70, attribute('oCurv', 'float') as unknown as F) as F;
  /** creases and panel joints (strongly concave) read as dark engraved lines */
  readonly groove = smoothstep(-40, -110, attribute('oCurv', 'float') as unknown as F) as F;
  readonly panel = userData('oPanel', 'color') as unknown as V3;
  readonly panel2 = userData('oPanel2', 'color') as unknown as V3;
  readonly ink = userData('oInk', 'color') as unknown as V3;
  readonly glow = userData('oGlow', 'color') as unknown as V3;
  readonly accent = userData('oAccent', 'color') as unknown as V3;
  readonly slot = userData('oSlot', 'float') as unknown as F;
  readonly side = userData('oSide', 'float') as unknown as F;
  readonly seed = userData('oSeed', 'float') as unknown as F;
  /** approximate meters per pixel at this fragment */
  readonly px = length(fwidth(attribute('oPos', 'vec3') as unknown as V3)).max(1e-6) as F;
  constructor(readonly detail: boolean) {}

  /** large-scale roughness / tint breakup (smudges, handling wear): ~55-220 cycles/m, -1..1 */
  breakup(seed = 0): F {
    if (!this.detail) return f(0);
    const n = mx_fractal_noise_float(this.P.mul(55).add(seed) as V3, 3, 2.0, 0.5) as unknown as F;
    return n.mul(this.fade(110)) as F;
  }

  /** 1 while a pattern of `freq` cycles/m is resolvable, fading to 0 before it aliases. */
  fade(freq: number): F {
    if (!this.detail) return f(0);
    return smoothstep(0.45, 0.12, this.px.mul(freq)) as F;
  }

  /** anti-aliased step: 1 where v > edge */
  aastep(edge: number, v: F): F {
    const w = fwidth(v).mul(0.75).max(1e-5);
    return smoothstep(w.negate().add(edge), w.add(edge), v) as F;
  }

  /** 1 inside the axis-aligned rectangle |a - ca| < ha, |b - cb| < hb, soft-edged in pixels */
  rect(a: F, b: F, ca: number, cb: number, ha: number, hb: number, r = 0.006): F {
    // rounded-rect signed distance
    const qx = abs(a.sub(ca)).sub(ha - r);
    const qy = abs(b.sub(cb)).sub(hb - r);
    const d = length(vec2(max(qx, 0), max(qy, 0))).add(min(max(qx, qy), 0)).sub(r) as F;
    return this.aastep(0, d.negate() as F);
  }
}

function noise(p: V3): F {
  return mx_noise_float(p) as unknown as F;
}

// ---------------------------------------------------------------------------
// base layers

/** Anodized aluminum: the oxide layer keeps a little diffuse response (metalness < 1). */
const LIMB_TINT = '#8c929b';
const FRAME_TINT = '#6b7079';

function anodized(I: Inputs, tint: string, rough = 0.42, metal = 0.8): Layer {
  const P = I.P;
  const brush = noise(vec3(P.x.mul(2600), P.y.mul(2600), P.z.mul(30)) as V3);
  const blotch = noise(P.mul(23) as V3);
  const fb = I.fade(2600);
  const fm = I.fade(23);
  const br = I.breakup(1.7);
  return {
    col: c3(tint).mul(float(1).add(brush.mul(0.06).mul(fb)).add(blotch.mul(0.03).mul(fm)).add(br.mul(0.03))) as V3,
    rough: f(rough).add(brush.mul(0.08).mul(fb)).add(blotch.mul(0.03).mul(fm)).add(br.mul(0.06)) as F,
    metal: f(metal),
    cc: f(0),
    ccr: f(0.2),
    h: brush.mul(6e-6).mul(fb) as F,
    emis: ZERO3(),
    aniso: f(0.5),
  };
}

function satinPolymer(I: Inputs, tint = '#2a2e35', rough = 0.42): Layer {
  const bead = noise(I.P.mul(1800) as V3);
  const fb = I.fade(1800);
  const blotch = noise(I.P.mul(17) as V3).mul(I.fade(17));
  const br = I.breakup(5.3);
  return {
    col: c3(tint).mul(float(1).add(blotch.mul(0.07)).add(br.mul(0.06))) as V3,
    rough: f(rough).add(bead.mul(0.06).mul(fb)).add(blotch.mul(0.04)).add(br.mul(0.1)) as F,
    metal: f(0),
    cc: f(0.3),
    ccr: f(0.28).add(br.mul(0.08)) as F,
    h: bead.mul(5e-6).mul(fb) as F,
    emis: ZERO3(),
    aniso: f(0),
  };
}

/** Planar coordinates on the face most aligned with the normal (body frame). */
function boxUV(I: Inputs): V2 {
  const an = abs(I.N);
  const P = I.P;
  return select(
    an.x.greaterThan(max(an.y, an.z)),
    vec2(P.y, P.z),
    select(an.y.greaterThan(an.z), vec2(P.x, P.z), vec2(P.x, P.y)),
  ) as unknown as V2;
}

function carbon(I: Inputs, tow = 0.0042): Layer {
  const uv = boxUV(I).div(tow) as V2;
  const cell = floor(uv);
  const fr = fract(uv);
  // 2x2 twill: diagonal staircase of warp / weft floats
  const k = cell.x.add(cell.y);
  const k4 = k.sub(floor(k.div(4)).mul(4));
  const warp = k4.lessThan(2);
  const prof = select(warp, sin(fr.y.mul(Math.PI)), sin(fr.x.mul(Math.PI))) as unknown as F;
  const fd = I.fade(1 / tow);
  const tone = mix(f(0.5), prof, fd) as F;
  return {
    col: mix(c3('#0b0c0f'), c3('#363b44'), tone.mul(select(warp, f(0.85), f(0.55)) as unknown as F)) as V3,
    rough: mix(f(0.32), select(warp, f(0.24), f(0.42)) as unknown as F, fd) as F,
    metal: f(0.15),
    cc: f(1),
    ccr: f(0.04).add(I.breakup(9.1).mul(0.03)) as F,
    h: prof.mul(2.5e-5).mul(fd) as F,
    emis: ZERO3(),
    aniso: f(0),
  };
}

function rubber(I: Inputs, tint = '#1b1c1f'): Layer {
  const s = noise(I.P.mul(2200) as V3);
  const fs = I.fade(2200);
  const br = I.breakup(3.3);
  return {
    col: c3(tint).mul(float(1).add(s.mul(0.1).mul(fs)).add(br.mul(0.08))) as V3,
    rough: f(0.8).add(s.mul(0.08).mul(fs)).add(br.mul(0.06)) as F,
    metal: f(0),
    cc: f(0),
    ccr: f(0.5),
    h: s.mul(1.4e-5).mul(fs) as F,
    emis: ZERO3(),
    aniso: f(0),
  };
}

/** Clear-coated two-tone team paint with metallic flake (gradient 0 = panel, 1 = panel2). */
function teamPaint(I: Inputs, gradient: F): Layer {
  const flake = noise(I.P.mul(9000) as V3);
  const ff = I.fade(9000);
  const br = I.breakup(7.7);
  const base = mix(I.panel, I.panel2, gradient) as V3;
  return {
    col: base.mul(float(1).add(flake.mul(0.07).mul(ff)).add(br.mul(0.03))) as V3,
    rough: f(0.34).add(flake.mul(0.12).mul(ff)).add(br.mul(0.06)) as F,
    metal: f(0.25),
    cc: f(1),
    ccr: f(0.035).add(br.mul(0.025)) as F,
    h: f(0),
    emis: ZERO3(),
    aniso: f(0),
  };
}

/** A layer plus the mask of where it applies (so later layers can avoid it). */
interface Masked {
  layer: Layer;
  mask: F;
}

/**
 * Machined aluminum end caps on actuator axes: lathe rings, a polished chamfer, a groove,
 * a dark hub and six socket-head bolts. r and theta come from the exact in-plane coordinates
 * (oAng), so the bolt circle stays round inside each triangle of the cap fan.
 */
function machinedCaps(I: Inputs, base: Layer, strength = 1): Masked {
  const r = I.rad;
  const h = I.ring.y as unknown as F;
  const c = I.ring.z as unknown as F;
  const k = I.ring.w as unknown as F;
  const onCap = smoothstep(0.82, 0.94, c).mul(I.aastep(0, k.mul(1.02).sub(r) as F)).mul(I.aastep(0, k.mul(1.6).sub(abs(h)) as F)) as F;
  const lathe = sin(r.mul(2 * Math.PI * 900)).mul(0.5).add(0.5) as F;
  const fl = I.fade(900);
  const rn = r.div(k.max(1e-3)) as F;
  // stepped faces: satin outer chamfer, turned annulus, darker anodized hub
  const chamfer = smoothstep(0.86, 0.9, rn).mul(smoothstep(1.0, 0.96, rn)) as F;
  const hub = smoothstep(0.36, 0.33, rn) as F;
  const groove = smoothstep(0.035, 0.0, abs(rn.sub(0.62))).mul(I.fade(400)) as F;
  const br = I.breakup(2.9);
  const metal: Layer = {
    col: mix(c3('#aeb3ba'), c3('#c9ccd2'), lathe.mul(fl).mul(0.6)).mul(float(1).sub(groove.mul(0.55))).mul(float(1).add(br.mul(0.04))) as V3,
    rough: max(f(0.22), f(0.27).add(lathe.mul(0.08).mul(fl)).sub(chamfer.mul(0.05)).add(groove.mul(0.2)).add(br.mul(0.06))) as F,
    metal: f(1),
    cc: f(0),
    ccr: f(0.2),
    h: lathe.mul(1.2e-6).mul(fl).sub(groove.mul(4e-5)) as F,
    emis: ZERO3(),
    aniso: f(0.75),
  };
  let capped = blend(metal, { ...metal, col: c3('#30343b'), rough: f(0.34), aniso: f(0.3) }, hub);
  // six socket-head bolts on a pitch circle; suppressed on the atan seam (theta wraps at +-pi)
  const theta = I.theta;
  const seg = Math.PI / 3;
  const dth = theta.sub(floor(theta.div(seg).add(0.5)).mul(seg));
  const bd = length(vec2(rn.sub(0.72), rn.mul(dth))) as F;
  const br0 = 0.085;
  const seam = smoothstep(0.5, 0.3, fwidth(theta)) as F;
  const bolt = I.aastep(0, float(br0).sub(bd) as F).mul(I.fade(60)).mul(seam) as F;
  const socket = I.aastep(0, float(br0 * 0.45).sub(bd) as F) as F;
  const dome = float(1).sub(bd.div(br0).pow(2)).max(0).sqrt();
  capped = blend(
    capped,
    {
      ...metal,
      col: mix(c3('#9aa0a8'), c3('#15171a'), socket) as V3,
      rough: mix(f(0.28), f(0.6), socket) as F,
      h: dome.mul(k).mul(0.012).sub(socket.mul(k).mul(0.01)) as F,
      aniso: f(0),
    },
    bolt,
  );
  const mask = onCap.mul(strength) as F;
  return { layer: blend(base, capped, mask), mask };
}

// ---------------------------------------------------------------------------
// livery prints

function atlasUV(cellIndex: F, u: F, v: F, aspect: number, v0 = 0): V2 {
  const col = cellIndex.sub(floor(cellIndex.div(ATLAS_COLS)).mul(ATLAS_COLS));
  const row = floor(cellIndex.div(ATLAS_COLS));
  // the art occupies `aspect` (h / w) of the cell height starting at v0
  const uu = col.add(clamp(u, 0.002, 0.998)).div(ATLAS_COLS);
  const vv = row.add(clamp(v, 0.002, 0.998).mul(aspect).add(v0)).div(ATLAS_ROWS);
  return vec2(uu, vv) as unknown as V2;
}

/** Race bib printed on a flat-ish chest/back region: projected along body x. */
function bibLayer(I: Inputs, atlas: Texture, front: boolean, cz: number): Masked {
  const P = I.P;
  const facing = front ? I.N.x : I.N.x.negate();
  const yy = front ? P.y : P.y.negate(); // u runs left->right as seen by a viewer facing the print
  const u = yy.div(BIB_W).add(0.5) as F;
  const v = float(cz + BIB_H / 2).sub(P.z).div(BIB_H) as F;
  const inside = I.rect(P.y as F, P.z as F, 0, cz, BIB_W / 2, BIB_H / 2, 0.005);
  const mask = inside.mul(smoothstep(0.35, 0.6, facing)) as F;
  const tex = texture(atlas, atlasUV(I.slot, u, v, BIB_H / BIB_W));
  const weave = noise(P.mul(5000) as V3).mul(I.fade(5000));
  return {
    mask,
    layer: {
      col: tex.rgb.mul(float(0.82).add(weave.mul(0.04))) as V3,
      rough: f(0.62).add(weave.mul(0.08)) as F,
      metal: f(0),
      cc: f(0.15),
      ccr: f(0.4),
      h: weave.mul(6e-6).add(1.2e-4) as F,
      emis: ZERO3(),
      aniso: f(0),
    },
  };
}

/** Small emissive LED dot at (y, z) on a face whose normal is along `axis` (+x front). */
function ledDot(I: Inputs, y: number, z: number, radius: number, frontSign: number): F {
  const d = length(vec2(I.P.y.sub(y), I.P.z.sub(z)));
  const facing = smoothstep(0.3, 0.6, I.N.x.mul(frontSign));
  return I.aastep(0, float(radius).sub(d) as F).mul(facing) as F;
}

/** Dark engraved panel lines from the curvature bake (joints between shells, creases). */
function panelLines(I: Inputs, L: Layer, amount = 1): Layer {
  const g = I.groove.mul(amount) as F;
  return { ...L, col: L.col.mul(float(1).sub(g.mul(0.6))) as V3, rough: L.rough.add(g.mul(0.3)) as F, cc: L.cc.mul(float(1).sub(g)) as F };
}

// ---------------------------------------------------------------------------
// parts

/** Upper torso shell height (body frame) where the team paint starts. */
const YOKE_Z = 0.12;

function partLayer(part: RobotPart, I: Inputs, atlas: Texture): Layer {
  const P = I.P;
  const N = I.N;
  switch (part) {
    case 'frame':
      return machinedCaps(I, panelLines(I, anodized(I, FRAME_TINT, 0.45, 0.78))).layer;
    case 'limb':
      return machinedCaps(I, panelLines(I, anodized(I, LIMB_TINT))).layer;
    case 'cover': {
      const base = satinPolymer(I);
      return panelLines(I, blend(base, carbon(I), smoothstep(0.55, 0.7, abs(N.y)) as F));
    }
    case 'torso': {
      let L = satinPolymer(I, '#353a42', 0.44);
      const upper = I.aastep(0, P.z.sub(YOKE_Z) as F);
      // carbon side pods on the lower torso
      L = blend(L, carbon(I), smoothstep(0.6, 0.8, abs(N.y)).mul(smoothstep(0.06, 0.075, abs(P.y))).mul(upper.oneMinus()) as F);
      // team shell: the whole upper torso around the bibs, panel colour on the chest, back and
      // shoulders, the second tone down the flanks
      const flank = smoothstep(0.45, 0.75, abs(N.y)).mul(smoothstep(0.24, 0.2, P.z)) as F;
      const paint = teamPaint(I, max(flank, smoothstep(0.2, 0.13, P.z)) as F);
      L = blend(L, paint, upper.mul(smoothstep(-0.92, -0.75, N.z)) as F);
      // waist seam and the model accent pinstripe just above it
      const seam = I.aastep(0, float(0.0012).sub(abs(P.z.sub(YOKE_Z - 0.0015))) as F).mul(I.fade(250)) as F;
      L = blend(L, { ...L, col: c3('#050506'), rough: f(0.7), cc: f(0), h: f(-1.5e-4) }, seam);
      const pin = I.aastep(0, float(0.0024).sub(abs(P.z.sub(YOKE_Z + 0.0045))) as F) as F;
      L = blend(L, { ...paint, col: I.accent }, pin.mul(smoothstep(-0.9, -0.7, N.z)) as F);
      L = panelLines(I, L);
      const front = bibLayer(I, atlas, true, 0.19);
      const back = bibLayer(I, atlas, false, 0.222);
      L = blend(L, front.layer, front.mask);
      L = blend(L, back.layer, back.mask);
      // status LEDs: green heartbeat + team colour above the bib on the chest; one on the back
      const beat = sin(time.mul(2.2).add(I.seed.mul(6.283))).mul(0.5).add(0.5);
      const ledA = ledDot(I, -0.062, 0.268, 0.0045, 1);
      const ledB = ledDot(I, -0.049, 0.268, 0.0045, 1);
      const ledC = ledDot(I, 0.0, 0.295, 0.005, -1);
      const ledMask = max(max(ledA, ledB), ledC) as F;
      const ledCol = c3('#39ff9a').mul(ledA.mul(beat.mul(0.7).add(0.3))).add(I.glow.mul(ledB.add(ledC))).mul(12) as V3;
      L = blend(L, { col: c3('#0a0b0c'), rough: f(0.1), metal: f(0), cc: f(1), ccr: f(0.02), h: f(0), emis: ledCol, aniso: f(0) }, ledMask);
      return L;
    }
    case 'head': {
      // helmet: deep clear-coated polymer shell over a satin graphite neck
      let L = satinPolymer(I, '#1d2026', 0.18);
      L = { ...L, cc: f(1), ccr: f(0.05).add(I.breakup(4.4).mul(0.03)) as F };
      const neck = I.aastep(0, float(0.343).sub(P.z) as F);
      L = blend(L, satinPolymer(I, '#2a2d33', 0.46), neck);
      // team crown stripe: 20 mm over the top of the helmet, from behind the forehead print to
      // the back rim; thin accent pinstripes either side
      const onDome = I.aastep(0, P.z.sub(0.434) as F).mul(I.aastep(0, float(0.052).sub(P.x) as F)) as F;
      const stripe = I.aastep(0, float(0.01).sub(abs(P.y)) as F).mul(onDome) as F;
      const pins = I.aastep(0, float(0.0011).sub(abs(abs(P.y).sub(0.0128))) as F).mul(onDome) as F;
      const paint = teamPaint(I, smoothstep(0.03, -0.05, P.x) as F);
      L = blend(L, paint, stripe);
      L = blend(L, { ...paint, col: I.accent }, pins);
      // provider mark printed on the forehead slope, projected along the slope normal so it
      // stays flat and legible from the front three-quarter
      const dN = vec3(0.62, 0, 0.785);
      const tV = vec3(-0.785, 0, 0.62);
      const rel = P.sub(vec3(0.064, 0, 0.4655));
      const pv = rel.dot(tV) as unknown as F;
      const u = P.y.div(VISOR_W).add(0.5) as F;
      const v = float(VISOR_H / 2).sub(pv).div(VISOR_H) as F;
      const inPrint = I.rect(P.y as F, pv, 0, 0, VISOR_W / 2, VISOR_H / 2, 0.002).mul(smoothstep(0.8, 0.9, N.dot(dN) as unknown as F)) as F;
      const print = texture(atlas, atlasUV(I.slot.add(SLOTS) as F, u, v, VISOR_H / VISOR_W));
      const pm = print.a.mul(inPrint) as F;
      L = blend(L, { col: print.rgb as unknown as V3, rough: f(0.3), metal: f(0), cc: f(1), ccr: f(0.04), h: f(0), emis: print.rgb.mul(0.1) as unknown as V3, aniso: f(0) }, pm);
      // emissive team accent strip round the helmet rim (10 mm), with a slow light sweep
      const stripZ = float(0.431).add(N.x.oneMinus().mul(0.004));
      const strip = I.aastep(0, float(0.005).sub(abs(P.z.sub(stripZ))) as F).mul(smoothstep(-0.45, -0.1, N.x)) as F;
      const sweep = sin(time.mul(1.6).sub(abs(P.y).mul(60)).add(I.seed.mul(6.283))).mul(0.2).add(0.8);
      L = blend(L, { ...L, col: c3('#0d0e10'), rough: f(0.2), metal: f(0) }, strip);
      L.emis = L.emis.add(I.glow.mul(strip.mul(sweep).mul(1.3))) as V3;
      return panelLines(I, L, 0.6);
    }
    case 'face': {
      // smoked glass over the sensor head: near-black, mirror clear coat, two team-colour
      // sensor dots glowing behind the glass
      const glass: Layer = { col: c3('#030405'), rough: f(0.05), metal: f(0.05), cc: f(1), ccr: f(0.02), h: f(0), emis: ZERO3(), aniso: f(0) };
      const fwd = smoothstep(0.55, 0.85, N.x) as F;
      const dotA = I.aastep(0, float(0.0032).sub(length(vec2(P.y.sub(0.017), P.z.sub(0.397)))) as F);
      const dotB = I.aastep(0, float(0.0032).sub(length(vec2(P.y.add(0.017), P.z.sub(0.397)))) as F);
      const halo = smoothstep(0.012, 0.0, length(vec2(abs(P.y).sub(0.017), P.z.sub(0.397)))) as F;
      const e = I.glow.mul(dotA.add(dotB).mul(4).add(halo.mul(0.15)).mul(fwd)) as V3;
      return { ...glass, emis: e };
    }
    case 'shoulder': {
      const caps = machinedCaps(I, anodized(I, LIMB_TINT));
      // outward-facing shell of the shoulder roll link
      const out = smoothstep(0.25, 0.55, N.y.mul(I.side)) as F;
      const m = out.mul(I.aastep(0, P.z.add(0.06) as F)).mul(caps.mask.oneMinus()) as F;
      return panelLines(I, blend(caps.layer, teamPaint(I, smoothstep(0.05, -0.05, P.z) as F), m));
    }
    case 'hiproll': {
      const caps = machinedCaps(I, panelLines(I, anodized(I, LIMB_TINT)));
      // upper-thigh cover: team panel on the front and sides below the roll motor
      const out = smoothstep(-0.45, -0.15, N.x) as F;
      const below = I.aastep(0, float(-0.032).sub(P.z) as F) as F;
      const paint = teamPaint(I, smoothstep(-0.04, -0.2, P.z).mul(0.35) as F);
      return blend(caps.layer, paint, out.mul(below).mul(caps.mask.oneMinus()) as F);
    }
    case 'thigh': {
      const caps = machinedCaps(I, panelLines(I, anodized(I, LIMB_TINT)));
      // team panel round the whole thigh shell; never on the end caps or the knee motor housing
      // (G1 hip_yaw_link: knee axis along y at x = -0.078, z = -0.177, housing radius ~0.045)
      const out = smoothstep(-0.75, -0.45, N.x) as F;
      const band = I.aastep(0, P.z.add(0.24) as F) as F;
      const paint = teamPaint(I, smoothstep(-0.02, -0.2, P.z).mul(0.65).add(0.35) as F);
      const knee = I.aastep(0, length(vec2(P.x.add(0.078), P.z.add(0.177))).sub(0.049) as F) as F;
      const keep = caps.mask.oneMinus().mul(knee) as F;
      let L = blend(caps.layer, paint, out.mul(band).mul(keep) as F);
      // model accent pinstripe at the top edge of the panel
      const stripe = I.aastep(0, float(0.0035).sub(abs(P.z.add(0.024))) as F).mul(out).mul(keep) as F;
      L = blend(L, { ...paint, col: I.accent }, stripe);
      // hip number sticker on the outer face (projected along body y)
      const cx = -0.008;
      const cz = -0.085;
      const hu2 = select(I.side.greaterThan(0), float(cx).sub(P.x).div(HIP_W).add(0.5), P.x.sub(cx).div(HIP_W).add(0.5)) as unknown as F;
      const hv = float(cz + HIP_H / 2).sub(P.z).div(HIP_H) as F;
      const onSide = smoothstep(0.55, 0.8, N.y.mul(I.side)) as F;
      const hipMask = I.rect(P.x as F, P.z as F, cx, cz, HIP_W / 2, HIP_H / 2, 0.004).mul(onSide).mul(keep) as F;
      const hip = texture(atlas, atlasUV(I.slot.add(SLOTS) as F, hu2, hv, HIP_H / HIP_W, HIP_V0));
      L = blend(L, { col: hip.rgb.mul(0.85) as unknown as V3, rough: f(0.5), metal: f(0), cc: f(0.6), ccr: f(0.1), h: f(8e-5), emis: ZERO3(), aniso: f(0) }, hipMask.mul(hip.a) as F);
      return L;
    }
    case 'shin': {
      const caps = machinedCaps(I, panelLines(I, anodized(I, '#8f959e')));
      // team-colour shin guard wrapping the forward face (second tone), so the livery reads
      // on the legs from a wide camera; carbon backing at its edges
      const guardN = smoothstep(0.05, 0.35, N.x) as F;
      const below = I.aastep(0, float(-0.06).sub(P.z) as F).mul(caps.mask.oneMinus()) as F;
      const edge = smoothstep(-0.25, 0.05, N.x).mul(below) as F;
      const L = blend(caps.layer, carbon(I), edge);
      return blend(L, teamPaint(I, f(0.7)), guardN.mul(below) as F);
    }
    case 'foot': {
      const upper = satinPolymer(I, '#25282e', 0.42);
      const sole = smoothstep(-0.4, -0.75, N.z).add(I.aastep(0, float(-0.025).sub(P.z) as F)).min(1) as F;
      let L = blend(upper, rubber(I), sole);
      // team flash along the side of the upper
      const flash = I.aastep(0, float(0.0045).sub(abs(P.z.sub(0.003).add(P.x.mul(0.18)))) as F).mul(smoothstep(0.5, 0.8, abs(N.y))) as F;
      L = blend(L, teamPaint(I, f(0.5)), flash);
      return panelLines(I, L);
    }
    case 'hand':
      return panelLines(I, rubber(I, '#26282c'));
    default:
      return anodized(I, '#6b7079');
  }
}

/** View-space normal perturbed by a procedural height field (meters), Mikkelsen 2010. */
function bumpNormal(h: F): V3 {
  const dpdx = positionView.dFdx();
  const dpdy = positionView.dFdy();
  const dhdx = h.dFdx();
  const dhdy = h.dFdy();
  const n = normalView;
  const r1 = dpdy.cross(n);
  const r2 = n.cross(dpdx);
  const det = dpdx.dot(r1).mul(faceDirection);
  const grad = det.sign().mul(dhdx.mul(r1).add(dhdy.mul(r2)));
  return det.abs().mul(n).sub(grad).normalize() as unknown as V3;
}

const ANISO_PARTS: ReadonlySet<RobotPart> = new Set(['frame', 'limb', 'shoulder', 'hiproll', 'thigh', 'shin']);

export interface RobotMaterialOptions {
  tier: QualityTier;
  atlas: Texture;
}

/** One shared node material per robot part. */
export function createPartMaterial(part: RobotPart, opts: RobotMaterialOptions): MeshPhysicalNodeMaterial {
  const detail = opts.tier !== 'low';
  const I = new Inputs(detail);
  const L = partLayer(part, I, opts.atlas);
  const m = new MeshPhysicalNodeMaterial();
  m.name = `g1:${part}`;
  // edge wear: convex edges catch light (brighter, smoother); cavities collect grime
  const wear = I.edge.mul(0.35);
  const grime = I.cavity;
  m.colorNode = L.col.mul(float(1).add(wear)).mul(float(1).sub(grime.mul(0.55)));
  m.aoNode = float(1).sub(grime.mul(0.7));
  m.roughnessNode = clamp(L.rough.sub(wear.mul(0.12)).add(grime.mul(0.18)), 0.02, 1);
  m.metalnessNode = clamp(L.metal, 0, 1);
  m.clearcoatNode = L.cc;
  m.clearcoatRoughnessNode = L.ccr;
  m.emissiveNode = L.emis;
  if (detail) m.normalNode = bumpNormal(L.h);
  // brushed / turned aluminum: anisotropic highlights along the baked tangent (high+ tiers)
  if (ANISO_PARTS.has(part) && (opts.tier === 'high' || opts.tier === 'ultra')) m.anisotropyNode = vec2(clamp(L.aniso, 0, 1), 0);
  return m;
}

export class RobotMaterials {
  private readonly cache = new Map<RobotPart, MeshPhysicalNodeMaterial>();
  constructor(private readonly opts: RobotMaterialOptions) {}

  get(part: RobotPart): MeshPhysicalNodeMaterial {
    let m = this.cache.get(part);
    if (!m) {
      m = createPartMaterial(part, this.opts);
      this.cache.set(part, m);
    }
    return m;
  }

  dispose(): void {
    for (const m of this.cache.values()) m.dispose();
    this.cache.clear();
  }
}
