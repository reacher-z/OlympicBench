// Night-final dressing for the home straight under the look-dev stadium: floodlight banks
// that pool light along the lanes and rim the robots from the far roof, plus a low floodlit
// haze that hangs over the infield and the far apron behind the runners. Everything here
// is event-local (the venue keeps its own rig); animated parts are pure functions of the
// broadcast time T, so paused frames and scrubbing are stable.
import {
  BackSide,
  Color,
  CylinderGeometry,
  DoubleSide,
  Vector3,
  Group,
  Mesh,
  MeshBasicNodeMaterial,
  PlaneGeometry,
  SphereGeometry,
  InstancedBufferAttribute,
  type Node,
  SpotLight,
  Sprite,
  SpriteNodeMaterial,
} from 'three/webgpu';
import {
  Fn,
  Loop,
  sqrt,
  cameraFar,
  fract,
  interleavedGradientNoise,
  inverseSqrt,
  screenCoordinate,
  texture,
  varying,
  cameraNear,
  cameraPosition,
  exp,
  max,
  abs,
  atan,
  dot,
  normalView,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  clamp,
  float,
  instancedBufferAttribute,
  length,
  mix,
  mx_noise_float,
  perspectiveDepthToViewZ,
  positionView,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  viewportDepthTexture,
} from 'three/tsl';
import type { QualityTier } from '../../../core/types';
import { tierAtLeast } from '../../../stage/tier';
import { wetTexture } from './textures';
import { makeAdditive, venueDebug } from './venue/common';

type V4 = Node<'vec4'>;

export interface NightSpec {
  startX: number;
  finishX: number;
  /** lane-1 infield edge / lane-8 outer edge (world y) */
  inner: number;
  outer: number;
  tier: QualityTier;
  /** WebGL2 backend: no depth-texture soft fade (the haze stays clear of the ground instead) */
  webgl?: boolean;
}

export interface NightBank {
  name: string;
  pos: [number, number, number];
  target: [number, number, number];
  color: string;
  /** illuminance at the target (lux-like, decay 2) */
  lux: number;
  /** strength of the visible shaft in the haze (0 = none) */
  shaft?: number;
  angle: number;
  penumbra: number;
  shadow?: boolean;
}

/**
 * Floodlight banks for the straight: three broad, soft-edged banks from the main-stand roof
 * (the light structure sits on the lanes: brightest over the blocks and the finish, ~25% down
 * between them, spilling evenly onto the near infield and fading toward the far stand), and a
 * cool low back-rim from the far stand's front gantry.
 */
export function nightBanks(s: Pick<NightSpec, 'startX' | 'finishX' | 'inner' | 'outer'>): NightBank[] {
  const L = s.finishX - s.startX;
  const mid = (s.inner + s.outer) / 2;
  const roofNear = s.outer - 30;
  const gantryFar = s.inner + 70;
  return [
    { name: 'pool:start', pos: [s.startX - 14, roofNear, 38], target: [s.startX, mid + 0.6, 0], color: '#ffe4c2', lux: 2.6, angle: 0.36, penumbra: 0.9, shaft: 0.1 },
    { name: 'pool:mid', pos: [s.startX + L * 0.5, roofNear - 6, 42], target: [s.startX + L * 0.5, mid - 0.4, 0], color: '#fff0de', lux: 0.4, angle: 0.36, penumbra: 0.9, shaft: 0.05 },
    { name: 'pool:finish', pos: [s.finishX + 16, roofNear, 38], target: [s.finishX + 5, mid + 0.4, 0], color: '#ffe4c2', lux: 3.1, angle: 0.36, penumbra: 0.9, shaft: 0.1 },
    // cool back-rim, low from the far stand's lighting gantry: clips the robots' shoulders and
    // heads against the bowl and lays a soft glare on the wet lanes toward the cameras. Its
    // shadow map also holds a blocker laid over the infield (see buildNightRig), so the grazing
    // rim never washes over the lawn behind the runners.
    { name: 'rim:far', pos: [(s.startX + s.finishX) / 2 + 3, gantryFar, 30], target: [(s.startX + s.finishX) / 2, mid, 1.0], color: '#cbd9ff', lux: 1.3, angle: 0.2, penumbra: 0.6, shadow: true, shaft: 0.04 },
  ];
}

/** Numeric look-dev knob from the `trk` hash list, e.g. `trk=vg0.004` (volume gain). */
function knob(dbg: Set<string>, key: string, fallback: number): number {
  for (const f of dbg) {
    if (!f.startsWith(key)) continue;
    const v = Number.parseFloat(f.slice(key.length));
    if (Number.isFinite(v)) return v;
  }
  return fallback;
}

/** A narrow floodlight beam seen in the haze (no light of its own: the banks light the field). */
export interface NightBeam {
  apex: [number, number, number];
  target: [number, number, number];
  /** half angle (rad) */
  angle: number;
  /** brightness of the shaft */
  strength: number;
  color: string;
}

/**
 * Beams from single lamps of the roof rings (the stadium's lamp ring runs ~24.5 m outside the
 * track's inner edge at z ~40.3). The far-ring beams rake sideways across the bowl, so the
 * cameras on the lanes looking at the far stand see them cross the upper part of the frame at
 * 35-45 degrees in front of the stand (crossing each other in an X), and dissolve in the haze
 * over the far infield; the near-ring beams do the same in front of the main stand for the
 * infield cameras that look back at it (photo finish, reverse angles).
 */
export function nightBeams(s: Pick<NightSpec, 'startX' | 'finishX' | 'inner' | 'outer'>): NightBeam[] {
  const far = s.inner + 97;
  const near = s.outer - 14.7;
  const z = 40.3;
  const cx = (s.startX + s.finishX) / 2;
  const warm = '#ffe7c7';
  const cool = '#dfe8ff';
  return [
    { apex: [cx - 58, far, z], target: [cx - 14, s.inner + 50, 0], angle: 0.016, strength: 1.0, color: cool },
    { apex: [cx - 24, far, z], target: [cx + 20, s.inner + 56, 0], angle: 0.014, strength: 0.85, color: warm },
    { apex: [cx + 54, far, z], target: [cx + 12, s.inner + 48, 0], angle: 0.016, strength: 1.0, color: warm },
    { apex: [cx + 22, far, z], target: [cx - 22, s.inner + 58, 0], angle: 0.014, strength: 0.8, color: cool },
    { apex: [cx - 40, near, z], target: [cx - 2, s.outer - 1.5, 0], angle: 0.014, strength: 0.7, color: warm },
    { apex: [cx + 42, near, z], target: [cx + 6, s.outer - 1.5, 0], angle: 0.014, strength: 0.7, color: cool },
  ];
}

/** Object layer seen only by the rim light's shadow camera (its infield blocker). */
export const RIM_LAYER = 7;

export interface NightRig {
  group: Group;
  update(T: number): void;
  dispose(): void;
}

export function buildNightRig(spec: NightSpec): NightRig {
  const group = new Group();
  group.name = 'track:night';
  const lights: SpotLight[] = [];
  const blockers: Mesh[] = [];
  const dbg = venueDebug();
  // below 'high' the rim has no shadow map (so no infield blocker): it stays a faint edge light
  const rimScale = tierAtLeast(spec.tier, 'high') ? 1 : 0.35;
  const banks = nightBanks(spec).map((b) => ({ ...b, lux: b.lux * (b.name.startsWith('rim') ? rimScale * knob(dbg, 'rl', 1) : knob(dbg, 'pl', 1)) }));
  for (const b of dbg.has('nolights') ? [] : banks) {
    const d = Math.hypot(b.pos[0] - b.target[0], b.pos[1] - b.target[1], b.pos[2] - b.target[2]);
    const spot = new SpotLight(new Color(b.color), b.lux * d * d, 0, b.angle, b.penumbra, 2);
    spot.name = b.name;
    spot.position.set(...b.pos);
    spot.target.position.set(...b.target);
    if (b.shadow && tierAtLeast(spec.tier, 'high')) {
      spot.castShadow = true;
      spot.shadow.mapSize.set(2048, 2048);
      spot.shadow.bias = -0.0002;
      spot.shadow.normalBias = 0.02;
      spot.shadow.camera.near = d * 0.6;
      spot.shadow.camera.far = d * 1.4;
      if (b.name.startsWith('rim')) {
        // an infield blocker only this light's shadow camera sees (layer RIM_LAYER): the rim
        // grazes the lanes and the robots, never the lawn between it and the kerb
        spot.shadow.camera.layers.enable(RIM_LAYER);
        const geo = new PlaneGeometry(spec.finishX - spec.startX + 120, 90);
        geo.translate((spec.startX + spec.finishX) / 2, spec.inner + 0.45 + 45, 0.12);
        const blocker = new Mesh(geo, new MeshBasicNodeMaterial({ side: DoubleSide }));
        blocker.name = 'track:rim-blocker';
        blocker.layers.set(RIM_LAYER);
        blocker.castShadow = true;
        blocker.receiveShadow = false;
        blocker.frustumCulled = false;
        group.add(blocker);
        blockers.push(blocker);
      }
    }
    group.add(spot, spot.target);
    lights.push(spot);
  }

  const T = uniform(0);
  const fx: (Sprite | Mesh)[] = [];
  if (spec.tier !== 'low' && !dbg.has('nohaze')) {
    // scene depth is readable on WebGPU only: WebGL2 keeps the venue's own fog and gets
    // depth-free beams (no ground mist, which would wash over the lanes there)
    const soft = !spec.webgl && !dbg.has('nosoft');
    if (soft) {
      if (!dbg.has('nomist')) fx.push(buildVeil(hazePoints(spec), T, { mode: 'add', soft, name: 'track:mist', color: '#e9dcc8', alpha: 0.004 }));
      if (!dbg.has('noshell')) fx.push(buildFogShell(spec, T, knob(dbg, 'fg', 1), knob(dbg, 'hg', 1)));
    }
    if (!dbg.has('noshafts')) {
      if (soft && tierAtLeast(spec.tier, 'high')) fx.push(buildVolume(banks, nightBeams(spec), T, spec.tier === 'ultra' ? 16 : 10, knob(dbg, 'vg', VOL_GAIN), knob(dbg, 'vn', 0.08), knob(dbg, 'bg', BEAM_GAIN)));
      else {
        // no scene depth to march against: the narrow beams as soft cone meshes
        nightBeams(spec).forEach((bm, i) =>
          fx.push(buildShaft({ name: `beam${i}`, pos: bm.apex, target: bm.target, color: bm.color, lux: 0, angle: bm.angle * 1.6, penumbra: 1, shaft: bm.strength }, i, T, soft)),
        );
      }
    }
    if (!dbg.has('nomotes')) fx.push(buildMotes(spec, banks, T, spec.tier === 'ultra' ? 4000 : spec.tier === 'high' ? 2600 : 1200, knob(dbg, 'mg', 0.25)));
  }
  for (const f of fx) {
    // hidden until the first frame: keeps the venue's env-map capture free of it
    f.visible = false;
    group.add(f);
  }

  return {
    group,
    update(t: number) {
      T.value = t;
      for (const f of fx) f.visible = true;
    },
    dispose() {
      for (const l of lights) {
        l.shadow?.map?.dispose();
        l.dispose();
      }
      for (const f of [...fx, ...blockers]) {
        f.geometry.dispose();
        (f.material as SpriteNodeMaterial | MeshBasicNodeMaterial).dispose();
      }
      group.removeFromParent();
    },
  };
}

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface HazePoint {
  x: number;
  y: number;
  z: number;
  size: number;
  seed: number;
  gain: number;
}

/** Where the low ground mist hangs: just behind the runners, on the far apron and down the run-outs. */
export function hazePoints(spec: Pick<NightSpec, 'startX' | 'finishX' | 'inner' | 'outer'>): HazePoint[] {
  const rnd = rng(0x2bad5e);
  const out: HazePoint[] = [];
  const add = (x: number, y: number, z: number, size: number, gain = 1) => out.push({ x, y, z, size, seed: rnd(), gain: gain * (0.7 + rnd() * 0.6) });
  const span = (lo: number, hi: number) => lo + rnd() * (hi - lo);
  {
    const xn = spec.startX - 30;
    const xf = spec.finishX + 30;
    // over the far infield (the grass right behind the runners stays clear and saturated)
    for (let i = 0; i < 22; i++) add(span(xn, xf), spec.inner + span(20, 40), span(1.5, 4.5), span(12, 22));
    // down the run-outs beyond the finish and behind the start (depth for the head-on cameras)
    for (let i = 0; i < 6; i++) add(spec.finishX + span(10, 30), spec.outer + rnd() * (spec.inner - spec.outer + 6), span(1.5, 3.5), span(10, 16), 0.6);
    for (let i = 0; i < 6; i++) add(spec.startX - span(12, 30), spec.outer + rnd() * (spec.inner - spec.outer + 6), span(1.5, 3.5), span(10, 16), 0.6);
  }
  return out;
}

interface VeilOptions {
  /** 'over': alpha-blended veil (absorbs and in-scatters); 'add': additive glow */
  mode: 'over' | 'add';
  soft: boolean;
  name: string;
  color: string;
  alpha: number;
}

/**
 * Big soft camera-facing veils with wispy noise, densest low down. Soft-depth faded against
 * the scene, so a veil never shows a seam where it meets the grass, a stand or a robot.
 */
function buildVeil(points: HazePoint[], T: Node<'float'>, o: VeilOptions): Sprite {
  const n = points.length;
  const a = new InstancedBufferAttribute(new Float32Array(points.flatMap((h) => [h.x, h.y, h.z, h.size])), 4);
  const b = new InstancedBufferAttribute(new Float32Array(points.flatMap((h) => [h.seed, h.gain, 0, 0])), 4);
  const p = instancedBufferAttribute(a) as unknown as V4;
  const q = instancedBufferAttribute(b) as unknown as V4;
  const seed = q.x;
  const gain = q.y;

  const mat = o.mode === 'add' ? makeAdditive(new SpriteNodeMaterial()) : new SpriteNodeMaterial({ transparent: true, depthWrite: false });
  mat.fog = false;
  // slow drift along +x (the breeze down the straight), bobbing a little
  const drift = vec3(T.mul(0.12).add(seed.mul(3)).sin().mul(0.6).add(T.mul(0.05)), T.mul(0.09).add(seed.mul(7)).sin().mul(0.4), 0);
  mat.positionNode = p.xyz.add(drift);
  mat.scaleNode = vec2(p.w.mul(1.6), p.w);

  const c = uv().sub(0.5).mul(2);
  const r2 = c.dot(c);
  const body = clamp(float(1).sub(r2), 0, 1).pow(2);
  // wisps: two octaves of 3D noise scrolled by T (deterministic)
  const w1 = mx_noise_float(vec3(c.x.mul(1.7).add(seed.mul(9)), c.y.mul(2.6), T.mul(0.035).add(seed.mul(4)))).mul(0.5).add(0.5);
  const w2 = mx_noise_float(vec3(c.x.mul(4.1).sub(T.mul(0.05)), c.y.mul(5.3).add(seed.mul(13)), T.mul(0.05))).mul(0.5).add(0.5);
  const wisp = smoothstep(0.2, 0.85, w1.mul(0.7).add(w2.mul(0.3)));
  // heavier at the bottom of each veil (ground haze)
  const low = smoothstep(1.0, -0.6, c.y);
  let dens: Node<'float'> = body.mul(wisp).mul(low).mul(gain);
  // keep veils from washing over the lens: fade those within a few metres of the camera
  dens = dens.mul(smoothstep(3.0, 10.0, length(positionView)));
  if (o.soft) {
    const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture().x, cameraNear, cameraFar);
    dens = dens.mul(smoothstep(0.0, o.mode === 'add' ? 2.5 : 6.0, positionView.z.sub(sceneZ)));
  }
  const col = new Color(o.color);
  if (o.mode === 'add') {
    // floodlit mist: warm white low down, cooler where it thins out on top
    const tint = mix(vec3(col.r, col.g, col.b).mul(vec3(0.75, 0.85, 1.05)), vec3(col.r, col.g, col.b), low);
    mat.colorNode = vec4(tint.mul(dens).mul(o.alpha), 1);
  } else {
    mat.colorNode = vec4(col.r, col.g, col.b, 1);
    mat.opacityNode = dens.mul(o.alpha).clamp(0, 0.6);
  }
  const sprite = new Sprite(mat);
  sprite.count = n;
  sprite.frustumCulled = false;
  sprite.renderOrder = o.mode === 'add' ? 9 : 8;
  sprite.castShadow = false;
  sprite.receiveShadow = false;
  sprite.name = o.name;
  return sprite;
}

/**
 * Aerial perspective for the bowl: a shell round the camera that lays a floodlit night haze
 * over whatever lies beyond FOG_START, using the scene depth behind each pixel (exponential
 * in the ray length, thinning with height). The lanes within ~15 m of the lens stay clear;
 * the infield takes ~15%, the far stand at ~80 m ~35-40%, so the bowl recedes in depth and
 * the floodlit lanes and the robots carry the frame. The haze is lit: a cool blue-grey that
 * warms toward the lamp colour low down, where the floodlights scatter most.
 */
const FOG_START = 15;
export const HAZE_DENSITY = 0.006;
function buildFogShell(spec: NightSpec, T: Node<'float'>, strength: number, glow: number): Mesh {
  const mat = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: BackSide });
  mat.fog = false;
  const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture().x, cameraNear, cameraFar).negate();
  const dir = normalize(positionWorld.sub(cameraPosition));
  const vdir = normalize(positionView);
  // distance along the ray to the opaque surface behind this pixel (sky: capped)
  const dist = sceneZ.div(max(vdir.z.negate(), 0.05)).min(240);
  const run = max(dist.sub(FOG_START), 0);
  // mean height of the hazed part of the ray
  const zMid = max(cameraPosition.z.add(dir.z.mul(dist.add(FOG_START).mul(0.5))), 0);
  const H = 12.0;
  const wisp = mx_noise_float(vec3(dir.x.mul(5.0).add(T.mul(0.004)), dir.y.mul(5.0), dir.z.mul(9.0).sub(T.mul(0.006)))).mul(0.3).add(1);
  const tau = run.mul(HAZE_DENSITY * strength).mul(exp(zMid.negate().div(H))).mul(wisp);
  const aerial = float(1).sub(exp(tau.negate())).min(0.62);
  // floodlit haze: blue-grey (#1a2233) high up, warmed by the lamps low down
  const low = exp(zMid.negate().div(8.0));
  const cool = new Color('#2a3550');
  const warm = new Color('#5a4a38');
  mat.colorNode = mix(vec3(cool.r, cool.g, cool.b), vec3(warm.r, warm.g, warm.b), low.mul(0.6)).mul(glow);
  mat.opacityNode = aerial;
  const geo = new SphereGeometry(12, 32, 16);
  const shell = new Mesh(geo, mat);
  shell.name = 'track:fogshell';
  shell.frustumCulled = false;
  shell.renderOrder = 50;
  shell.castShadow = false;
  shell.receiveShadow = false;
  shell.onBeforeRender = (_r, _s, camera) => {
    shell.position.copy(camera.position);
    shell.updateMatrixWorld();
  };
  void spec;
  return shell;
}

/**
 * Volumetric floodlight haze (WebGPU): a ray march through every bank's cone from the lens to
 * the opaque surface behind each pixel. Each sample scatters the banks' light toward the lens
 * (forward-peaked phase, inverse-square falloff, soft cone edge) in a low-lying, drifting haze;
 * the density is streaked radially from each lamp so the beams read as shafts. Additive with
 * alpha 0, so the post pipeline's G-buffers stay untouched.
 */
const VOL_MAX = 150;
const VOL_GAIN = 0.004;
const BEAM_GAIN = 0.8;
function buildVolume(banks: NightBank[], beams: NightBeam[], T: Node<'float'>, steps: number, gain: number, nearPools: number, beamGain: number): Mesh {
  const tex = wetTexture();
  const mat = makeAdditive(new MeshBasicNodeMaterial());
  mat.side = BackSide;
  mat.depthTest = false;
  const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture().x, cameraNear, cameraFar).negate();
  const vdir = normalize(positionView);
  const dist = sceneZ.div(max(vdir.z.negate(), 0.05)).min(VOL_MAX);
  const rd = normalize(positionWorld.sub(cameraPosition));
  const jitter = interleavedGradientNoise(screenCoordinate.xy);
  const lit = banks.filter((b) => (b.shaft ?? 0) > 0).map((b) => {
    const apex = new Vector3(...b.pos);
    const target = new Vector3(...b.target);
    const d = apex.distanceTo(target);
    const axis = target.clone().sub(apex).normalize();
    const c = new Color(b.color);
    return {
      apex: vec3(apex.x, apex.y, apex.z),
      axis: vec3(axis.x, axis.y, axis.z),
      // radiant intensity scaled so the illuminance at the target is `lux`
      // the main-stand pools sit behind the lens: they only add a faint glow round the lanes
      I: b.lux * d * d * (b.shaft ?? 1) * (b.name.startsWith('pool') ? nearPools / 0.3 : 1),
      minR2: (0.3 * d) ** 2,
      cosO: Math.cos(b.angle),
      cosI: Math.cos(b.angle * (1 - b.penumbra * 0.9)),
      color: vec3(c.r, c.g, c.b),
    };
  });
  mat.colorNode = Fn(() => {
    const acc = vec3(0, 0, 0).toVar();
    const t0 = float(2.0);
    const dt = max(dist.sub(t0), 0).div(steps);
    Loop(steps, ({ i }) => {
      const t = t0.add(float(i).add(jitter).mul(dt));
      const p = cameraPosition.add(rd.mul(t)).toVar();
      // low-lying haze, thinner up in the roof, drifting slowly across the bowl
      const drift = texture(tex, p.xy.div(41.0).add(vec2(T.mul(0.004), T.mul(0.0017)))).level(float(0)).r;
      const dens = exp(p.z.negate().div(14.0)).mul(0.8).add(0.2).mul(mix(float(0.45), float(1.35), drift));
      const s = vec3(0, 0, 0).toVar();
      for (const b of lit) {
        const v = p.sub(b.apex);
        const r2 = max(dot(v, v), b.minR2);
        const inv = inverseSqrt(r2);
        const along = dot(v, b.axis);
        const cone = smoothstep(b.cosO, b.cosI, along.mul(inv));
        // scattering angle between the light's travel and the way to the lens
        const mu = dot(v, rd).mul(inv).negate();
        const hg = float(0.75).div(pow(float(1.25).sub(mu), 1.5).mul(4 * Math.PI));
        const phase = mix(float(1 / (4 * Math.PI)), hg, 0.65);
        s.addAssign(b.color.mul(cone.mul(phase).mul(b.I).div(r2)));
      }
      acc.addAssign(s.mul(dens).mul(dt));
    });
    const out = acc.mul(gain).toVar();
    // narrow beams, integrated analytically across each one (no sampling stripes): the
    // closest approach of the view ray to the beam axis, a soft radial profile and the
    // chord through the beam at that angle, cut where the opaque surface hides the beam
    beams.forEach((bm, i) => {
      const apex = new Vector3(...bm.apex);
      const tip = new Vector3(...bm.target);
      const Lb = apex.distanceTo(tip) * 1.03;
      const ax = tip.clone().sub(apex).normalize();
      const A = vec3(apex.x, apex.y, apex.z);
      const D = vec3(ax.x, ax.y, ax.z);
      const w0 = cameraPosition.sub(A);
      const b = dot(rd, D);
      const dd = dot(rd, w0);
      const e = dot(D, w0);
      const den = max(float(1).sub(b.mul(b)), 1e-4);
      const sAx = clamp(e.sub(b.mul(dd)).div(den), 0, Lb);
      const Q = A.add(D.mul(sAx));
      const tR = max(dot(Q.sub(cameraPosition), rd), 0);
      const P = cameraPosition.add(rd.mul(tR));
      const rad = sAx.mul(Math.tan(bm.angle)).add(0.2);
      const off = P.sub(Q);
      const x2 = dot(off, off).div(rad.mul(rad));
      const prof = exp(x2.mul(-2.2));
      const chord = rad.div(sqrt(den)).min(rad.mul(8));
      const vis = smoothstep(rad.negate(), rad, dist.sub(tR)).mul(smoothstep(3.0, 14.0, tR));
      const u = sAx.div(Lb);
      const along = smoothstep(0.03, 0.16, u).mul(smoothstep(1.0, 0.7, u));
      const mu = b.negate();
      const hg = float(0.75).div(pow(float(1.25).sub(mu), 1.5).mul(4 * Math.PI));
      const phase = mix(float(1 / (4 * Math.PI)), hg, 0.6);
      const dens = exp(Q.z.negate().div(22.0)).mul(0.7).add(0.3);
      // streaks along the beam: the off-axis offset picks a noise column, slowly drifting
      const side = dot(off, vec3(-ax.y, ax.x, 0).normalize()).div(rad);
      const streak = texture(tex, vec2(side.mul(0.22).add(0.11 * (i + 1)), u.mul(0.35).add(T.mul(0.003)))).level(float(0)).r;
      const sk = smoothstep(0.25, 0.8, streak).mul(1.4).add(0.3);
      const c = new Color(bm.color);
      out.addAssign(vec3(c.r, c.g, c.b).mul(prof.mul(chord).mul(vis).mul(along).mul(phase).mul(dens).mul(sk).mul(bm.strength * beamGain)));
    });
    return vec4(out, 1);
  })();
  const geo = new SphereGeometry(1.0, 24, 12);
  const mesh = new Mesh(geo, mat);
  mesh.name = 'track:volume';
  mesh.frustumCulled = false;
  mesh.renderOrder = 52;
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.onBeforeRender = (_r, _s, camera) => {
    mesh.position.copy(camera.position);
    mesh.updateMatrixWorld();
  };
  return mesh;
}

/**
 * Floating dust in the floodlight: tiny additive motes drifting slowly round the straight,
 * lit by whichever bank cones they sit in (dark outside the beams). Pure function of T.
 */
function buildMotes(spec: NightSpec, banks: NightBank[], T: Node<'float'>, count: number, gain: number): Sprite {
  const rnd = rng(0x5eed01);
  const lo = new Vector3(spec.startX - 10, spec.outer - 3, 0.15);
  const hi = new Vector3(spec.finishX + 14, spec.inner + 22, 10);
  const data = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    // denser low down
    const h = rnd();
    data.set([rnd(), rnd(), h * h, rnd()], i * 4);
  }
  const attr = new InstancedBufferAttribute(data, 4);
  const a = instancedBufferAttribute(attr) as unknown as V4;
  const mat = makeAdditive(new SpriteNodeMaterial());
  const size = vec3(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z);
  const seed = a.w;
  // drift down the straight with the breeze, bobbing and swirling; wraps inside the box
  const wob = vec3(T.mul(0.31).add(seed.mul(40)).sin().mul(0.35), T.mul(0.23).add(seed.mul(17)).cos().mul(0.3), T.mul(0.19).add(seed.mul(29)).sin().mul(0.25));
  const flow = vec3(T.mul(0.12).add(seed.mul(3)), T.mul(0.03), T.mul(0.015).negate());
  const unit = fract(a.xyz.add(flow.div(size)));
  const world = vec3(lo.x, lo.y, lo.z).add(unit.mul(size)).add(wob);
  mat.positionNode = world;
  const r = seed.mul(0.008).add(0.006);
  mat.scaleNode = vec2(r, r);
  // light reaching the mote: the banks' cones (vertex stage)
  let E: Node<'vec3'> = vec3(0.015, 0.017, 0.022);
  for (const b of banks) {
    const apex = new Vector3(...b.pos);
    const target = new Vector3(...b.target);
    const d = apex.distanceTo(target);
    const axis = target.clone().sub(apex).normalize();
    const v = world.sub(vec3(apex.x, apex.y, apex.z));
    const inv = inverseSqrt(max(dot(v, v), 1));
    const cone = smoothstep(Math.cos(b.angle), Math.cos(b.angle * (1 - b.penumbra * 0.9)), dot(v, vec3(axis.x, axis.y, axis.z)).mul(inv));
    const c = new Color(b.color);
    E = E.add(vec3(c.r, c.g, c.b).mul(cone.mul(inv).mul(inv).mul(b.lux * d * d)));
  }
  const lightV = varying(E);
  const c = uv().sub(0.5).mul(2);
  const disc = clamp(float(1).sub(c.dot(c)), 0, 1).pow(2);
  // fade the motes near the lens (they would blow up into blobs) and far away
  const fade = smoothstep(1.5, 4.0, length(positionView)).mul(smoothstep(70.0, 35.0, length(positionView)));
  const twinkle = T.mul(1.7).add(seed.mul(91)).sin().mul(0.35).add(0.75);
  mat.colorNode = vec4(lightV.mul(disc).mul(fade).mul(twinkle).mul(gain), 1);
  const sprite = new Sprite(mat);
  sprite.count = count;
  sprite.frustumCulled = false;
  sprite.renderOrder = 11;
  sprite.castShadow = false;
  sprite.receiveShadow = false;
  sprite.name = 'track:motes';
  return sprite;
}

/**
 * Visible floodlight shaft: an open cone from the bank to its pool, glowing where the haze
 * scatters it. Brightest along the core (view-facing), streaked by slow drifting density,
 * soft-faded where it meets the ground and near the lens. Additive with alpha 0, so the
 * post pipeline's G-buffers stay untouched.
 */
function buildShaft(b: NightBank, index: number, T: Node<'float'>, soft: boolean): Mesh {
  const apex = new Vector3(...b.pos);
  const target = new Vector3(...b.target);
  const dir = target.clone().sub(apex);
  // stop a little below the ground so the soft fade (not the cone's end cap) closes it
  const len = dir.length() * 1.04;
  dir.normalize();
  const r0 = Math.min(1.2, 0.3 + b.angle * 20);
  const r1 = r0 + Math.tan(b.angle * 0.85) * len;
  const geo = new CylinderGeometry(r0, r1, len, 40, 1, true).translate(0, -len / 2, 0);
  const mat = makeAdditive(new MeshBasicNodeMaterial());
  mat.side = DoubleSide;
  const t = positionLocal.y.negate().div(len).clamp(0, 1);
  const ang = atan(positionLocal.z, positionLocal.x);
  const facing = abs(dot(normalize(normalView), normalize(positionView.negate())));
  const s1 = mx_noise_float(vec3(ang.mul(3.0), t.mul(2.2).sub(T.mul(0.03)), float(index * 3.7))).mul(0.5).add(0.5);
  const s2 = mx_noise_float(vec3(ang.mul(9.0), t.mul(5.0).add(T.mul(0.02)), float(index * 1.3 + 9))).mul(0.5).add(0.5);
  const streak = mix(float(0.25), float(1.3), s1.mul(0.6).add(s2.mul(0.4)));
  // the shaft reads in mid-air: it fades in below the lamps and dissolves into the haze
  // well above the field, so it never draws its footprint on the ground
  const along = smoothstep(0.0, 0.1, t).mul(smoothstep(0.95, 0.6, t));
  let k: Node<'float'> = pow(facing, float(1.5)).mul(along).mul(streak).mul(b.shaft ?? 1);
  k = k.mul(smoothstep(6.0, 18.0, length(positionView)));
  // from inside the beam there is no shaft to see (only the glow of the lamp itself)
  const vc = cameraPosition.sub(vec3(apex.x, apex.y, apex.z));
  const ax = vec3(dir.x, dir.y, dir.z);
  const ca = dot(vc, ax);
  const radial = length(vc.sub(ax.mul(ca)));
  const coneR = float(r0).add(ca.max(0).mul(Math.tan(b.angle * 0.85)));
  k = k.mul(smoothstep(coneR.mul(0.9), coneR.mul(1.6), radial));
  if (soft) {
    const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture().x, cameraNear, cameraFar);
    k = k.mul(smoothstep(0.0, 4.0, positionView.z.sub(sceneZ)));
  }
  const c = new Color(b.color);
  mat.colorNode = vec4(vec3(c.r, c.g, c.b).mul(k).mul(soft ? 1.2 : 0.7), 1);
  const mesh = new Mesh(geo, mat);
  mesh.position.copy(apex);
  mesh.quaternion.setFromUnitVectors(new Vector3(0, -1, 0), dir);
  mesh.name = `track:shaft:${b.name}`;
  mesh.renderOrder = 10;
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  return mesh;
}
