// Shared pieces of the preview venue: broadcast-time uniform, the occlusion cut that dithers
// away stand geometry hiding the field from a camera placed in the stands, additive FX
// blending and small colour helpers.
import {
  AddEquation,
  Color,
  CustomBlending,
  type MeshBasicNodeMaterial,
  type Node,
  OneFactor,
  type SpriteNodeMaterial,
} from 'three/webgpu';
import {
  cameraPosition,
  float,
  interleavedGradientNoise,
  length,
  max,
  positionWorld,
  screenCoordinate,
  smoothstep,
  step,
  uniform,
  vec3,
} from 'three/tsl';
import { type OvalSpec, ovalDistanceNode } from '../oval';

export type F1 = Node<'float'>;
export type V3 = Node<'vec3'>;

/** sRGB hex -> linear vec3 node */
export function lin(hex: string | number): V3 {
  const c = new Color(hex);
  return vec3(c.r, c.g, c.b);
}

export function createUniforms() {
  return {
    /** broadcast time (s): every animated venue effect is a pure function of it */
    T: uniform(0),
    /** 1 while the camera sits outside the track (concourse, stands, roof), else 0 */
    tunnel: uniform(0),
  };
}

export type VenueUniforms = ReturnType<typeof createUniforms>;

/** Per-pixel dither threshold (0..1). */
function dither(): F1 {
  return interleavedGradientNoise(screenCoordinate.xy) as F1;
}

/** Height (m) of the line of sight that must stay clear: robots' chests. */
const SIGHT_Z = 1.2;

/**
 * Occlusion cut (1 keep, 0 discard) for venue geometry seen from a camera placed outside the
 * track (in the concourse, the stands or on a roof rig). A fragment is dithered away when the
 * ray from the camera through it reaches chest height over the track or infield, i.e. when it
 * would hide the field of play; geometry below that line (the rows in front of the camera,
 * the boards) stays. `nearR` also clears anything closer than that to the lens. Inactive while
 * the camera is on the track or infield (u.tunnel = 0).
 */
export function tunnelMask(u: VenueUniforms, o: OvalSpec, fieldEdge: number, nearR = 3): F1 {
  const cam = cameraPosition;
  const P = positionWorld;
  const drop = cam.z.sub(P.z);
  // ray parameter where the camera->fragment ray reaches SIGHT_Z (>= 1 when P is above it)
  const k = cam.z.sub(SIGHT_Z).div(max(drop, 1e-3));
  const Q = cam.xy.add(P.xy.sub(cam.xy).mul(k));
  const dQ = ovalDistanceNode(o, Q);
  const valid = step(SIGHT_Z, P.z).mul(step(0.02, drop)).mul(step(SIGHT_Z + 0.3, cam.z));
  // narrow dithered edges: a wide screen-door band reads as see-through spectators
  const occludes = smoothstep(fieldEdge + 1.2, fieldEdge + 0.8, dQ).mul(valid);
  const near = smoothstep(nearR + 0.4, nearR, length(P.sub(cam)));
  const cut = max(occludes, near).mul(u.tunnel);
  return cut.lessThan(dither().mul(0.98).add(0.01)).select(float(1), float(0)) as F1;
}

/** Additive glow blending (One/One, no depth write, no fog). */
export function makeAdditive<T extends MeshBasicNodeMaterial | SpriteNodeMaterial>(m: T): T {
  m.transparent = true;
  m.blending = CustomBlending;
  m.blendSrc = OneFactor;
  m.blendDst = OneFactor;
  m.blendEquation = AddEquation;
  // alpha 0: the post pipeline's G-buffers (normal/material/velocity) are scaled by alpha,
  // so additive FX never disturb SSR, AO, TRAA or motion blur
  m.opacity = 0;
  m.depthWrite = false;
  m.fog = false;
  return m;
}

/**
 * Look-dev switches from the URL hash, e.g. `#...&trk=norefl,noglow` (norefl, noglow, nofog,
 * noshadow, nobeams, nomotes, nopost, nocrowd, noflare, noenv, norim). Ignored by the rest of
 * the app.
 */
export function venueDebug(): Set<string> {
  try {
    const q = new URLSearchParams((globalThis.location?.hash ?? '').replace(/^#/, ''));
    return new Set((q.get('trk') ?? '').split(',').filter(Boolean));
  } catch {
    return new Set();
  }
}

/** Numeric look-dev knob from the `trk` hash list, e.g. `trk=hg2.5` (haze glow); fallback otherwise. */
export function venueKnob(key: string, fallback: number): number {
  for (const f of venueDebug()) {
    if (!f.startsWith(key)) continue;
    const v = Number.parseFloat(f.slice(key.length));
    if (Number.isFinite(v)) return v;
  }
  return fallback;
}
