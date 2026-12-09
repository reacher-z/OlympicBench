// Indoor velodrome: a 250 m-class banked board track (13° on the straights, 42° in the
// bends, côte d'azur, measurement/sprinter/stayer lines) wrapped around the event's infield
// strip, a track-top safety barrier, a concourse wall with LED boards, one continuous seating
// tier, a timber-slat saddle roof on radial ribs, a lighting bridge ring over the track and a
// centre-hung four-sided video cube.
import {
  Box3,
  BoxGeometry,
  BufferGeometry,
  Color,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  type Material,
  Mesh,
  MeshStandardNodeMaterial,
  type Object3D,
  PlaneGeometry,
  Vector3,
} from 'three/webgpu';
import { abs, float, fract, mix, mx_noise_float, positionWorld, smoothstep, vec3 } from 'three/tsl';
import { type GlowSource, createMotes } from '../kit/atmosphere';
import { type BeamSpec, type LampSpec, buildBeams, buildLamps } from '../kit/floodlights';
import { concreteMaterial, screenMaterial, steelMaterial } from '../kit/materials';
import { Oval, blank } from '../kit/oval';
import { Struts, addTruss } from '../kit/struts';
import { boardsMaterial, glassMaterial, sportFloorMaterial } from '../kit/surfaces';
import { ovalDisk, sweepProfile } from '../kit/sweep';
import { adRibbonTexture } from '../kit/textures';
import { ovalSeats, tierProfile, type TierRows } from './common';
import { thinGlow } from './hall';
import { addCrowd, disposeGroup, shadowFlags, VideoBoard } from './shared';
import type { Venue, VenueContext } from './types';

const DEG = Math.PI / 180;
const TRACK_W = 8;

/** Banking angle along the base arc length (smooth transitions into and out of each bend). */
export function bankAngle(oval: Oval, s: number, straightDeg = 13, bendDeg = 42, transition = 14): number {
  const P = oval.perimeter(0);
  const a2 = 2 * oval.a;
  const arc = Math.PI * oval.r;
  const bends: [number, number][] = [
    [a2, a2 + arc],
    [2 * a2 + arc, 2 * a2 + 2 * arc],
  ];
  const sm = (e0: number, e1: number, x: number) => {
    const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  let k = 0;
  for (const [b0, b1] of bends) {
    for (const off of [-P, 0, P]) {
      const x = s + off;
      k = Math.max(k, sm(b0 - transition, b0 + transition, x) * (1 - sm(b1 - transition, b1 + transition, x)));
    }
  }
  return (straightDeg + (bendDeg - straightDeg) * k) * DEG;
}

/** Banked surface between d0..d1 (metres across the banking); uv = (metres along, metres up). */
function bankedSurface(oval: Oval, d0: number, d1: number, nd: number, ss: number[], zAt: (s: number, d: number) => number): BufferGeometry {
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];
  const smp = blank();
  ss.forEach((s) => {
    const th = bankAngle(oval, s);
    for (let j = 0; j <= nd; j++) {
      const d = d0 + ((d1 - d0) * j) / nd;
      oval.atBase(s, d, smp);
      pos.push(smp.x, smp.y, zAt(s, d));
      uvs.push(s, d / Math.cos(th));
    }
  });
  const row = nd + 1;
  for (let i = 0; i < ss.length - 1; i++) {
    for (let j = 0; j < nd; j++) {
      const a = i * row + j;
      const b = (i + 1) * row + j;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/**
 * The cycling scene dresses its own velodrome (track, stands, roof and its own key light).
 * The stage then keeps that building and its light balance and only adds the atmosphere,
 * the post look and the environment capture.
 */
function eventHallVenue(ctx: VenueContext, hall: Object3D): Venue {
  const group = new Group();
  group.name = 'venue:velodrome';
  const st = ctx.stage;
  const box = new Box3().setFromObject(hall);
  const c = box.getCenter(new Vector3());
  const B = ctx.bounds;
  const z0 = Math.min(0, B.min[2]);
  const fcx = (B.min[0] + B.max[0]) / 2;
  const fcy = (B.min[1] + B.max[1]) / 2;
  if (ctx.tier !== 'low') {
    group.add(
      createMotes({
        count: ctx.tier === 'ultra' ? 1600 : 800,
        min: new Vector3(B.min[0] - 20, B.min[1] - 22, z0 + 0.5),
        max: new Vector3(B.max[0] + 20, B.max[1] + 22, z0 + 14),
        size: 0.035,
        intensity: 0.9,
        color: new Color('#ffe9cf'),
      }),
    );
  }
  const bg = st.scene.background as Color | null;
  return {
    kind: 'velodrome',
    group,
    lights: {
      keyDir: st.keyDir.clone(),
      keyColor: st.sun.color.clone(),
      keyIntensity: st.sun.intensity,
      fills: [],
      hemiSky: st.hemi.color.clone(),
      hemiGround: st.hemi.groundColor.clone(),
      hemiIntensity: st.hemi.intensity,
      envIntensity: 0.55,
      background: bg?.isColor ? bg.clone() : new Color('#05070b'),
    },
    haze: { color: new Color('#120f0c'), density: 0.0035, falloff: 16, baseZ: z0, glow: 0.03 },
    glow: [],
    look: { exposure: 0.92, bloomStrength: 0.42, bloomThreshold: 1.25, bloomRadius: 0.32, flare: 0.16, streaks: 0.4, grade: 'indoor' },
    envProbe: new Vector3(fcx, fcy, z0 + 4),
    crowdCount: 0,
    cameras: {
      establish: { pos: new Vector3(c.x - (c.x - box.min.x) * 0.42, c.y - (c.y - box.min.y) * 0.42, z0 + 10), target: new Vector3(c.x + 8, fcy + 2, z0 + 1), fov: 62 },
      overhead: { pos: new Vector3(fcx, fcy - 10, z0 + 30), target: new Vector3(fcx, fcy, z0), fov: 75 },
    },
    update() {},
    dispose() {
      const mats = new Set<Material>();
      group.traverse((o) => {
        const m = (o as Mesh).material as Material | undefined;
        if (m) mats.add(m);
      });
      disposeGroup(group, [...mats]);
    },
  };
}

export function buildVelodrome(ctx: VenueContext): Venue {
  const eventHall = ctx.stage.scene.getObjectByName('velodrome:venue');
  if (eventHall) return eventHallVenue(ctx, eventHall);
  const group = new Group();
  group.name = 'venue:velodrome';
  const B = ctx.bounds;
  const fcx = (B.min[0] + B.max[0]) / 2;
  const fcy = (B.min[1] + B.max[1]) / 2;
  const fieldLen = B.max[0] - B.min[0];
  const r = Math.max(22, (B.max[1] - B.min[1]) / 2 + 8);
  const a = Math.max(26, fieldLen / 2 + 3);
  const oval = new Oval(fcx, fcy, a, r);
  const z0 = Math.min(0, B.min[2]);
  const P = oval.perimeter(0);

  // --- materials ---------------------------------------------------------------------------
  const boards = boardsMaterial({ width: TRACK_W });
  const infield = sportFloorMaterial('#1d2b44', '#dfe6ee', 8);
  const apronMat = concreteMaterial({ color: '#2b3a55', roughness: 0.6 });
  const concrete = concreteMaterial({ color: '#4a4f58', roughness: 0.9 });
  const wallMat = concreteMaterial({ color: '#262a31', roughness: 0.9 });
  const steel = steelMaterial({ color: '#dfe3e8', roughness: 0.4, metalness: 0.6 });
  const darkSteel = steelMaterial({ color: '#1f232a', roughness: 0.5, metalness: 0.5 });
  const glass = glassMaterial({ tint: '#0e1a24', glow: '#0a1220', glowIntensity: 0.05, paneW: 2, paneH: 1.1 });
  // timber slat ceiling: warm larch strips running around the bowl
  const ceiling = new MeshStandardNodeMaterial({ roughness: 0.7, metalness: 0, side: DoubleSide });
  {
    const p = positionWorld;
    const slat = smoothstep(0.38, 0.5, abs(fract(p.x.add(p.y.mul(0.3)).div(0.18)).sub(0.5)));
    const n = mx_noise_float(p.mul(0.6)).mul(0.5).add(0.5);
    ceiling.colorNode = mix(vec3(0.42, 0.27, 0.15), vec3(0.58, 0.39, 0.22), n).mul(float(1).sub(slat.mul(0.55)));
  }
  const materials: Material[] = [boards, infield, apronMat, concrete, wallMat, steel, darkSteel, glass, ceiling];

  // --- infield + track -----------------------------------------------------------------------
  const ss = oval.sweepParams(72, 24);
  const zTrack = (s: number, d: number) => z0 + 0.02 + Math.max(0, d) * Math.tan(bankAngle(oval, s)) + (d < 0 ? (d + 1.2) * 0.1 : 0.12);
  const floor = new Mesh(ovalDisk(oval, -4.2, z0 - 0.01, 64), infield);
  floor.name = 'infield';
  group.add(floor);
  const apron = new Mesh(bankedSurface(oval, -4.2, -1.2, 1, ss, () => z0 - 0.004), apronMat);
  group.add(apron);
  const track = new Mesh(bankedSurface(oval, -1.2, TRACK_W, 16, ss, zTrack), boards);
  track.name = 'track';
  group.add(track);
  const topZ = (s: number) => zTrack(s, TRACK_W);
  const maxTop = z0 + TRACK_W * Math.tan(42 * DEG) + 0.2;
  // track-top barrier (glass panels under a steel rail)
  group.add(new Mesh(bankedSurface(oval, TRACK_W, TRACK_W + 0.01, 1, ss, (s, d) => topZ(s) + (d > TRACK_W + 0.005 ? 1.12 : 0)), glass));
  group.add(new Mesh(bankedSurface(oval, TRACK_W + 0.01, TRACK_W + 0.08, 1, ss, (s) => topZ(s) + 1.14), steel));
  // walkway from the barrier to the concourse wall
  const walkD = TRACK_W + 2.4;
  group.add(new Mesh(bankedSurface(oval, TRACK_W, walkD, 1, ss, (s) => topZ(s) - 0.02), concrete));
  // concourse wall up to the first row of seats, with an LED board band
  const tier: TierRows = { d0: walkD + 0.3, z0: maxTop + 1.6, rows: 16, depth: 0.85, rise: 0.52 };
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [walkD, tier.z0],
        [walkD, z0],
      ], { arcSteps: 72 }),
      wallMat,
    ),
  );
  const adTex = adRibbonTexture();
  const adMat = screenMaterial(adTex, { intensity: 1.6, scrollSpeed: 0.003 });
  materials.push(adMat);
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [walkD - 0.03, tier.z0 - 0.4],
        [walkD - 0.03, tier.z0 - 1.3],
      ], { arcSteps: 72, uScale: -36, vMode: 'unit' }),
      adMat,
    ),
  );

  // --- seating tier + crowd ------------------------------------------------------------------
  group.add(new Mesh(sweepProfile(oval, tierProfile(tier, 1.4), { arcSteps: 72 }), concrete));
  const seats = ovalSeats(oval, tier, { pitch: 0.6, aisleEvery: 16, aisleWidth: 1.2, sectionLen: 16 });
  // the track lighting rig spills onto the tier: the crowd's colours read in the dark hall
  const crowd = addCrowd(group, ctx, seats, [new Color('#c8202e'), new Color('#1c2a5c'), new Color('#e8eaee')], 31, 200, {
    center: new Vector3(oval.cx, oval.cy, z0),
    color: new Color('#f4efe6'),
    intensity: 0.12,
    zTop: tier.z0 + tier.rows * tier.rise,
    elevation: 0.55,
  });
  const tierTopD = tier.d0 + tier.rows * tier.depth;
  const tierTopZ = tier.z0 + tier.rows * tier.rise;

  // --- saddle roof: timber ceiling on radial steel ribs --------------------------------------
  const eaveZ = tierTopZ + 4.5;
  const ridgeZ = eaveZ + 9;
  const dOut = tierTopD + 1;
  const dIn = -r + 0.6;
  const roofZAt = (t: number) => eaveZ + (ridgeZ - eaveZ) * Math.sin((t * Math.PI) / 2);
  const roofProfile: [number, number][] = [];
  for (let i = 14; i >= 0; i--) {
    const t = i / 14;
    roofProfile.push([dOut + (dIn - dOut) * t, roofZAt(t)]);
  }
  const roof = new Mesh(sweepProfile(oval, roofProfile, { arcSteps: 72 }), ceiling);
  roof.name = 'roof';
  group.add(roof);
  const ridge = new Mesh(new PlaneGeometry(2 * a, 1.3).translate(fcx, fcy, ridgeZ), ceiling);
  group.add(ridge);
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [dOut, eaveZ],
        [dOut, tierTopZ],
      ], { arcSteps: 72 }),
      wallMat,
    ),
  );
  const ribs = new Struts();
  const smp = blank();
  const nRibs = 40;
  const roofAt = (s: number, t: number) => {
    oval.atBase(s, dOut + (dIn - dOut) * t, smp);
    return new Vector3(smp.x, smp.y, roofZAt(t) - 0.35);
  };
  for (let i = 0; i < nRibs; i++) {
    const s = (P * (i + 0.5)) / nRibs;
    for (let k = 0; k < 10; k++) ribs.add(roofAt(s, k / 10), roofAt(s, (k + 1) / 10), 0.35, 0.6);
  }

  // --- lighting bridge ring over the track ---------------------------------------------------
  const bridgeD = TRACK_W * 0.45;
  const bridgeZ = eaveZ - 1.5;
  const ringN = 96;
  for (let i = 0; i < ringN; i++) {
    const pa = oval.atBase((P * i) / ringN, bridgeD, blank());
    const pb = oval.atBase((P * (i + 1)) / ringN, bridgeD, blank());
    addTruss(ribs, new Vector3(pa.x, pa.y, bridgeZ), new Vector3(pb.x, pb.y, bridgeZ), new Vector3(0, 0, 1), 1.2, 1.0, 2.2, 0.12, 0.06);
  }
  const ribMesh = ribs.build(steel);
  ribMesh.name = 'roof-ribs';
  group.add(ribMesh);
  const lamps: LampSpec[] = [];
  const beams: BeamSpec[] = [];
  const glow: GlowSource[] = [];
  const lampColor = new Color('#f6f4ee');
  const nLamps = 120;
  for (let i = 0; i < nLamps; i++) {
    const s = (P * (i + 0.5)) / nLamps;
    const p = oval.atBase(s, bridgeD, blank());
    const pos = new Vector3(p.x, p.y, bridgeZ - 1.4);
    const tgt = oval.atBase(s, i % 2 ? TRACK_W * 0.4 : -3, blank());
    const dir = new Vector3(tgt.x - pos.x, tgt.y - pos.y, zTrack(s, 3) - pos.z).normalize();
    lamps.push({ pos, dir });
    if (i % 6 === 0) beams.push({ apex: pos.clone().addScaledVector(dir, 0.5), dir, length: pos.z - z0, angle: 0.1, radius: 0.4, intensity: 0.025, color: lampColor });
    if (i % 8 === 0) glow.push({ pos, color: lampColor, intensity: 4, radius: 6 });
  }

  // centre-hung video cube with an infield flood cluster under it
  const cube = new Group();
  cube.name = 'video-cube';
  const vb = new VideoBoard(ctx, 2.0);
  const cubeZ = bridgeZ - 4.5;
  const cw = Math.min(12, r * 0.5);
  const ch = cw * 0.42;
  const cd = cw * 0.7;
  for (let k = 0; k < 4; k++) {
    const w = k % 2 ? cd : cw;
    const off = k % 2 ? cw / 2 : cd / 2;
    const ang = (k * Math.PI) / 2;
    const m = vb.mesh(w, ch);
    m.rotation.z = ang;
    m.position.set(fcx + Math.sin(ang) * off, fcy - Math.cos(ang) * off, cubeZ);
    cube.add(m);
  }
  const body = new Mesh(new BoxGeometry(cw - 0.05, cd - 0.05, ch + 0.4), darkSteel);
  body.position.set(fcx, fcy, cubeZ);
  cube.add(body);
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      const hang = new Mesh(new BoxGeometry(0.05, 0.05, ridgeZ - cubeZ), darkSteel);
      hang.position.set(fcx + sx * cw * 0.4, fcy + sy * cd * 0.4, (ridgeZ + cubeZ) / 2);
      cube.add(hang);
    }
  }
  group.add(cube);
  for (let k = 0; k < 16; k++) {
    const ang = (k / 16) * Math.PI * 2;
    const pos = new Vector3(fcx + Math.cos(ang) * cw * 0.5, fcy + Math.sin(ang) * cd * 0.5, cubeZ - ch / 2 - 0.6);
    const tgt = new Vector3(fcx + Math.cos(ang) * a * 0.7, fcy + Math.sin(ang) * r * 0.6, z0);
    lamps.push({ pos, dir: tgt.sub(pos).normalize() });
  }
  group.add(buildLamps(lamps, { color: lampColor, intensity: 70, radius: 0.3 }));
  group.add(buildBeams(beams));

  if (ctx.tier !== 'low') {
    group.add(
      createMotes({
        count: ctx.tier === 'ultra' ? 2000 : 1000,
        min: new Vector3(fcx - a - r, fcy - r - 6, 0.5),
        max: new Vector3(fcx + a + r, fcy + r + 6, eaveZ),
        size: 0.04,
        intensity: 1.0,
      }),
    );
  }
  shadowFlags(group);
  for (const o of [roof, ridge, ribMesh, cube]) o.traverse((c) => (c.castShadow = false));

  const sBend = 2 * a + Math.PI * r * 0.62; // just past the apex of the east bend
  const pBend = oval.atBase(sBend, 6.2, blank());
  const pLook = oval.atBase(a * 0.9, 2.5, blank());
  return {
    kind: 'velodrome',
    group,
    lights: {
      keyDir: new Vector3(-0.1, -0.2, 1).normalize(),
      keyColor: new Color('#fff6ea'),
      keyIntensity: 1.7,
      fills: [],
      hemiSky: new Color('#b8a58e'),
      hemiGround: new Color('#3c4350'),
      hemiIntensity: 0.45,
      envIntensity: 0.8,
      background: new Color('#0d0b0a'),
    },
    haze: { color: new Color('#16130f'), density: 0.0016, falloff: 18, baseZ: z0, glow: 0.015 },
    glow: thinGlow(glow, 14),
    look: { exposure: 0.95, bloomStrength: 0.35, bloomThreshold: 1.4, bloomRadius: 0.3, flare: 0.12, streaks: 0.3, grade: 'indoor' },
    envProbe: new Vector3(fcx, fcy, z0 + 4),
    crowdCount: crowd.count,
    cameras: {
      establish: {
        pos: new Vector3(fcx - a - r - 4, fcy - r * 0.55, tier.z0 + 8),
        target: new Vector3(fcx + a * 0.3, fcy + 2, z0 + 1),
        fov: 62,
      },
      banking: { pos: new Vector3(pBend.x, pBend.y, zTrack(sBend, 6.2) + 1.5), target: new Vector3(pLook.x, pLook.y, z0 + 2.5), fov: 64, focus: 20 },
      infield: { pos: new Vector3(B.min[0] + 4, B.min[1] - 3, z0 + 1.4), target: new Vector3(fcx + a * 0.5, fcy + r * 0.2, z0 + 3), fov: 60, focus: 10 },
      overhead: { pos: new Vector3(fcx, fcy - 10, ridgeZ - 2), target: new Vector3(fcx, fcy, z0), fov: 75 },
    },
    update(T: number) {
      vb.update(T);
    },
    dispose() {
      crowd.dispose();
      vb.dispose();
      adTex.dispose();
      disposeGroup(group, materials);
    },
  };
}
