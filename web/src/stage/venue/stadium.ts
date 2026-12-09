// Night athletics stadium: a real-scale bowl (400 m-class oval, 8 lanes of 1.22 m) wrapped
// around the event's field of play. Two seating tiers with ribbon fascias, a cantilevered
// roof ring on a front truss carrying ~200 lamps, four lattice floodlight towers with 60 lamps
// each, two giant video boards, LED ad boards on the track edge, a photo-finish tower at
// the finish line, wet-sheen track, striped infield grass, and a ~30k robot crowd.
import {
  BoxGeometry,
  Color,
  DirectionalLight,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  SpotLight,
  Vector3,
} from 'three/webgpu';
import { smoothstep, uv, vec3 } from 'three/tsl';
import type { GlowSource } from '../kit/atmosphere';
import { createCameraMotes, createMotes } from '../kit/atmosphere';
import { Crowd, type SeatSpot } from '../kit/crowd';
import { type BeamSpec, type GlareSpec, type LampSpec, buildBeamField, buildGlare, buildLamps, lampGrid } from '../kit/floodlights';
import {
  type LightPool,
  concreteMaterial,
  emissiveMaterial,
  grassMaterial,
  screenMaterial,
  steelMaterial,
  trackMaterial,
} from '../kit/materials';
import { Oval, blank } from '../kit/oval';
import { nightSky } from '../kit/sky';
import { Struts, addLatticeMast, addTruss } from '../kit/struts';
import { ovalDisk, ringGeometry, sweepProfile } from '../kit/sweep';
import { Scoreboard, adRibbonTexture, ribbonTexture } from '../kit/textures';
import { ovalSeats, scoreboardInfo, tierProfile, type TierRows } from './common';
import { ACTOR_SHADOW_LAYER, CROWD_BUDGET, type Venue, type VenueContext } from './types';

const TRACK_EVENTS = new Set(['sprint_100m', 'hurdles_110m', 'race_walk']);
const LANES = 8;
const LANE_W = 1.22;
/** depth (m) of the camera moat between the home-straight apron and the main stand */
const MOAT = 12;

export function buildStadium(ctx: VenueContext): Venue {
  const group = new Group();
  group.name = 'venue:stadium';
  const { bounds: B } = ctx;
  const fcx = (B.min[0] + B.max[0]) / 2;
  const fcy = (B.min[1] + B.max[1]) / 2;
  const fieldLen = B.max[0] - B.min[0];
  const trackEvent = TRACK_EVENTS.has(ctx.eventId) || (fieldLen > 14 && B.max[1] - B.min[1] < 12 && !String(ctx.eventId).includes('throw'));

  // --- layout -------------------------------------------------------------------------
  const r = 36.5;
  const a = Math.max(42.2, fieldLen / 2 + 14);
  // the event's lane block always fits on the track (wide replay lanes widen the track)
  const laneW = trackEvent ? Math.max(LANE_W, (B.max[1] - B.min[1] + 0.3) / LANES) : LANE_W;
  const trackW = LANES * laneW;
  // track events: the field's lane 1 (highest y) is the home straight's inner lane.
  // Field events sit centred across the infield with their far (+x, throwing/runway) end in the
  // east bend, so the broadcast cameras behind the athletes look straight into the end stand
  // and its floodlight towers instead of across 90 m of empty grass.
  const hy = Math.max(Math.abs(B.min[1] - fcy), Math.abs(B.max[1] - fcy));
  const endReach = Math.min(r - 9, Math.sqrt(Math.max(0, r * r - (hy + 3) * (hy + 3))));
  const cy = trackEvent ? B.max[1] + 0.02 + r : fcy;
  const ocx = trackEvent ? fcx : Math.min(fcx, B.max[0] - a - endReach);
  const oval = new Oval(ocx, cy, a, r);
  // camera moat on the main-stand side: the broadcast cameras sit in the lower tier and need
  // ~37 m to the near lanes to look across at the far stands over the rows in front of them
  oval.moat = { depth: MOAT, d0: 12.6, d1: 16.0 };
  const homeY = cy - r; // inner edge of the home straight

  // --- materials ----------------------------------------------------------------------
  // the banks across the bowl light the stands: front rows brightest, back rows under the roof
  // a little darker, sections facing a bank brighter than those between banks
  const spill = { center: new Vector3(oval.cx, oval.cy, 0), intensity: 0.16, zTop: 40, elevation: 0.45 };
  const concrete = concreteMaterial({ color: '#50545c', roughness: 0.9, spill });
  const concreteDark = concreteMaterial({ color: '#3b3f47', roughness: 0.92, spill });
  const soffit = concreteMaterial({ color: '#2c3038', roughness: 0.95, stain: 0.2, spill: { ...spill, intensity: 0.1, elevation: -0.35 } });
  const whiteSteel = steelMaterial({ color: '#e7eaee', roughness: 0.42, metalness: 0.55 });
  const darkSteel = steelMaterial({ color: '#2b2f36', roughness: 0.5, metalness: 0.6 });

  // --- ground: infield grass, track ring, apron ----------------------------------------
  // floodlight pools: the banks converge on the field of play; the bends and the gaps between
  // pools fall off, so the turf reads as lit by lamps, not by the sky
  const playPools: LightPool[] = trackEvent
    ? [{ x: fcx, y: fcy, rx: Math.max(22, fieldLen * 0.62), ry: 11 }]
    : [
        // field events: brightest on the runway / circle end where the athletes work, a softer
        // pool over the landing area
        { x: B.min[0] + Math.min(10, fieldLen * 0.25), y: fcy, rx: 16, ry: 13 },
        { x: fcx, y: fcy, rx: Math.max(16, fieldLen * 0.28), ry: 14, peak: 0.85 },
        { x: B.max[0] - 8, y: fcy, rx: 18, ry: 14, peak: 0.8 },
      ];
  const pools: LightPool[] = [
    ...playPools,
    { x: oval.cx - a * 0.55, y: oval.cy + r * 0.32, rx: 24, ry: 18, peak: 0.85 },
    { x: oval.cx + a * 0.55, y: oval.cy + r * 0.32, rx: 24, ry: 18, peak: 0.85 },
    { x: oval.cx - a - r * 0.5, y: oval.cy - r * 0.15, rx: 18, ry: 24, peak: 0.7 },
    { x: oval.cx + a + r * 0.5, y: oval.cy - r * 0.15, rx: 18, ry: 24, peak: 0.7 },
    { x: oval.cx, y: oval.cy - r * 0.62, rx: 36, ry: 12, peak: 0.8 },
  ];
  const grass = new Mesh(
    ovalDisk(oval, -0.3, -0.012, 72),
    grassMaterial({ stripe: 5.5, alongX: true, dew: 0.5, colorA: '#1b2e1b', colorB: '#263e24', pools, poolFloor: 0.52 }),
  );
  grass.receiveShadow = true;
  grass.name = 'infield';
  group.add(grass);

  const track = new Mesh(ringGeometry(oval, 0, trackW + 1.6, -0.008, { arcSteps: 96, straightSteps: 40 }), trackMaterial({ wet: 0.7, laneWidth: laneW, pools, poolFloor: 0.58 }));
  track.receiveShadow = true;
  track.name = 'track';
  group.add(track);
  const apronMat = trackMaterial({ wet: 0.55, lanes: 0, color: '#8a3a28', pools, poolFloor: 0.58 });
  const apron = new Mesh(ringGeometry(oval, trackW + 1.6, 16.0, -0.008, { arcSteps: 96, straightSteps: 20 }), apronMat);
  apron.receiveShadow = true;
  group.add(apron);
  // inner kerb (raised white aluminium)
  const kerb = new Mesh(
    sweepProfile(oval, [
      [-0.05, 0.05],
      [-0.25, 0.05],
    ], { arcSteps: 96 }),
    steelMaterial({ color: '#f1f2f4', roughness: 0.3, metalness: 0.4 }),
  );
  kerb.add(new Mesh(sweepProfile(oval, [[-0.05, 0.05], [-0.05, -0.01]], { arcSteps: 96, flip: true }), kerb.material));
  group.add(kerb);

  // --- LED ad boards around the track ------------------------------------------------------
  const adTex = adRibbonTexture();
  const adMat = screenMaterial(adTex, { intensity: 2.2, scrollSpeed: 0.004 });
  const boardD = trackW + 2.4;
  const adBoard = new Mesh(
    sweepProfile(oval, [
      [boardD, 0.95],
      [boardD, 0.05],
    ], { arcSteps: 96, uScale: -48, vMode: 'z' }),
    adMat,
  );
  // remap v so the 0.05..0.95 band spans the texture
  adBoard.name = 'adboards';
  group.add(adBoard);
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [boardD + 0.18, 0.0],
        [boardD + 0.18, 0.98],
        [boardD, 0.98],
        [boardD, 0.95],
      ], { arcSteps: 96 }),
      darkSteel,
    ),
  );

  // --- stands ---------------------------------------------------------------------------
  const podiumD = 16.4;
  const lower: TierRows = { d0: podiumD, z0: 2.6, rows: 26, depth: 0.85, rise: 0.36 };
  const upper: TierRows = { d0: 32.2, z0: 17.4, rows: 22, depth: 0.85, rise: 0.5 };
  const lowerTop = lower.d0 + lower.rows * lower.depth;
  const upperTop = upper.d0 + upper.rows * upper.depth;
  const upperTopZ = upper.z0 + upper.rows * upper.rise;
  // podium wall with a fascia ribbon
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [podiumD, 2.6],
        [podiumD, 0],
      ], { arcSteps: 96 }),
      concreteDark,
    ),
  );
  const ribbonColors = ['#ffcc33', '#ff6a2a', '#e0457b', '#5a5cff', '#21c7ff'];
  const ribbonMat = screenMaterial(ribbonTexture(ribbonColors), { intensity: 2.6, scrollSpeed: -0.01, scanlines: false });
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [podiumD - 0.02, 2.45],
        [podiumD - 0.02, 1.85],
      ], { arcSteps: 96, uScale: -64, vMode: 'unit' }),
      ribbonMat,
    ),
  );
  group.add(new Mesh(sweepProfile(oval, tierProfile(lower, 2.6), { arcSteps: 96 }), concrete));
  // upper tier with its fascia, soffit and back wall
  group.add(new Mesh(sweepProfile(oval, tierProfile(upper, 3.0), { arcSteps: 96 }), concrete));
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [upper.d0, upper.z0],
        [upper.d0 - 0.3, upper.z0 - 0.2],
        [upper.d0 - 0.3, upper.z0 - 2.6],
      ], { arcSteps: 96 }),
      concreteDark,
    ),
  );
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [upper.d0 - 0.32, upper.z0 - 0.75],
        [upper.d0 - 0.32, upper.z0 - 1.85],
      ], { arcSteps: 96, uScale: -64, vMode: 'unit' }),
      ribbonMat,
    ),
  );
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [upper.d0 - 0.3, upper.z0 - 2.6],
        [lowerTop + 2, lower.z0 + lower.rows * lower.rise + 3.2],
        [upperTop + 1, upperTopZ - 6],
      ], { arcSteps: 96, flip: true }),
      soffit,
    ),
  );
  // concourse wall behind the lower tier (with glowing vomitory slots)
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [lowerTop, lower.z0 + lower.rows * lower.rise + 3.2],
        [lowerTop, lower.z0 + lower.rows * lower.rise],
      ], { arcSteps: 96 }),
      concreteDark,
    ),
  );

  // --- roof canopy ring + front truss + radial trusses --------------------------------------
  const roofIn = 23.5;
  const roofOut = upperTop + 4;
  const roofZin = 44.5;
  const roofZout = 40.5;
  const roofUnder = new MeshStandardNodeMaterial({ color: new Color('#c9ccd2'), roughness: 0.82, metalness: 0.05 });
  // PTFE membrane underside: panels catch the floodlight spill
  {
    const seamU = smoothstep(0.0, 0.04, uv().x.div(6).fract().sub(0.5).abs().sub(0.46).negate());
    const seamV = smoothstep(0.0, 0.05, uv().y.div(4.2).fract().sub(0.5).abs().sub(0.45).negate());
    const rim = smoothstep(14.0, 0.0, uv().y);
    roofUnder.colorNode = vec3(0.3, 0.31, 0.34).mul(seamU.mul(seamV).mul(0.35).add(0.65)).mul(rim.mul(0.5).add(0.5));
  }
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [roofIn, roofZin - 0.6],
        [roofOut, roofZout - 0.6],
      ], { arcSteps: 96 }),
      roofUnder,
    ),
  );
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [roofOut, roofZout],
        [roofIn, roofZin],
        [roofIn, roofZin - 0.6],
      ], { arcSteps: 96 }),
      darkSteel,
    ),
  );
  // back wall up to the roof
  group.add(
    new Mesh(
      sweepProfile(oval, [
        [upperTop + 0.2, roofZout - 0.6],
        [upperTop + 0.2, upperTopZ],
      ], { arcSteps: 96 }),
      concreteDark,
    ),
  );

  const truss = new Struts();
  const smp = blank();
  const P_in = oval.perimeter(0);
  const ringSteps = 140;
  const ringPt = (s: number, d: number, z: number) => {
    oval.atBase(s, d, smp);
    return new Vector3(smp.x, smp.y, z);
  };
  const trussD = roofIn + 1.0;
  for (let i = 0; i < ringSteps; i++) {
    const s0 = (P_in * i) / ringSteps;
    const s1 = (P_in * (i + 1)) / ringSteps;
    const t0a = ringPt(s0, trussD - 0.9, roofZin - 0.7);
    const t0b = ringPt(s0, trussD + 0.9, roofZin - 0.75);
    const b0 = ringPt(s0, trussD, roofZin - 3.6);
    const t1a = ringPt(s1, trussD - 0.9, roofZin - 0.7);
    const t1b = ringPt(s1, trussD + 0.9, roofZin - 0.75);
    const b1 = ringPt(s1, trussD, roofZin - 3.6);
    truss.add(t0a, t1a, 0.32).add(t0b, t1b, 0.32).add(b0, b1, 0.36);
    truss.add(t0a, b0, 0.14).add(t0b, b0, 0.14).add(t0a, t0b, 0.12);
    if (i % 2) truss.add(t0a, b1, 0.12).add(t0b, b1, 0.12);
    else truss.add(b0, t1a, 0.12).add(b0, t1b, 0.12);
  }
  // radial cantilever trusses
  const radials = 44;
  for (let i = 0; i < radials; i++) {
    const s = (P_in * (i + 0.5)) / radials;
    const p0 = ringPt(s, trussD + 0.9, roofZin - 0.8);
    const p1 = ringPt(s, roofOut - 1, roofZout - 0.8);
    addTruss(truss, p0, p1, new Vector3(0, 0, 1), 2.2, 0.8, 3.2, 0.22, 0.1);
  }
  const trussMesh = truss.build(whiteSteel);
  trussMesh.name = 'roof-truss';
  trussMesh.castShadow = false;
  group.add(trussMesh);

  // --- balcony floodlight gantries under the upper-tier fascia --------------------------------
  // A ring of lamp banks hangs below the upper tier's front edge, aimed across the field. The
  // broadcast cameras look slightly down at the far stand, so these banks (not the roof ring,
  // 40 m up) are the lights that sit in the top of the frame: they blaze toward the lens,
  // glare and throw soft cones through the haze onto the field.
  const gantryD = upper.d0 - 1.3;
  const gantryZ = upper.z0 - 3.35;
  const gantryLamps: LampSpec[] = [];
  const gantryBeams: BeamSpec[] = [];
  const glares: GlareSpec[] = [];
  const bankCount = ctx.tier === 'low' ? 36 : 56;
  const housingGeo = new BoxGeometry(3.3, 1.5, 0.42).translate(0, 0, -0.3);
  const housings = new InstancedMesh(housingGeo, darkSteel, bankCount);
  housings.name = 'gantry:housings';
  {
    const m4 = new Matrix4();
    const q4 = new Quaternion();
    const zAxis = new Vector3(0, 0, 1);
    const centre = new Vector3(oval.cx, oval.cy, 0);
    for (let i = 0; i < bankCount; i++) {
      const s = (P_in * (i + 0.5)) / bankCount;
      oval.atBase(s, gantryD, smp);
      const pos = new Vector3(smp.x, smp.y, gantryZ);
      // aim a little past the centre of the bowl (banks cross-light the field), jittered
      const jitter = Math.sin(i * 2.17) * 6;
      const tgt = centre
        .clone()
        .addScaledVector(new Vector3(centre.x - pos.x, centre.y - pos.y, 0).normalize(), 6 + Math.cos(i * 1.31) * 4)
        .add(new Vector3(-smp.ny * jitter, smp.nx * jitter, 0));
      const aim = new Vector3().subVectors(tgt, pos).normalize();
      gantryLamps.push(...lampGrid(pos, tgt, 2, 4, 0.7, 0.06));
      q4.setFromUnitVectors(zAxis, aim);
      m4.compose(pos, q4, new Vector3(1, 1, 1));
      housings.setMatrixAt(i, m4);
      glares.push({ pos: pos.clone().addScaledVector(aim, 0.6), dir: aim, size: 2.6, intensity: 2.2 });
      if (i % 3 === 0) {
        const len = Math.min(95, pos.distanceTo(tgt) * 1.1);
        gantryBeams.push({ apex: pos.clone().addScaledVector(aim, 0.8), dir: aim, length: len, angle: 0.13, radius: 1.3, intensity: 0.06, color: new Color('#fff0dc') });
      }
    }
    housings.instanceMatrix.needsUpdate = true;
    housings.computeBoundingSphere();
    housings.castShadow = false;
    group.add(housings);
    // catwalk the banks hang from, along the fascia's underside
    group.add(
      new Mesh(
        sweepProfile(oval, [
          [upper.d0 - 0.3, upper.z0 - 2.62],
          [gantryD - 0.4, upper.z0 - 2.62],
          [gantryD - 0.4, upper.z0 - 2.95],
          [upper.d0 - 0.3, upper.z0 - 2.95],
        ], { arcSteps: 96 }),
        darkSteel,
      ),
    );
  }

  // --- lamps: roof ring + four towers -------------------------------------------------------
  const lamps: LampSpec[] = [];
  const glow: GlowSource[] = [];
  const beams: BeamSpec[] = [];
  const fieldTarget = trackEvent ? new Vector3(fcx, cy - r * 0.35, 0) : new Vector3(fcx, fcy, 0);
  const lampColor = new Color('#fff3df');
  const clusters = 12;
  const perCluster = 16;
  for (let c = 0; c < clusters; c++) {
    const center = new Vector3();
    for (let k = 0; k < perCluster; k++) {
      const s = (P_in * (c + (k + 0.5) / perCluster)) / clusters;
      const p = ringPt(s, trussD, roofZin - 3.95);
      // aim across the bowl at a spot on the far side of the field
      oval.atBase(s, 0, smp);
      const tgt = new Vector3(oval.cx - smp.nx * a * 0.25 + (k - perCluster / 2) * 0.8, oval.cy - smp.ny * r * 0.55, 0);
      lamps.push({ pos: p, dir: tgt.sub(p).normalize() });
      center.add(p);
    }
    center.divideScalar(perCluster);
    glow.push({ pos: center, color: lampColor, intensity: 4, radius: 2.5 });
    const aim = new Vector3().subVectors(new Vector3(oval.cx, oval.cy, 0).lerp(fieldTarget, 0.4), center).normalize();
    beams.push({ apex: center.clone().addScaledVector(aim, 1.5), dir: aim, length: 56, angle: 0.12, radius: 3.0, intensity: 0.06, color: lampColor });
  }
  const towerGroup = new Group();
  towerGroup.name = 'towers';
  const towerStruts = new Struts();
  const towerAngles = [-0.85, 0.85, Math.PI - 0.85, Math.PI + 0.85];
  const towerHeads: Vector3[] = [];
  const towerSpots: { head: Vector3; east: boolean; north: boolean }[] = [];
  towerAngles.forEach((th, i) => {
    const east = Math.cos(th) > 0;
    const ox = oval.cx + (east ? a : -a);
    // just outside the roof, tall enough that the banks see the field over the roof's inner edge
    const R = r + roofOut + 4 + oval.extra(roofOut + 4, Math.sin(th));
    const base = new Vector3(ox + Math.cos(th) * R, oval.cy + Math.sin(th) * R, 0);
    const height = 84;
    addLatticeMast(towerStruts, base, height, 4.2, 1.8, 3.5, 0.34, 0.12);
    const head = new Vector3(base.x, base.y, height + 4);
    towerHeads.push(head);
    const aim = new Vector3(oval.cx + (east ? 12 : -12), oval.cy - r * 0.3, 0);
    // head frame
    const fwd = new Vector3().subVectors(aim, head).normalize();
    const right = new Vector3().crossVectors(fwd, new Vector3(0, 0, 1)).normalize();
    const upv = new Vector3().crossVectors(right, fwd).normalize();
    const wHalf = 7.2;
    const hHalf = 4.6;
    const corner = (u: number, v: number) => head.clone().addScaledVector(right, u * wHalf).addScaledVector(upv, v * hHalf).addScaledVector(fwd, -0.6);
    for (let k = -1; k <= 1; k += 0.5) {
      towerStruts.add(corner(-1, k), corner(1, k), 0.22);
      towerStruts.add(corner(k, -1), corner(k, 1), 0.22);
    }
    towerStruts.add(new Vector3(base.x, base.y, height), corner(0, -1), 0.5);
    const grid = lampGrid(head, aim, 6, 10, 1.32, 0.1);
    lamps.push(...grid);
    // the bank's pool of light on the field: a soft-edged cone per tower, aimed so the pools
    // overlap on the field of play and fall off toward the infield and the far straight
    towerSpots.push({ head: head.clone(), east, north: Math.sin(th) > 0 });
    glow.push({ pos: head.clone(), color: lampColor, intensity: 16, radius: 6 });
    beams.push({ apex: head.clone().addScaledVector(fwd, 2), dir: fwd.clone(), length: 110, angle: 0.1, radius: 6.0, intensity: 0.09, color: lampColor });
    const fwd2 = new Vector3().subVectors(new Vector3(oval.cx + (east ? -20 : 20), oval.cy + r * 0.2, 0), head).normalize();
    beams.push({ apex: head.clone().addScaledVector(fwd2, 2), dir: fwd2, length: 90, angle: 0.07, radius: 5, intensity: 0.05, color: lampColor });
    void i;
  });
  // pools: the two south towers light the field of play (crossing from both ends), the north
  // towers the far half of the infield and the back straight; the gaps between stay darker
  const poolColor = new Color('#f2f4ff');
  let shadowed = 0;
  // crossed pool shadows: ultra shadows the whole scene from two banks, high only the
  // athletes from one (a light pass of ~30 draws per robot)
  const maxShadowed = ctx.tier === 'ultra' ? 2 : ctx.tier === 'high' ? 1 : 0;
  for (const t of towerSpots) {
    const tgt = t.north
      ? new Vector3(oval.cx + (t.east ? a * 0.42 : -a * 0.42), oval.cy + r * 0.25, 0)
      : new Vector3(fcx + (t.east ? -1 : 1) * Math.min(18, fieldLen * 0.22 + 4), fcy + 1, 0);
    const dist = t.head.distanceTo(tgt);
    const pool = t.north ? 26 : 16;
    const spot = new SpotLight(poolColor, t.north ? 0.9 : 1.6, 0, Math.atan(pool / dist), 0.75, 0);
    spot.position.copy(t.head);
    spot.target.position.copy(tgt);
    spot.name = 'pool';
    // crossed multi-shadows: a south bank throws a second, softer shadow across the key's
    if (!t.north && shadowed < maxShadowed) {
      shadowed++;
      spot.castShadow = true;
      const ms = ctx.tier === 'ultra' ? 2048 : 1024;
      spot.shadow.mapSize.set(ms, ms);
      spot.shadow.camera.near = Math.max(10, dist - 60);
      spot.shadow.camera.far = dist + 40;
      spot.shadow.bias = -0.0002;
      spot.shadow.normalBias = 0.04;
      spot.shadow.radius = 3;
      if (ctx.tier !== 'ultra') spot.shadow.camera.layers.set(ACTOR_SHADOW_LAYER);
    }
    group.add(spot, spot.target);
  }
  const towerMesh = towerStruts.build(darkSteel);
  towerMesh.castShadow = false;
  towerGroup.add(towerMesh);
  group.add(towerGroup);
  group.add(buildLamps(lamps, { color: lampColor, intensity: 110 }));
  const gantryLampGroup = buildLamps(gantryLamps, { color: lampColor, intensity: 70, radius: 0.27 });
  gantryLampGroup.name = 'lamps:gantry';
  group.add(gantryLampGroup);
  const beamGroup = new Group();
  beamGroup.name = 'beams';
  if (ctx.tier !== 'low') beamGroup.add(buildBeamField([...beams, ...gantryBeams], { groundFade: 7, nearFade: 8 }));
  beamGroup.add(buildGlare(glares));
  group.add(beamGroup);

  // --- video boards at both ends ----------------------------------------------------------
  const board = new Scoreboard();
  const eventTitle = ctx.entrants[0]?.replay.header.event.name ?? ctx.eventId.replace(/_/g, ' ');
  board.draw(scoreboardInfo(ctx.entrants, eventTitle));
  const boardMat = screenMaterial(board.texture, { intensity: 2.4 });
  for (const east of [true, false]) {
    const bx = oval.cx + (east ? a + r + roofIn - 2.5 : -(a + r + roofIn - 2.5));
    const frame = new Mesh(boxGeo(1, 28.5, 12.2), darkSteel);
    frame.position.set(bx + (east ? 0.7 : -0.7), oval.cy, roofZin - 11.2);
    group.add(frame);
    const screen = new Mesh(planeGeo(27, 11.2), boardMat);
    screen.position.set(bx + (east ? 0.15 : -0.15), oval.cy, roofZin - 11.2);
    screen.rotation.set(Math.PI / 2, east ? -Math.PI / 2 : Math.PI / 2, 0);
    screen.name = 'videoboard';
    group.add(screen);
  }

  // --- photo-finish tower at the finish line ---------------------------------------------------
  if (trackEvent) {
    const finishX = Number(ctx.physics.finish_x ?? B.max[0]);
    const pf = new Group();
    pf.name = 'photo-finish';
    const tower = new Mesh(boxGeo(0.9, 0.9, 5.2), darkSteel);
    tower.position.set(0, 0, 2.6);
    const cab = new Mesh(boxGeo(1.3, 1.1, 0.9), steelMaterial({ color: '#3a3f47', roughness: 0.4, metalness: 0.5 }));
    cab.position.set(0, -0.1, 5.6);
    const lens = new Mesh(boxGeo(0.2, 0.36, 0.36), emissiveMaterial('#ff3b30', 6));
    lens.position.set(0, -0.68, 5.6);
    const timing = new Mesh(planeGeo(1.6, 0.6), emissiveMaterial('#ffd34d', 1.4));
    timing.position.set(0, -0.47, 4.4);
    timing.rotation.x = Math.PI / 2;
    pf.add(tower, cab, lens, timing);
    // outside the home straight between the track edge and the LED boards, lens toward the field
    pf.position.set(finishX, homeY - trackW - 1.1, 0);
    pf.rotation.z = Math.PI;
    pf.traverse((o) => (o.castShadow = true));
    group.add(pf);
  }

  // --- crowd -----------------------------------------------------------------------------------
  const mediaX = trackEvent ? fcx : oval.cx;
  const mediaSkip = (x: number, _y: number, row: number, segment: number) => segment === 0 && row < 7 && Math.abs(x - mediaX) < 26;
  const seatsLower = ovalSeats(oval, lower, { pitch: 0.62, aisleEvery: 18, aisleWidth: 1.3, sectionLen: 18, skip: mediaSkip });
  const seatsUpper = ovalSeats(oval, upper, { pitch: 0.62, aisleEvery: 18, aisleWidth: 1.3, sectionLen: 18, sectionOffset: 1000 });
  const allSeats: SeatSpot[] = [...seatsLower, ...seatsUpper];
  const budget = CROWD_BUDGET[ctx.tier];
  // fill the lower tier first (it carries the close-ups), the upper tier takes the rest
  const lowerFill = Math.min(0.94, budget / Math.max(1, seatsLower.length));
  const upperFill = Math.min(0.9, Math.max(0, budget - seatsLower.length * lowerFill) / Math.max(1, seatsUpper.length));
  let pick = 7;
  const chance = () => ((pick = (pick * 16807) % 2147483647) / 2147483647);
  const unpicked: SeatSpot[] = [];
  const picked = allSeats.filter((st) => {
    const keep = chance() < (st.section >= 1000 ? upperFill : lowerFill);
    if (!keep) unpicked.push(st);
    return keep;
  });
  // empty chairs: dark navy/teal blocks (impostors in the same pass as the spectators)
  const seatColors = [new Color('#16275a'), new Color('#122049'), new Color('#145a73'), new Color('#16275a')];
  const crowd = new Crowd({
    seats: [...picked, ...unpicked],
    occupancy: picked.length / Math.max(1, picked.length + unpicked.length),
    maxCount: budget,
    palette: ctx.palette,
    flashes: ctx.tier === 'low' ? 0 : 260,
    spill: { ...spill, intensity: 0.2 },
    flagFraction: 0.012,
    seed: 17,
    seatColors,
    maxEmpty: ctx.tier === 'ultra' ? 26000 : ctx.tier === 'high' ? 16000 : 8000,
  });
  group.add(crowd.group);
  // media tribune desks
  const desk = new Mesh(boxGeo(52, 0.8, 0.85), darkSteel);
  desk.position.set(mediaX, homeY - (lower.d0 + 2.2 + MOAT), lower.z0 + 2 * lower.rise + 0.42);
  group.add(desk);

  // --- sky, motes -----------------------------------------------------------------------------
  const sky = nightSky({ stars: 0, pollution: 1 });
  group.add(sky);
  if (ctx.tier !== 'low') {
    // drifting dust that travels with the camera (always the same density round the lens) plus
    // a sparse field of brighter motes high over the bowl, lit by the banks
    group.add(
      createCameraMotes({
        count: ctx.tier === 'ultra' ? 4000 : ctx.tier === 'high' ? 3000 : 1600,
        box: 26,
        lightDir: new Vector3(0.28, 0.66, 0.7),
        intensity: 1.1,
      }),
    );
    const far = createMotes({
      count: ctx.tier === 'ultra' ? 1600 : 900,
      min: new Vector3(oval.cx - a - r * 0.6, oval.cy - r - 6, 4),
      max: new Vector3(oval.cx + a + r * 0.6, oval.cy + r * 0.4, 30),
      size: 0.09,
      intensity: 1.2,
    });
    far.name = 'motes:far';
    group.add(far);
  }

  // fill lights: the other floodlight banks (no shadows)
  const lights = {
    keyDir: new Vector3(0.28, 0.66, 0.7).normalize(),
    keyColor: new Color('#ffeedd'),
    keyIntensity: 0.95,
    fills: [] as { dir: Vector3; color: Color; intensity: number }[],
    hemiSky: new Color('#1a2747'),
    hemiGround: new Color('#0d130d'),
    hemiIntensity: 0.1,
    envIntensity: 0.36,
    background: new Color('#02040a'),
  };
  for (const f of lights.fills) {
    const l = new DirectionalLight(f.color, f.intensity);
    l.position.copy(f.dir).multiplyScalar(100).add(new Vector3(fcx, fcy, 0));
    l.target.position.set(fcx, fcy, 0);
    group.add(l, l.target);
  }

  // bowl light: front light from the main-stand roof with one coarse shadow map over the whole
  // venue, so the roof shades the upper tiers and the stands read in depth
  const bowl = new DirectionalLight(new Color('#c9d5ff'), 0.4);
  const bowlDir = new Vector3(-0.22, -0.55, 0.8).normalize();
  const bowlCenter = new Vector3(oval.cx, oval.cy, 10);
  bowl.position.copy(bowlCenter).addScaledVector(bowlDir, 320);
  bowl.target.position.copy(bowlCenter);
  if (ctx.tier !== 'low') {
    bowl.castShadow = true;
    const ms = ctx.tier === 'ultra' ? 4096 : 2048;
    bowl.shadow.mapSize.set(ms, ms);
    const ext = a + r + roofOut + MOAT + 6;
    Object.assign(bowl.shadow.camera, { left: -ext, right: ext, top: ext * 0.8, bottom: -ext * 0.8, near: 150, far: 520 });
    bowl.shadow.camera.updateProjectionMatrix();
    bowl.shadow.bias = -0.0006;
    bowl.shadow.normalBias = 0.08;
    // the bowl is static (the crowd does not cast): render this shadow map once
    bowl.shadow.autoUpdate = false;
    bowl.shadow.needsUpdate = true;
  }
  group.add(bowl, bowl.target);
  group.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh || o.userData.noShadow) return;
    if (o.name.startsWith('crowd') || o.name.startsWith('seats')) {
      m.receiveShadow = true;
      return;
    }
    if (o.name.startsWith('beam') || o.name.startsWith('lamps:lens') || o.name === 'videoboard' || o.name.startsWith('sky')) return;
    m.castShadow = true;
    m.receiveShadow = true;
  });

  let boardClock = -1;
  const center = trackEvent ? new Vector3(fcx, homeY + 4, 0) : new Vector3(fcx, fcy, 0);
  return {
    kind: 'stadium',
    group,
    lights,
    haze: { color: new Color('#0a0e18'), density: 0.0052, falloff: 16, baseZ: 0, glow: 0.05 },
    glow,
    look: { exposure: 0.86, bloomStrength: 0.5, bloomThreshold: 1.3, bloomRadius: 0.3, flare: 0.16, streaks: 0.6, grade: 'night' },
    envProbe: trackEvent ? new Vector3(fcx, homeY + 8, 5) : new Vector3(fcx, fcy, 4),
    crowdCount: crowd.count,
    cameras: {
      establish: { pos: new Vector3(oval.cx - a - r * 0.35, homeY - 13, 27), target: new Vector3(oval.cx + a * 0.35, oval.cy + 2, 3), fov: 58 },
      lowstraight: {
        pos: new Vector3(B.min[0] - 4, homeY - trackW * 0.6, 0.45),
        target: new Vector3(B.min[0] + 40, homeY - trackW - 4, 16),
        fov: 52,
        focus: 6,
      },
      floodlights: {
        pos: new Vector3(B.min[0] - 5, B.min[1] - 2.2, 0.45),
        target: towerHeads[1].clone().lerp(new Vector3(B.min[0] + 3, (B.min[1] + B.max[1]) / 2, 1.0), 0.64),
        fov: 55,
        focus: 9,
      },
      crowd: { pos: new Vector3(fcx - 4, homeY + 7, 2.4), target: new Vector3(fcx + 8, homeY - lower.d0 - MOAT - 9, 6.2), fov: 22, focus: 52 },
      reverse: { pos: new Vector3(fcx - 6, homeY + 22, 7), target: new Vector3(fcx + 4, homeY - 20, 8), fov: 48 },
      overhead: { pos: new Vector3(center.x, center.y - 10, 60), target: center.clone(), fov: 50 },
      field: { pos: new Vector3(fcx - 10, homeY - trackW - 3.5, 2.2), target: new Vector3(fcx + 2, fcy, 0.8), fov: 38, focus: 12 },
    },
    update(T: number, _dt: number, camera: { position: Vector3 }) {
      sky.position.copy(camera.position);
      const sec = Math.floor(Math.max(0, T) * 10);
      if (sec !== boardClock) {
        boardClock = sec;
        const info = scoreboardInfo(ctx.entrants, eventTitle);
        info.clock = T < 0 ? '0.0' : (Math.floor(T * 10) / 10).toFixed(1);
        board.draw(info);
      }
    },
    dispose() {
      crowd.dispose();
      board.dispose();
      adTex.dispose();
      group.traverse((o) => {
        const m = o as Mesh;
        if (m.isMesh) m.geometry?.dispose();
      });
      for (const m of [concrete, concreteDark, soffit, whiteSteel, darkSteel, roofUnder, adMat, ribbonMat, boardMat, apronMat]) m.dispose();
      group.removeFromParent();
    },
  };
}

function boxGeo(x: number, y: number, z: number) {
  return new BoxGeometry(x, y, z);
}
function planeGeo(w: number, h: number) {
  return new PlaneGeometry(w, h);
}
