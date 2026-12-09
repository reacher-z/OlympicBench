// Indoor aquatics centre: the competition pool (event-owned) on a wet tiled deck, a diving
// pool with a 10 m platform tower beside it, two long stepped stands with the robot crowd,
// an arched long-span roof on white plane trusses with high-bay lamp rows, clerestory
// glazing, team banners and an end-wall video board. Humid, slightly cool haze.
import { BoxGeometry, Color, Group, type Material, Mesh, PlaneGeometry, Vector3 } from 'three/webgpu';
import { vec3 } from 'three/tsl';
import { createMotes } from '../kit/atmosphere';
import { buildBeams, buildLamps } from '../kit/floodlights';
import { concreteMaterial, emissiveMaterial, screenMaterial, steelMaterial } from '../kit/materials';
import { adRibbonTexture } from '../kit/textures';
import { tileMaterial, waterMaterial } from '../kit/surfaces';
import { straightSeats, type TierRows } from './common';
import { buildHall, straightStand } from './hall';
import { addCrowd, disposeGroup, floorWithHoles, shadowFlags, VideoBoard } from './shared';
import type { CameraPreset, Venue, VenueContext } from './types';

export function buildAquatics(ctx: VenueContext): Venue {
  const group = new Group();
  group.name = 'venue:aquatics';
  const B = ctx.bounds;
  const pcx = (B.min[0] + B.max[0]) / 2;
  const pcy = (B.min[1] + B.max[1]) / 2;
  // the event's pool deck sits ~0.24 m above its water line; the hall floor continues it
  const waterZ = Number(ctx.physics.water_z);
  const deckZ = Number.isFinite(waterZ) ? waterZ + 0.24 : Math.min(0, B.min[2]);
  group.position.z = deckZ;
  const deckW = 4.5;

  // --- layout ------------------------------------------------------------------------------
  const tier: TierRows = { d0: 0, z0: 1.0, rows: 16, depth: 0.85, rise: 0.44 };
  const standDepth = tier.rows * tier.depth;
  const southFront = B.min[1] - deckW;
  const northFront = B.max[1] + deckW;
  const dive = { x0: B.max[0] + 7, x1: B.max[0] + 25, y0: pcy - 10, y1: pcy + 10 };
  const x0 = B.min[0] - 12;
  const x1 = dive.x1 + 9;
  const hallY0 = southFront - standDepth - 3;
  const hallY1 = northFront + standDepth + 3;
  const standTop = tier.z0 + tier.rows * tier.rise;

  // --- materials -----------------------------------------------------------------------------
  const deck = tileMaterial({ color: '#dfe4e6', grout: '#9aa3a8', size: 0.25, wet: 0.75 });
  const poolTile = tileMaterial({ color: '#2a8fb5', grout: '#1d6c8c', size: 0.25, wet: 0 });
  const concrete = concreteMaterial({ color: '#7b8088', roughness: 0.88 });
  const standMat = concreteMaterial({ color: '#4a4f58', roughness: 0.9 });
  const water = waterMaterial({ deep: '#021219', shallow: '#073847', chop: 0.1, scale: 0.8 });
  // pool lights under the surface: the water glows teal from below
  water.emissiveNode = vec3(0.004, 0.03, 0.04);
  const rail = steelMaterial({ color: '#e9ecef', roughness: 0.25, metalness: 0.8 });
  const materials: Material[] = [deck, poolTile, concrete, standMat, water, rail];

  // --- deck around both pools ----------------------------------------------------------------
  const outer = { x0, x1, y0: southFront, y1: northFront };
  const comp = { x0: B.min[0], x1: B.max[0], y0: B.min[1], y1: B.max[1] };
  const floor = new Mesh(floorWithHoles(outer, [comp, dive], -0.004), deck);
  floor.name = 'deck';
  group.add(floor);

  // diving pool basin + water
  const depth = 5;
  const basin = new Group();
  const wallGeo = (w: number, h: number) => new PlaneGeometry(w, h);
  const dw = dive.x1 - dive.x0;
  const dh = dive.y1 - dive.y0;
  const dcx = (dive.x0 + dive.x1) / 2;
  const dcy = (dive.y0 + dive.y1) / 2;
  for (const [px, py, rx, rz, w] of [
    [dcx, dive.y0, Math.PI / 2, 0, dw],
    [dcx, dive.y1, -Math.PI / 2, 0, dw],
    [dive.x0, dcy, Math.PI / 2, -Math.PI / 2, dh],
    [dive.x1, dcy, Math.PI / 2, Math.PI / 2, dh],
  ] as const) {
    const m = new Mesh(wallGeo(w, depth), poolTile);
    m.rotation.set(rx, 0, rz, 'ZXY');
    m.position.set(px, py, -depth / 2);
    basin.add(m);
  }
  const bottom = new Mesh(new PlaneGeometry(dw, dh), poolTile);
  bottom.position.set(dcx, dcy, -depth);
  basin.add(bottom);
  const surf = new Mesh(new PlaneGeometry(dw, dh, 1, 1), water);
  surf.position.set(dcx, dcy, -0.24);
  surf.name = 'water';
  basin.add(surf);
  group.add(basin);

  // 10 m platform tower with 3 / 5 / 7.5 / 10 m boards
  const tower = new Group();
  tower.name = 'dive-tower';
  const tx = dive.x1 + 2.2;
  const core = new Mesh(boxGeo(3.2, 7, 10.6), concrete);
  core.position.set(tx + 1.2, dcy, 5.3);
  tower.add(core);
  [
    [3, 4.8],
    [5, 5.6],
    [7.5, 6.2],
    [10, 7.4],
  ].forEach(([h, len], i) => {
    const y = dcy + (i - 1.5) * 1.6;
    const slab = new Mesh(boxGeo(len, i === 3 ? 6 : 2.2, 0.28), concrete);
    slab.position.set(tx - len / 2 + 1.2, i === 3 ? dcy : y, h);
    tower.add(slab);
    const edge = new Mesh(boxGeo(0.06, i === 3 ? 6 : 2.2, 0.08), rail);
    edge.position.set(tx - len + 1.2, i === 3 ? dcy : y, h + 0.17);
    tower.add(edge);
  });
  group.add(tower);

  // --- stands --------------------------------------------------------------------------------
  const sx0 = x0 + 4;
  const sx1 = x1 - 4;
  group.add(new Mesh(straightStand(sx0, sx1, southFront, 1, tier), standMat));
  group.add(new Mesh(straightStand(sx0, sx1, northFront, -1, tier), standMat));
  // glass balustrades at the stand fronts
  for (const [y, f] of [
    [southFront, 1],
    [northFront, -1],
  ] as const) {
    const bal = new Mesh(boxGeo(sx1 - sx0, 0.04, 1.0), rail);
    bal.position.set((sx0 + sx1) / 2, y + f * 0.02, tier.z0 + 0.5);
    group.add(bal);
  }
  const seatOpts = { pitch: 0.6, aisleEvery: 14, aisleWidth: 1.2, sectionLen: 14 };
  const seats = [
    ...straightSeats(sx0, sx1, southFront, 1, tier, seatOpts),
    ...straightSeats(sx0, sx1, northFront, -1, tier, { ...seatOpts, sectionOffset: 500 }),
  ];
  const crowd = addCrowd(group, ctx, seats, [new Color('#e8eaee'), new Color('#1f8fc8'), new Color('#1f3f9c')], 23, 160, {
    center: new Vector3((B.min[0] + B.max[0]) / 2, (B.min[1] + B.max[1]) / 2, 0),
    color: '#eef3ff',
    intensity: 0.1,
    zTop: 14,
    elevation: 0.6,
  });

  // --- hall shell ----------------------------------------------------------------------------
  const hall = buildHall({
    x0,
    x1,
    y0: hallY0,
    y1: hallY1,
    wallH: standTop + 7.5,
    ridgeH: standTop + 17,
    trussEvery: 9,
    trussDepth: 3.2,
    lampsPerTruss: 6,
    lampSpanY: [B.min[1] - 2, B.max[1] + 2],
    lampAim: new Vector3(pcx + 6, pcy, 0),
    wallColor: '#262b33',
    roofColor: '#4b525c',
    steelColor: '#e3e6ea',
    glazing: { height: 4.5, glow: '#24344c' },
    banners: {
      colors: ctx.palette.slice(0, 6).map((c) => `#${c.getHexString()}`),
      text: ['OLYMPICBENCH', 'AQUATICS', 'G1 FINAL', 'FAIR PLAY'],
    },
  });
  materials.push(...hall.materials);
  group.add(hall.group);
  group.add(buildLamps(hall.lamps, { color: new Color('#f4f6ff'), intensity: 60, radius: 0.32 }));
  const beams = buildBeams(hall.beams);
  group.add(beams);

  // video board on the start end wall
  const vb = new VideoBoard(ctx, 2.0);
  const screen = vb.mesh(16, 6.7);
  screen.rotation.z = Math.PI / 2;
  screen.position.set(x0 + 0.3, pcy, standTop + 4.5);
  group.add(screen);
  const frame = new Mesh(boxGeo(0.5, 17, 7.6), steelMaterial({ color: '#1d2026', roughness: 0.5 }));
  frame.position.set(x0 + 0.05, pcy, standTop + 4.5);
  group.add(frame);

  // end walls: an LED fascia band behind the start and turn ends (the backdrop of every
  // starter and block close-up) and a cyan kick-light strip at deck level that the wet tiles
  // pick up
  const fasciaTex = adRibbonTexture(
    [
      { text: 'OLYMPICBENCH', bg: '#04101f', fg: '#e8f4ff', accent: '#21c6ff' },
      { text: 'AQUATICS FINAL', bg: '#06234a', fg: '#9fe3ff' },
      { text: '25 M FREESTYLE', bg: '#04101f', fg: '#ffffff', accent: '#1f6fff' },
      { text: 'REPLAYED LIVE', bg: '#0a1a33', fg: '#ffd166' },
      { text: 'OLYMPICBENCH', bg: '#04101f', fg: '#e8f4ff', accent: '#e0457b' },
      { text: 'FAIR PLAY', bg: '#062b2a', fg: '#7dffc8' },
    ],
    512,
    96,
  );
  const fasciaW = hallY1 - hallY0;
  const fascia = screenMaterial(fasciaTex, { intensity: 0.5, repeatX: fasciaW / 23 });
  const kick = emissiveMaterial('#5fd8ff', 3.2);
  materials.push(fascia, kick);
  for (const [x, rz] of [
    [x0 + 0.32, Math.PI / 2],
    [x1 - 0.32, -Math.PI / 2],
  ] as const) {
    const band = new Mesh(new PlaneGeometry(fasciaW, 0.8).rotateX(Math.PI / 2).rotateZ(rz).translate(x, (hallY0 + hallY1) / 2, 4.1), fascia);
    band.name = 'fascia';
    group.add(band);
    const strip = new Mesh(new BoxGeometry(0.04, fasciaW, 0.07).translate(x + Math.sign(rz) * 0.02, (hallY0 + hallY1) / 2, 0.45), kick);
    strip.name = 'kick-light';
    group.add(strip);
  }

  if (ctx.tier !== 'low') {
    group.add(
      createMotes({
        count: ctx.tier === 'ultra' ? 1800 : 900,
        min: new Vector3(x0, southFront, 0.5),
        max: new Vector3(x1, northFront, standTop + 8),
        size: 0.04,
        intensity: 1.1,
        color: new Color('#e6f2ff'),
      }),
    );
  }
  shadowFlags(group);

  return {
    kind: 'aquatics',
    group,
    lights: {
      keyDir: new Vector3(0.15, -0.25, 1).normalize(),
      keyColor: new Color('#f2f5ff'),
      keyIntensity: 1.6,
      fills: [],
      hemiSky: new Color('#a9bcd2'),
      hemiGround: new Color('#41525e'),
      hemiIntensity: 0.5,
      envIntensity: 0.85,
      background: new Color('#0b0f15'),
    },
    haze: { color: new Color('#141c26'), density: 0.004, falloff: 14, baseZ: deckZ, glow: 0.03 },
    glow: hall.glow.map((g) => ({ ...g, pos: g.pos.clone().setZ(g.pos.z + deckZ) })),
    look: { exposure: 0.92, bloomStrength: 0.35, bloomThreshold: 1.4, bloomRadius: 0.3, flare: 0.12, streaks: 0.3, grade: 'indoor' },
    envProbe: new Vector3(pcx, pcy, deckZ + 3),
    crowdCount: crowd.count,
    cameras: lift(deckZ, {
      establish: { pos: new Vector3(x0 + 6, southFront - standDepth + 2, standTop + 3.5), target: new Vector3(pcx + 8, pcy + 4, 0), fov: 62 },
      deck: { pos: new Vector3(B.min[0] - 2.5, B.min[1] - 2.2, 1.4), target: new Vector3(pcx + 4, pcy + 3, 0.6), fov: 55, focus: 8 },
      crowd: { pos: new Vector3(pcx, B.min[1] - 1, 1.6), target: new Vector3(pcx + 6, northFront + standDepth * 0.6, 5.5), fov: 40, focus: 30 },
      dive: { pos: new Vector3(dive.x0 - 4, dive.y0 - 2, 2.5), target: new Vector3(tx, dcy, 7), fov: 55 },
      overhead: { pos: new Vector3(pcx, pcy - 8, 40), target: new Vector3(pcx, pcy, 0), fov: 60 },
    }),
    update(T: number) {
      vb.update(T);
    },
    dispose() {
      crowd.dispose();
      vb.dispose();
      fasciaTex.dispose();
      disposeGroup(group, materials);
    },
  };
}

/** camera presets authored relative to the deck */
function lift(dz: number, cams: Record<string, CameraPreset>): Record<string, CameraPreset> {
  for (const c of Object.values(cams)) {
    c.pos.z += dz;
    c.target.z += dz;
  }
  return cams;
}

function boxGeo(x: number, y: number, z: number) {
  return new BoxGeometry(x, y, z);
}
