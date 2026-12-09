// Outdoor dusk course (triathlon and other open-air events): procedural dusk sky with a low
// sun behind a lit city skyline across open water, a park of instanced trees, a temporary
// grandstand under a white membrane canopy, standing crowds along the barriers, a finish
// gantry, feather flags and street lamps coming on. Warm key light, violet shadows.
import {
  BoxGeometry,
  Color,
  CylinderGeometry,
  Group,
  IcosahedronGeometry,
  InstancedMesh,
  type Material,
  Matrix4,
  Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  Vector3,
} from 'three/webgpu';
import { abs, float, floor, fract, hash, instanceIndex, mix, positionWorld, smoothstep, step, vec3 } from 'three/tsl';
import { mergeGeometries, mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { type GlowSource, createMotes } from '../kit/atmosphere';
import type { SeatSpot } from '../kit/crowd';
import { concreteMaterial, emissiveMaterial, grassMaterial, screenMaterial, steelMaterial } from '../kit/materials';
import { duskSky } from '../kit/sky';
import { Struts, addTruss } from '../kit/struts';
import { foliageMaterial, waterMaterial } from '../kit/surfaces';
import { adRibbonTexture, ribbonTexture } from '../kit/textures';
import { straightSeats, type TierRows } from './common';
import { straightStand } from './hall';
import { addCrowd, disposeGroup, shadowFlags } from './shared';
import type { Venue, VenueContext } from './types';

export const DUSK_SUN = new Vector3(0.72, 0.66, 0.2).normalize();
/** the visible disc sits a few degrees lower than the key light, just above the skyline */
const SKY_SUN = new Vector3(0.72, 0.66, 0.1).normalize();

export function buildOutdoor(ctx: VenueContext): Venue {
  const group = new Group();
  group.name = 'venue:outdoor';
  const B = ctx.bounds;
  const fcx = (B.min[0] + B.max[0]) / 2;
  const fcy = (B.min[1] + B.max[1]) / 2;
  const len = B.max[0] - B.min[0];
  const z0 = Math.min(0, B.min[2]);
  let seed = 41;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const materials: Material[] = [];
  // grandstand footprint on the far (+y) side, along the finish half of the course
  const finishX = Number(ctx.physics.finish_x ?? B.max[0] - 2);
  const standFront = B.max[1] + 7.2;
  const tier: TierRows = { d0: 0, z0: 1.9, rows: 12, depth: 0.85, rise: 0.42 };
  const sx1 = Math.min(B.max[0] + 6, finishX + 6);
  const sx0 = Math.max(B.min[0] + 8, sx1 - 54);

  // --- ground, promenade, water ---------------------------------------------------------------
  const shoreY = B.max[1] + 26;
  const grass = grassMaterial({ stripe: 7, alongX: true, dew: 0.3, colorA: '#3b4f29', colorB: '#455c30' });
  const ground = new Mesh(new PlaneGeometry(1400, shoreY + 700).translate(fcx, (shoreY - 700) / 2, z0 - 0.02), grass);
  ground.name = 'ground';
  group.add(ground);
  const paving = concreteMaterial({ color: '#8b8580', roughness: 0.75, scale: 0.6 });
  const prom = new Mesh(new PlaneGeometry(len + 120, 8).translate(fcx, shoreY - 4, z0 - 0.012), paving);
  group.add(prom);
  const quay = new Mesh(new BoxGeometry(1400, 0.8, 2.2).translate(fcx, shoreY + 0.4, z0 - 1.1), concreteMaterial({ color: '#6d6a66' }));
  group.add(quay);
  const water = waterMaterial({ deep: '#0a1420', shallow: '#26364a', chop: 0.22, scale: 0.35 });
  const lake = new Mesh(new PlaneGeometry(2400, 1100).translate(fcx, shoreY + 0.8 + 550, z0 - 0.45), water);
  lake.name = 'water';
  group.add(lake);
  materials.push(grass, paving, quay.material as Material, water);

  // --- sky + distant city -------------------------------------------------------------------
  const sky = duskSky({ sunDir: SKY_SUN, radius: 1500 });
  group.add(sky);
  const city = new MeshStandardNodeMaterial({ roughness: 0.55, metalness: 0.35 });
  {
    const p = positionWorld;
    const u = p.x.add(p.y).div(3.1);
    const v = p.z.div(3.6);
    const cell = vec3(floor(u), floor(v), float(instanceIndex));
    const lit = step(0.7, hash(cell.x.mul(12.9898).add(cell.y.mul(78.233)).add(cell.z.mul(3.17))));
    const fx = abs(fract(u).sub(0.5));
    const fy = abs(fract(v).sub(0.5));
    const win = smoothstep(0.36, 0.3, fx).mul(smoothstep(0.34, 0.26, fy));
    const warm = mix(vec3(1.0, 0.72, 0.42), vec3(0.75, 0.85, 1.0), step(0.7, hash(cell.x.add(cell.y.mul(7.1)))));
    city.colorNode = vec3(0.07, 0.075, 0.09);
    city.emissiveNode = warm.mul(win.mul(lit)).mul(1.1);
  }
  materials.push(city);
  const nB = ctx.tier === 'low' ? 60 : 180;
  const bGeo = new BoxGeometry(1, 1, 1).translate(0, 0, 0.5);
  const towers = new InstancedMesh(bGeo, city, nB);
  const m4 = new Matrix4();
  const q = new Quaternion();
  const up = new Vector3(0, 0, 1);
  for (let i = 0; i < nB; i++) {
    const x = fcx - 700 + rnd() * 1400;
    const y = shoreY + 520 + rnd() * 300;
    const centre = Math.exp(-(((x - fcx - 150) / 380) ** 2));
    const h = 14 + rnd() * 30 + centre * (rnd() * 110);
    const w = 16 + rnd() * 26;
    q.setFromAxisAngle(up, (rnd() - 0.5) * 0.3);
    m4.compose(new Vector3(x, y, z0 - 0.5), q, new Vector3(w, 14 + rnd() * 22, h));
    towers.setMatrixAt(i, m4);
  }
  towers.instanceMatrix.needsUpdate = true;
  towers.computeBoundingSphere();
  towers.name = 'city';
  towers.userData.noShadow = true;
  group.add(towers);

  // --- trees ----------------------------------------------------------------------------------
  const trunkGeo = new CylinderGeometry(0.12, 0.2, 3.2, 6).rotateX(Math.PI / 2).translate(0, 0, 1.6);
  // crowns are a cluster of small leaf clumps (a cumulus outline, not one boulder): each clump is
  // a welded icosphere with a little positional lumpiness, keeping its own rounded normals so
  // every clump catches the light on its own
  const CLUMPS: [number, number, number, number][] = [
    [0, 0, 4.6, 1.3],
    [0.95, 0.3, 4.0, 1.0],
    [-0.85, 0.45, 4.1, 0.95],
    [0.2, -0.95, 4.0, 1.0],
    [-0.3, -0.2, 5.55, 0.95],
    [0.75, -0.4, 5.15, 0.8],
    [-0.8, -0.6, 4.9, 0.8],
    [0.4, 0.85, 5.05, 0.85],
    [0.05, 0.1, 3.35, 0.95],
  ];
  const crownParts = CLUMPS.map(([cx, cy, cz, r], j) => {
    const g = mergeVertices(new IcosahedronGeometry(r, 1).deleteAttribute('normal').deleteAttribute('uv'), 1e-4);
    const pos = g.getAttribute('position');
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const k = 1 + 0.16 * Math.sin(3.1 * x + 1.7 * j) * Math.sin(2.7 * y - 0.9 * z + j) + 0.08 * Math.sin(5.3 * z + 2.1 * x);
      pos.setXYZ(i, cx + x * k, cy + y * k, cz + z * k);
    }
    g.computeVertexNormals();
    return g;
  });
  const crownGeo = mergeGeometries(crownParts)!;
  crownParts.forEach((g) => g.dispose());
  const treeSpots: Vector3[] = [];
  const nTrees = ctx.tier === 'ultra' ? 900 : ctx.tier === 'high' ? 600 : 300;
  for (let i = 0; i < nTrees * 3 && treeSpots.length < nTrees; i++) {
    const x = fcx - 260 + rnd() * 520;
    const y = B.min[1] - 160 + rnd() * (shoreY - 6 - (B.min[1] - 160));
    // keep the course, the stands and the promenade clear
    if (y > B.min[1] - 34 && y < shoreY - 6 && x > B.min[0] - 30 && x < B.max[0] + 30) continue;
    treeSpots.push(new Vector3(x, y, z0));
  }
  // a row along the promenade
  for (let x = B.min[0] - 60; x < B.max[0] + 60; x += 9) {
    if (x > sx0 - 6 && x < sx1 + 6) continue;
    treeSpots.push(new Vector3(x + rnd() * 2, shoreY - 9.5, z0));
  }
  const bark = new MeshStandardNodeMaterial({ color: new Color('#2a2119'), roughness: 0.9 });
  const leaves = foliageMaterial('#34522a', { rim: '#8c9a30' });
  materials.push(bark, leaves);
  const trunks = new InstancedMesh(trunkGeo, bark, treeSpots.length);
  const crowns = new InstancedMesh(crownGeo, leaves, treeSpots.length);
  treeSpots.forEach((p, i) => {
    const s = 0.8 + rnd() * 0.7;
    q.setFromAxisAngle(up, rnd() * Math.PI * 2);
    m4.compose(p, q, new Vector3(s, s, s * (0.9 + rnd() * 0.4)));
    trunks.setMatrixAt(i, m4);
    crowns.setMatrixAt(i, m4);
  });
  for (const t of [trunks, crowns]) {
    t.instanceMatrix.needsUpdate = true;
    t.computeBoundingSphere();
  }
  trunks.name = 'trees:trunks';
  crowns.name = 'trees:crowns';
  group.add(trunks, crowns);

  // --- grandstand with membrane canopy + standing crowd ----------------------------------------
  // Everything for spectators sits across the course on the far (+y) side, facing the cameras
  // (which work from the -y side): a rail crowd along the barrier and a temporary grandstand
  // behind it along the finish half, so the swim start keeps its open view of the lake.
  const standMat = steelMaterial({ color: '#4b5058', roughness: 0.6, metalness: 0.4 });
  materials.push(standMat);
  group.add(new Mesh(straightStand(sx0, sx1, standFront, -1, tier, 0.4), standMat));
  const seats: SeatSpot[] = straightSeats(sx0, sx1, standFront, -1, tier, { pitch: 0.6, aisleEvery: 12, aisleWidth: 1.1, sectionLen: 12 });
  // standing spectators along the far barrier (three loose rows), in front of the stand
  for (let row = 0; row < 3; row++) {
    for (let x = B.min[0] - 8; x < B.max[0] + 8; x += 0.62) {
      seats.push({ x: x + (rnd() - 0.5) * 0.3, y: B.max[1] + 4.2 + row * 0.7 + (rnd() - 0.5) * 0.2, z: z0, yaw: -Math.PI / 2 + (rnd() - 0.5) * 0.6, section: 900 + Math.floor(x / 10) });
    }
  }
  // the course floodlights and the low sun catch the faces on the stand
  const crowd = addCrowd(group, ctx, seats, [new Color('#d9dde2'), new Color('#2a5fbf')], 43, 110, {
    center: new Vector3(fcx, fcy, 0),
    color: '#ffd9b8',
    intensity: 0.14,
    zTop: 12,
    elevation: 0.35,
  });
  // barriers along the far side
  const barrierMat = steelMaterial({ color: '#c9ced6', roughness: 0.35, metalness: 0.7 });
  materials.push(barrierMat);
  const barrier = new Mesh(new BoxGeometry(len + 16, 0.05, 1.1).translate(fcx, B.max[1] + 3.4, z0 + 0.55), barrierMat);
  group.add(barrier);
  // printed fence wraps on the course side of the barrier
  const fenceTex = adRibbonTexture(
    [
      { text: 'OLYMPICBENCH', bg: '#0b1530', fg: '#ffffff', accent: '#ff8a3d' },
      { text: 'SWIM · BIKE · RUN', bg: '#f5f6f8', fg: '#0b1530', accent: '#2a7fff' },
      { text: 'TRIATHLON FINAL', bg: '#d9122b', fg: '#ffffff' },
      { text: 'REPLAYED LIVE', bg: '#ffcc33', fg: '#101010' },
      { text: 'OLYMPICBENCH', bg: '#0b1530', fg: '#ffffff', accent: '#e0457b' },
      { text: 'FAIR PLAY', bg: '#11a35a', fg: '#ffffff' },
    ],
    512,
    112,
  );
  fenceTex.repeat.set((len + 16) / 20, 1);
  const fenceMat = new MeshStandardNodeMaterial({ map: fenceTex, roughness: 0.62, metalness: 0 });
  materials.push(fenceMat);
  const fence = new Mesh(new PlaneGeometry(len + 16, 0.92).rotateX(Math.PI / 2).translate(fcx, B.max[1] + 3.37, z0 + 0.58), fenceMat);
  fence.name = 'fence';
  group.add(fence);
  // canopy: white membrane on masts behind the stand, cantilevered out over the front rows
  const standDepth = tier.rows * tier.depth;
  const standBack = standFront + standDepth;
  const canopyZ = tier.z0 + tier.rows * tier.rise + 4.2;
  const membrane = new MeshStandardNodeMaterial({ color: new Color('#e9e6e1'), roughness: 0.7, side: 2 });
  materials.push(membrane);
  const cGeo = new PlaneGeometry(sx1 - sx0 + 4, standDepth + 4, 24, 6);
  {
    const pos = cGeo.getAttribute('position');
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      // local +y points at the course: the front edge rises a little
      const y = pos.getY(i);
      const sag = Math.cos((x / 9) * Math.PI) * 0.45;
      pos.setXYZ(i, x + (sx0 + sx1) / 2, standFront + standDepth / 2 + 0.5 - y, canopyZ + y * 0.12 + sag);
    }
    cGeo.computeVertexNormals();
  }
  const canopy = new Mesh(cGeo, membrane);
  canopy.name = 'canopy';
  group.add(canopy);
  const masts = new Struts();
  for (let x = sx0; x <= sx1 + 0.1; x += 18) {
    masts.add(new Vector3(x, standBack + 1, z0), new Vector3(x, standBack + 1, canopyZ + 3), 0.3);
    masts.add(new Vector3(x, standBack + 1, canopyZ + 3), new Vector3(x, standFront - 1.2, canopyZ + 0.5), 0.08);
  }

  // --- finish gantry -------------------------------------------------------------------------
  const gy0 = B.min[1] - 2.5;
  const gy1 = B.max[1] + 2.5;
  const gz = 6.2;
  addTruss(masts, new Vector3(finishX, gy0, gz), new Vector3(finishX, gy1, gz), new Vector3(1, 0, 0), 1.0, 0.8, 1.2, 0.1, 0.05);
  for (const y of [gy0, gy1]) {
    masts.add(new Vector3(finishX - 0.4, y, z0), new Vector3(finishX - 0.4, y, gz + 0.4), 0.14);
    masts.add(new Vector3(finishX + 0.4, y, z0), new Vector3(finishX + 0.4, y, gz + 0.4), 0.14);
  }
  const mastMesh = masts.build(steelMaterial({ color: '#d4d8de', roughness: 0.35, metalness: 0.7 }));
  materials.push(mastMesh.material as Material);
  group.add(mastMesh);
  const finTex = ribbonTexture(['#ff8a3d', '#ffd166', '#ff5d73'], 'FINISH  ·  OLYMPICBENCH  ·  ', 2048, 128);
  const finMat = screenMaterial(finTex, { intensity: 1.6, scanlines: false });
  materials.push(finMat);
  for (const side of [-1, 1]) {
    const pane = new Mesh(new PlaneGeometry(gy1 - gy0, 1.1), finMat);
    pane.rotation.order = 'ZXY';
    pane.rotation.set(Math.PI / 2, 0, (side * Math.PI) / 2);
    pane.position.set(finishX + side * 0.55, (gy0 + gy1) / 2, gz - 0.95);
    pane.name = 'videoboard';
    group.add(pane);
  }

  // --- feather flags + street lamps ----------------------------------------------------------
  const flagGroup = new Group();
  const flagCols = ctx.palette.length ? ctx.palette : [new Color('#ff8a3d')];
  const flagPole = new CylinderGeometry(0.03, 0.04, 4.2, 5).rotateX(Math.PI / 2).translate(0, 0, 2.1);
  const poleMat = steelMaterial({ color: '#cfd3d8' });
  materials.push(poleMat);
  let fi = 0;
  for (let x = B.min[0] - 6; x < B.max[0] + 8; x += 5) {
    // far side only: the near side is the cameras' corridor
    for (const y of [B.max[1] + 2.9]) {
      const pole = new Mesh(flagPole, poleMat);
      pole.position.set(x, y, z0);
      const fm = new MeshStandardNodeMaterial({ color: flagCols[fi % flagCols.length], roughness: 0.75, side: 2 });
      materials.push(fm);
      const cloth = new Mesh(new PlaneGeometry(0.75, 3.0).rotateX(Math.PI / 2).translate(0.4, 0, 2.6), fm);
      cloth.position.copy(pole.position);
      flagGroup.add(pole, cloth);
      fi++;
    }
  }
  group.add(flagGroup);
  const glow: GlowSource[] = [];
  const lampMat = emissiveMaterial('#ffcf8a', 30);
  const lampPost = new CylinderGeometry(0.06, 0.09, 6, 6).rotateX(Math.PI / 2).translate(0, 0, 3);
  const lampHead = new BoxGeometry(0.7, 0.25, 0.12).translate(0.3, 0, 6.05);
  materials.push(lampMat);
  for (let x = B.min[0] - 50; x < B.max[0] + 50; x += 16) {
    const post = new Mesh(lampPost, poleMat);
    post.position.set(x, shoreY - 2, z0);
    const head = new Mesh(lampHead, lampMat);
    head.position.copy(post.position);
    head.name = 'lamps:lens';
    group.add(post, head);
    if (glow.length < 14) glow.push({ pos: new Vector3(x + 0.3, shoreY - 2, z0 + 5.9), color: new Color('#ffbf75'), intensity: 2.2, radius: 1.5 });
  }

  if (ctx.tier !== 'low') {
    group.add(
      createMotes({
        count: ctx.tier === 'ultra' ? 1600 : 800,
        min: new Vector3(B.min[0] - 20, B.min[1] - 20, 0.4),
        max: new Vector3(B.max[0] + 20, shoreY, 9),
        size: 0.035,
        intensity: 1.2,
        color: new Color('#ffd9a8'),
      }),
    );
  }
  shadowFlags(group);
  for (const o of [towers, lake, ground, sky]) {
    o.castShadow = false;
  }

  const sunFrom = DUSK_SUN.clone();
  return {
    kind: 'outdoor',
    group,
    lights: {
      keyDir: sunFrom,
      keyColor: new Color('#ffb27a'),
      keyIntensity: 2.2,
      fills: [],
      hemiSky: new Color('#7484b8'),
      hemiGround: new Color('#4a3a30'),
      hemiIntensity: 0.55,
      envIntensity: 0.7,
      background: new Color('#2a2440'),
    },
    haze: { color: new Color('#5a4a5e'), density: 0.0016, falloff: 60, baseZ: z0, glow: 0.04 },
    glow,
    look: { exposure: 0.9, bloomStrength: 0.3, bloomThreshold: 1.8, bloomRadius: 0.35, flare: 0.25, streaks: 0.12, grade: 'dusk', godrays: 0.4 },
    sunDir: SKY_SUN.clone(),
    envProbe: new Vector3(fcx, fcy, z0 + 4),
    crowdCount: crowd.count,
    cameras: {
      establish: { pos: new Vector3(B.min[0] - 26, B.min[1] - 14, 15), target: new Vector3(fcx + 26, fcy + 34, 6), fov: 56 },
      course: { pos: new Vector3(B.min[0] + len * 0.3, B.min[1] - 2.2, 1.3), target: new Vector3(finishX + 30, fcy + 18, 4), fov: 50, focus: 12 },
      lake: { pos: new Vector3(fcx - 10, shoreY - 3, 2.2), target: new Vector3(fcx + 60, shoreY + 200, 10), fov: 55 },
      overhead: { pos: new Vector3(fcx, fcy - 30, 60), target: new Vector3(fcx, fcy, z0), fov: 60 },
    },
    update(_T: number, _dt: number, camera: { position: Vector3 }) {
      sky.position.copy(camera.position);
    },
    dispose() {
      crowd.dispose();
      finTex.dispose();
      fenceTex.dispose();
      trunkGeo.dispose();
      crownGeo.dispose();
      flagPole.dispose();
      lampPost.dispose();
      lampHead.dispose();
      disposeGroup(group, materials);
    },
  };
}

