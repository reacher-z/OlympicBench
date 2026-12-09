// The city course at blue hour: a rain-wet plaza around the course, perimeter LED boards on
// barriers (event wordmark and the start list), a temporary grandstand facing the broadcast
// side and a smaller one at the finish, standing crowds along the barriers, lattice floodlight
// towers with volumetric beams, LED street lights, a video board over the main stand, a
// skyline of lit towers with blinking aviation lights, a moonlit night sky and drifting motes.
import {
  BoxGeometry,
  type BufferGeometry,
  IcosahedronGeometry,
  type CanvasTexture,
  ConeGeometry,
  Color,
  CylinderGeometry,
  Group,
  InstancedMesh,
  type Material,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  SphereGeometry,
  SpotLight,
  Vector3,
} from 'three/webgpu';
import { bumpMap, float, fract, hash, instanceIndex, mix, mx_noise_float, positionWorld, sin, smoothstep, step, time, vec3 } from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { QualityTier } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { type GlowSource, createMotes } from '../../stage/kit/atmosphere';
import { Crowd, type SeatSpot } from '../../stage/kit/crowd';
import { type BeamSpec, type LampSpec, buildBeams, buildLamps, lampGrid } from '../../stage/kit/floodlights';
import { concreteMaterial, emissiveMaterial, screenMaterial, steelMaterial } from '../../stage/kit/materials';
import { Struts, addLatticeMast } from '../../stage/kit/struts';
import { buildEmptySeats, straightSeats, type TierRows } from '../../stage/venue/common';
import { straightStand } from '../../stage/venue/hall';
import { VideoBoard } from '../../stage/venue/shared';
import type { VenueContext } from '../../stage/venue/types';
import { Batch, boxGeo } from './geo';
import type { Course, Field } from './layout';
import { cityMaterial, nightSkyMaterial, paverMaterial } from './materials';
import { PANEL_H, PANEL_W, boardRibbon, fasciaStrip, ribbonChunks, signTexture, startListPanels } from './textures';

export interface TriVenueOptions {
  course: Course;
  field: Field;
  tier: QualityTier;
  entrants: Entrant[];
}

/** Moon low over the skyline behind the main stand. */
export const MOON_DIR = new Vector3(0.32, 0.88, 0.34).normalize();
/** Plaza margin around the barriers (both sides together), m. */
const PLAZA_PAD = 66;

/** Key light: the main-stand floodlight towers, behind the athletes as the cameras see them. */
export const KEY_DIR = new Vector3(0.18, 0.62, 0.76).normalize();
export const LAMP_COLOR = new Color('#f4f1ff');

const CROWD_CAP: Record<QualityTier, number> = { ultra: 6000, high: 4200, medium: 2400, low: 900 };

export class TriVenue {
  readonly group = new Group();
  readonly glow: GlowSource[] = [];
  /** world point the environment map is captured from */
  readonly envProbe = new Vector3();
  sky: Mesh | null = null;
  board: VideoBoard | null = null;
  private readonly crowds: Crowd[] = [];
  private readonly materials: Material[] = [];
  private readonly textures: CanvasTexture[] = [];

  constructor(private readonly o: TriVenueOptions) {
    this.group.name = 'tri:venue';
  }

  build(): void {
    const { course: c, field: F, tier } = this.o;
    const keep = <M extends Material>(m: M): M => (this.materials.push(m), m);
    let seed = 97;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const g = this.group;
    const yN = F.yMax + 1.3; // barrier lines
    const yS = F.yMin - 1.3;
    const xW = c.startWall.x0 - 7; // start-end barrier
    const xE = c.finishX + 12; // finish-end barrier
    const cx = (xW + xE) / 2;
    const cy = (yN + yS) / 2;
    this.envProbe.set(c.finishX - 14, cy, 3);
    const b = new Batch();

    // --- ground -------------------------------------------------------------------------------
    const plaza = keep(paverMaterial('#24262a'));
    const ground = new Mesh(new PlaneGeometry(xE - xW + PLAZA_PAD, yN - yS + PLAZA_PAD).translate(cx, cy, -0.02), plaza);
    ground.name = 'tri:plaza';
    ground.receiveShadow = true;
    g.add(ground);
    const outer = keep(concreteMaterial({ color: '#101216', roughness: 0.6, scale: 0.08, stain: 0.6 }));
    const far = new Mesh(new PlaneGeometry(3200, 3200).translate(cx, cy, -0.08), outer);
    far.name = 'tri:ground';
    g.add(far);
    // kerbs around the plaza
    const kerb = keep(concreteMaterial({ color: '#8d9096', roughness: 0.7 }));
    const px0 = cx - (xE - xW + PLAZA_PAD) / 2;
    const px1 = cx + (xE - xW + PLAZA_PAD) / 2;
    const py0 = cy - (yN - yS + PLAZA_PAD) / 2;
    const py1 = cy + (yN - yS + PLAZA_PAD) / 2;
    b.add('kerb', kerb, boxGeo(px0, px1, py0 - 0.25, py0, -0.08, 0.1), false);
    b.add('kerb', kerb, boxGeo(px0, px1, py1, py1 + 0.25, -0.08, 0.1), false);

    // --- barriers with LED boards ---------------------------------------------------------------
    // the start list is split over several ribbons (no canvas wider than MAX_CANVAS); each run
    // of boards shows one ribbon, scrolling within it, with a dark seam between boards
    const agents = this.o.entrants.map((e) => ({ name: e.info.displayName, primary: e.info.team.primary, secondary: e.info.team.secondary }));
    const chunks = ribbonChunks(startListPanels(agents));
    const ribbons = chunks.map((ch) => boardRibbon(ch));
    this.textures.push(...ribbons);
    const boardH = 0.82;
    const panelM = boardH * (PANEL_W / PANEL_H);
    const frame = keep(steelMaterial({ color: '#15181e', roughness: 0.5, metalness: 0.5 }));
    const boardMats = new Map<string, Material>();
    const boardMat = (k: number, scroll: number) => {
      const key = `${k}:${scroll}`;
      let m = boardMats.get(key);
      if (!m) {
        m = keep(screenMaterial(ribbons[k], { intensity: 1.35, scrollSpeed: scroll }));
        boardMats.set(key, m);
      }
      return m;
    };
    let run = 0;
    /** boards from a to b along `axis` at the fixed coordinate c, facing `face` (+-1 along the other axis) */
    const boards = (axis: 'x' | 'y', c0: number, s0: number, s1: number, face: 1 | -1, scroll: number) => {
      for (let s = s0; s < s1 - 0.3; ) {
        const k = run++ % ribbons.length;
        const lenC = chunks[k].length * panelM;
        const len = Math.min(lenC, s1 - s);
        const geo = new PlaneGeometry(len - 0.06, boardH);
        const uvA = geo.getAttribute('uv');
        for (let i = 0; i < uvA.count; i++) uvA.setX(i, uvA.getX(i) * (len / lenC));
        geo.rotateX(Math.PI / 2); // faces -y
        if (axis === 'x') {
          if (face > 0) geo.rotateZ(Math.PI);
          geo.translate(s + len / 2, c0 + face * 0.07, 0.12 + boardH / 2);
        } else {
          geo.rotateZ(face < 0 ? -Math.PI / 2 : Math.PI / 2);
          geo.translate(c0 + face * 0.07, s + len / 2, 0.12 + boardH / 2);
        }
        b2.add(`board${k}:${scroll}`, boardMat(k, scroll), geo, false);
        s += len;
      }
      if (axis === 'x') {
        b.add('frame', frame, boxGeo(s0, s1, c0 - 0.06, c0 + 0.06, 0.05, 0.12 + boardH + 0.05));
        for (let x = s0 + 0.5; x < s1; x += 3) b.add('frame', frame, boxGeo(x - 0.03, x + 0.03, c0 - face * 0.55, c0, 0, 0.05), false);
      } else {
        b.add('frame', frame, boxGeo(c0 - 0.06, c0 + 0.06, s0, s1, 0.05, 0.12 + boardH + 0.05));
      }
    };
    const b2 = new Batch();
    // static panels: every run starts on a panel edge, so no text is cut where runs meet
    boards('x', yN, xW + 1, xE - 1, -1, 0);
    boards('x', yS, xW + 1, xE - 1, 1, 0);
    boards('y', xE, yS, yN, -1, 0);
    boards('y', xW, yS, yN, 1, 0);
    for (const m of b2.build('tri:boards')) g.add(m);

    // --- grandstands --------------------------------------------------------------------------
    const standMat = keep(concreteMaterial({ color: '#3b4049', roughness: 0.75, scale: 0.5, stain: 0.25 }));
    const seats: SeatSpot[] = [];
    const tierN: TierRows = { d0: 0, z0: 1.1, rows: 15, depth: 0.82, rise: 0.44 };
    const nX0 = c.t1.archX - 8;
    const nX1 = c.finishX + 5;
    const nFront = yN + 2.4;
    g.add(Object.assign(new Mesh(straightStand(nX0, nX1, nFront, -1, tierN, 1.2), standMat), { name: 'tri:stand-n', castShadow: true, receiveShadow: true }));
    seats.push(...straightSeats(nX0 + 0.4, nX1 - 0.4, nFront, -1, tierN, { pitch: 0.58, aisleEvery: 11, aisleWidth: 1.1, sectionLen: 11 }));
    const tierS: TierRows = { d0: 0, z0: 1.0, rows: 8, depth: 0.82, rise: 0.42 };
    const sX0 = c.t2.archX - 4;
    const sX1 = c.finishX + 5;
    const sFront = yS - 2.4;
    g.add(Object.assign(new Mesh(straightStand(sX0, sX1, sFront, 1, tierS, 1.0), standMat), { name: 'tri:stand-s', castShadow: true, receiveShadow: true }));
    seats.push(...straightSeats(sX0 + 0.4, sX1 - 0.4, sFront, 1, tierS, { pitch: 0.58, aisleEvery: 11, aisleWidth: 1.1, sectionLen: 11, sectionOffset: 400 }));
    // a broadcast-side stand along the bike leg
    const tierB: TierRows = { d0: 0, z0: 1.0, rows: 10, depth: 0.82, rise: 0.42 };
    const bX0 = c.bikeStartX + 2;
    const bX1 = sX0 - 2;
    g.add(Object.assign(new Mesh(straightStand(bX0, bX1, sFront, 1, tierB, 1.0), standMat), { name: 'tri:stand-b', castShadow: true, receiveShadow: true }));
    seats.push(...straightSeats(bX0 + 0.4, bX1 - 0.4, sFront, 1, tierB, { pitch: 0.58, aisleEvery: 11, aisleWidth: 1.1, sectionLen: 11, sectionOffset: 600 }));
    // standing crowd along the barriers
    for (let row = 0; row < 3; row++) {
      for (let x = c.bikeStartX + 1; x < sX0 - 1; x += 0.6) {
        seats.push({ x: x + (rnd() - 0.5) * 0.25, y: yS - 0.55 - row * 0.62 + (rnd() - 0.5) * 0.15, z: 0, yaw: Math.PI / 2 + (rnd() - 0.5) * 0.7, section: 800 + Math.floor(x / 9) });
      }
      for (let x = xW + 2; x < nX0 - 1; x += 0.6) {
        seats.push({ x: x + (rnd() - 0.5) * 0.25, y: yN + 0.55 + row * 0.62 + (rnd() - 0.5) * 0.15, z: 0, yaw: -Math.PI / 2 + (rnd() - 0.5) * 0.7, section: 900 + Math.floor(x / 9) });
      }
    }
    // fan zone between the finish-side stands and the hospitality marquees: a standing crowd in
    // loose groups watching a big screen at its east end
    const fz = { x0: c.t2.archX - 8, x1: xE - 3, y0: yS - 19.5, y1: yS - 12 };
    const fzScreen = new Vector3(fz.x1 + 0.6, (fz.y0 + fz.y1) / 2, 3.4);
    const tower5 = new Vector3(c.t2.archX + 6, sFront - tierS.rows * tierS.depth - 5, 0);
    for (let k = 0; k < 46; k++) {
      const gx = fz.x0 + rnd() * (fz.x1 - fz.x0 - 6);
      const gy = fz.y0 + rnd() * (fz.y1 - fz.y0);
      const n = 6 + Math.floor(rnd() * 12);
      for (let j = 0; j < n; j++) {
        const x = gx + (rnd() - 0.5) * 3.2;
        const y = gy + (rnd() - 0.5) * 2.6;
        if (y < fz.y0 || y > fz.y1 || Math.hypot(x - tower5.x, y - tower5.y) < 2.6) continue;
        seats.push({ x, y, z: 0, yaw: Math.atan2(fzScreen.y - y, fzScreen.x - x) + (rnd() - 0.5) * 0.5, section: 1200 + k });
      }
    }
    // stand front walls: LED fascia ribbons
    const strip = fasciaStrip(['#2a7fff', '#3fe0ff', '#ffc233', '#ff5a3c'], 'OLYMPICBENCH  ·  TRIATHLON NIGHT FINAL  ·  SWIM  ·  BIKE  ·  RUN  ·  ');
    const fasciaTex = strip.texture;
    this.textures.push(fasciaTex);
    // the text keeps the texture's aspect: one repeat per (strip height x 4096 / 64) metres
    const fasciaH = 0.5;
    const fasciaMat = (len: number) => keep(screenMaterial(fasciaTex, { intensity: 1.6, scrollSpeed: -0.004, repeatX: len / (fasciaH * strip.aspect), scanlines: false }));
    {
      const p = new Mesh(new PlaneGeometry(nX1 - nX0, fasciaH).rotateX(Math.PI / 2), fasciaMat(nX1 - nX0));
      p.position.set((nX0 + nX1) / 2, nFront - 0.02, tierN.z0 - 0.35);
      p.name = 'tri:fascia';
      g.add(p);
      for (const [a0, a1, z0] of [
        [sX0, sX1, tierS.z0],
        [bX0, bX1, tierB.z0],
      ]) {
        const q = new Mesh(new PlaneGeometry(a1 - a0, fasciaH).rotateX(Math.PI / 2).rotateZ(Math.PI), fasciaMat(a1 - a0));
        q.position.set((a0 + a1) / 2, sFront + 0.02, z0 - 0.35);
        q.name = 'tri:fascia';
        g.add(q);
      }
    }
    const cap = CROWD_CAP[tier];
    const palette = [...new Set(this.o.entrants.map((e) => e.info.team.primary))].map((h) => new Color(h));
    palette.push(new Color('#d8dde6'), new Color('#1c4fd8'));
    const crowd = new Crowd({ seats, occupancy: 0.9, maxCount: cap, palette, flashes: tier === 'low' ? 0 : 420, flagFraction: 0.035, seed: 31 });
    this.crowds.push(crowd);
    dimCrowd(crowd.group, 0.6, 0.4);
    g.add(crowd.group);
    g.add(buildEmptySeats(crowd.empty, [new Color('#1d3e9a'), new Color('#2560c8'), new Color('#1a2f6e')]));

    // --- video board over the main stand ------------------------------------------------------
    const ctxLike = { entrants: this.o.entrants, eventId: 'triathlon' } as unknown as VenueContext;
    const dark = keep(steelMaterial({ color: '#101216', roughness: 0.5, metalness: 0.6 }));
    const board = new VideoBoard(ctxLike, 1.6);
    this.board = board;
    const standTop = tierN.z0 + tierN.rows * tierN.rise;
    const backY = nFront + tierN.rows * tierN.depth + 0.6;
    const bw = 15;
    const bh = 8.4;
    const bx = (nX0 + nX1) / 2 + 2;
    const bz = standTop + 2.2 + bh / 2;
    const screen = board.mesh(bw, bh);
    screen.position.set(bx, backY - 0.3, bz);
    g.add(screen);
    {
      const fzw = 7.2;
      const s2 = board.mesh(fzw, fzw * (bh / bw));
      s2.rotation.z = -Math.PI / 2;
      s2.position.copy(fzScreen);
      g.add(s2);
      const zt = fzScreen.z + fzw * (bh / bw) / 2;
      b.add('dark', dark, boxGeo(fzScreen.x + 0.02, fzScreen.x + 0.3, fzScreen.y - fzw / 2 - 0.2, fzScreen.y + fzw / 2 + 0.2, fzScreen.z - fzw * (bh / bw) / 2 - 0.2, zt + 0.2));
      for (const dy of [-fzw / 2 + 0.4, fzw / 2 - 0.4]) b.add('dark', dark, boxGeo(fzScreen.x + 0.1, fzScreen.x + 0.3, fzScreen.y + dy - 0.1, fzScreen.y + dy + 0.1, 0, fzScreen.z));
      this.glow.push({ pos: fzScreen.clone().setX(fzScreen.x - 1), color: new Color('#5d86ff'), intensity: 0.6, radius: 3 });
    }
    b.add('dark', dark, boxGeo(bx - bw / 2 - 0.35, bx + bw / 2 + 0.35, backY - 0.25, backY + 0.6, bz - bh / 2 - 0.35, bz + bh / 2 + 0.35));
    for (const dx of [-bw / 3, bw / 3]) b.add('dark', dark, boxGeo(bx + dx - 0.25, bx + dx + 0.25, backY, backY + 0.5, 0, bz - bh / 2));
    this.glow.push({ pos: new Vector3(bx, backY - 1, bz), color: new Color('#5d86ff'), intensity: 1.2, radius: 5 });
    // a back wall behind the upper rows
    b.add('standback', standMat, boxGeo(nX0, nX1, backY - 0.4, backY, standTop - 0.2, standTop + 1.4));

    // --- floodlight towers -----------------------------------------------------------------------
    const struts = new Struts();
    const lamps: LampSpec[] = [];
    const beams: BeamSpec[] = [];
    const towers: { base: Vector3; aim: Vector3; h: number }[] = [
      { base: new Vector3(xW + 2, yN + 17, 0), aim: new Vector3(6, cy - 2, 0), h: 24 },
      { base: new Vector3(cx - 6, backY + 6, 0), aim: new Vector3(cx - 4, cy - 4, 0), h: 28 },
      { base: new Vector3(xE - 2, yN + 17, 0), aim: new Vector3(c.finishX - 6, cy - 2, 0), h: 26 },
      { base: new Vector3(c.t1.archX + 6, yS - 15, 0), aim: new Vector3(c.t1.archX + 2, cy + 2, 0), h: 22 },
      { base: new Vector3(c.t2.archX + 6, sFront - tierS.rows * tierS.depth - 5, 0), aim: new Vector3(c.finishX - 4, cy + 2, 0), h: 24 },
    ];
    for (const t of towers) {
      addLatticeMast(struts, t.base, t.h, 1.8, 0.9, 2.4, 0.16, 0.06);
      const head = new Vector3(t.base.x, t.base.y, t.h + 1.6);
      const fwd = new Vector3().subVectors(t.aim, head).normalize();
      const right = new Vector3().crossVectors(fwd, new Vector3(0, 0, 1)).normalize();
      const upv = new Vector3().crossVectors(right, fwd).normalize();
      const corner = (u: number, v: number) => head.clone().addScaledVector(right, u * 2.6).addScaledVector(upv, v * 1.3).addScaledVector(fwd, -0.4);
      for (let k = -1; k <= 1; k += 1) {
        struts.add(corner(-1, k), corner(1, k), 0.1);
        struts.add(corner(k, -1), corner(k, 1), 0.1);
      }
      struts.add(new Vector3(t.base.x, t.base.y, t.h - 0.5), corner(0, -1), 0.22);
      lamps.push(...lampGrid(head, t.aim, 3, 6, 0.82, 0.14));
      this.glow.push({ pos: head.clone(), color: LAMP_COLOR, intensity: 2.2, radius: 2.4 });
      beams.push({ apex: head.clone().addScaledVector(fwd, 1.2), dir: fwd.clone(), length: Math.min(55, head.distanceTo(t.aim) * 1.1), angle: 0.12, radius: 1.8, intensity: 0.045, color: LAMP_COLOR });
      const fwd2 = new Vector3().subVectors(t.aim.clone().add(new Vector3(9, 4, 0)), head).normalize();
      beams.push({ apex: head.clone().addScaledVector(fwd2, 1.2), dir: fwd2, length: 45, angle: 0.07, radius: 1.4, intensity: 0.03, color: LAMP_COLOR });
    }
    const towerMat = keep(steelMaterial({ color: '#2a2e36', roughness: 0.5, metalness: 0.6 }));
    const towerMesh = struts.build(towerMat);
    towerMesh.name = 'tri:towers';
    towerMesh.castShadow = false;
    g.add(towerMesh);
    const lampGroup = buildLamps(lamps, { color: LAMP_COLOR, intensity: 80, radius: 0.3 });
    g.add(lampGroup);
    if (tier !== 'low') g.add(buildBeams(beams));
    // front light from the broadcast-side towers (no shadows; the key light casts them)
    if (tier === 'high' || tier === 'ultra') {
      for (const t of towers.slice(3)) {
        const s = new SpotLight(LAMP_COLOR, 0.55, 0, 0.5, 0.6, 0);
        s.position.set(t.base.x, t.base.y, t.h + 1.6);
        s.target.position.copy(t.aim);
        s.castShadow = false;
        s.name = 'tri:front-light';
        g.add(s, s.target);
      }
    }

    // --- street lights along both barriers -----------------------------------------------------
    {
      const posts: Matrix4[] = [];
      const heads: Matrix4[] = [];
      const m4 = new Matrix4();
      const q = new Quaternion();
      const one = new Vector3(1, 1, 1);
      const up = new Vector3(0, 0, 1);
      let gl = 0;
      for (let x = xW + 4; x < xE - 2; x += 9) {
        for (const [y, face] of [
          [yN + 1.0, -1],
          [yS - 1.0, 1],
        ] as const) {
          if (face < 0 && x > nX0 - 1 && x < nX1 + 1) continue; // the stand is there
          if (face > 0 && x > sX0 - 1 && x < sX1 + 1) continue;
          if (face > 0 && x > bX0 - 1 && x < bX1 + 1) continue; // the bike-leg stand
          if (face > 0 && x < c.tank.x1 + 1) continue; // the start-end camera positions
          q.setFromAxisAngle(up, face > 0 ? Math.PI / 2 : -Math.PI / 2);
          posts.push(m4.compose(new Vector3(x, y, 0), q, one).clone());
          heads.push(m4.compose(new Vector3(x, y + face * 1.5, 7.0), q, one).clone());
          if (gl < 3 && face > 0 && x > 8 && x % 18 < 9) {
            this.glow.push({ pos: new Vector3(x, y + face * 1.5, 6.9), color: new Color('#cfe0ff'), intensity: 1.5, radius: 0.9 });
            gl++;
          }
        }
      }
      const postGeo = new CylinderGeometry(0.07, 0.11, 7.2, 8).rotateX(Math.PI / 2).translate(0, 0, 3.6);
      const armGeo = new BoxGeometry(0.06, 1.6, 0.06).translate(0, 0.75, 7.1);
      const pg = new InstancedMesh(postGeo, frame, posts.length);
      const ag = new InstancedMesh(armGeo, frame, posts.length);
      posts.forEach((m, i) => {
        pg.setMatrixAt(i, m);
        ag.setMatrixAt(i, m);
      });
      const headGeo = new BoxGeometry(0.34, 0.7, 0.08);
      const lensGeo = new PlaneGeometry(0.28, 0.62).rotateX(Math.PI).translate(0, 0, -0.045);
      const hg = new InstancedMesh(headGeo, dark, heads.length);
      const lensMat = keep(emissiveMaterial('#d9e6ff', 26));
      const lg = new InstancedMesh(lensGeo, lensMat, heads.length);
      heads.forEach((m, i) => {
        hg.setMatrixAt(i, m);
        lg.setMatrixAt(i, m);
      });
      for (const im of [pg, ag, hg, lg]) {
        im.instanceMatrix.needsUpdate = true;
        im.computeBoundingSphere();
        im.castShadow = false;
      }
      pg.name = 'tri:streetlights';
      lg.name = 'lamps:lens';
      g.add(pg, ag, hg, lg);
    }

    // --- skyline: a ring of lit towers, tallest behind the main stand --------------------------
    {
      const city = keep(cityMaterial());
      const nB = tier === 'low' ? 110 : tier === 'medium' ? 200 : 320;
      const geo = new BoxGeometry(1, 1, 1).translate(0, 0, 0.5);
      const towersIM = new InstancedMesh(geo, city, nB);
      const crowns = new InstancedMesh(new BoxGeometry(1, 1, 1).translate(0, 0, 0.5), keep(emissiveMaterial('#9fd8ff', 5)), nB);
      const m4 = new Matrix4();
      const q = new Quaternion();
      const up = new Vector3(0, 0, 1);
      const tops: Vector3[] = [];
      let nc = 0;
      for (let i = 0; i < nB; i++) {
        const a = rnd() * Math.PI * 2;
        const north = Math.sin(a) > 0.2;
        const r = (north ? 290 : 300) + rnd() * (north ? 520 : 420);
        const x = cx + Math.cos(a) * r * 1.2;
        const y = cy + Math.sin(a) * r;
        const centre = Math.exp(-(((a - Math.PI * 0.55) / 0.55) ** 2));
        const h = 24 + rnd() * 46 + (north ? centre * rnd() * 230 : 0) + (r > 500 ? rnd() * 60 : 0);
        const w = 16 + rnd() * 30;
        const d = 16 + rnd() * 26;
        q.setFromAxisAngle(up, a + (rnd() - 0.5) * 0.3);
        m4.compose(new Vector3(x, y, -0.1), q, new Vector3(w, d, h));
        towersIM.setMatrixAt(i, m4);
        if (h > 75) tops.push(new Vector3(x, y, h + 1.5));
        if (h > 45 && rnd() < 0.45) {
          m4.compose(new Vector3(x, y, h - 1.2), q, new Vector3(w + 0.3, d + 0.3, 0.5));
          crowns.setMatrixAt(nc++, m4);
        }
      }
      crowns.count = nc;
      for (const im of [towersIM, crowns]) {
        im.instanceMatrix.needsUpdate = true;
        im.computeBoundingSphere();
        im.castShadow = false;
        im.receiveShadow = false;
      }
      towersIM.name = 'tri:skyline';
      crowns.name = 'tri:skyline-crowns';
      g.add(towersIM, crowns);
      if (tops.length) {
        const red = new MeshBasicNodeMaterial();
        const blink = step(0.55, sin(time.mul(2.2).add(hash(instanceIndex).mul(6.28))).mul(0.5).add(0.5));
        red.colorNode = vec3(1.0, 0.08, 0.04).mul(blink.mul(36).add(float(2)));
        keep(red);
        const av = new InstancedMesh(new SphereGeometry(0.9, 8, 6), red, tops.length);
        tops.forEach((p, i) => av.setMatrixAt(i, m4.makeTranslation(p.x, p.y, p.z)));
        av.instanceMatrix.needsUpdate = true;
        av.computeBoundingSphere();
        av.name = 'tri:aviation';
        av.castShadow = false;
        g.add(av);
      }
    }

    // --- the city around the plaza: mid-rise blocks and street trees ----------------------------
    {
      const city = keep(cityMaterial());
      const spots: { x: number; y: number; w: number; d: number; h: number; yaw: number }[] = [];
      const ring = (x0: number, x1: number, y0: number, y1: number, step: number) => {
        for (let x = x0; x < x1; x += step * (0.8 + rnd() * 0.5)) {
          for (let y = y0; y < y1; y += step * (0.8 + rnd() * 0.5)) {
            spots.push({ x, y, w: 14 + rnd() * 16, d: 12 + rnd() * 14, h: 12 + rnd() * 30, yaw: (rnd() - 0.5) * 0.08 });
          }
        }
      };
      ring(px0 - 50, px1 + 50, py1 + 9, py1 + 60, 22); // behind the main stand
      ring(px0 - 50, px1 + 50, py0 - 60, py0 - 9, 22); // behind the finish stand
      ring(px0 - 60, px0 - 9, py0 - 9, py1 + 9, 22); // start end
      ring(px1 + 9, px1 + 60, py0 - 9, py1 + 9, 22); // finish end
      const near = new InstancedMesh(new BoxGeometry(1, 1, 1).translate(0, 0, 0.5), city, spots.length);
      const m4 = new Matrix4();
      const q = new Quaternion();
      const up = new Vector3(0, 0, 1);
      spots.forEach((p, i) => {
        q.setFromAxisAngle(up, p.yaw);
        near.setMatrixAt(i, m4.compose(new Vector3(p.x, p.y, -0.1), q, new Vector3(p.w, p.d, p.h)));
      });
      near.instanceMatrix.needsUpdate = true;
      near.computeBoundingSphere();
      near.castShadow = false;
      near.name = 'tri:blocks';
      g.add(near);
      // rooftop plant: AC units, water tanks, masts with red lights; lit signs on the facades
      // facing the course
      {
        const boxes: Matrix4[] = [];
        const masts: Vector3[] = [];
        const sc = new Vector3();
        for (const p of spots) {
          q.setFromAxisAngle(up, p.yaw);
          const n = 1 + Math.floor(rnd() * 3);
          for (let k = 0; k < n; k++) {
            const w = 1.2 + rnd() * 2.6;
            sc.set(w, 1 + rnd() * 2, 0.8 + rnd() * 1.6);
            boxes.push(new Matrix4().compose(new Vector3(p.x + (rnd() - 0.5) * p.w * 0.6, p.y + (rnd() - 0.5) * p.d * 0.6, p.h - 0.1), q, sc));
          }
          if (rnd() < 0.3) masts.push(new Vector3(p.x + (rnd() - 0.5) * p.w * 0.4, p.y + (rnd() - 0.5) * p.d * 0.4, p.h));
        }
        const plant = new InstancedMesh(new BoxGeometry(1, 1, 1).translate(0, 0, 0.5), dark, boxes.length);
        boxes.forEach((m, i) => plant.setMatrixAt(i, m));
        const mastGeo = new CylinderGeometry(0.06, 0.1, 6, 5).rotateX(Math.PI / 2).translate(0, 0, 3);
        const mastIM = new InstancedMesh(mastGeo, dark, Math.max(1, masts.length));
        masts.forEach((m, i) => mastIM.setMatrixAt(i, m4.makeTranslation(m.x, m.y, m.z)));
        mastIM.count = masts.length;
        for (const im of [plant, mastIM]) {
          im.instanceMatrix.needsUpdate = true;
          im.computeBoundingSphere();
          im.castShadow = false;
          im.name = 'tri:rooftops';
        }
        g.add(plant, mastIM);
        // red obstruction lights on the masts
        if (masts.length) {
          const red = keep(new MeshBasicNodeMaterial());
          red.colorNode = vec3(1.0, 0.06, 0.03).mul(step(0.5, sin(time.mul(1.7).add(hash(instanceIndex).mul(6.28))).mul(0.5).add(0.5)).mul(22).add(1.5));
          const lights = new InstancedMesh(new SphereGeometry(0.22, 8, 6), red, masts.length);
          masts.forEach((m, i) => lights.setMatrixAt(i, m4.makeTranslation(m.x, m.y, m.z + 6.1)));
          lights.instanceMatrix.needsUpdate = true;
          lights.computeBoundingSphere();
          lights.name = 'tri:mast-lights';
          g.add(lights);
        }
        // lit signs on the first row of blocks behind each stand
        const words = ['HOTEL', 'OLYMPICBENCH', 'CAFÉ', 'METRO', 'NIGHT FINAL', 'SWIM · BIKE · RUN', 'BAR', 'CINEMA'];
        const colors = ['#ff4f6d', '#3fe0ff', '#ffc233', '#7cff8a', '#ff8a3a', '#b07cff'];
        let k = 0;
        for (const p of spots) {
          const northRow = p.y > py1 + 8 && p.y < py1 + 22;
          const southRow = p.y < py0 - 8 && p.y > py0 - 22;
          if ((!northRow && !southRow) || p.h < 14 || rnd() < 0.45 || k >= 10) continue;
          const word = words[k % words.length];
          const tx = signTexture(word, colors[k % colors.length]);
          this.textures.push(tx);
          const sm = keep(screenMaterial(tx, { intensity: 2.2, scanlines: false }));
          const sw = Math.min(p.w * 0.7, 1.1 * word.length + 2);
          const sign = new Mesh(new PlaneGeometry(sw, sw * 0.22).rotateX(Math.PI / 2), sm);
          const face = northRow ? -1 : 1;
          if (face > 0) sign.geometry.rotateZ(Math.PI);
          sign.position.set(p.x, p.y + face * (p.d / 2 + 0.08), p.h * (0.55 + rnd() * 0.3));
          sign.rotation.z = p.yaw;
          sign.name = 'tri:sign';
          g.add(sign);
          k++;
        }
      }
      // street trees along the plaza edges
      const trees: Vector3[] = [];
      for (let x = px0 + 4; x < px1 - 2; x += 7 + rnd() * 2) {
        trees.push(new Vector3(x, py0 + 3 + rnd() * 0.6, 0), new Vector3(x + 2, py1 - 3 - rnd() * 0.6, 0));
      }
      for (let y = py0 + 8; y < py1 - 6; y += 7 + rnd() * 2) trees.push(new Vector3(px0 + 3, y, 0), new Vector3(px1 - 3, y, 0));
      const trunkGeo = new CylinderGeometry(0.1, 0.16, 3.0, 6).rotateX(Math.PI / 2).translate(0, 0, 1.5);
      const crownGeo = treeCrown(rnd);
      const bark = keep(new MeshStandardNodeMaterial({ color: new Color('#221a14'), roughness: 0.9 }));
      const leaves = keep(new MeshStandardNodeMaterial({ color: new Color('#1b2a1a'), roughness: 0.85 }));
      {
        const p = positionWorld;
        const clump = mx_noise_float(p.mul(2.6)).mul(0.5).add(0.5);
        const fine = mx_noise_float(p.mul(11)).mul(0.5).add(0.5);
        leaves.colorNode = mix(vec3(0.05, 0.075, 0.04), vec3(0.11, 0.15, 0.07), clump).mul(fine.mul(0.5).add(0.7));
        leaves.normalNode = bumpMap(clump.mul(0.08).add(fine.mul(0.03)));
      }
      const trunks = new InstancedMesh(trunkGeo, bark, trees.length);
      const crowns = new InstancedMesh(crownGeo, leaves, trees.length);
      trees.forEach((p, i) => {
        const sc = 0.8 + rnd() * 0.5;
        q.setFromAxisAngle(up, rnd() * 6.28);
        m4.compose(p, q, new Vector3(sc, sc, sc));
        trunks.setMatrixAt(i, m4);
        crowns.setMatrixAt(i, m4);
      });
      for (const t of [trunks, crowns]) {
        t.instanceMatrix.needsUpdate = true;
        t.computeBoundingSphere();
        t.castShadow = false;
      }
      trunks.name = 'tri:trees';
      crowns.name = 'tri:trees';
      g.add(trunks, crowns);

      // hospitality marquees behind the finish-side stand, lit from inside
      const tents: Vector3[] = [];
      const towerXs = [c.t1.archX + 6, c.t2.archX + 6];
      for (let x = xW + 3; x < xE - 3; x += 7.5) if (towerXs.every((tx) => Math.abs(tx - x) > 4.5)) tents.push(new Vector3(x, yS - 23, 0));
      const walls = new BoxGeometry(5.6, 5.6, 2.3).translate(0, 0, 1.15);
      const roof = new ConeGeometry(5.6 / Math.SQRT2 + 0.15, 2.1, 4, 1).rotateY(Math.PI / 4).rotateX(Math.PI / 2).translate(0, 0, 2.3 + 1.05);
      // fabric lit from inside: panel seams, a soft fold relief, warm light through the cloth
      const canvas = keep(new MeshStandardNodeMaterial({ color: new Color('#6f6a62'), roughness: 0.9 }));
      const top = keep(new MeshStandardNodeMaterial({ color: new Color('#3a3835'), roughness: 0.9 }));
      {
        const p = positionWorld;
        const along = p.x.add(p.y);
        const seam = smoothstep(0.03, 0.0, fract(along.div(1.4)).sub(0.5).abs().sub(0.47));
        const fold = sin(along.mul(4.4)).mul(0.5).add(0.5);
        const glow = smoothstep(0.0, 1.6, p.z).mul(smoothstep(2.4, 1.2, p.z)).mul(0.7).add(0.25);
        canvas.emissiveNode = vec3(1.0, 0.68, 0.38).mul(glow.mul(seam.oneMinus().mul(0.75).add(0.25)).mul(fold.mul(0.35).add(0.65))).mul(0.6);
        canvas.normalNode = bumpMap(fold.mul(0.006));
        top.emissiveNode = vec3(1.0, 0.72, 0.42).mul(smoothstep(3.4, 2.3, p.z).mul(0.14).add(0.01));
        top.normalNode = bumpMap(sin(along.mul(3.0)).mul(0.004));
      }
      const tw = new InstancedMesh(walls, canvas, tents.length);
      const tr = new InstancedMesh(roof, top, tents.length);
      tents.forEach((p, i) => {
        m4.makeTranslation(p.x, p.y, 0);
        tw.setMatrixAt(i, m4);
        tr.setMatrixAt(i, m4);
      });
      for (const t of [tw, tr]) {
        t.instanceMatrix.needsUpdate = true;
        t.computeBoundingSphere();
        t.castShadow = false;
        t.name = 'tri:marquees';
      }
      g.add(tw, tr);
    }

    // --- sky + motes -------------------------------------------------------------------------------
    const skyMat = keep(nightSkyMaterial(MOON_DIR));
    const sky = new Mesh(new SphereGeometry(1900, 48, 24), skyMat);
    sky.name = 'sky:night';
    sky.renderOrder = -10;
    sky.frustumCulled = false;
    sky.castShadow = false;
    sky.receiveShadow = false;
    this.sky = sky;
    g.add(sky);
    if (tier !== 'low') {
      g.add(
        createMotes({
          count: tier === 'ultra' ? 1800 : 1000,
          min: new Vector3(xW, yS - 6, 0.3),
          max: new Vector3(xE, yN + 8, 10),
          size: 0.045,
          intensity: 1.3,
          color: new Color('#ffe2b8'),
        }),
      );
    }

    g.add(...b.build('tri:venue'));
    g.traverse((o) => {
      const m = o as Mesh;
      if (m.isMesh && (o.name.startsWith('tri:venue:frame') || o.name.startsWith('tri:venue:dark'))) m.castShadow = true;
    });
  }

  update(T: number, camera: { position: Vector3 }): void {
    this.sky?.position.copy(camera.position);
    this.board?.update(T);
  }

  dispose(): void {
    for (const c of this.crowds) c.dispose();
    this.board?.dispose();
    this.group.traverse((o) => {
      const m = o as Mesh;
      if (m.isMesh) m.geometry?.dispose();
    });
    for (const m of this.materials) m.dispose();
    for (const t of this.textures) t.dispose();
    this.group.removeFromParent();
  }
}


/** Darkens a crowd's shading (the far stands sit back in the night; close shots blur them). */
function dimCrowd(group: Group, color: number, emissive: number): void {
  const done = new Set<Material>();
  group.traverse((o) => {
    const m = (o as Mesh).material as MeshStandardNodeMaterial | undefined;
    if (!m || done.has(m) || !(m as { isNodeMaterial?: boolean }).isNodeMaterial) return;
    done.add(m);
    type V = ReturnType<typeof vec3>;
    if (m.colorNode) m.colorNode = (m.colorNode as V).mul(color);
    if (m.emissiveNode) m.emissiveNode = (m.emissiveNode as V).mul(emissive);
    m.needsUpdate = true;
  });
}

/** Street-tree crown: a cluster of lumpy blobs (non-indexed, ~4.2 m up). */
function treeCrown(rnd: () => number): BufferGeometry {
  const parts: BufferGeometry[] = [];
  const blobs = [
    [0, 0, 4.3, 1.35],
    [0.8, 0.3, 3.8, 1.0],
    [-0.7, 0.5, 3.9, 1.05],
    [0.2, -0.8, 4.0, 1.0],
    [-0.1, 0.1, 5.1, 0.95],
    [0.6, -0.3, 4.8, 0.85],
  ];
  for (const [x, y, z, r] of blobs) {
    const g = new IcosahedronGeometry(r, 1);
    const pos = g.getAttribute('position');
    for (let i = 0; i < pos.count; i++) {
      const k = 0.82 + rnd() * 0.3;
      pos.setXYZ(i, pos.getX(i) * k, pos.getY(i) * k, pos.getZ(i) * k * 1.1);
    }
    g.translate(x, y, z);
    parts.push(g.index ? g.toNonIndexed() : g);
  }
  const merged = mergeGeometries(parts, false)!;
  merged.computeVertexNormals();
  parts.forEach((g) => g.dispose());
  return merged;
}
