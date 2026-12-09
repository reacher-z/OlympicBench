// Course furniture placed at the exact course positions: start gates holding each rear
// wheel (release at T = 0), start clock and signal posts, lane numbers, 10 m distance
// posts, and the full-width finish gantry with its checker beam, timing beam and
// photo-finish camera. The timing beam flashes when an entrant's finish mark fires.
import {
  BoxGeometry,
  type BufferGeometry,
  CylinderGeometry,
  Group,
  type Material,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  SphereGeometry,
  type Texture,
  Vector3,
} from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { ceil, float, floor, fract, mix, mx_noise_float, positionWorld, select, smoothstep, step, texture, uniform, uv, vec2, vec3 } from 'three/tsl';
import { Struts } from '../../stage/kit/struts';
import { glowMaterial } from './glow';
import type { Course, Oval } from './layout';
import { ClockFace, TimingDisplay, checkerTexture, distanceTexture, gantryPanelTexture, laneNumberTexture } from './textures';

export interface GateLane {
  /** world position of the bike frame at the start (gate sits behind its rear wheel) */
  x: number;
  y: number;
  /** lane number shown to viewers (1-based) */
  number: number;
  /** team colour accent */
  color: string;
}

/** Photo-finish camera mast on the infield at the finish line: lens centre and box extents. */
export interface PhotoFinishMount {
  /** lens centre (world) */
  lens: { x: number; y: number; z: number };
  /** axis-aligned boxes of the mast, housing and lens hood (world min/max) */
  boxes: { min: [number, number, number]; max: [number, number, number] }[];
}

/** Where the photo-finish camera stands: high on the infield side, on the line, looking out. */
export function photoFinishMount(course: Course, oval: Oval): PhotoFinishMount {
  const x = course.finishX;
  const y = oval.p.yIn + 3.6;
  const z = 4.1;
  const box = (cx: number, cy: number, cz: number, hx: number, hy: number, hz: number) => ({
    min: [cx - hx, cy - hy, cz - hz] as [number, number, number],
    max: [cx + hx, cy + hy, cz + hz] as [number, number, number],
  });
  return {
    lens: { x, y: y - 0.2, z },
    boxes: [
      box(x, y + 0.12, z / 2 - 0.1, 0.035, 0.035, z / 2 - 0.1), // mast (behind the housing)
      box(x, y, z, 0.09, 0.13, 0.08), // housing
      box(x, y - 0.165, z, 0.045, 0.035, 0.045), // lens hood
    ],
  };
}

export class Fixtures {
  readonly group = new Group();
  /** finish gantry, posts, photocells, timing beam and photo-finish mast */
  readonly finish = new Group();
  /** infield-side finish post, photocell and photo-finish mast (hidden for the photo-finish lens) */
  private readonly nearLens = new Group();
  /** the gantry beam over the line (hidden for the photo-finish lens and a spider-cam over the line) */
  private readonly beam = new Group();
  readonly clock = new ClockFace();
  /** race clock on the gantry (stops on the first finish) */
  readonly timing = new TimingDisplay();
  private readonly gateT = uniform(-5); // broadcast time for the gate LED columns
  private readonly disposables: { dispose(): void }[] = [];
  private readonly pads: { pivot: Group; side: number }[] = [];
  private readonly gateLamp = uniform(0); // 0 = red (hold), 1 = green (go)
  private readonly beamFlash = uniform(0);
  private finishTimes: number[] = [];
  /** world position of the clock face centre (for cameras) */
  readonly clockPos = { x: 0, y: 0, z: 0 };

  constructor(
    readonly course: Course,
    readonly oval: Oval,
  ) {
    this.group.name = 'velodrome:fixtures';
  }

  private keep<T extends { dispose(): void }>(x: T): T {
    this.disposables.push(x);
    return x;
  }

  private box(sx: number, sy: number, sz: number, mat: Material, x: number, y: number, z: number, parent: Group = this.group): Mesh {
    const m = new Mesh(this.keep(new BoxGeometry(sx, sy, sz)), mat);
    m.position.set(x, y, z);
    m.castShadow = true;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  }

  private rbox(sx: number, sy: number, sz: number, mat: Material, x: number, y: number, z: number, parent: Group): Mesh {
    const r = Math.min(sx, sy, sz) * 0.3;
    const m = new Mesh(this.keep(new RoundedBoxGeometry(sx, sy, sz, 2, r)), mat);
    m.position.set(x, y, z);
    m.castShadow = true;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  }

  /** Distance boards (post + signs) by their world position. */
  private readonly markers: { x: number; y: number; z: number; group: Group }[] = [];

  /** Hides distance boards within `r` m of a lens (a board filling the frame is never the shot). */
  hideNear(p: { x: number; y: number; z: number }, r: number): void {
    for (const m of this.markers) {
      const d = Math.hypot(m.x - p.x, m.y - p.y, m.z - p.z);
      m.group.visible = d > r;
    }
  }

  /** Hides the furniture between the photo-finish lens and the line: infield post, photocell, gantry beam and camera mast. */
  hideFinish(hidden: boolean): void {
    this.nearLens.visible = !hidden;
    this.beam.visible = !hidden;
  }

  /** Hides only the gantry beam over the line (a lens looking down through it). */
  hideBeam(hidden: boolean): void {
    this.beam.visible = !hidden;
  }

  /** z of the track surface at world (x, y) on the home straight */
  private surfaceZ(y: number): number {
    const u = this.oval.p.yIn - y;
    return this.oval.profile(0, u).z;
  }

  build(lanes: GateLane[], finishTimes: number[]): void {
    this.finishTimes = finishTimes;
    const c = this.course;
    const yIn = this.oval.p.yIn;
    const W = this.oval.p.width;
    const metal = this.keep(new MeshStandardNodeMaterial({ name: 'fix:metal', color: 0x2a2f38, roughness: 0.38, metalness: 0.75 }));
    const white = this.keep(new MeshStandardNodeMaterial({ name: 'fix:white', color: 0xe8ecf2, roughness: 0.35, metalness: 0.2 }));
    const black = this.keep(new MeshStandardNodeMaterial({ name: 'fix:black', color: 0x0c0d10, roughness: 0.5, metalness: 0.3 }));
    const rubber = this.keep(new MeshStandardNodeMaterial({ name: 'fix:rubber', color: 0x111111, roughness: 0.9 }));
    // gate housings: dark anodised aluminium with a fine brushed grain; clamp arms in chrome
    const shell = this.keep(new MeshStandardNodeMaterial({ name: 'fix:shell', color: 0x262b34, roughness: 0.34, metalness: 0.7 }));
    const grain = mx_noise_float(vec2(positionWorld.x.mul(3), positionWorld.z.mul(320))).mul(0.5).add(0.5);
    shell.roughnessNode = mix(float(0.26), float(0.44), grain);
    const chrome = this.keep(new MeshStandardNodeMaterial({ name: 'fix:chrome', color: 0xe4e8ee, roughness: 0.1, metalness: 1 }));

    // --- start gates ------------------------------------------------------------------
    const lampMat = this.keep(new MeshBasicNodeMaterial({ name: 'fix:gatelamp' }));
    lampMat.colorNode = mix(vec3(3.2, 0.15, 0.1), vec3(0.2, 3.4, 0.6), this.gateLamp);
    const ledGeo = this.keep(new PlaneGeometry(0.034, 0.42));
    const ledMat = this.keep(new MeshBasicNodeMaterial({ name: 'fix:gateled' }));
    {
      const cell = floor(uv().y.mul(5)); // 0 = bottom
      const inCell = fract(uv().y.mul(5));
      const lens = smoothstep(0.08, 0.2, inCell).mul(smoothstep(0.92, 0.8, inCell)).mul(smoothstep(0.0, 0.2, uv().x)).mul(smoothstep(1.0, 0.8, uv().x));
      const T = this.gateT;
      // lit cells while holding: the bottom ceil(-T) of five; all on (green) for 1.2 s after GO
      const lit = select(T.greaterThan(0), step(T, float(1.2)), step(cell, ceil(T.negate()).sub(1)));
      const on = select(T.greaterThan(0), vec3(0.2, 3.2, 0.7), vec3(3.4, 0.22, 0.12));
      ledMat.colorNode = mix(vec3(0.05, 0.03, 0.03), on, lit).mul(lens).add(vec3(0.012, 0.012, 0.014));
    }
    for (const lane of lanes) {
      const g = new Group();
      g.name = `gate:${lane.number}`;
      g.position.set(lane.x, lane.y, 0);
      const accent = this.keep(new MeshStandardNodeMaterial({ color: lane.color, roughness: 0.3, metalness: 0.3, emissive: lane.color, emissiveIntensity: 0.9 }));
      // chassis on casters behind the rear wheel
      this.rbox(0.44, 0.3, 0.055, shell, -0.84, 0, 0.05, g);
      this.rbox(0.4, 0.012, 0.02, accent, -0.84, 0.151, 0.055, g);
      this.rbox(0.4, 0.012, 0.02, accent, -0.84, -0.151, 0.055, g);
      for (const [cx, cy] of [[-1.02, 0.12], [-1.02, -0.12], [-0.66, 0.12], [-0.66, -0.12]]) {
        const w = new Mesh(this.keep(new CylinderGeometry(0.022, 0.022, 0.02, 14)), rubber);
        w.position.set(cx, cy, 0.022);
        g.add(w);
      }
      // column, head with signal lamp strip, arm reaching over the tyre
      this.rbox(0.07, 0.11, 0.56, shell, -0.97, 0, 0.36, g);
      this.rbox(0.072, 0.02, 0.4, black, -0.97, 0.056, 0.34, g);
      this.rbox(0.072, 0.02, 0.4, black, -0.97, -0.056, 0.34, g);
      this.rbox(0.2, 0.15, 0.09, black, -0.9, 0, 0.66, g);
      const strip = new Mesh(this.keep(new BoxGeometry(0.012, 0.11, 0.022)), lampMat);
      strip.position.set(-0.797, 0, 0.67);
      g.add(strip);
      // countdown LED column on the column's front face: five cells go out one per second
      // through the hold (red), all green on the signal
      const led = new Mesh(ledGeo, ledMat);
      led.position.set(-0.934, 0, 0.38);
      led.quaternion.set(0.5, 0.5, 0.5, 0.5); // plane +z -> +x, plane +y -> +z
      g.add(led);
      this.rbox(0.3, 0.05, 0.035, chrome, -0.68, 0, 0.6, g);
      // clamp jaws either side of the rear tyre (rear-top quadrant), swing open at T = 0
      for (const side of [-1, 1]) {
        const pivot = new Group();
        pivot.position.set(-0.56, side * 0.03, 0.585);
        this.rbox(0.03, 0.02, 0.09, chrome, 0, side * 0.012, -0.045, pivot);
        this.rbox(0.05, 0.014, 0.06, rubber, 0.01, -side * 0.005, -0.09, pivot);
        g.add(pivot);
        this.pads.push({ pivot, side });
      }
      this.group.add(g);
      // painted lane number behind the gate
      const numTex = this.keep(laneNumberTexture(lane.number));
      const numMat = this.keep(new MeshBasicNodeMaterial({ name: 'fix:lanenum', transparent: true, depthWrite: false }));
      numMat.colorNode = vec3(0.85, 0.86, 0.88).mul(0.55);
      numMat.opacityNode = texture(numTex, uv()).a.mul(0.9);
      const num = new Mesh(this.keep(new PlaneGeometry(0.9, 0.9)), numMat);
      num.position.set(lane.x - 2.2, lane.y, 0.004);
      num.rotation.z = -Math.PI / 2; // reads from the rider's seat (+x up the page)
      num.renderOrder = 2;
      this.group.add(num);
    }

    // --- start clock + signal posts ----------------------------------------------------
    const clockG = new Group();
    clockG.name = 'start-clock';
    clockG.position.set(c.startX - 1.3, yIn + 1.55, 0);
    clockG.rotation.z = Math.atan2(-0.83, 0.55); // face (+x of the group) toward +x/-y
    this.box(0.08, 0.08, 2.0, metal, 0, 0, 1.0, clockG);
    this.box(0.5, 0.5, 0.05, metal, 0, 0, 0.025, clockG);
    this.box(0.16, 1.0, 1.0, black, 0, 0, 2.2, clockG);
    const faceMat = this.keep(new MeshBasicNodeMaterial({ name: 'fix:clockface' }));
    faceMat.colorNode = texture(this.clock.texture, uv()).rgb.mul(2.2);
    const face = new Mesh(this.keep(new PlaneGeometry(0.9, 0.9)), faceMat);
    face.position.set(0.081, 0, 2.2);
    face.quaternion.set(0.5, 0.5, 0.5, 0.5); // plane +z -> +x, plane +y -> +z
    clockG.add(face);
    this.group.add(clockG);
    clockG.updateMatrixWorld(true);
    const fp = face.getWorldPosition(face.position.clone());
    this.clockPos.x = fp.x;
    this.clockPos.y = fp.y;
    this.clockPos.z = fp.z;
    // start line posts (course start_post_*) at the inner and outer edges
    const startPost = c.posts.find((p) => p.name.startsWith('start_post'));
    const sr = startPost ? startPost.size[0] : 0.04;
    const sh = startPost ? startPost.size[1] : 0.55;
    const edgeOff = startPost ? Math.abs(startPost.y) - c.laneHalfWidth : 0.25;
    for (const y of [yIn + edgeOff, yIn - W - edgeOff]) {
      const z0 = this.surfaceZ(y);
      const post = new Mesh(this.keep(new CylinderGeometry(sr, sr, 2 * sh, 16)), white);
      post.rotation.x = Math.PI / 2;
      post.position.set(c.startX, y, z0 + sh);
      post.castShadow = true;
      this.group.add(post);
      const lamp = new Mesh(this.keep(new SphereGeometry(sr * 1.6, 14, 10)), lampMat);
      lamp.position.set(c.startX, y, z0 + 2 * sh + sr);
      this.group.add(lamp);
    }

    // --- distance posts (course marker_post_*) ----------------------------------------
    const markers = c.posts.filter((p) => p.name.startsWith('marker_post') && p.y > 0);
    const postMat = this.keep(new MeshStandardNodeMaterial({ name: 'fix:marker', color: 0xf2c230, roughness: 0.35, metalness: 0.1, emissive: 0xf2c230, emissiveIntensity: 0.25 }));
    for (const mk of markers) {
      const off = Math.abs(mk.y) - c.laneHalfWidth;
      const label = `${Math.round(mk.x - c.startX)} m`;
      const t = this.keep(distanceTexture(label));
      const signMat = this.keep(new MeshBasicNodeMaterial({ name: 'fix:sign' }));
      signMat.colorNode = texture(t, uv()).rgb.mul(1.4);
      for (const y of [yIn + off, yIn - W - off]) {
        const z0 = this.surfaceZ(y);
        const mg = new Group();
        mg.name = `marker:${label}`;
        this.group.add(mg);
        this.markers.push({ x: mk.x, y, z: z0 + 0.6, group: mg });
        this.box(2 * mk.size[0], 2 * mk.size[1], 2 * mk.size[2], postMat, mk.x, y, z0 + mk.size[2], mg);
        // printed on both faces, each reading the right way round (the track side and the
        // infield/stand side): normal -y on the infield side, +y on the outer side
        const signGeo = this.keep(new PlaneGeometry(0.44, 0.22));
        for (const face of [1, -1]) {
          const sign = new Mesh(signGeo, signMat);
          sign.position.set(mk.x, y, z0 + 2 * mk.size[2] + 0.16);
          const sx = (y > 0 ? 1 : -1) * face;
          sign.quaternion.setFromRotationMatrix(new Matrix4().makeBasis(new Vector3(sx, 0, 0), new Vector3(0, 0, 1), new Vector3(0, -sx, 0)));
          mg.add(sign);
        }
      }
    }

    // --- finish gantry: full-width beam over all lanes ---------------------------------
    const fin = this.finish;
    fin.name = 'finish';
    this.group.add(fin);
    const gan = c.gantry;
    const fpost = c.posts.find((p) => p.name.startsWith('finish_post'));
    const fx = c.finishX;
    const postHalf = fpost ? fpost.size[0] : 0.09;
    const postHalfZ = fpost ? fpost.size[2] : 1.45;
    const postOff = fpost ? Math.abs(fpost.y) - c.laneHalfWidth : 0.35;
    const yL = yIn + postOff;
    const yR = yIn - W - postOff;
    // gantry and posts: brushed aluminium, a fine grain running along each member
    const alu = this.keep(new MeshStandardNodeMaterial({ name: 'fix:gantry-alu', color: 0x59606b, roughness: 0.3, metalness: 0.88 }));
    const brush = mx_noise_float(vec2(positionWorld.y.mul(1.5).add(positionWorld.x.mul(1.5)), positionWorld.z.mul(260))).mul(0.5).add(0.5);
    alu.roughnessNode = mix(float(0.2), float(0.42), brush);
    this.nearLens.name = 'finish:near-lens';
    fin.add(this.nearLens);
    this.beam.name = 'finish:beam';
    fin.add(this.beam);
    for (const y of [yL, yR]) {
      const z0 = this.surfaceZ(y);
      const parent = y === yL ? this.nearLens : fin;
      this.rbox(2 * postHalf, 2 * postHalf, 2 * postHalfZ, alu, fx, y, z0 + postHalfZ, parent);
      // photocell heads at beam height
      this.box(0.12, 0.1, 0.16, metal, fx, y + (y > 0 ? -postHalf - 0.05 : postHalf + 0.05), z0 + 0.25, parent);
    }
    if (gan) this.buildGantry(gan, fx, yL, yR, postHalf, alu, black);
    // timing beam: thin red laser between the photocells
    const beamMat = this.keep(glowMaterial('fix:laser'));
    // dim at rest (a rider parked in the beam must not glow), flashing on each crossing
    beamMat.colorNode = vec3(1.0, 0.08, 0.05).mul(float(0.6).add(this.beamFlash.mul(30)));
    const beamCore = new Mesh(this.keep(new CylinderGeometry(0.0035, 0.0035, yL - yR, 6)), beamMat);
    beamCore.position.set(fx, (yL + yR) / 2, 0.25);
    fin.add(beamCore);
    const glowMat = this.keep(glowMaterial('fix:laserglow', true));
    const gv = uv().y.sub(0.5).abs().mul(2);
    glowMat.colorNode = vec3(1.0, 0.12, 0.06).mul(smoothstep(1, 0, gv).pow(2.5)).mul(float(0.06).add(this.beamFlash.mul(3)));
    for (const vertical of [false, true]) {
      // both glow cards run along the beam (world y): one flat, one upright
      const glow = new Mesh(this.keep(new PlaneGeometry(yL - yR, 0.08)), glowMat);
      if (vertical) glow.quaternion.set(0.5, 0.5, 0.5, 0.5); // x -> y, y -> z
      else glow.rotation.set(0, 0, Math.PI / 2);
      glow.position.copy(beamCore.position);
      fin.add(glow);
    }
    // photo-finish camera on a mast on the infield side, looking along the line
    const pf = new Group();
    pf.name = 'photo-finish';
    const mount = photoFinishMount(c, this.oval);
    const mats = [metal, black, metal];
    mount.boxes.forEach((b, i) => {
      const m = this.box(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2], mats[i], (b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, (b.min[2] + b.max[2]) / 2, pf);
      m.castShadow = false;
    });
    this.box(0.5, 0.5, 0.04, metal, fx, mount.boxes[0].min[1] + 0.035, 0.02, pf);
    this.nearLens.add(pf);
  }

  /**
   * Finish gantry over every lane: a box truss of brushed aluminium tubes (four chords, lacing
   * on the top and bottom faces) carrying a backlit sponsor panel on both faces, the course's
   * checker band above it, and the amber race clock over the middle lanes.
   */
  private buildGantry(gan: NonNullable<Course['gantry']>, fx: number, yL: number, yR: number, postHalf: number, alu: MeshStandardNodeMaterial, core: Material): void {
    const c = this.course;
    const parent = this.beam;
    const yA = yR - postHalf;
    const yB = yL + postHalf;
    const span = yB - yA;
    const yc = (yA + yB) / 2;
    const hx = Math.max(0.12, gan.halfX);
    const z0 = gan.z - gan.halfZ;
    const z1 = gan.z + gan.halfZ;
    const r = 0.034;
    const st = new Struts();
    for (const x of [fx - hx + r, fx + hx - r]) for (const z of [z0 + r, z1 - r]) st.add(new Vector3(x, yA, z), new Vector3(x, yB, z), 2 * r, 2 * r);
    const n = Math.max(2, Math.round(span / 0.42));
    for (let i = 0; i < n; i++) {
      const ya = yA + (span * i) / n;
      const yb = yA + (span * (i + 1)) / n;
      const xa = i % 2 ? fx - hx + r : fx + hx - r;
      const xb = i % 2 ? fx + hx - r : fx - hx + r;
      for (const z of [z0 + r, z1 - r]) st.add(new Vector3(xa, ya, z), new Vector3(xb, yb, z), 0.018, 0.018);
    }
    for (const y of [yA + 0.02, yB - 0.02]) for (const x of [fx - hx + r, fx + hx - r]) st.add(new Vector3(x, y, z0 + r), new Vector3(x, y, z1 - r), 0.03, 0.03);
    const truss = st.build(alu, true);
    truss.name = 'gantry:truss';
    this.keep(truss.geometry);
    parent.add(truss);
    // panel core between the chords, the two printed faces, checker band and clock
    const pz0 = z0 + 2 * r + 0.006;
    const pz1 = z1 - 2 * r - 0.006;
    const chk = 0.06;
    const panH = pz1 - pz0 - chk - 0.008;
    const coreBox = this.box(2 * hx - 0.03, span - 0.06, pz1 - pz0, core, fx, yc, (pz0 + pz1) / 2, parent);
    coreBox.name = 'gantry:core';
    const panelTex = this.keep(gantryPanelTexture());
    const reps = Math.max(1, Math.round(span / (16 * panH)));
    const panelMat = this.keep(new MeshBasicNodeMaterial({ name: 'fix:gantry-panel' }));
    panelMat.colorNode = texture(panelTex, vec2(uv().x.mul(reps), uv().y)).rgb.mul(1.35);
    const n2 = c.checker ? Math.round(span / c.checker.pitch) : Math.round(span / 0.3);
    const chkTex = this.keep(checkerTexture(n2));
    const chkMat = this.keep(new MeshBasicNodeMaterial({ name: 'fix:gantry-checker' }));
    chkMat.colorNode = texture(chkTex, uv()).rgb.mul(0.9);
    const timeMat = this.keep(new MeshBasicNodeMaterial({ name: 'fix:gantry-clock' }));
    timeMat.colorNode = texture(this.timing.texture, uv()).rgb.mul(2.4);
    const panelGeo = this.keep(new PlaneGeometry(span - 0.08, panH));
    const chkGeo = this.keep(new PlaneGeometry(span - 0.08, chk));
    const timeGeo = this.keep(new PlaneGeometry(1.7, 0.2125));
    for (const side of [-1, 1]) {
      // side -1 faces the approaching riders (-x): u runs toward -y so the text reads
      const basis = new Matrix4().makeBasis(new Vector3(0, side, 0), new Vector3(0, 0, 1), new Vector3(side, 0, 0));
      const x = fx + side * (hx - 0.014);
      const add = (geo: BufferGeometry, mat: Material, y: number, z: number, dx = 0) => {
        const m = new Mesh(geo, mat);
        m.quaternion.setFromRotationMatrix(basis);
        m.position.set(x + side * dx, y, z);
        m.raycast = () => {};
        parent.add(m);
        return m;
      };
      add(panelGeo, panelMat, yc, pz0 + panH / 2);
      add(chkGeo, chkMat, yc, pz1 - chk / 2);
      add(timeGeo, timeMat, yc, pz0 + panH / 2, 0.004);
    }
  }

  update(T: number): void {
    this.clock.draw(T);
    this.timing.draw(T, this.finishTimes.length ? Math.min(...this.finishTimes) : null);
    this.gateT.value = T;
    this.gateLamp.value = T > 0 ? 1 : 0; // red on hold through the signal instant
    // gate pads swing open over 0.12 s after the signal
    const open = Math.min(1, Math.max(0, T / 0.12));
    for (const p of this.pads) p.pivot.rotation.z = p.side * open * 0.9;
    let flash = 0;
    for (const t of this.finishTimes) if (T >= t) flash = Math.max(flash, Math.exp(-(T - t) * 5));
    this.beamFlash.value = flash;
  }

  dispose(): void {
    this.group.removeFromParent();
    for (const d of this.disposables) d.dispose();
    this.disposables.length = 0;
    this.clock.dispose();
    this.timing.dispose();
  }
}

export type { Texture };
