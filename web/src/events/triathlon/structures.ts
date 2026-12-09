// Timing structures and transition furniture: the T1 and T2 arches and the finish gantry
// (recorded posts per lane, one truss beam with LED fascias and a live clock spanning every
// lane), beacons, finish tape and timing laser per lane, and the bike stands the recordings
// park each bike in (T1 before the swim, T2 after the bike).
import {
  CanvasTexture,
  Color,
  CylinderGeometry,
  DoubleSide,
  Group,
  type Material,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  SphereGeometry,
  Vector3,
} from 'three/webgpu';
import { cameraPosition, fract, positionLocal, positionWorld, sin, smoothstep, texture, time, uv, vec2, vec3 } from 'three/tsl';
import type { GlowSource } from '../../stage/kit/atmosphere';
import { additiveMaterial, emissiveMaterial, screenMaterial, steelMaterial } from '../../stage/kit/materials';
import { Batch, boxGeo } from './geo';
import type { Course } from './layout';
import { LedClock, checkerTexture, chevronTile, fasciaTexture, tapeTexture } from './textures';

export interface StructureOptions {
  course: Course;
  ys: number[];
}

export class Structures {
  readonly group = new Group();
  readonly glow: GlowSource[] = [];
  readonly clocks: LedClock[] = [];
  /** finish tape per lane: two halves pivoting on the posts */
  readonly tapes: Group[][] = [];
  private readonly materials: Material[] = [];
  private readonly textures: CanvasTexture[] = [];
  private readonly beacons: MeshBasicNodeMaterial[] = [];

  constructor(private readonly o: StructureOptions) {
    this.group.name = 'tri:structures';
  }

  build(): void {
    const { course: c, ys } = this.o;
    const keep = <M extends Material>(m: M): M => (this.materials.push(m), m);
    const yLo = Math.min(...ys);
    const yHi = Math.max(...ys);
    const steel = keep(steelMaterial({ color: '#d6dae0', roughness: 0.3, metalness: 0.8 }));
    const dark = keep(steelMaterial({ color: '#16191f', roughness: 0.45, metalness: 0.6 }));
    const b = new Batch();
    // fascia band along a beam at true aspect: the label panel in the middle (its canvas
    // aspect), chevron bands tiled out to both ends
    const band = (x: number, yc: number, z: number, len: number, h: number, s: number, label: CanvasTexture, aspect: number, accent: string, intensity: number) => {
      const lw = Math.min(len, h * aspect);
      const side = (len - lw) / 2;
      const lm = keep(screenMaterial(label, { intensity }));
      const parts: [number, number, ReturnType<typeof screenMaterial>][] = [[yc, lw, lm]];
      if (side > 0.05) {
        const ct = chevronTile(accent);
        this.textures.push(ct);
        const cm = keep(screenMaterial(ct, { intensity: intensity * 0.8, repeatX: side / (h * 4), scanlines: false }));
        parts.push([yc - (lw + side) / 2, side, cm], [yc + (lw + side) / 2, side, cm]);
      }
      for (const [y, w, m] of parts) {
        const p = new Mesh(new PlaneGeometry(w, h), m);
        p.geometry.rotateX(Math.PI / 2).rotateZ(s < 0 ? -Math.PI / 2 : Math.PI / 2);
        p.position.set(x + s * 0.2, y, z);
        p.name = 'tri:fascia';
        this.group.add(p);
      }
    };

    // --- arches: recorded posts per lane, one beam over every lane -----------------------------
    const arch = (x: number, postY: number, top: number, color: string, label: string, line: string, accent: string) => {
      const postCol = keep(new MeshStandardNodeMaterial({ color: new Color(color), roughness: 0.35, metalness: 0.2 }));
      for (const ly of ys) for (const s of [-1, 1]) b.add(`post${label}`, postCol, boxGeo(x - 0.08, x + 0.08, ly + s * postY - 0.08, ly + s * postY + 0.08, 0, top - 0.4));
      const y0 = yLo - postY - 0.25;
      const y1 = yHi + postY + 0.25;
      // truss beam: chords + diagonals
      const zb = top - 0.4;
      const zt = top;
      for (const zz of [zb, zt]) for (const dx of [-0.14, 0.14]) b.add('steel', steel, boxGeo(x + dx - 0.025, x + dx + 0.025, y0, y1, zz - 0.025, zz + 0.025));
      for (let y = y0; y < y1 - 0.01; y += 0.5) {
        for (const dx of [-0.14, 0.14]) {
          const g = boxGeo(-0.012, 0.012, -0.012, 0.012, -0.24, 0.24);
          g.rotateX((y / 0.5) % 2 < 1 ? 0.8 : -0.8);
          g.translate(x + dx, y + 0.25, (zb + zt) / 2);
          b.add('steel', steel, g, false);
        }
      }
      // fascia LED panels on both faces
      const tex = fasciaTexture(label, line, accent, 1536, 192);
      this.textures.push(tex);
      for (const s of [-1, 1]) band(x, (y0 + y1) / 2, (zb + zt) / 2, y1 - y0 - 0.4, 0.36, s, tex, 1536 / 192, accent, 1.15);
      // live clock on top of the beam
      const clock = new LedClock(label, accent);
      this.clocks.push(clock);
      this.textures.push(clock.texture);
      const cm = keep(screenMaterial(clock.texture, { intensity: 1.4 }));
      // T2's clock faces the incoming bikes only: the run side looks at the finish clock
      for (const s of label === 'T2' ? [-1] : [-1, 1]) {
        const p = new Mesh(new PlaneGeometry(2.4, 0.6), cm);
        p.geometry.rotateX(Math.PI / 2).rotateZ(s < 0 ? -Math.PI / 2 : Math.PI / 2);
        p.position.set(x + s * 0.13, (yLo + yHi) / 2, zt + 0.4);
        p.name = 'tri:clock';
        this.group.add(p);
      }
      b.add('dark', dark, boxGeo(x - 0.12, x + 0.12, (yLo + yHi) / 2 - 1.25, (yLo + yHi) / 2 + 1.25, zt + 0.06, zt + 0.74));
      this.glow.push({ pos: new Vector3(x, (yLo + yHi) / 2, zb), color: new Color(accent), intensity: 0.45, radius: 1.8 });
    };
    arch(c.t1.archX, c.t1.archPostY, c.t1.archTop, '#1b71c9', 'T1', 'SWIM  →  BIKE', '#40c4e8');
    arch(c.t2.archX, c.t2.archPostY, c.t2.archTop, '#d9661c', 'T2', 'BIKE  →  RUN', '#ffa23a');

    // --- finish gantry ------------------------------------------------------------------------
    const F = c.finish;
    const fx = F.x;
    const postMat = keep(steelMaterial({ color: '#1d2027', roughness: 0.35, metalness: 0.7 }));
    for (const ly of ys) {
      for (const s of [-1, 1]) {
        const y = ly + s * F.postY;
        b.add('fpost', postMat, boxGeo(fx - 0.1, fx + 0.1, y - 0.1, y + 0.1, 0, F.beamZ - 0.24));
      }
    }
    const gy0 = yLo - F.postY - 0.45;
    const gy1 = yHi + F.postY + 0.45;
    // main beam with checker faces
    b.add('fbeam', postMat, boxGeo(fx - 0.16, fx + 0.16, gy0, gy1, F.beamZ - 0.26, F.beamZ + 0.26));
    const chk = checkerTexture(3);
    this.textures.push(chk);
    const chkMat = keep(new MeshStandardNodeMaterial({ roughness: 0.4 }));
    chkMat.colorNode = texture(chk, uv().mul(vec2((gy1 - gy0) / 0.32, 1))).rgb;
    for (const s of [-1, 1]) {
      const p = new Mesh(new PlaneGeometry(gy1 - gy0, 0.48), chkMat);
      p.geometry.rotateX(Math.PI / 2).rotateZ(s < 0 ? -Math.PI / 2 : Math.PI / 2);
      p.position.set(fx + s * 0.165, (gy0 + gy1) / 2, F.beamZ);
      p.name = 'tri:checker';
      this.group.add(p);
    }
    // upper truss with FINISH fascia and the big clock
    const zu0 = F.beamZ + 0.3;
    const zu1 = zu0 + 0.9;
    for (const zz of [zu0, zu1]) for (const dx of [-0.2, 0.2]) b.add('steel', steel, boxGeo(fx + dx - 0.03, fx + dx + 0.03, gy0, gy1, zz - 0.03, zz + 0.03));
    for (let y = gy0; y < gy1; y += 0.6) for (const dx of [-0.2, 0.2]) b.add('steel', steel, boxGeo(fx + dx - 0.015, fx + dx + 0.015, y - 0.015, y + 0.015, zu0, zu1), false);
    const finTex = fasciaTexture('FINISH', 'OLYMPICBENCH  ·  TRIATHLON NIGHT FINAL', '#ffcf3a');
    this.textures.push(finTex);
    for (const s of [-1, 1]) band(fx + s * 0.04, (gy0 + gy1) / 2, (zu0 + zu1) / 2, gy1 - gy0 - 1, 0.8, s, finTex, 2048 / 256, '#ffcf3a', 1.2);
    const big = new LedClock('FINISH', '#ffcf3a', 1024, 256);
    this.clocks.push(big);
    this.textures.push(big.texture);
    const bigMat = keep(screenMaterial(big.texture, { intensity: 1.6 }));
    for (const s of [-1, 1]) {
      const p = new Mesh(new PlaneGeometry(3.6, 0.9), bigMat);
      p.geometry.rotateX(Math.PI / 2).rotateZ(s < 0 ? -Math.PI / 2 : Math.PI / 2);
      p.position.set(fx + s * 0.16, (gy0 + gy1) / 2, zu1 + 0.6);
      p.name = 'tri:clock';
      this.group.add(p);
    }
    b.add('dark', dark, boxGeo(fx - 0.14, fx + 0.14, (gy0 + gy1) / 2 - 1.9, (gy0 + gy1) / 2 + 1.9, zu1 + 0.1, zu1 + 1.1));
    // end towers
    for (const y of [gy0 - 0.35, gy1 + 0.35]) {
      for (const dx of [-0.35, 0.35]) for (const dy of [-0.35, 0.35]) b.add('steel', steel, boxGeo(fx + dx - 0.04, fx + dx + 0.04, y + dy - 0.04, y + dy + 0.04, 0, zu1 + 0.2));
      for (let z = 0.4; z < zu1; z += 0.7) b.add('steel', steel, boxGeo(fx - 0.38, fx + 0.38, y - 0.38, y + 0.38, z - 0.015, z + 0.015), false);
    }
    // beacons on each recorded post (pulsing red), tape and laser per lane
    const beaconMat = keep(new MeshBasicNodeMaterial());
    beaconMat.colorNode = vec3(1.0, 0.12, 0.08).mul(sin(time.mul(5.0)).mul(0.5).add(0.5).mul(14).add(4));
    this.beacons.push(beaconMat);
    // finish tape: printed ribbon from post to post, sagging, in two halves that swing away
    // when the lane's athlete breaks it
    const tapeTex = tapeTexture();
    this.textures.push(tapeTex);
    const tape = keep(new MeshStandardNodeMaterial({ roughness: 0.5, metalness: 0, side: DoubleSide }));
    const tapeUV = uv().mul(vec2(F.postY / 0.9, 1));
    tape.colorNode = texture(tapeTex, tapeUV).rgb;
    tape.emissiveNode = texture(tapeTex, tapeUV).rgb.mul(0.16);
    // timing laser: three thin beams across the recorded laser plane, seen only from the side
    // (a head-on camera looks straight through the plane, as through a real light curtain)
    const laser = keep(additiveMaterial());
    {
      const v = positionLocal.z.div(F.laserHalfZ).add(1).mul(1.5); // 0..3 over the plane
      const d = fract(v).sub(0.5).abs();
      const line = smoothstep(0.03, 0.0, d);
      const edge = smoothstep(0, 0.05, v).mul(smoothstep(3, 2.95, v));
      const view = positionWorld.sub(cameraPosition).normalize();
      const graze = smoothstep(0.45, 0.92, view.x.abs().oneMinus());
      const flick = sin(time.mul(40).add(positionLocal.y.mul(9))).mul(0.08).add(0.92);
      laser.colorNode = vec3(1.0, 0.1, 0.06).mul(line.mul(0.55).add(0.004)).mul(edge).mul(graze).mul(flick);
    }
    const lensMat = keep(emissiveMaterial('#ff2a18', 9));
    const sag = 0.07;
    const halfLen = F.postY - 0.1;
    for (const ly of ys) {
      for (const s of [-1, 1]) {
        const m = new Mesh(new SphereGeometry(0.08, 16, 10), beaconMat);
        m.position.set(fx, ly + s * F.postY, F.beaconZ);
        m.name = 'tri:beacon';
        this.group.add(m);
      }
      const halves: Group[] = [];
      for (const s of [-1, 1] as const) {
        // half from the post (pivot) to the lane centre: along -s*y, sagging to the centre
        const geo = new PlaneGeometry(halfLen, 0.05, 18, 1).rotateX(Math.PI / 2).rotateZ(Math.PI / 2);
        const pos = geo.getAttribute('position');
        for (let i = 0; i < pos.count; i++) {
          const y = pos.getY(i) + halfLen / 2; // 0..halfLen
          const dist = s > 0 ? halfLen - y : y; // distance from the pivot
          const u = 1 - dist / halfLen;
          pos.setY(i, -s * dist);
          pos.setZ(i, pos.getZ(i) - sag * (1 - u * u));
        }
        geo.computeVertexNormals();
        const piv = new Group();
        piv.position.set(fx + 0.02, ly + s * (F.postY - 0.1), F.tapeZ + sag);
        const mesh = new Mesh(geo, tape);
        mesh.name = 'tri:tape';
        mesh.castShadow = false;
        piv.add(mesh);
        piv.userData.side = s;
        halves.push(piv);
        this.group.add(piv);
        // tape holder on the post
        b.add('dark', dark, boxGeo(fx - 0.03, fx + 0.07, ly + s * (F.postY - 0.1) - 0.02, ly + s * (F.postY - 0.1) + 0.02, F.tapeZ + sag - 0.05, F.tapeZ + sag + 0.05), false);
      }
      this.tapes.push(halves);
      const l = new Mesh(new PlaneGeometry(2 * c.corridorHalf, 2 * F.laserHalfZ).rotateX(Math.PI / 2).rotateZ(Math.PI / 2), laser);
      l.position.set(fx, ly, F.laserZ);
      l.name = 'tri:laser';
      l.renderOrder = 12;
      this.group.add(l);
      // laser emitters on the posts, with red lenses
      for (const s of [-1, 1]) {
        const ey = ly + s * (F.postY - 0.13);
        b.add('dark', dark, boxGeo(fx - 0.05, fx + 0.05, ey - 0.03, ey + 0.03, F.laserZ - F.laserHalfZ, F.laserZ + F.laserHalfZ), false);
        for (let k = 0; k < 3; k++) {
          const z = F.laserZ + ((k + 0.5) / 1.5 - 1) * F.laserHalfZ;
          b.add('lens', lensMat, boxGeo(fx - 0.012, fx + 0.012, ey - s * 0.032, ey - s * 0.03, z - 0.012, z + 0.012), false);
        }
      }
    }
    this.glow.push({ pos: new Vector3(fx, (yLo + yHi) / 2, zu1 + 0.6), color: new Color('#ffd27a'), intensity: 0.4, radius: 1.5 });
    this.glow.push({ pos: new Vector3(fx, yLo - F.postY, F.beaconZ), color: new Color('#ff3020'), intensity: 0.5, radius: 0.8 });

    // --- bike stands (where the recordings park the bikes) ------------------------------------
    const stand = keep(steelMaterial({ color: '#9aa1ab', roughness: 0.35, metalness: 0.85 }));
    const rackBar = keep(steelMaterial({ color: '#c3c8cf', roughness: 0.25, metalness: 0.9 }));
    const rearX = -0.36; // rear axle, bike frame frame
    for (const ly of ys) {
      // T1: a wheel stand at the rear axle of the parked bike
      const sx = c.t1.rackX + rearX;
      const sy = ly + c.t1.rackY;
      b.add('stand', stand, boxGeo(sx - 0.32, sx + 0.32, sy - 0.16, sy + 0.16, 0, 0.012));
      for (const s of [-1, 1]) {
        const g = new CylinderGeometry(0.012, 0.012, 0.34, 8).rotateX(Math.PI / 2).translate(sx, sy + s * 0.045, 0.17);
        b.add('stand', stand, g);
        b.add('stand', stand, new CylinderGeometry(0.012, 0.012, 0.3, 8).rotateZ(Math.PI / 2).translate(sx - 0.0, sy + s * 0.045, 0.34));
      }
      // T2: classic rack bar beside the parked bike, with A-frame legs
      const rx = c.t2.rackX;
      const ry = ly + c.t2.rackY + 0.3;
      b.add('rack', rackBar, new CylinderGeometry(0.022, 0.022, 1.9, 10).rotateZ(Math.PI / 2).translate(rx - 0.15, ry, 0.78));
      for (const ex of [rx - 1.05, rx + 0.75]) {
        for (const s of [-1, 1]) {
          const g = new CylinderGeometry(0.018, 0.018, 0.86, 8).rotateX(Math.PI / 2 + s * 0.28).translate(ex, ry + s * 0.12, 0.4);
          b.add('rack', rackBar, g);
        }
      }
      b.add('stand', stand, boxGeo(c.t2.rackX + rearX - 0.3, c.t2.rackX + rearX + 0.3, ly + c.t2.rackY - 0.14, ly + c.t2.rackY + 0.14, 0, 0.012));
    }
    this.group.add(...b.build('tri:struct'));
  }

  /** Arch clocks run with the race; the finish clock stops at `finishClock`. */
  update(T: number, finishClock = T): void {
    this.clocks.forEach((c, i) => c.draw(i === this.clocks.length - 1 ? Math.min(T, finishClock) : T));
  }

  /** `since`: seconds since the lane's athlete broke the tape (null = intact). */
  setTape(lane: number, since: number | null): void {
    const halves = this.tapes[lane];
    if (!halves) return;
    const a = since === null ? 0 : Math.min(1, Math.max(0, since) / 0.75);
    const e = 1 - (1 - a) ** 3;
    for (const h of halves) {
      const s = h.userData.side as number;
      h.rotation.z = s * e * 1.2;
      h.rotation.x = s * e * 0.95;
    }
  }

  dispose(): void {
    this.group.traverse((o) => {
      const m = o as Mesh;
      if (m.isMesh) m.geometry?.dispose();
    });
    for (const m of this.materials) m.dispose();
    for (const t of this.textures) t.dispose();
    this.group.removeFromParent();
  }
}
