// Infield dressing: a team pen per entrant along the home straight (team-colour backboard
// with an LED top strip, bikes on rollers, a disc-wheel rack, chairs, toolbox and standing
// staff), the commissaires' timing table on the finish line with lit monitors, TV camera
// risers, and a warm-up row along the back straight. Static parts are merged per material.
import {
  BoxGeometry,
  type BufferGeometry,
  Color,
  CylinderGeometry,
  Float32BufferAttribute,
  Group,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  SRGBColorSpace,
  TorusGeometry,
  Vector3,
} from 'three/webgpu';
import { texture, uv } from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { QualityTier } from '../../core/types';
import { Crowd, type SeatSpot } from '../../stage/kit/crowd';
import { aeroTube } from '../../equipment/bike';
import type { Oval } from './layout';
import { teamBoardTexture } from './textures';

export interface InfieldTeam {
  name: string;
  primary: string;
}

export interface InfieldOptions {
  tier: QualityTier;
  teams: InfieldTeam[];
  startX: number;
  finishX: number;
  /** distance from the inner edge of the laned track to the infield floor (cote + apron) */
  inset: number;
}

type BatchKey = 'paint' | 'matte' | 'metal' | 'carbon' | 'glow';

const UP = new Vector3(0, 0, 1);

/** Bike (no rider) facing +x with both tyres on z = lift, built from body-frame tubes. */
function bikeParts(lift: number): { frame: BufferGeometry[]; tyres: BufferGeometry[]; carbon: BufferGeometry[]; metal: BufferGeometry[] } {
  const r = 0.335;
  const zr = lift + r;
  const rear = new Vector3(-0.5, 0, zr);
  const front = new Vector3(0.5, 0, zr);
  const bb = new Vector3(-0.06, 0, lift + 0.27);
  const seatTop = new Vector3(-0.2, 0, lift + 0.86);
  const headTop = new Vector3(0.38, 0, lift + 0.86);
  const headLow = new Vector3(0.42, 0, lift + 0.68);
  const v = (a: Vector3, b: Vector3, w: number, d: number) => aeroTube(a, b, w, d, 8);
  const frame = [
    v(bb, seatTop, 0.035, 0.07),
    v(seatTop, headTop, 0.032, 0.05),
    v(bb, headLow, 0.04, 0.08),
    v(headLow, headTop, 0.035, 0.06),
    v(bb, rear, 0.022, 0.04),
    v(seatTop, rear, 0.02, 0.035),
    v(headLow, front, 0.028, 0.06),
  ];
  const tyre = (c: Vector3) => new TorusGeometry(r, 0.014, 6, 32).rotateX(Math.PI / 2).translate(c.x, c.y, c.z);
  const tyres = [tyre(rear), tyre(front)];
  const carbon = [
    new CylinderGeometry(r - 0.012, r - 0.012, 0.022, 28).translate(rear.x, rear.y, rear.z),
    // front: deep-section rim and a three-spoke hub
    new TorusGeometry(r - 0.05, 0.04, 4, 32).rotateX(Math.PI / 2).scale(1, 0.35, 1).translate(front.x, front.y, front.z),
    ...[0, 1, 2].map((k) =>
      new BoxGeometry(r - 0.05, 0.012, 0.035)
        .translate((r - 0.05) / 2, 0, 0)
        .rotateY((k * 2 * Math.PI) / 3)
        .translate(front.x, front.y, front.z),
    ),
    new BoxGeometry(0.22, 0.08, 0.035).translate(seatTop.x - 0.02, 0, seatTop.z + 0.04), // saddle
    new BoxGeometry(0.06, 0.42, 0.03).translate(headTop.x + 0.06, 0, headTop.z + 0.02), // bars
  ];
  const metal = [
    new CylinderGeometry(0.1, 0.1, 0.02, 20).translate(bb.x, 0.06, bb.z), // chainring
    new CylinderGeometry(0.012, 0.012, 0.5, 6).translate(rear.x, 0, rear.z), // axle stub
  ];
  return { frame, tyres, carbon, metal };
}

export class Infield {
  readonly group = new Group();
  crowdCount = 0;
  private readonly disposables: { dispose(): void }[] = [];
  private readonly batch = new Map<BatchKey, BufferGeometry[]>();
  private crowd: Crowd | null = null;
  private readonly m4 = new Matrix4();
  private readonly q = new Quaternion();

  constructor(
    readonly oval: Oval,
    readonly opts: InfieldOptions,
  ) {
    this.group.name = 'velodrome:infield';
  }

  private keep<T extends { dispose(): void }>(x: T): T {
    this.disposables.push(x);
    return x;
  }

  /** Queues a geometry, coloured and placed (yaw about +z, then translate), for a merged batch. */
  private put(key: BatchKey, geo: BufferGeometry, color: Color, x: number, y: number, z: number, yaw = 0): void {
    const g = geo.index ? geo.toNonIndexed() : geo;
    if (g !== geo) geo.dispose();
    for (const name of Object.keys(g.attributes)) if (name !== 'position' && name !== 'normal') g.deleteAttribute(name);
    const n = g.getAttribute('position').count;
    const c = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) c.set([color.r, color.g, color.b], i * 3);
    g.setAttribute('color', new Float32BufferAttribute(c, 3));
    this.q.setFromAxisAngle(UP, yaw);
    this.m4.compose(new Vector3(x, y, z), this.q, new Vector3(1, 1, 1));
    g.applyMatrix4(this.m4);
    const list = this.batch.get(key) ?? [];
    list.push(g);
    this.batch.set(key, list);
  }

  private box(key: BatchKey, sx: number, sy: number, sz: number, color: Color, x: number, y: number, z: number, yaw = 0): void {
    this.put(key, new BoxGeometry(sx, sy, sz), color, x, y, z, yaw);
  }

  build(): void {
    const { oval, opts } = this;
    const yIn = oval.p.yIn;
    const near = yIn + opts.inset + 0.9; // first clear metre of infield floor on the home side
    const far = yIn + 2 * oval.p.radius - opts.inset - 0.9;
    const dark = new Color(0x15181d);
    const grey = new Color(0x3a3f47);
    const chrome = new Color(0xb9bec6);
    const tyreC = new Color(0x0c0d10);
    const white = new Color(0xe9edf2);
    const staff: SeatSpot[] = [];
    const teams = opts.teams.length ? opts.teams : [{ name: 'Team', primary: '#2a5bd7' }];

    const bike = (team: Color, x: number, y: number, yaw: number, rollers: boolean) => {
      const lift = rollers ? 0.11 : 0;
      const p = bikeParts(lift);
      for (const g of p.frame) this.put('paint', g, team, x, y, 0, yaw);
      for (const g of p.tyres) this.put('matte', g, tyreC, x, y, 0, yaw);
      for (const g of p.carbon) this.put('carbon', g, dark, x, y, 0, yaw);
      for (const g of p.metal) this.put('metal', g, chrome, x, y, 0, yaw);
      if (rollers) {
        // three-drum rollers on a low frame
        const c = Math.cos(yaw);
        const s = Math.sin(yaw);
        for (const dx of [-0.62, -0.38, 0.5]) {
          this.put('metal', new CylinderGeometry(0.05, 0.05, 0.56, 12), chrome, x + c * dx, y + s * dx, 0.06, yaw);
        }
        this.box('matte', 1.5, 0.06, 0.04, grey, x - s * 0.3, y + c * 0.3, 0.02, yaw);
        this.box('matte', 1.5, 0.06, 0.04, grey, x + s * 0.3, y - c * 0.3, 0.02, yaw);
      }
    };
    const chair = (color: Color, x: number, y: number, yaw: number) => {
      const c = Math.cos(yaw);
      const s = Math.sin(yaw);
      this.box('matte', 0.44, 0.44, 0.05, color, x, y, 0.46, yaw);
      this.box('matte', 0.05, 0.44, 0.42, color, x - c * 0.2, y - s * 0.2, 0.72, yaw);
      for (const [a, b] of [[-0.18, -0.18], [-0.18, 0.18], [0.18, -0.18], [0.18, 0.18]]) {
        this.put('metal', new CylinderGeometry(0.012, 0.012, 0.44, 5).rotateX(Math.PI / 2), grey, x + c * a - s * b, y + s * a + c * b, 0.22, 0);
      }
    };
    const facing = (yaw: number) => yaw; // crowd figures face +x at yaw 0

    // ---- team pens along the home straight, before the finish area ------------------------
    const x0 = oval.p.x0 + 1.5;
    const x1 = opts.finishX - 7;
    const n = teams.length;
    const w = Math.min(9, (x1 - x0) / n);
    const depth = 4.4;
    const yBack = near + depth;
    teams.forEach((t, i) => {
      const col = new Color().setStyle(t.primary, SRGBColorSpace);
      const cx = x0 + w * (i + 0.5);
      const pw = w - 0.7;
      // floor mat in a dark tint of the team colour, low partitions, backboard frame
      this.box('matte', pw, depth, 0.012, col.clone().multiplyScalar(0.16).add(new Color(0x0b0e13)), cx, near + depth / 2, 0.006);
      this.box('matte', pw + 0.1, 0.1, 1.32, dark, cx, yBack + 0.06, 0.66);
      for (const sx of [-1, 1]) this.box('matte', 0.05, depth - 0.6, 0.86, grey, cx + (sx * pw) / 2, near + depth / 2 + 0.3, 0.43);
      // LED strip along the top of the board
      this.box('glow', pw, 0.04, 0.05, col.clone().multiplyScalar(1.4), cx, yBack - 0.01, 1.33);
      // board face (team name) facing the track
      const tex = this.keep(teamBoardTexture(t.name, t.primary));
      const fm = this.keep(new MeshStandardNodeMaterial({ name: 'infield:board', roughness: 0.55, metalness: 0 }));
      fm.colorNode = texture(tex, uv()).rgb;
      fm.emissiveNode = texture(tex, uv()).rgb.mul(0.28);
      const face = new Mesh(this.keep(new PlaneGeometry(pw - 0.1, 1.06).rotateX(Math.PI / 2)), fm);
      face.position.set(cx, yBack - 0.0, 0.69);
      face.name = 'infield:team-board';
      this.group.add(face);
      // two bikes on rollers, a rack of disc wheels against the board, chairs and a toolbox
      bike(col, cx - pw * 0.24, near + 1.5, 0, true);
      bike(col, cx + pw * 0.2, near + 2.5, 0.12, true);
      for (let k = 0; k < 4; k++) {
        const wx = cx - pw * 0.36 + k * 0.42;
        this.put('carbon', new CylinderGeometry(0.33, 0.33, 0.03, 28), dark, wx, yBack - 0.32, 0.36);
        this.box('glow', 0.5, 0.004, 0.035, col.clone().multiplyScalar(0.9), wx, yBack - 0.35, 0.56);
      }
      this.box('metal', 1.8, 0.3, 0.04, grey, cx - pw * 0.36 + 0.63, yBack - 0.32, 0.02);
      for (let k = 0; k < 3; k++) chair(dark, cx + pw * 0.08 + k * 0.55, yBack - 1.1, -Math.PI / 2);
      this.box('paint', 0.62, 0.4, 0.46, col.clone().multiplyScalar(0.7), cx + pw * 0.38, near + 0.7, 0.23);
      this.box('metal', 0.5, 0.05, 0.03, chrome, cx + pw * 0.38, near + 0.7, 0.48);
      // staff: a coach at the front rail, mechanics at the bikes
      staff.push(
        { x: cx - pw * 0.05, y: near + 0.35, z: 0, yaw: facing(-Math.PI / 2 + (i % 2 ? 0.2 : -0.25)), section: i },
        { x: cx - pw * 0.24 + 0.2, y: near + 2.25, z: 0, yaw: facing(-Math.PI / 2 - 0.5), section: i },
        { x: cx + pw * 0.3, y: near + 3.3, z: 0, yaw: facing(-Math.PI / 2 + 0.4), section: i },
      );
    });

    // ---- commissaires' timing table on the finish line ------------------------------------
    const fx = opts.finishX;
    const ty = near + 1.4;
    this.box('matte', 0.6, 0.6, 0.32, dark, fx + 1.2, ty + 0.4, 0.16); // riser under the table
    this.box('matte', 7.2, 0.9, 0.05, dark, fx + 1.8, ty, 0.78);
    this.box('matte', 7.2, 0.04, 0.72, white.clone().multiplyScalar(0.8), fx + 1.8, ty - 0.45, 0.4); // skirt
    this.box('glow', 7.2, 0.02, 0.06, new Color(0.9, 0.75, 0.2).multiplyScalar(1.6), fx + 1.8, ty - 0.47, 0.72);
    for (let k = 0; k < 5; k++) {
      const mx = fx - 1.0 + k * 1.4;
      this.box('matte', 0.58, 0.05, 0.38, dark, mx, ty - 0.1, 1.05);
      this.box('metal', 0.06, 0.06, 0.22, grey, mx, ty - 0.05, 0.9);
      // screens face the officials (the infield side)
      this.box('glow', 0.54, 0.01, 0.34, k === 2 ? new Color(0.95, 0.55, 0.25) : new Color(0.35, 0.6, 1.0), mx, ty - 0.07, 1.05);
      chair(grey, mx, ty + 0.85, -Math.PI / 2);
      staff.push({ x: mx + 0.1, y: ty + 0.85, z: 0, yaw: -Math.PI / 2, section: n });
    }

    // ---- TV camera risers: past the finish and at the start ------------------------------
    const riser = (x: number, y: number, yaw: number) => {
      this.box('matte', 2.0, 2.0, 1.0, dark, x, y, 0.5);
      this.box('metal', 2.0, 0.04, 0.05, chrome, x, y - 1.0, 1.95);
      this.box('metal', 0.04, 2.0, 0.05, chrome, x - 1.0, y, 1.95);
      this.box('metal', 0.04, 2.0, 0.05, chrome, x + 1.0, y, 1.95);
      this.put('metal', new CylinderGeometry(0.03, 0.05, 0.6, 6), grey, x, y, 1.3);
      this.box('carbon', 0.5, 0.24, 0.3, dark, x, y, 1.75, yaw);
      this.put('carbon', new CylinderGeometry(0.08, 0.08, 0.36, 12).rotateZ(Math.PI / 2), dark, x + Math.cos(yaw) * 0.4, y + Math.sin(yaw) * 0.4, 1.78, yaw);
      this.box('glow', 0.04, 0.04, 0.04, new Color(3, 0.1, 0.1), x - Math.cos(yaw) * 0.2, y, 1.95); // tally
      staff.push({ x: x - Math.cos(yaw) * 0.55, y: y - Math.sin(yaw) * 0.55, z: 1.0, yaw, section: n + 1 });
    };
    riser(Math.min(oval.p.x1 - 2, fx + 9.5), near + 1.6, -Math.PI * 0.62);
    riser(opts.startX + 2, near + depth + 3, -Math.PI * 0.3);

    // ---- warm-up row along the back straight --------------------------------------------
    const wy = far - 1.6;
    const span = oval.straight - 8;
    const nb = Math.max(6, teams.length * 2);
    for (let k = 0; k < nb; k++) {
      const t = teams[k % teams.length];
      const col = new Color().setStyle(t.primary, SRGBColorSpace);
      const x = oval.p.x0 + 4 + ((k + 0.5) * span) / nb;
      bike(col, x, wy, Math.PI, true);
      chair(dark, x + 0.9, wy + 0.9, Math.PI / 2);
      if (k % 2 === 0) staff.push({ x: x - 0.3, y: wy - 0.7, z: 0, yaw: Math.PI / 2, section: n + 2 });
    }
    this.box('matte', span, 0.1, 1.0, dark, oval.p.x0 + 4 + span / 2, far + 0.5, 0.5);
    this.box('glow', span, 0.04, 0.05, new Color(0.35, 0.6, 1.0).multiplyScalar(1.2), oval.p.x0 + 4 + span / 2, far + 0.44, 1.01);

    this.flush();

    // staff: the shared crowd figures, every spot filled
    const palette = teams.map((t) => new Color().setStyle(t.primary, SRGBColorSpace));
    const crowd = new Crowd({ seats: staff, occupancy: 1, maxCount: staff.length, palette, flashes: 0, flagFraction: 0, seed: 41 });
    this.crowd = crowd;
    this.crowdCount = crowd.count;
    this.group.add(crowd.group);
    // nothing in the infield shades the stand-side camera paths: skip it in ray tests
    // (the merged batches span the whole infield and would be tested triangle by triangle)
    this.group.traverse((o) => {
      if ((o as Mesh).isMesh) (o as Mesh).raycast = () => {};
    });
  }

  private flush(): void {
    const mats: Record<BatchKey, () => MeshStandardNodeMaterial | MeshBasicNodeMaterial> = {
      paint: () => new MeshPhysicalNodeMaterial({ name: 'infield:paint', vertexColors: true, roughness: 0.38, metalness: 0.1, clearcoat: 1, clearcoatRoughness: 0.08 }),
      matte: () => new MeshStandardNodeMaterial({ name: 'infield:matte', vertexColors: true, roughness: 0.78, metalness: 0 }),
      metal: () => new MeshStandardNodeMaterial({ name: 'infield:metal', vertexColors: true, roughness: 0.32, metalness: 0.85 }),
      carbon: () => new MeshPhysicalNodeMaterial({ name: 'infield:carbon', vertexColors: true, roughness: 0.42, metalness: 0.15, clearcoat: 1, clearcoatRoughness: 0.12 }),
      glow: () => new MeshBasicNodeMaterial({ name: 'infield:glow', vertexColors: true }),
    };
    for (const [key, list] of this.batch) {
      const geo = mergeGeometries(list, false);
      list.forEach((g) => g.dispose());
      if (!geo) continue;
      const mat = this.keep(mats[key]());
      const mesh = new Mesh(this.keep(geo), mat);
      mesh.name = `infield:${key}`;
      mesh.castShadow = key !== 'glow';
      mesh.receiveShadow = key !== 'glow';
      this.group.add(mesh);
    }
    this.batch.clear();
  }

  dispose(): void {
    this.group.removeFromParent();
    this.crowd?.dispose();
    for (const d of this.disposables) d.dispose();
    this.disposables.length = 0;
  }
}
