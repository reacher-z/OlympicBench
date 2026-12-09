// Team-colour mark flag planted at an entrant's result (long jump landing mark, high jump /
// pole vault clearance). Rises out of the ground when the mark is set; the cloth waves in
// the vertex stage. Text: result value + entrant name on the team colour.
import { CylinderGeometry, DoubleSide, Group, Mesh, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial, PlaneGeometry, type Texture } from 'three/webgpu';
import { float, positionLocal, sin, texture, uniform, uv, vec3 } from 'three/tsl';
import type { TeamStyle } from '../../core/types';
import { canvasTexture, fitText, font, loadLogo, luminance, rgba } from './labels';

export interface FlagOptions {
  team: TeamStyle;
  /** big text, e.g. "2.00" */
  value: string;
  /** small text, e.g. entrant display name */
  name: string;
  /** red flag (foul) instead of the team flag */
  foul?: boolean;
  /** pole height (m) */
  height?: number;
  cloth?: [number, number];
}

function flagTexture(o: FlagOptions, logo: HTMLImageElement | null): Texture {
  const W = 512;
  const H = 320;
  return canvasTexture(W, H, (ctx) => {
    const bg = o.foul ? '#d8261c' : o.team.primary;
    const grad = ctx.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, bg);
    grad.addColorStop(1, rgba(o.foul ? '#8a1008' : o.team.secondary, 1));
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = rgba('#ffffff', 0.9);
    ctx.fillRect(0, H - 18, W, 6);
    const dark = luminance(bg) > 0.55;
    ctx.fillStyle = dark ? '#0b0f14' : '#ffffff';
    ctx.textBaseline = 'alphabetic';
    let x = 26;
    if (logo) {
      const s = 96;
      ctx.drawImage(logo, x, 28, s, s);
      x += s + 18;
    }
    fitText(ctx, o.name.toUpperCase(), W - x - 20, 64, 800);
    ctx.fillText(o.name.toUpperCase(), x, 96);
    const size = fitText(ctx, o.value, W - 52, 170, 900);
    ctx.font = font(size, 900, true);
    ctx.fillText(o.value, 26, H - 44);
  });
}

export class MarkFlag {
  readonly group = new Group();
  readonly rise = uniform(0);
  private readonly clothMat: MeshPhysicalNodeMaterial;
  private readonly poleMat: MeshStandardNodeMaterial;
  private tex: Texture;
  private readonly height: number;
  readonly opts: FlagOptions;

  constructor(opts: FlagOptions) {
    this.opts = opts;
    this.height = opts.height ?? 0.62;
    const [cw, ch] = opts.cloth ?? [0.34, 0.21];
    this.group.name = 'mark-flag';
    this.poleMat = new MeshStandardNodeMaterial({ color: '#e9ecef', roughness: 0.3, metalness: 0.6 });
    const pole = new Mesh(new CylinderGeometry(0.006, 0.004, this.height, 10).rotateX(Math.PI / 2).translate(0, 0, this.height / 2), this.poleMat);
    pole.castShadow = true;
    const cap = new Mesh(new CylinderGeometry(0.011, 0.011, 0.016, 12).rotateX(Math.PI / 2).translate(0, 0, this.height + 0.008), this.poleMat);
    this.tex = flagTexture(opts, null);
    this.clothMat = new MeshPhysicalNodeMaterial({ side: DoubleSide, roughness: 0.55, sheen: 0.6, sheenRoughness: 0.4 });
    const u = uv();
    // flag cloth in the XZ plane (faces -y), hoisted at the pole, waving with distance
    const wave = sin(u.x.mul(7.5).sub(this.rise.mul(9))).mul(u.x).mul(0.028).add(sin(u.x.mul(13).add(u.y.mul(2)).sub(this.rise.mul(14))).mul(u.x).mul(0.008));
    this.clothMat.positionNode = positionLocal.add(vec3(0, wave, float(0)));
    const tc = texture(this.tex, u);
    this.clothMat.colorNode = tc.rgb;
    this.clothMat.emissiveNode = tc.rgb.mul(0.22);
    const cloth = new Mesh(new PlaneGeometry(cw, ch, 24, 8).rotateX(Math.PI / 2).translate(cw / 2 + 0.006, 0, this.height - ch / 2 - 0.02), this.clothMat);
    cloth.castShadow = true;
    cloth.name = 'flag-cloth';
    this.group.add(pole, cap, cloth);
    this.group.visible = false;
    void loadLogo(opts.team.logo).then((img) => {
      if (!img) return;
      const old = this.tex;
      this.tex = flagTexture(opts, img);
      (tc as unknown as { value: Texture }).value = this.tex;
      old.dispose();
    });
  }

  /** k in [0,1]: 0 hidden below ground, 1 fully planted; `wave` advances the cloth. */
  set(k: number, wave: number): void {
    this.group.visible = k > 0.001;
    const e = k >= 1 ? 1 : 1 - (1 - k) ** 3 * (1 + 2.2 * k);
    this.group.position.z = (e - 1) * this.height;
    this.rise.value = wave;
  }

  dispose(): void {
    this.group.traverse((o) => (o as Mesh).geometry?.dispose());
    this.clothMat.dispose();
    this.poleMat.dispose();
    this.tex.dispose();
    this.group.removeFromParent();
  }
}
