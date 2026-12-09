// In-venue tag over a rider that did not finish ("DNF · CRASH"): a red broadcast pill drawn
// on a canvas, shown as a sprite above the fallen rider.
import { CanvasTexture, SRGBColorSpace, Sprite, SpriteNodeMaterial, type Vector3 } from 'three/webgpu';
import { texture, uniform, uv } from 'three/tsl';

/** "CRASH_FOUL" -> "DNF · CRASH" */
export function dnfLabel(code: string): string {
  const what = code
    .replace(/_?FOUL$/i, '')
    .replace(/_/g, ' ')
    .trim()
    .toUpperCase();
  return what && what !== 'DNF' ? `DNF · ${what}` : 'DNF';
}

export class DnfTag {
  readonly sprite: Sprite;
  private readonly mat: SpriteNodeMaterial;
  private readonly tex: CanvasTexture;
  private readonly alpha = uniform(0);

  constructor(code: string) {
    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 128;
    const g = c.getContext('2d', { willReadFrequently: true });
    if (!g) throw new Error('cycling: 2d canvas unavailable');
    const label = dnfLabel(code);
    g.font = '800 64px "Inter", "Helvetica Neue", Arial, sans-serif';
    const w = Math.min(500, g.measureText(label).width + 72);
    const x0 = (512 - w) / 2;
    g.fillStyle = 'rgba(8, 10, 14, 0.82)';
    g.beginPath();
    g.roundRect(x0, 14, w, 100, 18);
    g.fill();
    g.fillStyle = '#e0202f';
    g.beginPath();
    g.roundRect(x0, 14, 22, 100, [18, 0, 0, 18]);
    g.fill();
    g.fillStyle = '#ffffff';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(label, 256 + 11, 66);
    this.tex = new CanvasTexture(c);
    this.tex.colorSpace = SRGBColorSpace;
    this.mat = new SpriteNodeMaterial({ name: 'cycling:dnftag', transparent: true, depthWrite: false });
    this.mat.fog = false;
    const t = texture(this.tex, uv());
    this.mat.colorNode = t.rgb.mul(1.15);
    this.mat.opacityNode = t.a.mul(this.alpha);
    this.sprite = new Sprite(this.mat);
    this.sprite.name = 'cycling:dnftag';
    this.sprite.scale.set(1.25, 0.31, 1);
    this.sprite.renderOrder = 20;
    this.sprite.visible = false;
  }

  /** Places the tag at world `pos` with opacity `a` (hidden at 0). */
  set(pos: Vector3, a: number): void {
    this.sprite.position.copy(pos);
    this.alpha.value = a;
    this.sprite.visible = a > 0.001;
  }

  dispose(): void {
    this.sprite.removeFromParent();
    this.mat.dispose();
    this.tex.dispose();
  }
}
