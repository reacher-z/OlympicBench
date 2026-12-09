// Landing mat (high jump / pole vault): a rounded foam block in a coated-polyester cover.
// The top is a separately tessellated quilted sheet whose panels puff up 1-2 cm between the
// stitched seams (displaced in the vertex stage, normals from the same height function);
// woven canvas micro-normal, vinyl sheen, glossier white piping along the top edges, a
// stitched side seam, a darker base where the cover meets the ground, printed side panels.
// Exact footprint from the header box; a body lying on the mat settles into the puff.
import { Group, Mesh, MeshStandardNodeMaterial, PlaneGeometry } from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { abs, float, fract, min, normalize, positionGeometry, positionLocal, smoothstep, step, texture, uv, vec3 } from 'three/tsl';
import type { OlyrGeom } from '../../core/types';
import { canvasTexture, fitText, font } from './labels';
import { type N, vinylMaterial } from './materials';
import type { Disposable } from './jumpscene';

export interface MatOptions {
  color?: string;
  /** printed text on the side panels */
  print?: string;
  /** quilt panel pitch (x, y) in metres */
  panel?: [number, number];
  /** max puff of a panel (m) */
  puff?: number;
  /** lane number printed on the side panel and on the top (1-based) */
  lane?: number;
  /** team accent behind the lane number on the side panel */
  accent?: string;
}

/** Distance (m) to the nearest seam line of a seam grid with pitch `p`, centred on 0. */
function seamDist(c: N, p: number): N {
  return abs(fract(c.div(p).add(0.5)).sub(0.5)).mul(p);
}

export function buildMat(g: OlyrGeom, opts: MatOptions, owned: Disposable[]): Group {
  const group = new Group();
  group.name = `mat:${g.name}`;
  const [hx, hy, hz] = g.size;
  const r = Math.min(0.05, hz * 0.4);
  const [px, py] = opts.panel ?? [1.175, 1.0];
  const color = opts.color ?? '#2f62c4';

  // --- body: sides, rounded edges, piping, side seam, base occlusion --------------------
  const p: N = positionLocal;
  const sx = seamDist(p.x, px);
  const side = float(1).sub(smoothstep(hz - 0.02, hz - 0.004, p.z));
  const seamSide = float(1)
    .sub(smoothstep(0.003, 0.008, abs(p.z.sub(hz * 0.15))))
    .add(float(1).sub(smoothstep(0.004, 0.01, sx)).mul(step(abs(p.y), hy - 0.01)))
    .mul(side)
    .clamp(0, 1);
  const edge = min(float(hx).sub(abs(p.x)), float(hy).sub(abs(p.y)));
  const piping = float(1).sub(smoothstep(0.012, 0.02, abs(edge.sub(0.016)))).mul(smoothstep(hz - 0.07, hz - 0.035, p.z));
  const occlusion = float(1).sub(smoothstep(-hz, -hz + 0.08, p.z)).mul(0.5);
  const body = vinylMaterial(color, { seams: seamSide, piping, occlusion });
  owned.push(body);
  const mesh = new Mesh(new RoundedBoxGeometry(2 * hx, 2 * hy, 2 * hz, 4, r), body);
  mesh.position.set(g.pos[0], g.pos[1], g.pos[2]);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.name = 'mat-body';
  group.add(mesh);

  // --- quilted top sheet ----------------------------------------------------------------
  const W = 2 * (hx - r);
  const D = 2 * (hy - r);
  const puff = opts.puff ?? 0.016;
  const bulge = (x: N, y: N): N => {
    const bx = smoothstep(0.0, 0.24, seamDist(x, px));
    const by = smoothstep(0.0, 0.24, seamDist(y, py));
    const ex = smoothstep(0.0, 0.12, float(W / 2).sub(abs(x)));
    const ey = smoothstep(0.0, 0.12, float(D / 2).sub(abs(y)));
    return bx.mul(by).mul(ex).mul(ey).mul(puff);
  };
  const gx: N = positionGeometry.x;
  const gy: N = positionGeometry.y;
  const e = 0.01;
  const h0 = bulge(gx, gy);
  const dzdx = bulge(gx.add(e), gy).sub(h0).div(e);
  const dzdy = bulge(gx, gy.add(e)).sub(h0).div(e);
  const macro = normalize(vec3(dzdx.negate(), dzdy.negate(), 1));
  const tsx = seamDist(gx, px);
  const tsy = seamDist(gy, py);
  const seamTop = float(1).sub(smoothstep(0.004, 0.011, min(tsx, tsy)));
  // cheap cavity: the cover darkens into the seams, the top is a deeper blue than the walls
  const cavity = float(1).sub(smoothstep(0.0, 0.16, min(tsx, tsy))).mul(0.16).add(0.04);
  const top = vinylMaterial(color, { seams: seamTop, occlusion: cavity, baseNormal: macro });
  top.positionNode = positionLocal.add(vec3(0, 0, h0));
  owned.push(top);
  const cell = 0.03;
  const sheet = new Mesh(new PlaneGeometry(W, D, Math.max(2, Math.round(W / cell)), Math.max(2, Math.round(D / cell))), top);
  sheet.position.set(g.pos[0], g.pos[1], g.pos[2] + hz + 0.0006);
  sheet.castShadow = true;
  sheet.receiveShadow = true;
  sheet.name = 'mat-top';
  group.add(sheet);

  // --- printed side panel (camera side -y): lane badge in the team colour + print --------
  if (opts.print || opts.lane) {
    const text = opts.print ?? '';
    const lane = opts.lane;
    const tex = canvasTexture(1024, 128, (ctx, w, h) => {
      ctx.clearRect(0, 0, w, h);
      let x = 0;
      if (lane) {
        ctx.fillStyle = opts.accent ?? '#ffffff';
        ctx.beginPath();
        ctx.roundRect(0, 8, 150, h - 16, 18);
        ctx.fill();
        ctx.fillStyle = '#ffffff';
        ctx.font = font(104, 900, true);
        ctx.textAlign = 'center';
        ctx.fillText(String(lane), 75, h * 0.83);
        x = 180;
      }
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'left';
      ctx.font = font(fitText(ctx, text, w - x - 8, 92, 900), 900, true);
      ctx.fillText(text, x, h * 0.78);
    });
    owned.push(tex);
    const pm = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false, roughness: 0.45 });
    const t: N = texture(tex, uv());
    pm.colorNode = t.rgb.mul(0.9);
    pm.opacityNode = t.a.mul(0.95);
    pm.polygonOffset = true;
    pm.polygonOffsetFactor = -2;
    pm.polygonOffsetUnits = -2;
    owned.push(pm);
    const w = Math.min(2 * hx - 0.3, 2.4);
    const panel = new Mesh(new PlaneGeometry(w, w / 8).rotateX(Math.PI / 2), pm);
    panel.position.set(g.pos[0], g.pos[1] - hy - 0.0015, g.pos[2] + hz * 0.52);
    panel.name = 'mat-print';
    group.add(panel);
  }

  // --- lane number printed on the top, back half, reading from the camera side ------------
  if (opts.lane) {
    const n = String(opts.lane);
    const tex = canvasTexture(256, 256, (ctx, w, h) => {
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = '#ffffff';
      ctx.font = font(236, 900, true);
      ctx.textAlign = 'center';
      ctx.fillText(n, w / 2, h * 0.86);
    });
    owned.push(tex);
    const S = Math.min(0.9, D * 0.42, W * 0.3);
    const cx = W / 2 - S * 0.75;
    const cy = 0;
    const dm = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false, roughness: 0.5 });
    const gxx: N = positionGeometry.x;
    const gyy: N = positionGeometry.y;
    // same quilt puff as the sheet below it, so the print follows the panels
    dm.positionNode = positionLocal.add(vec3(0, 0, bulge(gxx, gyy).add(0.0012)));
    const t: N = texture(tex, uv());
    dm.colorNode = vec3(0.6, 0.62, 0.66);
    dm.opacityNode = t.a.mul(0.88);
    dm.polygonOffset = true;
    dm.polygonOffsetFactor = -2;
    dm.polygonOffsetUnits = -2;
    owned.push(dm);
    const cells = Math.max(2, Math.round(S / cell));
    const dgeo = new PlaneGeometry(S, S, cells, cells).translate(cx, cy, 0);
    const deco = new Mesh(dgeo, dm);
    deco.position.copy(sheet.position);
    deco.receiveShadow = true;
    deco.name = 'mat-lane';
    group.add(deco);
  }
  return group;
}
