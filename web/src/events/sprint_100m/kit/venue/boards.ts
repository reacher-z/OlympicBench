// LED content for the preview venue: the perimeter board ribbon and the giant screen,
// rendered once per scene to canvas textures (event title, provider wordmarks for real
// replays only, start list), and the perimeter LED board ring itself.
import { CanvasTexture, DoubleSide, Group, LinearFilter, Mesh, MeshBasicNodeMaterial, MeshStandardNodeMaterial, RepeatWrapping, SRGBColorSpace } from 'three/webgpu';
import { uv, vec2 } from 'three/tsl';
import type { Entrant } from '../../../../entrants/entrant';
import { type OvalSpec, sweepOval } from '../oval';
import { FONT_STACK, makeCanvas } from '../textures';
import { type VenueUniforms, tunnelMask } from './common';
import { ledFace } from './stands';

export const BOARD_H = 0.9;
const PX_PER_M = 110;

const EVENT_TITLES: Record<string, string> = {
  sprint_100m: '100 M FINAL',
  hurdles_110m: '110 M HURDLES FINAL',
  race_walk: 'RACE WALK FINAL',
};

export function eventTitle(id: string): string {
  return EVENT_TITLES[id] ?? id.replace(/_/g, ' ').toUpperCase();
}

interface Panel {
  bg: string;
  fg: string;
  text: string;
  /** metres */
  w: number;
  dot?: string;
}

function realTeams(entrants: readonly Entrant[]): { name: string; primary: string; secondary: string }[] {
  const seen = new Map<string, { name: string; primary: string; secondary: string }>();
  for (const e of entrants) {
    const t = e.info.team;
    if (!t || t.id === 'baseline' || seen.has(t.id)) continue;
    seen.set(t.id, { name: t.name.toUpperCase(), primary: t.primary, secondary: t.secondary });
  }
  return [...seen.values()];
}

export interface BoardContent {
  ribbon: CanvasTexture;
  /** ribbon length in metres (one texture period) */
  ribbonLength: number;
  screen: CanvasTexture;
}

export function boardContent(eventId: string, entrants: readonly Entrant[]): BoardContent {
  const title = eventTitle(eventId);
  const panels: Panel[] = [
    { bg: '#0b2f7a', fg: '#ffffff', text: 'OLYMPICBENCH', w: 7 },
    { bg: '#ffb21e', fg: '#0c0f14', text: title, w: 7.5 },
    { bg: '#06080c', fg: '#ffb21e', text: 'ROBOT ATHLETICS', w: 7 },
    { bg: '#0c0f14', fg: '#ffffff', text: 'LIVE', w: 3.2, dot: '#ff2a2a' },
  ];
  for (const t of realTeams(entrants)) panels.push({ bg: t.primary, fg: '#ffffff', text: t.name, w: 5.5 });
  panels.push({ bg: '#e9eef4', fg: '#0b2f7a', text: 'NIGHT SESSION', w: 6.5 });
  const total = panels.reduce((s, p) => s + p.w, 0);
  const H = Math.round(BOARD_H * PX_PER_M);
  const W = Math.min(8192, Math.round(total * PX_PER_M));
  const sx = W / total;
  const [c, ctx] = makeCanvas(W, H);
  let x = 0;
  for (const p of panels) {
    const w = p.w * sx;
    ctx.fillStyle = p.bg;
    ctx.fillRect(x, 0, w, H);
    // thin separator and a subtle gradient band, like a real board's content
    const grd = ctx.createLinearGradient(0, 0, 0, H);
    grd.addColorStop(0, 'rgba(255,255,255,0.10)');
    grd.addColorStop(0.5, 'rgba(255,255,255,0)');
    grd.addColorStop(1, 'rgba(0,0,0,0.18)');
    ctx.fillStyle = grd;
    ctx.fillRect(x, 0, w, H);
    ctx.fillStyle = p.fg;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `800 ${Math.round(H * 0.52)}px ${FONT_STACK}`;
    const tx = p.dot ? x + w / 2 + H * 0.25 : x + w / 2;
    ctx.fillText(p.text, tx, H * 0.53, w * 0.86);
    if (p.dot) {
      ctx.fillStyle = p.dot;
      ctx.beginPath();
      ctx.arc(x + w / 2 - ctx.measureText(p.text).width / 2 - H * 0.12, H * 0.52, H * 0.14, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = '#000';
    ctx.fillRect(x + w - 2, 0, 2, H);
    x += w;
  }
  const ribbon = new CanvasTexture(c);
  ribbon.colorSpace = SRGBColorSpace;
  ribbon.wrapS = RepeatWrapping;
  ribbon.anisotropy = 8;

  // giant screen: header, event and the start list
  const [sc, s2] = makeCanvas(1024, 432);
  const bg = s2.createLinearGradient(0, 0, 0, 432);
  bg.addColorStop(0, '#0d1d3f');
  bg.addColorStop(1, '#05080f');
  s2.fillStyle = bg;
  s2.fillRect(0, 0, 1024, 432);
  s2.fillStyle = '#ffb21e';
  s2.fillRect(0, 0, 1024, 70);
  s2.fillStyle = '#0c0f14';
  s2.textBaseline = 'middle';
  s2.textAlign = 'left';
  s2.font = `800 44px ${FONT_STACK}`;
  s2.fillText('OLYMPICBENCH', 28, 37);
  s2.textAlign = 'right';
  s2.fillText(title, 996, 37, 560);
  const list = [...entrants].sort((a, b) => a.info.lane - b.info.lane).slice(0, 8);
  const rowH = Math.min(42, 330 / Math.max(1, list.length));
  list.forEach((e, i) => {
    const y = 92 + i * rowH;
    s2.fillStyle = i % 2 ? 'rgba(255,255,255,0.04)' : 'rgba(255,255,255,0.08)';
    s2.fillRect(20, y, 984, rowH - 4);
    s2.fillStyle = e.info.team?.primary ?? '#888';
    s2.fillRect(20, y, 10, rowH - 4);
    s2.fillStyle = '#ffffff';
    s2.textAlign = 'left';
    s2.font = `700 ${Math.round(rowH * 0.6)}px ${FONT_STACK}`;
    s2.fillText(String(e.info.lane || i + 1), 46, y + (rowH - 4) / 2);
    s2.fillText(e.info.displayName.toUpperCase(), 110, y + (rowH - 4) / 2, 820);
  });
  const screen = new CanvasTexture(sc);
  screen.colorSpace = SRGBColorSpace;
  screen.minFilter = LinearFilter;
  return { ribbon, ribbonLength: total, screen };
}

export interface BoardsBuild {
  group: Group;
  dispose(): void;
}

/** Perimeter LED boards round the oval at outward offset `d`, scrolling with broadcast time. */
export function buildBoards(o: OvalSpec, d: number, fieldEdge: number, content: BoardContent, u: VenueUniforms): BoardsBuild {
  const group = new Group();
  group.name = 'venue:boards';
  const faceGeo = sweepOval(o, [
    [d, 0.06],
    [d, 0.06 + BOARD_H],
  ], { straightSteps: 6, arcSteps: 80 });
  const face = new MeshBasicNodeMaterial({ side: DoubleSide });
  // text reads left to right from the field: texture u runs against the arc direction
  const tu = uv().x.negate().add(u.T.mul(0.9)).div(content.ribbonLength);
  face.colorNode = ledFace(content.ribbon, vec2(tu, uv().y.div(BOARD_H)), uv(), 1.25, 0.02);
  face.maskNode = tunnelMask(u, o, fieldEdge).greaterThan(0.5);
  const faceMesh = new Mesh(faceGeo, face);
  faceMesh.name = 'boards:face';
  const caseGeo = sweepOval(o, [
    [d - 0.01, 0.06 + BOARD_H],
    [d, 0.06 + BOARD_H + 0.04],
    [d + 0.35, 0.06 + BOARD_H + 0.04],
    [d + 0.45, 0],
  ], { straightSteps: 6, arcSteps: 80 });
  const caseMat = new MeshStandardNodeMaterial({ color: 0x15181d, roughness: 0.6, metalness: 0.3 });
  const caseMesh = new Mesh(caseGeo, caseMat);
  caseMesh.receiveShadow = true;
  group.add(faceMesh, caseMesh);
  return {
    group,
    dispose() {
      faceGeo.dispose();
      face.dispose();
      caseGeo.dispose();
      caseMat.dispose();
      content.ribbon.dispose();
      content.screen.dispose();
      group.removeFromParent();
    },
  };
}
