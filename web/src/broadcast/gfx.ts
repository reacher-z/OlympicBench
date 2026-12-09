// Shared pieces of the graphics package: the per-frame context and small builders
// (name block, tier badge, medal disc, lane box) used by several graphics.
import type { PerspectiveCamera } from 'three/webgpu';
import type { BroadcastData, Person } from './data';
import { h } from './dom';
import { providerMark } from './marks';
import type { TierBadge } from './model';
import type { Medal } from './results';

export interface GfxFrame {
  T: number;
  speed: number;
  playing: boolean;
  /** a director replay (slow-motion sequence) is on air */
  replay: boolean;
  /** entrant that replay is about (-1 when unknown) */
  replaySubject: number;
  /** px at the bottom held by the control dock while it is up */
  dock: number;
  camera: PerspectiveCamera | null;
  width: number;
  height: number;
  /** px at the right edge held by a side graphic (the mark board), for in-scene labels */
  reserveRight: number;
  /** px at the bottom held by the player dock whenever it can show (0 without it) */
  reserveBottom?: number;
  /** bumps whenever the viewport or fonts change (graphics re-measure their text) */
  layout: number;
  /** each entrant's projected body box and name-tag anchor this frame */
  screens: EntrantScreen[];
  /** screen rects held by visible graphics (bugs, tracker, mark board) */
  obstacles: Rect[];
  /** the director has its mark comparison (labelled marks) on air */
  marks?: boolean;
  /** entrant the picture is about (-1: the field / a wide / unknown) */
  subject?: number;
  /**
   * The call-out the director's live edit has on air ({T, index}), null for none; undefined
   * when the graphics time call-outs themselves (matched to `subject`).
   */
  callout?: { T: number; index: number } | null;
}

/** Screen-space rectangle in CSS px (x0 < x1, y0 < y1). */
export interface Rect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** One entrant projected to the screen. */
export interface EntrantScreen {
  index: number;
  /** some of the robot is in front of the camera and inside the frame */
  visible: boolean;
  /** padded box around head, pelvis, hands and feet */
  box: Rect;
  /** point above the head where a name tag stands, or null when behind the camera */
  tag: { x: number; y: number } | null;
  /** camera distance to the pelvis (m) */
  depth: number;
}

export function overlaps(a: Rect, b: Rect, pad = 0): boolean {
  return a.x0 < b.x1 + pad && a.x1 > b.x0 - pad && a.y0 < b.y1 + pad && a.y1 > b.y0 - pad;
}

export function overlapArea(a: Rect, b: Rect): number {
  const w = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
  const hgt = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
  return w > 0 && hgt > 0 ? w * hgt : 0;
}

export interface Gfx {
  readonly el: Element;
  update(f: GfxFrame): void;
  dispose?(): void;
}

export function markFor(p: Person, cls?: string): HTMLSpanElement {
  return providerMark({ team: p.team, provider: p.provider, agentId: p.agentId, cls });
}

const ORGS: Record<string, string> = {
  openai: 'OpenAI',
  google: 'Google',
};

/** Organisation for a provider id ("OpenAI"); falls back to the team name. */
export function providerOrg(provider: string, teamName: string): string {
  return ORGS[provider] ?? teamName;
}

/** Organisation behind an entrant ("OpenAI"), or "Baseline policy" for neutral liveries. */
export function orgName(p: Person): string {
  if (p.team.id === 'baseline') return 'Baseline policy';
  return providerOrg(p.provider, p.team.name);
}

/** Label under a name: "OpenAI · seed 202". */
export function subline(p: Person, withSeed = true): string {
  return withSeed ? `${orgName(p)} · seed ${p.seed}` : orgName(p);
}

export function tierEl(t: TierBadge, cls = 'ob-tier'): HTMLSpanElement {
  const el = h('span', `${cls} ob-tier--${t.tier}`, h('span', 'ob-tier-name', t.label));
  if (t.pts && t.tier !== 'none') el.append(h('span', 'ob-tier-pts', t.pts));
  return el;
}

export function medalEl(medal: Medal | null, place: number | null): HTMLSpanElement {
  if (place === null) return h('span', 'ob-place ob-place--none', '—');
  if (!medal) return h('span', 'ob-place', String(place));
  return h('span', `ob-place ob-medal ob-medal--${medal}`, h('span', 'ob-medal-num', String(place)));
}

export function laneBox(lane: number, cls = 'ob-lane'): HTMLSpanElement {
  return h('span', cls, String(lane));
}

/** Round label shown with the event name. */
export const ROUND = 'Final';

/** Course length label: "25 m course". */
export function courseLabel(d: BroadcastData): string | null {
  if (d.course) return `${trimNum(d.course.length)} m course`;
  return null;
}

export function trimNum(v: number): string {
  return Number.isInteger(v) ? String(v) : v.toFixed(1);
}

/** Visibility helper: toggles .ob-on with enter/leave transitions handled in CSS. */
export function show(el: Element, on: boolean): void {
  if (el.classList.contains('ob-on') !== on) el.classList.toggle('ob-on', on);
}
