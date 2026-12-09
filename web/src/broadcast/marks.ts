// Provider marks for the graphics: a team-coloured tile with a glyph. A logo from the teams
// registry (TeamStyle.logo: SVG markup, SVG path data, or an image URL) replaces the glyph.
// OpenAI and the baselines use typographic wordmark tiles; Google uses a drawn spark.
import type { TeamStyle } from '../core/types';
import { svg } from './dom';

const SPARK =
  '<path d="M16 3.5c.9 7 5.5 11.6 12.5 12.5-7 .9-11.6 5.5-12.5 12.5-.9-7-5.5-11.6-12.5-12.5 7-.9 11.6-5.5 12.5-12.5z" fill="currentColor"/>';

function word(text: string, size: number): string {
  return `<text x="16" y="16.5" text-anchor="middle" dominant-baseline="central" font-family="Barlow Condensed, Arial Narrow, sans-serif" font-weight="800" font-size="${size}" letter-spacing="0.2" fill="currentColor">${text}</text>`;
}

function glyphFor(provider: string, agentId: string): string {
  switch (provider) {
    case 'google':
      return SPARK;
    case 'openai':
      return word('GPT', 13.5);
    default: {
      const id = agentId.toLowerCase();
      const t = id.startsWith('ref') ? 'REF' : id.startsWith('null') ? 'NUL' : id.startsWith('naive') ? 'NAI' : agentId.slice(0, 3).toUpperCase();
      return word(t, 12.5);
    }
  }
}

/** Element for a TeamStyle.logo value, or null when it is not usable. */
function customLogo(logo: string | null): Element | null {
  if (!logo) return null;
  const s = logo.trim();
  if (s.startsWith('<svg')) {
    try {
      return svg(s, 'ob-mark-logo');
    } catch {
      return null;
    }
  }
  if (/^[Mm][\d\s.,-]/.test(s)) {
    return svg(`<svg viewBox="0 0 24 24"><path d="${s.replace(/"/g, '')}" fill="currentColor"/></svg>`, 'ob-mark-logo');
  }
  if (/^(data:image\/|https?:|\/|\.{0,2}\/?[\w-]+\/)/.test(s)) {
    const img = document.createElement('img');
    img.className = 'ob-mark-logo';
    img.alt = '';
    img.decoding = 'async';
    img.src = s;
    return img;
  }
  return null;
}

export interface MarkOptions {
  team: TeamStyle;
  provider: string;
  agentId: string;
  /** extra class (size variants: ob-mark--lg) */
  cls?: string;
}

/** A provider mark tile (square, team colours). */
export function providerMark({ team, provider, agentId, cls }: MarkOptions): HTMLSpanElement {
  const tile = document.createElement('span');
  tile.className = `ob-mark${cls ? ` ${cls}` : ''}`;
  tile.dataset.provider = team.id === 'baseline' ? 'baseline' : provider;
  tile.style.setProperty('--team', team.primary);
  tile.style.setProperty('--team-2', team.secondary);
  const custom = customLogo(team.logo);
  tile.append(custom ?? svg(`<svg viewBox="0 0 32 32" aria-hidden="true">${glyphFor(team.id === 'baseline' ? 'baseline' : provider, agentId)}</svg>`, 'ob-mark-glyph'));
  return tile;
}

/** The OlympicBench emblem: five concentric ring bands, as on the site and the favicon. */
export function brandMark(cls = 'ob-brand-mark'): SVGSVGElement {
  return svg(
    `<svg viewBox="-16 -16 32 32" aria-hidden="true">
      <circle r="16" fill="#005eff"/>
      <circle r="13" fill="#ffdb00"/>
      <circle r="10" fill="#0fa911"/>
      <circle r="7" fill="#f5f5f5"/>
      <circle r="4" fill="#ff0000"/>
    </svg>`,
    cls,
  );
}
