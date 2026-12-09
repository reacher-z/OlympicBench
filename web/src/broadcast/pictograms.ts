// Event pictograms (own designs): a figure built from joints (head + limb polylines with
// round caps) plus equipment, on a 64x64 grid. Rendered with currentColor.
import { svg } from './dom';

type Pt = [number, number];

interface Figure {
  head: Pt;
  /** limb polylines (torso, arms, legs) */
  limbs: Pt[][];
  /** extra SVG (equipment), drawn behind the figure */
  back?: string;
  /** extra SVG drawn over the figure */
  front?: string;
  /** limb stroke width */
  w?: number;
}

const line = (pts: Pt[]) => `M${pts.map((p) => `${p[0]} ${p[1]}`).join('L')}`;

function figure(f: Figure): string {
  const w = f.w ?? 5.2;
  const limbs = f.limbs.map(line).join('');
  return `${f.back ?? ''}<path d="${limbs}" fill="none" stroke="currentColor" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/><circle cx="${f.head[0]}" cy="${f.head[1]}" r="${(w * 1.05).toFixed(2)}" fill="currentColor"/>${f.front ?? ''}`;
}

const thin = (d: string, w = 2.6, extra = '') => `<path d="${d}" fill="none" stroke="currentColor" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"${extra}/>`;

const RUNNER: Figure = {
  head: [41, 10],
  limbs: [
    [[37, 17], [29, 31]],
    [[36, 19], [43, 25], [50, 21]],
    [[35, 19], [27, 23], [22, 16]],
    [[29, 31], [40, 35], [38, 47]],
    [[29, 31], [22, 41], [11, 44]],
  ],
};

const FIGURES: Record<string, Figure> = {
  sprint_100m: {
    ...RUNNER,
    back: thin('M5 24H13M3 31H11M6 38H12', 2.4, ' opacity=".55"'),
  },
  hurdles_110m: {
    head: [39, 8],
    limbs: [
      [[36, 14], [29, 28]],
      [[29, 28], [42, 27], [56, 24]],
      [[29, 28], [18, 30], [13, 38]],
      [[35, 17], [43, 19], [50, 15]],
      [[34, 16], [26, 14], [20, 18]],
    ],
    back: thin('M34 39H59M37 39V57M56 39V57M33 57H41M52 57H60', 3),
  },
  race_walk: {
    head: [33, 9],
    limbs: [
      [[32, 16], [31, 33]],
      [[31, 33], [37, 44], [43, 54]],
      [[31, 33], [26, 44], [21, 54], [16, 55]],
      [[32, 18], [37, 25], [43, 22]],
      [[32, 18], [26, 24], [21, 21]],
    ],
  },
  long_jump: {
    head: [22, 14],
    limbs: [
      [[24, 21], [31, 33]],
      [[31, 33], [42, 31], [52, 37]],
      [[31, 33], [40, 37], [49, 43]],
      [[24, 22], [33, 18], [41, 13]],
      [[24, 22], [17, 18], [13, 11]],
    ],
    back: thin('M6 57H58', 3) + thin('M12 52l2-2M22 53l2-2M48 52l2-2', 2, ' opacity=".6"'),
  },
  high_jump: {
    head: [11, 34],
    limbs: [
      [[17, 29], [31, 19]],
      [[31, 19], [43, 20], [51, 28]],
      [[31, 19], [44, 15], [54, 21]],
      [[17, 29], [12, 23], [6, 26]],
    ],
    back: thin('M3 44H61', 3) + thin('M6 44V60M58 44V60', 2.2, ' opacity=".7"'),
  },
  pole_vault: {
    head: [23, 31],
    limbs: [
      [[27, 25], [36, 13]],
      [[36, 13], [45, 8], [54, 7]],
      [[36, 13], [44, 4]],
      [[27, 25], [30, 19]],
    ],
    back: thin('M6 61Q10 37 31 18', 3.2) + thin('M44 22H62', 3) + thin('M59 22V60', 2.2, ' opacity=".6"'),
  },
  javelin_throw: {
    head: [30, 12],
    limbs: [
      [[30, 19], [34, 34]],
      [[30, 20], [21, 22], [13, 24]],
      [[31, 20], [40, 21], [46, 16]],
      [[34, 34], [43, 43], [48, 55]],
      [[34, 34], [28, 44], [20, 53]],
    ],
    back: thin('M5 27.5L60 7', 2.6),
  },
  discus_throw: {
    head: [32, 11],
    limbs: [
      [[32, 18], [32, 34]],
      [[32, 20], [21, 23], [12, 26]],
      [[32, 20], [42, 22], [51, 19]],
      [[32, 34], [26, 45], [23, 56]],
      [[32, 34], [39, 45], [44, 55]],
    ],
    front: '<ellipse cx="8" cy="26.5" rx="5" ry="3" fill="currentColor"/>',
  },
  hammer_throw: {
    head: [27, 12],
    limbs: [
      [[28, 19], [30, 34]],
      [[29, 21], [37, 27], [42, 31]],
      [[30, 34], [24, 45], [22, 56]],
      [[30, 34], [36, 45], [37, 56]],
    ],
    back: thin('M42 31L54 44', 2) + thin('M8 46C10 26 46 18 60 30', 2, ' stroke-dasharray="2 4" opacity=".55"'),
    front: '<circle cx="56.5" cy="47" r="5" fill="currentColor"/>',
  },
  shot_put: {
    head: [29, 13],
    limbs: [
      [[30, 20], [30, 35]],
      [[31, 21], [39, 15], [45, 10]],
      [[30, 21], [22, 25], [16, 22]],
      [[30, 35], [22, 45], [15, 53]],
      [[30, 35], [38, 45], [43, 55]],
    ],
    front: '<circle cx="49.5" cy="6.5" r="4.8" fill="currentColor"/>',
  },
  swimming: {
    head: [17, 33],
    limbs: [
      [[23, 34], [43, 36]],
      [[43, 36], [52, 33], [60, 35]],
      [[43, 36], [52, 39], [59, 40]],
      [[24, 33], [21, 22], [9, 25]],
    ],
    back: thin('M3 46q5-4 10 0t10 0t10 0t10 0t10 0t10 0', 3),
  },
  cycling: {
    head: [42, 12],
    limbs: [
      [[38, 18], [24, 25]],
      [[38, 19], [41, 27]],
      [[24, 25], [34, 32], [31, 43]],
      [[24, 25], [26, 36], [22, 45]],
    ],
    back:
      '<circle cx="14" cy="45" r="10" fill="none" stroke="currentColor" stroke-width="3"/><circle cx="50" cy="45" r="10" fill="none" stroke="currentColor" stroke-width="3"/>' +
      thin('M14 45L27 45L41 31L50 45M27 45L22 29M22 31H41M41 31L40 27', 2.4),
    w: 4.8,
  },
  triathlon: {
    head: [46, 9],
    limbs: [
      [[43, 15], [37, 26]],
      [[42, 16], [48, 21], [53, 18]],
      [[41, 16], [35, 19], [31, 14]],
      [[37, 26], [45, 30], [43, 39]],
      [[37, 26], [31, 34], [23, 36]],
    ],
    back:
      '<circle cx="15" cy="38" r="9" fill="none" stroke="currentColor" stroke-width="3"/>' +
      thin('M15 38L21 31', 2.2, ' opacity=".7"') +
      thin('M3 54q4.5-3.5 9 0t9 0t9 0t9 0t9 0t9 0t9 0', 3),
    w: 4.6,
  },
  alpine_skiing: {
    head: [35, 12],
    limbs: [
      [[33, 18], [27, 30]],
      [[32, 20], [40, 25], [46, 30]],
      [[31, 20], [23, 25], [18, 22]],
      [[27, 30], [36, 37], [32, 47]],
      [[27, 30], [31, 40], [24, 47]],
    ],
    back: thin('M12 47L42 52M9 50L39 55', 2.6) + thin('M46 30L50 47', 2) + thin('M55 8V44', 2),
    front: '<path d="M55 9L63 13L55 17Z" fill="currentColor"/>',
  },
  ski_jumping: {
    head: [45, 15],
    limbs: [
      [[40, 19], [25, 28]],
      [[38, 21], [30, 27], [22, 31]],
      [[25, 28], [13, 33]],
    ],
    back: thin('M9 37L57 17M9 35L61 29', 2.6) + thin('M2 60Q30 42 62 61', 2, ' opacity=".55"'),
  },
  freestyle_skiing: {
    head: [24, 15],
    limbs: [
      [[28, 21], [36, 30]],
      [[29, 22], [37, 33]],
      [[28, 21], [21, 13], [15, 15]],
      [[36, 30], [45, 26], [43, 36]],
      [[36, 30], [41, 37], [35, 41]],
    ],
    back:
      thin('M30 45L55 30M29 37L53 43', 2.6) +
      thin('M2 61Q14 61 22 52', 3) +
      thin('M8 46C11 26 30 7 49 9', 2, ' stroke-dasharray="2 4" opacity=".55"'),
  },
  curling: {
    head: [22, 27],
    limbs: [
      [[27, 31], [40, 37]],
      [[27, 33], [18, 40], [13, 45]],
      [[30, 32], [38, 28]],
      [[40, 37], [31, 44], [30, 52]],
      [[40, 37], [51, 45], [61, 51]],
    ],
    back: thin('M34 31L58 21', 2.2) + thin('M2 57H62', 2.4, ' opacity=".55"'),
    front: '<ellipse cx="9" cy="50" rx="6.5" ry="3.6" fill="currentColor"/>' + thin('M7 45.5H12', 2),
  },
  golf_drive: {
    head: [29, 12],
    limbs: [
      [[29, 19], [31, 34]],
      [[30, 21], [38, 19], [40, 12]],
      [[31, 34], [26, 45], [25, 56]],
      [[31, 34], [38, 44], [37, 55]],
    ],
    back: thin('M40 12L21 4', 2.2) + thin('M8 58H56', 2.4, ' opacity=".55"') + thin('M46 33C49 22 52 15 55 12', 1.8, ' stroke-dasharray="2 3" opacity=".55"'),
    front: '<circle cx="57" cy="9.5" r="3.3" fill="currentColor"/>',
  },
  shooting_pistol: {
    head: [22, 12],
    limbs: [
      [[22, 19], [22, 36]],
      [[23, 20], [36, 18], [45, 17]],
      [[21, 21], [17, 29], [21, 34]],
      [[22, 36], [18, 47], [17, 57]],
      [[22, 36], [27, 47], [28, 57]],
    ],
    back: '<circle cx="58" cy="17" r="5" fill="none" stroke="currentColor" stroke-width="1.6"/><circle cx="58" cy="17" r="1.8" fill="currentColor"/>',
    front: '<path d="M44 14h7v3.5h-2.5l-1 4.5h-3z" fill="currentColor"/>',
  },
};

FIGURES.generic = RUNNER;

export function pictogramMarkup(eventId: string): string {
  const f = FIGURES[eventId] ?? FIGURES.generic;
  return `<svg viewBox="0 0 64 64" aria-hidden="true">${figure(f)}</svg>`;
}

export function pictogram(eventId: string, cls = 'ob-picto'): SVGSVGElement {
  return svg(pictogramMarkup(eventId), cls);
}
