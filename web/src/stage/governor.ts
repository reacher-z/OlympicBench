// Dynamic resolution: watches real frame intervals and steps the renderer pixel ratio down
// when frames run over budget, and back up after a long stretch at the display's refresh rate.
// Every post pass scales with the drawing buffer, so the pixel ratio is the one knob that
// reaches the whole GPU cost of a frame.

export interface GovernorOptions {
  /** highest pixel ratio (the tier's cap clamped to the device ratio) */
  max: number;
  /** lowest pixel ratio the governor will go to */
  min: number;
  /** frame budget in ms (60 Hz = 16.7) */
  budgetMs?: number;
}

const WINDOW = 40; // most frames in the rolling median
const MIN_SAMPLES = 6; // fewest frames to decide on ...
const MIN_SPAN_MS = 1000; // ... and the least time they must cover
const WARMUP_MS = 1500; // ignored after a reset (scene build, shader compiles)
const CLAMP_MS = 500; // longer intervals (tab switches, loads) count as this
const MAX_LEVELS_PER_STEP = 3;
const STEP = 0.85;
const DOWN_COOLDOWN_MS = 1200;
const UP_AFTER_MS = 6000;
const UP_FAIL_MS = 3000; // a drop this soon after a raise caps the ratio below that raise

export class ResolutionGovernor {
  ratio: number;
  private readonly max: number;
  private readonly bottom: number; // deepest level index (ratio = max * STEP^level)
  private readonly budget: number;
  private level = 0;
  private floorLevel = 0; // shallowest level allowed (raised after a failed climb)
  private readonly samples: number[] = [];
  private span = 0;
  private skipUntil = -Infinity;
  private needsStart = true;
  private lastChange = -Infinity;
  private lastRaise = -Infinity;
  private goodSince = -Infinity;

  constructor(opts: GovernorOptions) {
    this.max = Math.max(opts.min, opts.max);
    this.bottom = Math.max(0, Math.floor(Math.log(Math.min(opts.min, this.max) / this.max) / Math.log(STEP) + 1e-9));
    this.budget = opts.budgetMs ?? 1000 / 60;
    this.ratio = this.max;
  }

  /** Forget the history (new scene, resize); keeps the ratio and any learned ceiling. */
  reset(): void {
    this.samples.length = 0;
    this.span = 0;
    this.needsStart = true;
    this.goodSince = -Infinity;
  }

  /** Feeds one frame interval; returns the new pixel ratio when it should change, else null. */
  sample(frameMs: number, nowMs: number): number | null {
    if (!(frameMs > 0)) return null;
    if (this.needsStart) {
      this.needsStart = false;
      this.skipUntil = nowMs + WARMUP_MS;
    }
    if (nowMs < this.skipUntil) return null;
    const ms = Math.min(frameMs, CLAMP_MS);
    this.samples.push(ms);
    this.span += ms;
    if (this.samples.length > WINDOW) this.span -= this.samples.shift()!;
    if (this.samples.length < MIN_SAMPLES || (this.samples.length < WINDOW && this.span < MIN_SPAN_MS)) return null;
    const med = median(this.samples);
    if (med > this.budget * 1.15) {
      this.goodSince = -Infinity;
      if (nowMs - this.lastChange < DOWN_COOLDOWN_MS || this.level >= this.bottom) return null;
      if (nowMs - this.lastRaise < UP_FAIL_MS) this.floorLevel = this.level + 1;
      // pixel cost goes with ratio^2: drop as many levels as the overrun asks for (bounded)
      const want = Math.ceil(Math.log(Math.sqrt(this.budget / med)) / Math.log(STEP));
      const levels = Math.max(1, Math.min(MAX_LEVELS_PER_STEP, want));
      return this.set(Math.min(this.bottom, this.level + levels), nowMs);
    }
    if (med < this.budget * 1.06) {
      if (this.goodSince === -Infinity) this.goodSince = nowMs;
      if (this.level > this.floorLevel && nowMs - this.goodSince >= UP_AFTER_MS && nowMs - this.lastChange >= UP_AFTER_MS) {
        this.lastRaise = nowMs;
        return this.set(this.level - 1, nowMs);
      }
    } else {
      this.goodSince = -Infinity;
    }
    return null;
  }

  private set(level: number, nowMs: number): number {
    this.level = level;
    this.ratio = Math.round(this.max * STEP ** level * 1000) / 1000;
    this.lastChange = nowMs;
    this.samples.length = 0;
    this.span = 0;
    this.skipUntil = nowMs + 250; // the resize frames themselves are slow
    this.goodSince = -Infinity;
    return this.ratio;
  }
}

function median(a: readonly number[]): number {
  const s = [...a].sort((x, y) => x - y);
  return s[s.length >> 1];
}

/** `gov=0|1` in the hash or query forces the governor; by default it is off under automation. */
export function governorEnabled(loc: Pick<Location, 'hash' | 'search'> = location, nav: Navigator | undefined = globalThis.navigator): boolean {
  const pick = (s: string) => new URLSearchParams(s.replace(/^[#?]/, '')).get('gov');
  const v = pick(loc.hash) ?? pick(loc.search);
  if (v === '0') return false;
  if (v === '1') return true;
  return !nav?.webdriver;
}
