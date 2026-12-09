// Bridge from the director to an optional post-processing pipeline (letterbox + depth of
// field for slow-motion replays) and the replay transition graphics. The pipeline is found at
// runtime and every call is skipped when it is absent, so the director works with or without
// postfx/.
//
// Pipelines are found, first match wins:
//  1. the postfx module (src/postfx/index.ts) if the build has one: setLetterbox(on),
//     setFocus(Vector3 | number | null), setDof(on, { aperture, range }),
//  2. an object with setLetterbox / setDOF (aliases setDof, setDepthOfField) on stage.postfx |
//     stage.post | stage.postFX, app.postfx | app.post, an app plugin (or its .postfx /
//     .pipeline), or window.__olyPostfx.
// The director also publishes its wish list every frame on `director.cinema`, for pipelines
// that pull.
//
// Without a pipeline, CSS bars on the stage container letterbox replays (2.39:1) and depth
// of field is skipped. The replay stinger (a short white dip with a gold wipe) and, when no
// broadcast overlay is installed, a "REPLAY 0.25x" bug are drawn here in CSS.
import { Vector3 } from 'three/webgpu';

/**
 * Narrowest frame (width / height) that gets the 2.39:1 replay bars. A portrait phone would
 * keep a thin band of picture between them, so it shows replays full frame (the REPLAY bug
 * and the wipe mark them).
 */
export const LETTERBOX_MIN_ASPECT = 1.5;

/** Whether a frame of this aspect shows replays letterboxed. */
export function letterboxed(aspect: number): boolean {
  return aspect >= LETTERBOX_MIN_ASPECT;
}

export interface DofRequest {
  enabled: boolean;
  /** distance from the camera to the subject (m) */
  focusDistance: number;
  /** depth range kept sharp around the focus distance (m) */
  focalLength: number;
  bokehScale: number;
  /** world-space subject point */
  target: Vector3 | null;
}

export interface PostFxLike {
  setLetterbox?(on: boolean): void;
  setMotionBlur?(strength: number): void;
  setDOF?(req: DofRequest): void;
  setDof?(req: DofRequest): void;
  setDepthOfField?(req: DofRequest): void;
}

/** The functional API of src/postfx/index.ts. */
interface PostFxModule {
  setLetterbox?(on: boolean): void;
  setFocus?(target: Vector3 | number | null): void;
  setDof?(on: boolean, opts?: { aperture?: number; range?: number }): void;
  setMotionBlur?(strength: number): void;
}

/** What the director wants from post-processing this frame (read by pipelines that pull). */
export interface CinemaState {
  /** slow-motion replay on screen */
  replay: boolean;
  /** letterbox wanted */
  letterbox: boolean;
  dof: DofRequest | null;
  /** clock speed of the replay (for the bug) */
  speed?: number;
  /**
   * Motion-blur strength for this frame (1 = the tier's natural amount): 0 on the frame of a
   * cut or a seek (the velocity buffer still holds the previous shot), lower on close
   * tracking shots so the subject the camera follows stays crisp.
   */
  motionBlur?: number;
}

const DOF_KEYS = ['setDOF', 'setDof', 'setDepthOfField'] as const;

// Optional modules, resolved at build time: an empty record when the directory is absent.
const POSTFX_MODULES = import.meta.glob<PostFxModule>('../postfx/index.ts', { eager: true });
const BROADCAST_PRESENT = Object.keys(import.meta.glob('../broadcast/plugin.ts')).length > 0;

function hasApi(o: unknown): o is PostFxLike {
  if (!o || (typeof o !== 'object' && typeof o !== 'function')) return false;
  const r = o as Record<string, unknown>;
  return typeof r.setLetterbox === 'function' || DOF_KEYS.some((k) => typeof r[k] === 'function');
}

/** The postfx module's functions wrapped in the object contract. */
function fromModule(mod: PostFxModule): PostFxLike | null {
  if (typeof mod.setLetterbox !== 'function' && typeof mod.setDof !== 'function') return null;
  const focus = new Vector3();
  return {
    setLetterbox: mod.setLetterbox ? (on: boolean) => mod.setLetterbox!(on) : undefined,
    setMotionBlur: mod.setMotionBlur ? (k: number) => mod.setMotionBlur!(k) : undefined,
    setDOF: (req: DofRequest) => {
      if (req.enabled && req.target) mod.setFocus?.(focus.copy(req.target));
      else mod.setFocus?.(req.focusDistance);
      mod.setDof?.(req.enabled, { aperture: req.bokehScale, range: req.focalLength });
    },
  };
}

/** Finds a postfx-like object among the usual places (see the contract above). */
export function findPostFx(roots: unknown[]): PostFxLike | null {
  for (const mod of Object.values(POSTFX_MODULES)) {
    const api = fromModule(mod);
    if (api) return api;
  }
  const candidates: unknown[] = [];
  for (const root of roots) {
    if (!root || typeof root !== 'object') continue;
    const r = root as Record<string, unknown>;
    candidates.push(r.postfx, r.post, r.postFX, r.pipeline);
    if (Array.isArray(r.plugins)) {
      for (const p of r.plugins as Record<string, unknown>[]) candidates.push(p, p?.postfx, p?.pipeline);
    }
  }
  if (typeof window !== 'undefined') candidates.push((window as unknown as { __olyPostfx?: unknown }).__olyPostfx);
  for (const c of candidates) if (hasApi(c)) return c;
  return null;
}

type Style = Record<string, string>;

function el(tag: string, cls: string, style: Style, text?: string): HTMLElement {
  const d = document.createElement(tag);
  d.className = cls;
  Object.assign(d.style, style);
  if (text !== undefined) d.textContent = text;
  return d;
}

/** Applies the director's cinema state to a pipeline or the CSS fallback, only on change. */
export class CinemaBridge {
  private postfx: PostFxLike | null = null;
  private probeCountdown = 0;
  private logged = false;
  private bars: { top: HTMLElement; bottom: HTMLElement } | null = null;
  private stinger: { flash: HTMLElement; band: HTMLElement } | null = null;
  private bug: HTMLElement | null = null;
  private lastLetterbox: boolean | null = null;
  private lastDofEnabled = false;
  private lastReplay = false;
  private lastBlur = 1;

  constructor(
    private readonly roots: () => unknown[],
    private readonly container: HTMLElement | null,
  ) {}

  get pipeline(): PostFxLike | null {
    return this.postfx;
  }

  private probe(): void {
    if (this.postfx) return;
    if (this.probeCountdown-- > 0) return;
    this.probeCountdown = 30;
    this.postfx = findPostFx(this.roots());
    if (this.postfx) {
      if (!this.logged) {
        this.logged = true;
        console.info('[director] post pipeline found: letterbox and depth of field go to postfx');
      }
      this.lastLetterbox = null;
      this.removeBars();
    }
  }

  apply(state: CinemaState): void {
    this.probe();
    const px = this.postfx;
    if (state.letterbox !== this.lastLetterbox) {
      this.lastLetterbox = state.letterbox;
      if (px?.setLetterbox) {
        try {
          px.setLetterbox(state.letterbox);
        } catch (err) {
          console.warn('[director] postfx.setLetterbox failed', err);
        }
      } else this.cssLetterbox(state.letterbox);
    }
    const dofFn = px ? DOF_KEYS.map((k) => px[k]).find((f) => typeof f === 'function') : undefined;
    if (dofFn && (state.dof?.enabled || this.lastDofEnabled)) {
      const req: DofRequest = state.dof ?? { enabled: false, focusDistance: 10, focalLength: 4, bokehScale: 0, target: null };
      try {
        dofFn.call(px, req);
      } catch (err) {
        console.warn('[director] postfx DOF call failed', err);
      }
      this.lastDofEnabled = !!state.dof?.enabled;
    }
    const blur = state.motionBlur ?? 1;
    if (px?.setMotionBlur && Math.abs(blur - this.lastBlur) > 1e-3) {
      this.lastBlur = blur;
      try {
        px.setMotionBlur(blur);
      } catch (err) {
        console.warn('[director] postfx.setMotionBlur failed', err);
      }
    }
    if (state.replay !== this.lastReplay) {
      this.lastReplay = state.replay;
      this.transition();
      this.replayBug(state.replay, state.speed ?? 0.25);
    }
  }

  // ------------------------------------------------------------------ CSS fallback

  private cssLetterbox(on: boolean): void {
    if (!this.container || typeof document === 'undefined') return;
    if (!this.bars) {
      const mk = (edge: 'top' | 'bottom') => {
        const d = el('div', `oly-letterbox oly-letterbox-${edge}`, {
          position: 'absolute',
          left: '0',
          right: '0',
          [edge]: '0',
          height: 'max(0px, calc((100% - 100vw / 2.39) / 2))',
          background: '#000',
          pointerEvents: 'none',
          transform: edge === 'top' ? 'translateY(-101%)' : 'translateY(101%)',
          transition: 'transform 420ms cubic-bezier(0.2, 0.7, 0.2, 1)',
          zIndex: '1',
        });
        this.container!.append(d);
        return d;
      };
      this.bars = { top: mk('top'), bottom: mk('bottom') };
      // force a style flush so the first transition animates
      void this.bars.top.offsetHeight;
    }
    this.bars.top.style.transform = on ? 'translateY(0)' : 'translateY(-101%)';
    this.bars.bottom.style.transform = on ? 'translateY(0)' : 'translateY(101%)';
  }

  /** Replay in/out stinger: a 0.35 s white dip with a gold diagonal wipe across the frame. */
  private transition(): void {
    if (!this.container || typeof document === 'undefined' || typeof document.createElement !== 'function') return;
    if (!this.stinger) {
      const flash = el('div', 'oly-replay-flash', {
        position: 'absolute',
        inset: '0',
        background: 'radial-gradient(ellipse at 50% 50%, #ffffff 0%, #fff6dc 55%, #f3d27a 100%)',
        opacity: '0',
        pointerEvents: 'none',
        zIndex: '2',
      });
      const band = el('div', 'oly-replay-band', {
        position: 'absolute',
        top: '-30%',
        bottom: '-30%',
        width: '38%',
        left: '-60%',
        background: 'linear-gradient(90deg, rgba(242,193,78,0) 0%, rgba(242,193,78,0.85) 38%, #fff3c4 50%, rgba(242,193,78,0.85) 62%, rgba(242,193,78,0) 100%)',
        transform: 'skewX(-18deg)',
        opacity: '0',
        pointerEvents: 'none',
        zIndex: '2',
      });
      this.container.append(flash, band);
      this.stinger = { flash, band };
    }
    const { flash, band } = this.stinger;
    flash.animate?.(
      [
        { opacity: 0 },
        { opacity: 0.85, offset: 0.3 },
        { opacity: 0 },
      ],
      { duration: 350, easing: 'ease-out' },
    );
    band.animate?.(
      [
        { left: '-60%', opacity: 1 },
        { left: '120%', opacity: 1 },
      ],
      { duration: 380, easing: 'cubic-bezier(0.5, 0, 0.3, 1)' },
    );
  }

  /** "REPLAY 0.25x" bug while a replay is on air (the broadcast overlay draws its own). */
  private replayBug(on: boolean, speed: number): void {
    if (BROADCAST_PRESENT || !this.container || typeof document === 'undefined') return;
    if (!this.bug) {
      this.bug = el('div', 'oly-replay-bug', {
        position: 'absolute',
        top: 'max(14px, calc((100% - 100vw / 2.39) / 2 - 44px))',
        left: '50%',
        transform: 'translateX(-50%)',
        padding: '6px 14px 6px 12px',
        font: '700 15px/1 "Barlow Condensed", "Oswald", "Arial Narrow", system-ui, sans-serif',
        letterSpacing: '0.22em',
        color: '#111',
        background: 'linear-gradient(90deg, #f2c14e, #ffd977)',
        borderRadius: '2px',
        boxShadow: '0 2px 14px rgba(0,0,0,0.45)',
        pointerEvents: 'none',
        zIndex: '3',
        opacity: '0',
        transition: 'opacity 240ms ease-out',
        whiteSpace: 'nowrap',
      });
      this.container.append(this.bug);
    }
    this.bug.textContent = `▶ REPLAY · ${speed}×`;
    this.bug.style.opacity = on ? '1' : '0';
  }

  /** Snaps the CSS bars to their state without animating (scripted screenshots). */
  snap(): void {
    if (!this.bars) return;
    for (const b of [this.bars.top, this.bars.bottom]) {
      const t = b.style.transition;
      b.style.transition = 'none';
      void b.offsetHeight;
      b.style.transition = t;
    }
  }

  private removeBars(): void {
    this.bars?.top.remove();
    this.bars?.bottom.remove();
    this.bars = null;
  }

  dispose(): void {
    if (this.postfx?.setLetterbox && this.lastLetterbox) {
      try {
        this.postfx.setLetterbox(false);
      } catch {
        /* pipeline already gone */
      }
    }
    if (this.postfx && this.lastDofEnabled) {
      try {
        const f = DOF_KEYS.map((k) => this.postfx![k]).find((x) => typeof x === 'function');
        f?.call(this.postfx, { enabled: false, focusDistance: 10, focalLength: 4, bokehScale: 0, target: null });
      } catch {
        /* pipeline already gone */
      }
    }
    if (this.postfx?.setMotionBlur && this.lastBlur !== 1) {
      try {
        this.postfx.setMotionBlur(1);
      } catch {
        /* pipeline already gone */
      }
    }
    this.lastBlur = 1;
    this.removeBars();
    this.stinger?.flash.remove();
    this.stinger?.band.remove();
    this.stinger = null;
    this.bug?.remove();
    this.bug = null;
    this.lastLetterbox = null;
  }
}
