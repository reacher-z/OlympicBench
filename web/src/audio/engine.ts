// WebAudio engine: one AudioContext created on the first user gesture, a master chain
// (gain -> soft compressor -> destination) with a synthesized stadium reverb send, the
// crowd bed, and a mute switch remembered per browser.
import { type Bank, CrowdBed, type Mix, type PlayOptions, type SoundName, makeBank, playSound } from './synth';

const MUTE_KEY = 'oly.audio.muted';

function readMuted(): boolean {
  try {
    return localStorage.getItem(MUTE_KEY) === '1';
  } catch {
    return false;
  }
}

function writeMuted(m: boolean): void {
  try {
    localStorage.setItem(MUTE_KEY, m ? '1' : '0');
  } catch {
    /* storage unavailable: the switch still works for this page */
  }
}

export interface AudioGraph {
  ctx: BaseAudioContext;
  bank: Bank;
  mix: Mix;
  master: GainNode;
}

/** Builds the master chain and reverb on any context (live or offline). */
export function buildGraph(ctx: BaseAudioContext, bank = makeBank(ctx)): AudioGraph {
  const master = ctx.createGain();
  master.gain.value = 0.8;
  const comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -14;
  comp.knee.value = 10;
  comp.ratio.value = 4;
  comp.attack.value = 0.002;
  comp.release.value = 0.25;
  master.connect(comp).connect(ctx.destination);
  const dry = ctx.createGain();
  dry.connect(master);
  const wet = ctx.createGain();
  wet.gain.value = 0.55;
  const verb = ctx.createConvolver();
  verb.normalize = true;
  verb.buffer = bank.impulse;
  const verbHp = ctx.createBiquadFilter();
  verbHp.type = 'highpass';
  verbHp.frequency.value = 120;
  wet.connect(verbHp).connect(verb).connect(master);
  return { ctx, bank, mix: { dry, wet }, master };
}

type Listener = (muted: boolean) => void;

export class AudioEngine {
  private graph: AudioGraph | null = null;
  private bed: CrowdBed | null = null;
  private _muted = readMuted();
  private readonly listeners = new Set<Listener>();
  private excitement = 0.3;
  private pending: Promise<void> | null = null;

  get unlocked(): boolean {
    return this.graph !== null && (this.graph.ctx as AudioContext).state === 'running';
  }

  get muted(): boolean {
    return this._muted;
  }

  get context(): BaseAudioContext | null {
    return this.graph?.ctx ?? null;
  }

  /** Creates / resumes the AudioContext. Call from a user gesture handler. */
  unlock(): Promise<void> {
    if (this.graph) {
      const ctx = this.graph.ctx as AudioContext;
      return ctx.state === 'suspended' ? ctx.resume() : Promise.resolve();
    }
    if (this.pending) return this.pending;
    const Ctor = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return Promise.resolve();
    const ctx = new Ctor({ latencyHint: 'interactive' });
    this.graph = buildGraph(ctx);
    this.graph.master.gain.value = this._muted ? 0 : 0.8;
    this.bed = new CrowdBed(ctx, this.graph.bank, this.graph.mix);
    this.bed.set(this.excitement, 2);
    this.pending = ctx.resume().finally(() => {
      this.pending = null;
    });
    return this.pending;
  }

  setMuted(m: boolean): void {
    if (m === this._muted) return;
    this._muted = m;
    writeMuted(m);
    if (this.graph) {
      const t = this.graph.ctx.currentTime;
      this.graph.master.gain.cancelScheduledValues(t);
      this.graph.master.gain.setTargetAtTime(m ? 0 : 0.8, t, 0.04);
    }
    for (const fn of this.listeners) fn(m);
  }

  toggleMute(): boolean {
    this.setMuted(!this._muted);
    return this._muted;
  }

  onMute(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  /** Plays a sound `delay` seconds from now (no-op until unlocked). */
  play(name: SoundName, delay = 0, opts: PlayOptions = {}): void {
    if (!this.unlocked || !this.graph) return;
    const { ctx, bank, mix } = this.graph;
    playSound(ctx, bank, mix, name, ctx.currentTime + 0.005 + Math.max(0, delay), opts);
  }

  /** Crowd bed loudness / brightness, 0 (hushed) .. 1 (roaring). */
  setExcitement(x: number, seconds = 0.6): void {
    this.excitement = x;
    this.bed?.set(x, seconds);
  }

  dispose(): void {
    this.bed?.stop();
    this.bed = null;
    const ctx = this.graph?.ctx as AudioContext | undefined;
    this.graph = null;
    void ctx?.close?.();
  }
}
