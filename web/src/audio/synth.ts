// Synthesized one-shot sounds for the broadcast: starter's gun crack, electronic start
// horn, countdown beeps, official's whistle, crowd roar, applause, groan, water splash,
// sand thud, mat thud and javelin whoosh. Each voice is built from oscillators, noise
// buffers and filters on the given context and routed to a dry and a reverb send.
import { applause, crowdLoop, pinkNoise, stadiumImpulse, whiteNoise } from './dsp';

export type SoundName =
  | 'gun'
  | 'horn'
  | 'beep'
  | 'beepGo'
  | 'whistle'
  | 'roar'
  | 'applause'
  | 'groan'
  | 'splash'
  | 'sand'
  | 'thud'
  | 'whoosh';

export const SOUND_NAMES: readonly SoundName[] = [
  'gun',
  'horn',
  'beep',
  'beepGo',
  'whistle',
  'roar',
  'applause',
  'groan',
  'splash',
  'sand',
  'thud',
  'whoosh',
];

/** Shared buffers, computed once per context. */
export interface Bank {
  noise: AudioBuffer;
  pink: AudioBuffer;
  crowd: AudioBuffer;
  claps: AudioBuffer;
  impulse: AudioBuffer;
}

function stereo(ctx: BaseAudioContext, data: [Float32Array, Float32Array] | Float32Array): AudioBuffer {
  const chans = Array.isArray(data) ? data : [data];
  const buf = ctx.createBuffer(chans.length, chans[0].length, ctx.sampleRate);
  chans.forEach((c, i) => buf.copyToChannel(c as Float32Array<ArrayBuffer>, i));
  return buf;
}

export function makeBank(ctx: BaseAudioContext): Bank {
  const sr = ctx.sampleRate;
  return {
    noise: stereo(ctx, whiteNoise(Math.floor(sr * 2), 3)),
    pink: stereo(ctx, [pinkNoise(Math.floor(sr * 4), 5), pinkNoise(Math.floor(sr * 4), 6)]),
    crowd: stereo(ctx, crowdLoop(sr, 5, 11)),
    claps: stereo(ctx, applause(sr, 6, 1400, 23)),
    impulse: stereo(ctx, stadiumImpulse(sr, 3.2, 7)),
  };
}

/** Where a voice goes: `dry` to the master, `wet` into the stadium reverb. */
export interface Mix {
  dry: AudioNode;
  wet: AudioNode;
}

export interface PlayOptions {
  /** linear gain multiplier */
  gain?: number;
  /** stereo position -1..1 */
  pan?: number;
}

type Voice = (ctx: BaseAudioContext, bank: Bank, out: AudioNode, wet: AudioNode, t: number, g: number) => void;

function env(ctx: BaseAudioContext, t: number, points: [number, number][], into: AudioNode): GainNode {
  const g = ctx.createGain();
  g.gain.setValueAtTime(0, t);
  for (const [dt, v] of points) g.gain.linearRampToValueAtTime(v, t + dt);
  g.connect(into);
  return g;
}

function expEnv(ctx: BaseAudioContext, t: number, peak: number, attack: number, decay: number, into: AudioNode): GainNode {
  const g = ctx.createGain();
  g.gain.setValueAtTime(0, t);
  g.gain.linearRampToValueAtTime(peak, t + attack);
  g.gain.setTargetAtTime(0, t + attack, decay);
  g.connect(into);
  return g;
}

function noise(ctx: BaseAudioContext, buf: AudioBuffer, t: number, dur: number, offset = 0, rate = 1): AudioBufferSourceNode {
  const s = ctx.createBufferSource();
  s.buffer = buf;
  s.loop = true;
  s.playbackRate.value = rate;
  s.start(t, offset % buf.duration);
  s.stop(t + dur);
  return s;
}

function filter(ctx: BaseAudioContext, type: BiquadFilterType, f: number, q = 0.707): BiquadFilterNode {
  const b = ctx.createBiquadFilter();
  b.type = type;
  b.frequency.value = f;
  b.Q.value = q;
  return b;
}

function sendTo(node: AudioNode, ...dests: AudioNode[]): void {
  for (const d of dests) node.connect(d);
}

// --- voices -----------------------------------------------------------------------------

const gun: Voice = (ctx, bank, out, wet, t, g) => {
  // starting pistol as the broadcast mic across the track hears it: one compact report that
  // sits under the crowd, not a close-up movie gunshot. No ultra-bright click and no
  // discrete slap echoes (together they read as a camera shutter); the stadium answers
  // through the shared reverb send and one soft, diffuse return from the far stand.
  const crack = filter(ctx, 'bandpass', 2300, 0.7);
  const crackEnv = expEnv(ctx, t, 0.5 * g, 0.0012, 0.009, out);
  crack.connect(crackEnv);
  noise(ctx, bank.noise, t, 0.06, 0.13).connect(crack);
  // report body: lower and a little rounder, carried into the room
  const body = filter(ctx, 'lowpass', 1700, 0.6);
  const bodyEnv = expEnv(ctx, t, 0.42 * g, 0.002, 0.04, out);
  body.connect(bodyEnv);
  const bodySend = ctx.createGain();
  bodySend.gain.value = 0.6;
  bodyEnv.connect(bodySend).connect(wet);
  noise(ctx, bank.noise, t, 0.25, 0.71).connect(body);
  // light low thump
  const o = ctx.createOscillator();
  o.frequency.setValueAtTime(130, t);
  o.frequency.exponentialRampToValueAtTime(48, t + 0.07);
  const thump = expEnv(ctx, t, 0.22 * g, 0.003, 0.035, out);
  o.connect(thump);
  o.start(t);
  o.stop(t + 0.25);
  // far-stand return: dark, smeared over ~0.5 s, reverb only
  const far = filter(ctx, 'lowpass', 800, 0.5);
  const farEnv = env(ctx, t + 0.16, [[0.08, 0.06 * g], [0.55, 0]], wet);
  far.connect(farEnv);
  noise(ctx, bank.noise, t + 0.16, 0.6, 0.37).connect(far);
};

const horn: Voice = (ctx, _bank, out, wet, t, g) => {
  // electronic start horn: two detuned square/saw partials, a fifth apart, through a cabinet band
  const band = filter(ctx, 'bandpass', 1300, 0.9);
  const shape = filter(ctx, 'lowpass', 3600, 0.7);
  band.connect(shape);
  const e = env(ctx, t, [[0.008, 0.55 * g], [0.6, 0.5 * g], [0.66, 0]], out);
  shape.connect(e);
  e.connect(wet);
  for (const [f, type] of [
    [622, 'square'],
    [933, 'sawtooth'],
    [626, 'sawtooth'],
  ] as const) {
    const o = ctx.createOscillator();
    o.type = type;
    o.frequency.value = f;
    o.connect(band);
    o.start(t);
    o.stop(t + 0.7);
  }
};

function beepAt(ctx: BaseAudioContext, out: AudioNode, wet: AudioNode, t: number, f: number, dur: number, g: number): void {
  const e = env(ctx, t, [[0.004, 0.42 * g], [dur - 0.01, 0.4 * g], [dur, 0]], out);
  e.connect(wet);
  const o = ctx.createOscillator();
  o.type = 'sine';
  o.frequency.value = f;
  const o2 = ctx.createOscillator();
  o2.type = 'square';
  o2.frequency.value = f;
  const g2 = ctx.createGain();
  g2.gain.value = 0.12;
  o.connect(e);
  o2.connect(g2).connect(e);
  for (const x of [o, o2]) {
    x.start(t);
    x.stop(t + dur + 0.02);
  }
}

const beep: Voice = (ctx, _bank, out, wet, t, g) => beepAt(ctx, out, wet, t, 880, 0.14, g);
const beepGo: Voice = (ctx, _bank, out, wet, t, g) => beepAt(ctx, out, wet, t, 1320, 0.62, g);

const whistle: Voice = (ctx, bank, out, wet, t, g) => {
  // pea whistle: ~2.9 kHz tone, trilled by the pea (~32 Hz), with breath noise
  const o = ctx.createOscillator();
  o.frequency.value = 2900;
  const trill = ctx.createOscillator();
  trill.frequency.value = 32;
  const trillDepth = ctx.createGain();
  trillDepth.gain.value = 120;
  trill.connect(trillDepth).connect(o.frequency);
  const am = ctx.createGain();
  am.gain.value = 0.7;
  const amDepth = ctx.createGain();
  amDepth.gain.value = 0.3;
  trill.connect(amDepth).connect(am.gain);
  const e = env(ctx, t, [[0.02, 0.22 * g], [0.38, 0.2 * g], [0.46, 0]], out);
  e.connect(wet);
  o.connect(am).connect(e);
  const breath = filter(ctx, 'bandpass', 2900, 3);
  const be = env(ctx, t, [[0.02, 0.18 * g], [0.38, 0.12 * g], [0.46, 0]], out);
  breath.connect(be);
  noise(ctx, bank.noise, t, 0.5, 1.1).connect(breath);
  for (const x of [o, trill]) {
    x.start(t);
    x.stop(t + 0.5);
  }
};

const roar: Voice = (ctx, bank, out, wet, t, g) => {
  // a swell of many voices: the murmur loop sped up and opened up, over a pink-noise surge
  const lp = filter(ctx, 'lowpass', 1200, 0.5);
  lp.frequency.setValueAtTime(900, t);
  lp.frequency.linearRampToValueAtTime(4200, t + 0.5);
  lp.frequency.setTargetAtTime(1600, t + 1.2, 1.2);
  const e = env(ctx, t, [[0.45, 0.85 * g], [1.4, 0.75 * g], [4.6, 0]], out);
  sendTo(lp, e);
  e.connect(wet);
  noise(ctx, bank.crowd, t, 4.6, 0.7, 1.18).connect(lp);
  const surge = filter(ctx, 'bandpass', 900, 0.6);
  const se = env(ctx, t, [[0.5, 0.5 * g], [1.5, 0.35 * g], [4.2, 0]], out);
  surge.connect(se);
  se.connect(wet);
  noise(ctx, bank.pink, t, 4.2, 0.3).connect(surge);
};

const applauseVoice: Voice = (ctx, bank, out, wet, t, g) => {
  const e = env(ctx, t, [[0.3, 0.9 * g], [3.5, 0.7 * g], [5.8, 0]], out);
  e.connect(wet);
  noise(ctx, bank.claps, t, 5.8, 0).connect(e);
};

const groan: Voice = (ctx, bank, out, wet, t, g) => {
  const bp = filter(ctx, 'bandpass', 620, 1.4);
  bp.frequency.setValueAtTime(620, t);
  bp.frequency.exponentialRampToValueAtTime(260, t + 1.3);
  const e = env(ctx, t, [[0.18, 1.1 * g], [0.9, 0.8 * g], [1.6, 0]], out);
  bp.connect(e);
  e.connect(wet);
  noise(ctx, bank.crowd, t, 1.7, 2.1, 0.85).connect(bp);
};

const splash: Voice = (ctx, bank, out, wet, t, g) => {
  // impact sheet: bright noise closing to a low wash
  const lp = filter(ctx, 'lowpass', 7000, 0.6);
  lp.frequency.setValueAtTime(7000, t);
  lp.frequency.exponentialRampToValueAtTime(700, t + 0.55);
  const e = env(ctx, t, [[0.01, 0.8 * g], [0.12, 0.45 * g], [0.8, 0]], out);
  lp.connect(e);
  e.connect(wet);
  noise(ctx, bank.noise, t, 0.85, 0.53).connect(lp);
  // bubbles: short downward-chirping sines
  for (let k = 0; k < 7; k++) {
    const tk = t + 0.03 + k * 0.045 + ((k * 37) % 11) * 0.004;
    const o = ctx.createOscillator();
    const f0 = 380 + ((k * 151) % 420);
    o.frequency.setValueAtTime(f0, tk);
    o.frequency.exponentialRampToValueAtTime(f0 * 1.9, tk + 0.04);
    const be = expEnv(ctx, tk, 0.12 * g, 0.002, 0.015, out);
    o.connect(be);
    o.start(tk);
    o.stop(tk + 0.09);
  }
};

const sand: Voice = (ctx, bank, out, wet, t, g) => {
  // body hitting the pit: dull thump, a granular crunch and a spray of sand
  const o = ctx.createOscillator();
  o.frequency.setValueAtTime(95, t);
  o.frequency.exponentialRampToValueAtTime(48, t + 0.16);
  const th = expEnv(ctx, t, 0.85 * g, 0.004, 0.06, out);
  o.connect(th);
  o.start(t);
  o.stop(t + 0.45);
  const crunch = filter(ctx, 'lowpass', 1100, 0.8);
  const ce = expEnv(ctx, t, 0.55 * g, 0.003, 0.07, out);
  crunch.connect(ce);
  ce.connect(wet);
  noise(ctx, bank.noise, t, 0.4, 0.91).connect(crunch);
  const spray = filter(ctx, 'highpass', 2600, 0.6);
  const sp = env(ctx, t, [[0.03, 0.16 * g], [0.32, 0]], out);
  spray.connect(sp);
  noise(ctx, bank.noise, t, 0.36, 1.37).connect(spray);
};

const thud: Voice = (ctx, bank, out, wet, t, g) => {
  // landing on the high-jump mat: soft, airy, low
  const o = ctx.createOscillator();
  o.frequency.setValueAtTime(70, t);
  o.frequency.exponentialRampToValueAtTime(40, t + 0.2);
  const th = expEnv(ctx, t, 0.7 * g, 0.006, 0.08, out);
  o.connect(th);
  o.start(t);
  o.stop(t + 0.5);
  const air = filter(ctx, 'bandpass', 500, 0.7);
  const ae = env(ctx, t, [[0.02, 0.3 * g], [0.35, 0]], out);
  air.connect(ae);
  ae.connect(wet);
  noise(ctx, bank.noise, t, 0.4, 0.21).connect(air);
};

const whoosh: Voice = (ctx, bank, out, wet, t, g) => {
  // spear cutting the air past the camera: swept band of noise, panned across
  const bp = filter(ctx, 'bandpass', 400, 1.6);
  bp.frequency.setValueAtTime(380, t);
  bp.frequency.exponentialRampToValueAtTime(2300, t + 0.18);
  bp.frequency.exponentialRampToValueAtTime(650, t + 0.6);
  const pan = ctx.createStereoPanner();
  pan.pan.setValueAtTime(-0.7, t);
  pan.pan.linearRampToValueAtTime(0.7, t + 0.6);
  const e = env(ctx, t, [[0.16, 1.6 * g], [0.62, 0]], out);
  bp.connect(pan).connect(e);
  e.connect(wet);
  noise(ctx, bank.pink, t, 0.7, 1.9).connect(bp);
};

const VOICES: Record<SoundName, Voice> = {
  gun,
  horn,
  beep,
  beepGo,
  whistle,
  roar,
  applause: applauseVoice,
  groan,
  splash,
  sand,
  thud,
  whoosh,
};

/** Schedules sound `name` at context time `t`. */
export function playSound(ctx: BaseAudioContext, bank: Bank, mix: Mix, name: SoundName, t: number, opts: PlayOptions = {}): void {
  const g = opts.gain ?? 1;
  let out: AudioNode = mix.dry;
  if (opts.pan) {
    const p = ctx.createStereoPanner();
    p.pan.value = Math.max(-1, Math.min(1, opts.pan));
    p.connect(mix.dry);
    out = p;
  }
  VOICES[name](ctx, bank, out, mix.wet, t, g);
}

/** Looping crowd bed whose loudness and brightness follow `excitement` (0..1). */
export class CrowdBed {
  private readonly murmur: AudioBufferSourceNode;
  private readonly air: AudioBufferSourceNode;
  private readonly tone: BiquadFilterNode;
  private readonly level: GainNode;

  constructor(
    private readonly ctx: BaseAudioContext,
    bank: Bank,
    mix: Mix,
  ) {
    this.tone = filter(ctx, 'lowpass', 1600, 0.5);
    this.level = ctx.createGain();
    this.level.gain.value = 0;
    this.murmur = ctx.createBufferSource();
    this.murmur.buffer = bank.crowd;
    this.murmur.loop = true;
    this.air = ctx.createBufferSource();
    this.air.buffer = bank.pink;
    this.air.loop = true;
    const airLp = filter(ctx, 'lowpass', 700, 0.5);
    const airGain = ctx.createGain();
    airGain.gain.value = 0.25;
    this.murmur.connect(this.tone);
    this.air.connect(airLp).connect(airGain).connect(this.tone);
    this.tone.connect(this.level);
    this.level.connect(mix.dry);
    const send = ctx.createGain();
    send.gain.value = 0.35;
    this.level.connect(send).connect(mix.wet);
    this.murmur.start();
    this.air.start(0, 1.3);
  }

  /** Eases the bed toward an excitement level over ~`seconds`. */
  set(excitement: number, seconds = 0.6): void {
    const x = Math.max(0, Math.min(1, excitement));
    const t = this.ctx.currentTime;
    this.level.gain.setTargetAtTime(0.06 + 0.5 * x * x + 0.12 * x, t, seconds / 3);
    this.tone.frequency.setTargetAtTime(900 + 4200 * x, t, seconds / 3);
  }

  stop(): void {
    try {
      this.murmur.stop();
      this.air.stop();
    } catch {
      /* already stopped */
    }
    this.level.disconnect();
  }
}
