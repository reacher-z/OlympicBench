// Pure sample generators for the synthesized stadium sound: seeded noise, a stereo
// stadium impulse response, a seamless crowd-murmur loop and an applause bed. No audio
// files are shipped; every buffer is computed here once per AudioContext.

/** Small fast seeded PRNG (mulberry32) returning floats in [0, 1). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** White noise in [-1, 1]. */
export function whiteNoise(n: number, seed: number): Float32Array {
  const r = rng(seed);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = r() * 2 - 1;
  return out;
}

/** Pink-ish noise (Paul Kellet's economy filter), normalised to peak 1. */
export function pinkNoise(n: number, seed: number): Float32Array {
  const r = rng(seed);
  const out = new Float32Array(n);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  for (let i = 0; i < n; i++) {
    const w = r() * 2 - 1;
    b0 = 0.99765 * b0 + w * 0.099046;
    b1 = 0.963 * b1 + w * 0.2965164;
    b2 = 0.57 * b2 + w * 1.0526913;
    out[i] = b0 + b1 + b2 + w * 0.1848;
  }
  return normalise(out, 1);
}

export function normalise(x: Float32Array, peak: number): Float32Array {
  let m = 0;
  for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i]));
  if (m > 0) for (let i = 0; i < x.length; i++) x[i] *= peak / m;
  return x;
}

/** One-pole low-pass in place (cutoff in Hz). */
export function lowpass(x: Float32Array, sampleRate: number, cutoff: number): Float32Array {
  const a = Math.exp((-2 * Math.PI * cutoff) / sampleRate);
  let y = 0;
  for (let i = 0; i < x.length; i++) {
    y = (1 - a) * x[i] + a * y;
    x[i] = y;
  }
  return x;
}

/**
 * Stereo impulse response of an open stadium bowl: discrete early slaps off the stands
 * (left/right offset), then a dense exponentially decaying, progressively darker tail.
 */
export function stadiumImpulse(sampleRate: number, seconds = 3.2, seed = 7): [Float32Array, Float32Array] {
  const n = Math.max(1, Math.floor(sampleRate * seconds));
  const chans: [Float32Array, Float32Array] = [new Float32Array(n), new Float32Array(n)];
  for (let c = 0; c < 2; c++) {
    const r = rng(seed + c * 101);
    const x = chans[c];
    // dense tail: decaying noise whose high end dies faster (two bands blended)
    let lp = 0;
    for (let i = 0; i < n; i++) {
      const t = i / sampleRate;
      const w = r() * 2 - 1;
      lp = 0.86 * lp + 0.14 * w;
      const onset = Math.min(1, t / 0.035);
      const bright = Math.exp(-t / 0.35);
      const body = Math.exp(-t / 0.8);
      x[i] = onset * (w * bright * 0.5 + lp * body * 1.6);
    }
    // early reflections: stands at 40-110 m give 0.12-0.65 s round trips
    const slaps = [0.13, 0.21, 0.29, 0.38, 0.47, 0.61];
    for (let k = 0; k < slaps.length; k++) {
      const t0 = slaps[k] + (c === 0 ? 0.0 : 0.017) + (r() - 0.5) * 0.01;
      const g = 0.55 * Math.exp(-t0 / 0.45) * (0.7 + 0.3 * r());
      const i0 = Math.floor(t0 * sampleRate);
      const len = Math.floor(0.012 * sampleRate);
      for (let i = 0; i < len && i0 + i < n; i++) x[i0 + i] += g * (r() * 2 - 1) * Math.exp(-i / (len * 0.3));
    }
    normalise(x, 0.9);
  }
  return chans;
}

/**
 * Seamless crowd-murmur loop: many talkers modelled as formant-shaped noise with slow,
 * independent amplitude envelopes; the loop ends crossfade into its start.
 */
export function crowdLoop(sampleRate: number, seconds = 6, seed = 11): [Float32Array, Float32Array] {
  const n = Math.floor(sampleRate * seconds);
  const out: [Float32Array, Float32Array] = [new Float32Array(n), new Float32Array(n)];
  const r = rng(seed);
  for (let c = 0; c < 2; c++) {
    const base = pinkNoise(n, seed + 17 + c);
    const x = out[c];
    // 14 voice clusters, each a band (two cascaded one-poles around a formant) with a syllabic envelope
    for (let v = 0; v < 14; v++) {
      const f = 280 + 1400 * r();
      const rate = 2.5 + 3.5 * r();
      const ph = r() * Math.PI * 2;
      const g = 0.4 + 0.6 * r();
      const a1 = Math.exp((-2 * Math.PI * f * 1.6) / sampleRate);
      const a2 = Math.exp((-2 * Math.PI * f * 0.6) / sampleRate);
      let y1 = 0;
      let y2 = 0;
      const noise = whiteNoise(n, seed + 1000 + v * 7 + c * 131);
      for (let i = 0; i < n; i++) {
        y1 = (1 - a1) * noise[i] + a1 * y1;
        y2 = (1 - a2) * noise[i] + a2 * y2;
        const band = y1 - y2;
        const t = i / sampleRate;
        // envelope period divides the loop length so it wraps cleanly
        const cyc = Math.round(rate * seconds) / seconds;
        const env = Math.max(0, Math.sin(2 * Math.PI * cyc * t + ph)) ** 1.5;
        x[i] += band * env * g;
      }
    }
    for (let i = 0; i < n; i++) x[i] = x[i] * 0.8 + base[i] * 0.12;
    // wrap: crossfade the last 0.25 s into the first
    const xf = Math.floor(0.25 * sampleRate);
    for (let i = 0; i < xf; i++) {
      const k = i / xf;
      x[i] = x[i] * k + x[n - xf + i] * (1 - k);
    }
    normalise(x, 0.8);
  }
  // the crossfaded head continues where the dropped tail began, so the loop is seamless
  const keep = n - Math.floor(0.25 * sampleRate);
  return [out[0].slice(0, keep), out[1].slice(0, keep)];
}

/** Applause: thousands of individual claps (short band-passed bursts) at a given density. */
export function applause(sampleRate: number, seconds: number, clapsPerSecond: number, seed = 23): [Float32Array, Float32Array] {
  const n = Math.floor(sampleRate * seconds);
  const out: [Float32Array, Float32Array] = [new Float32Array(n), new Float32Array(n)];
  const r = rng(seed);
  const claps = Math.floor(clapsPerSecond * seconds);
  const len = Math.floor(0.018 * sampleRate);
  for (let k = 0; k < claps; k++) {
    const t = r() * seconds;
    // density thins out over the second half (people stop clapping)
    if (r() > Math.min(1, 1.6 * (1 - t / seconds) + 0.15)) continue;
    const i0 = Math.floor(t * sampleRate);
    const pan = r();
    const g = 0.3 + 0.7 * r() * r();
    const tone = 0.3 + 0.6 * r();
    let lp = 0;
    for (let i = 0; i < len && i0 + i < n; i++) {
      const w = r() * 2 - 1;
      lp = tone * lp + (1 - tone) * w;
      const s = (w - lp) * g * Math.exp(-i / (len * 0.22));
      out[0][i0 + i] += s * (1 - pan);
      out[1][i0 + i] += s * pan;
    }
  }
  normalise(out[0], 0.8);
  normalise(out[1], 0.8);
  return out;
}
