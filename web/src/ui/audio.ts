// Sound control and capture for the shell, independent of how the audio module builds its
// graph: it tracks every AudioContext and every node connected to a context destination,
// so mute can suspend/resume and Record clip can tap the mix. The audio module may also
// call registerAudioOutput(node) explicitly.

const contexts = new Set<BaseAudioContext>();
const outputs = new Map<BaseAudioContext, Set<AudioNode>>();
const listeners = new Set<() => void>();
let installed = false;

export const MUTE_EVENT = 'oly:mute';
const MUTE_KEY = 'oly.muted';

function track(node: AudioNode): void {
  const ctx = node.context;
  contexts.add(ctx);
  let set = outputs.get(ctx);
  if (!set) {
    set = new Set();
    outputs.set(ctx, set);
    ctx.addEventListener?.('statechange', () => listeners.forEach((f) => f()));
    listeners.forEach((f) => f());
  }
  set.add(node);
}

/** Lets the audio module declare its master output explicitly. */
export function registerAudioOutput(node: AudioNode): void {
  track(node);
}

/** Starts tracking connections to AudioContext destinations (idempotent). */
export function installAudioTracking(): void {
  if (installed || typeof AudioNode === 'undefined') return;
  installed = true;
  const connect = AudioNode.prototype.connect as (this: AudioNode, ...args: unknown[]) => unknown;
  AudioNode.prototype.connect = function (this: AudioNode, ...args: unknown[]) {
    const dest = args[0];
    if (typeof AudioDestinationNode !== 'undefined' && dest instanceof AudioDestinationNode) track(this);
    return connect.apply(this, args);
  } as typeof AudioNode.prototype.connect;
}

export function onAudioChange(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function audioContexts(): BaseAudioContext[] {
  return [...contexts];
}

export function preferredMuted(): boolean {
  try {
    return localStorage.getItem(MUTE_KEY) === '1';
  } catch {
    return false;
  }
}

let silentProbe: (() => boolean) | null = null;

/** Lets the audio module report its own muted / locked state to the shell. */
export function setSilentProbe(fn: () => boolean): void {
  silentProbe = fn;
  listeners.forEach((f) => f());
}

/** Tells the shell the sound state changed (the audio module's own mute or unlock). */
export function notifyAudioChange(): void {
  listeners.forEach((f) => f());
}

/** True when there is no running audio (no context yet, suspended, or muted). */
export function isSilent(): boolean {
  const list = audioContexts();
  if (!list.length || list.every((c) => c.state !== 'running')) return true;
  return silentProbe?.() ?? false;
}

export async function setMuted(muted: boolean): Promise<void> {
  try {
    localStorage.setItem(MUTE_KEY, muted ? '1' : '0');
  } catch {
    /* storage unavailable */
  }
  window.dispatchEvent(new CustomEvent(MUTE_EVENT, { detail: { muted } }));
  for (const c of audioContexts()) {
    const ac = c as AudioContext;
    try {
      if (muted && ac.state === 'running') await ac.suspend?.();
      else if (!muted && ac.state === 'suspended') await ac.resume?.();
    } catch {
      /* closed contexts */
    }
  }
  listeners.forEach((f) => f());
}

/** Taps every tracked output into one MediaStream per context; returns tracks + an undo. */
export function tapAudio(): { tracks: MediaStreamTrack[]; release(): void } {
  const undo: (() => void)[] = [];
  const tracks: MediaStreamTrack[] = [];
  for (const [ctx, nodes] of outputs) {
    const ac = ctx as AudioContext;
    if (typeof ac.createMediaStreamDestination !== 'function' || ac.state === 'closed') continue;
    const dest = ac.createMediaStreamDestination();
    for (const n of nodes) {
      try {
        n.connect(dest);
        undo.push(() => {
          try {
            n.disconnect(dest);
          } catch {
            /* already gone */
          }
        });
      } catch {
        /* node from a closed graph */
      }
    }
    tracks.push(...dest.stream.getAudioTracks());
  }
  return { tracks, release: () => undo.forEach((f) => f()) };
}
