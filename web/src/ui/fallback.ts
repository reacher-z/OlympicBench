// What the viewer shows when it cannot run: a browser with neither WebGPU nor WebGL 2, or a boot error.
// The panel replaces the loading screen with a poster of the requested event and links to the
// leaderboard and the event page, so a shared replay link still leads somewhere useful.

const SITE = 'https://olympicbench.com';
const EVENT_ID = /^[a-z0-9_]{2,40}$/;

export interface RenderSupportDeps {
  /** returns a WebGL 2 context for a fresh canvas, or null */
  webgl2: () => WebGL2RenderingContext | null;
  /** navigator.gpu, when the browser exposes WebGPU */
  gpu: { requestAdapter(): Promise<unknown> } | undefined;
}

/**
 * True when three.js' WebGPURenderer can start: it uses WebGPU when an adapter exists and falls back
 * to WebGL 2 otherwise. WebGL 2 is checked first because it is synchronous and cheap.
 */
export async function canRender(deps: RenderSupportDeps): Promise<boolean> {
  try {
    const gl = deps.webgl2();
    if (gl) {
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      return true;
    }
  } catch {
    // treated as unavailable
  }
  try {
    if (deps.gpu && (await deps.gpu.requestAdapter())) return true;
  } catch {
    // treated as unavailable
  }
  return false;
}

export function browserRenderSupport(): RenderSupportDeps {
  return {
    webgl2: () => document.createElement('canvas').getContext('webgl2'),
    gpu: (navigator as Navigator & { gpu?: RenderSupportDeps['gpu'] }).gpu,
  };
}

/** Event id from the viewer's hash state (`#e=<id>&...`), validated so it is safe in a path. */
export function eventFromHash(hash: string): string | null {
  const id = new URLSearchParams(hash.replace(/^#/, '')).get('e');
  return id && EVENT_ID.test(id) ? id : null;
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text) node.textContent = text;
  return node;
}

function link(label: string, href: string, primary = false): HTMLAnchorElement {
  const a = el('a', primary ? 'oly-fb-btn is-primary' : 'oly-fb-btn', label);
  a.href = href;
  return a;
}

export function showFallback(kind: 'unsupported' | 'error', err?: unknown): void {
  document.getElementById('boot')?.remove();
  const event = eventFromHash(location.hash);

  const panel = el('section', 'oly-fb');
  panel.setAttribute('role', 'alert');
  const card = el('div', 'oly-fb-card');
  if (event) {
    const poster = el('img', 'oly-fb-poster');
    poster.src = `thumbs/${event}.jpg`;
    poster.alt = '';
    poster.onerror = () => poster.remove();
    card.append(poster);
  }

  const body = el('div', 'oly-fb-body');
  body.append(el('p', 'oly-fb-kicker', 'OlympicBench replay'));
  if (kind === 'unsupported') {
    body.append(
      el('h1', 'oly-fb-title', 'This browser cannot run the 3D replay'),
      el(
        'p',
        'oly-fb-text',
        'The viewer renders with WebGPU or WebGL 2, and neither is available here. Current Chrome, Edge, Safari and Firefox support them with hardware acceleration turned on.',
      ),
    );
  } else {
    body.append(
      el('h1', 'oly-fb-title', 'The replay viewer could not start'),
      el('p', 'oly-fb-text', 'Reloading usually fixes it. The scores and event pages are on the website.'),
    );
  }

  const actions = el('div', 'oly-fb-actions');
  if (kind === 'error') {
    const reload = el('button', 'oly-fb-btn is-primary', 'Reload');
    reload.type = 'button';
    reload.onclick = () => location.reload();
    actions.append(reload);
  }
  actions.append(
    link(event ? 'Event page' : 'All events', event ? `${SITE}/events/${event}/` : `${SITE}/events/`, kind === 'unsupported'),
    link('Leaderboard', `${SITE}/leaderboard/`),
  );
  body.append(actions);

  if (kind === 'error' && err !== undefined) {
    const details = el('details', 'oly-fb-details');
    details.append(el('summary', undefined, 'Error details'), el('code', undefined, (err as Error)?.message ?? String(err)));
    body.append(details);
  }

  card.append(body);
  panel.append(card);
  document.getElementById('overlay')?.append(panel);
}
