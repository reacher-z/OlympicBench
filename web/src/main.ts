// Entry point. The scene is Z-up like MuJoCo: DEFAULT_UP is set before any Object3D
// exists, and the app is loaded only afterwards.
import { Object3D } from 'three/webgpu';
import type { ReadyControl, ReadyInfo } from './app';
import { browserRenderSupport, canRender, showFallback } from './ui/fallback';

Object3D.DEFAULT_UP.set(0, 0, 1);

let control!: ReadyControl;
window.__olyReady = new Promise<ReadyInfo>((resolve, reject) => {
  control = { resolve, reject };
});
window.__olyReady.catch(() => undefined);

/** Fades the inline loading screen (index.html) out. */
function hideBoot(): void {
  const boot = document.getElementById('boot');
  if (!boot) return;
  boot.classList.add('is-done');
  setTimeout(() => boot.remove(), 600);
}
void window.__olyReady.then(hideBoot, hideBoot);

void canRender(browserRenderSupport()).then((ok) => {
  if (!ok) {
    const err = new Error('neither WebGPU nor WebGL 2 is available');
    console.warn('[oly] no renderer backend:', err.message);
    showFallback('unsupported');
    control.reject(err);
    return;
  }
  import('./app')
    .then((m) => m.boot(control))
    .catch((err) => {
      console.error('[oly] boot failed', err);
      showFallback('error', err);
      control.reject(err);
    });
});
