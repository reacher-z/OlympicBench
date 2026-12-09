// Pointer input for the user orbit rig: drag to orbit around the action, wheel / pinch-free
// two-finger scroll to zoom. Writes into an OrbitInput that the orbit rig reads; with no
// input the orbit stays the deterministic slow auto-rotation.
import type { OrbitInput } from './rigs';

export class OrbitPointer {
  enabled = false;
  private dragging = false;
  private lastX = 0;
  private lastY = 0;
  private readonly off: (() => void)[] = [];

  constructor(
    el: HTMLElement,
    /** orbit state written by drag/wheel (swapped when the scene changes) */
    public input: OrbitInput,
  ) {
    const on = <K extends keyof HTMLElementEventMap>(type: K, fn: (e: HTMLElementEventMap[K]) => void, opts?: AddEventListenerOptions) => {
      el.addEventListener(type, fn as EventListener, opts);
      this.off.push(() => el.removeEventListener(type, fn as EventListener, opts));
    };
    on('pointerdown', (e) => {
      if (!this.enabled || e.button !== 0) return;
      this.dragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      el.setPointerCapture?.(e.pointerId);
    });
    on('pointermove', (e) => {
      if (!this.enabled || !this.dragging) return;
      const h = Math.max(1, el.clientHeight);
      this.input.az -= ((e.clientX - this.lastX) / h) * 2.6;
      this.input.el += ((e.clientY - this.lastY) / h) * 1.8;
      this.input.el = Math.min(1.2, Math.max(-0.3, this.input.el));
      this.lastX = e.clientX;
      this.lastY = e.clientY;
    });
    const end = (e: PointerEvent) => {
      this.dragging = false;
      el.releasePointerCapture?.(e.pointerId);
    };
    on('pointerup', end);
    on('pointercancel', end);
    on(
      'wheel',
      (e) => {
        if (!this.enabled) return;
        e.preventDefault();
        this.input.zoom = Math.min(4, Math.max(0.25, this.input.zoom * Math.exp(e.deltaY * 0.0012)));
      },
      { passive: false },
    );
  }

  dispose(): void {
    this.off.forEach((f) => f());
    this.off.length = 0;
  }
}
