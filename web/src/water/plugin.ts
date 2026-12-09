// Late per-frame hook for water scenes (swimming, triathlon). Runs after the director has
// placed the camera: lets the scene drive its own event rigs (underwater tracking, lane
// rail, finish touch), runs the scene's late update and switches the underwater look when
// the camera is below the surface. Without a stage post pipeline (no `stage` plugin) it
// renders water scenes through a small bloom + tone-map chain (post.ts).
import type { App } from '../app';
import type { AppPlugin } from '../core/plugins';
import type { EventScene } from '../core/types';
import { type WaterHost, isWaterHost } from './host';
import { type FallbackPost, createFallbackPost } from './post';

let app: App | null = null;
let host: (EventScene & WaterHost) | null = null;
let post: FallbackPost | null = null;

function dropPost(a: App | null): void {
  if (!post) return;
  a?.stage.setRenderFn(null);
  post.dispose();
  post = null;
}

const plugin: AppPlugin = {
  name: 'water',
  order: 900,
  setup(a) {
    app = a;
  },
  onScene(a, scene) {
    app = a;
    host = isWaterHost(scene) ? scene : null;
    host?.adoptEnvironment?.(a.stage.scene);
    const stagePost = a.plugins.some((p) => p.name === 'stage');
    if (host && !stagePost && !post) {
      try {
        const st = a.stage;
        post = createFallbackPost(st.renderer, st.scene, st.camera, st.tier);
        const p = post;
        st.setRenderFn(() => p.render());
      } catch (err) {
        console.warn('[water] post chain unavailable', err);
        post = null;
      }
    }
  },
  teardownScene(a) {
    host = null;
    dropPost(a);
  },
  update(T, dt) {
    if (!app || !host) return;
    const director = app.director;
    const camera = app.stage.camera;
    const rig = director.requested;
    if (host.directedShot) {
      const shot = director.shot;
      const lane = Number(String(rig).split(':')[1]);
      const byLane = Number.isInteger(lane) ? app.entrants.findIndex((e) => e.info.lane + 1 === lane) : -1;
      // programs name a framing either as a variant or (older plans) only as a label
      if (shot) host.directedShot({ rig: shot.rig, subject: shot.subject, variant: shot.variant ?? shot.label, t0: shot.t0 });
      else host.directedShot(byLane >= 0 ? { rig: director.active, subject: byLane } : null);
    }
    if (host.cameraRig && (director.rig !== rig || host.ownRigs?.includes(rig))) {
      host.cameraRig(rig, T, dt, camera);
    }
    host.lateUpdate?.(T, dt, camera);
    host.water?.updateView(camera, app.stage.sun, [app.stage.sun, app.stage.hemi]);
  },
};

export default plugin;
