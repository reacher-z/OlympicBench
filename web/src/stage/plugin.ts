// Stage plugin: night stadium / aquatics / velodrome / dusk venues, atmosphere, environment
// lighting and the post pipeline, hooked into the app without touching app.ts.
import type { AppPlugin } from '../core/plugins';
import { StageRuntime } from './runtime';

let runtime: StageRuntime | null = null;

/** The live stage runtime (venue, post pipeline, atmosphere), once the app has set up. */
export function stageRuntime(): StageRuntime | null {
  return runtime;
}

const plugin: AppPlugin = {
  name: 'stage',
  order: 10,
  setup(app) {
    runtime = new StageRuntime(app.stage);
  },
  async onScene(_app, scene, entrants) {
    await runtime?.buildVenue(scene, entrants);
  },
  teardownScene() {
    runtime?.disposeVenue();
  },
  update(T, dt) {
    runtime?.update(T, dt);
  },
};

export default plugin;
