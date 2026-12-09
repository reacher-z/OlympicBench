// Robot plugin: shared materials at the stage tier, team logos before replays load, demo
// liveries (livery=demo) after each scene build, a reflection probe fallback for the
// robot's metals, and the look-dev camera/lighting presets (look=...).
import type { App } from '../app';
import { type AppPlugin, discoverPlugins } from '../core/plugins';
import type { Entrant } from '../entrants/entrant';
import { loadLogos } from '../teams/logos';
import { demoTeamFor, liveryMode } from '../teams/registry';
import { stadiumProbe } from './env';
import { type LookParams, LookStage, applyLook, parseLook } from './lookdev';
import { applyLivery, robotKit } from './rig';

let app: App | null = null;
let entrants: Entrant[] = [];
let look: LookParams | null = null;
let lookStage: LookStage | null = null;
let probeOwned = false;

const plugin: AppPlugin = {
  name: 'robot',
  order: 20,
  async setup(a) {
    app = a;
    robotKit(a.stage.tier);
    look = parseLook(location.hash);
    await loadLogos();
    // look-dev lights, backdrop and bloom only on the bare foundation stage: when a venue
    // plugin owns lighting and post, look=... frames the camera inside the real venue
    const venueOwned = discoverPlugins().some((p) => p.name === 'stage');
    if (look && !venueOwned) lookStage = new LookStage(a.stage, look);
  },
  onScene(a, _scene, list) {
    entrants = list;
    const mode = liveryMode();
    if (mode.demo) {
      document.documentElement.dataset.olyLivery = 'demo';
      for (const e of list) {
        e.info.team = demoTeamFor(e.replay, e.info.lane, mode);
        applyLivery(e);
      }
    }
    const scene = a.stage.scene;
    if (!scene.environment || probeOwned) {
      try {
        scene.environment = stadiumProbe(a.stage.renderer);
        scene.environmentIntensity = look ? 0.7 : 0.6;
        probeOwned = true;
      } catch (err) {
        console.warn('[robot] reflection probe unavailable', err);
      }
    }
    if (lookStage && probeOwned && scene.environment) lookStage.setBackdrop(scene.environment);
    lookStage?.onScene(list);
  },
  teardownScene() {
    entrants = [];
  },
  update(T, dt) {
    if (look && app) {
      applyLook(app.stage.camera, look, entrants);
      lookStage?.update(T, dt, entrants);
    }
  },
};

export default plugin;
