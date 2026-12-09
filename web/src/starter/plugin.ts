// Start official plugin (AppPlugin, discovered from src/*/plugin.ts). Per scene it places a
// G1 official in red blazer and white cap on a stand (EventScene.starterAnchor, else beside
// lane 1 at the start), sets the clock pre-roll so the commands play before T = 0, poses the
// official every frame, fires the signal FX and publishes `caption` / `starter` bus events.
//
// Camera framings of the start are available as rigs `starter`, `starter_fire` and
// `starter_wide` (e.g. `#cam=starter`): applied after the director when requested, and
// exported via getStarter().frame(shot, T, camera) for the director's shot list.
import { Vector3 } from 'three/webgpu';
import { setDof, setFocus } from '../postfx';
import type { App } from '../app';
import type { AppPlugin } from '../core/plugins';
import type { EventScene } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import { type AnchorInput, resolveAnchor } from './anchor';
import { applyProbe, nightProbe } from './envmap';
import { resolveSignal } from './signal';
import { STARTER_SHOTS, Starter, type StarterShot } from './starter';

let app: App | null = null;
let current: Starter | null = null;
/** depth of field is ours while a starter close-up is on air */
let dofOwned = false;
const focusPoint = new Vector3();

/** `#cam=starter|starter_fire|starter_wide` (the director does not know these rigs). */
function hashShot(): StarterShot | null {
  if (typeof location === 'undefined') return null;
  const cam = new URLSearchParams(location.hash.replace(/^#/, '')).get('cam');
  return cam && (STARTER_SHOTS as readonly string[]).includes(cam) ? (cam as StarterShot) : null;
}

/** The start official on stage, if any. */
export function getStarter(): Starter | null {
  return current;
}

declare global {
  interface Window {
    __olyStarter?: Starter | null;
  }
}

function windOf(physics: Record<string, unknown>): Vector3 {
  const w = physics.wind;
  if (Array.isArray(w) && w.length >= 2 && w.every((x) => typeof x === 'number' && Number.isFinite(x))) {
    const v = new Vector3(w[0], w[1], 0);
    if (v.length() > 2.5) v.setLength(2.5);
    if (v.length() > 0.05) return v.multiplyScalar(0.6);
  }
  return new Vector3(0.32, 0.12, 0);
}

function build(a: App, scene: EventScene, entrants: Entrant[]): Starter | null {
  const header = entrants[0].replay.header;
  const replays = entrants.map((e) => e.replay);
  const sceneAnchor = scene.starterAnchor?.(entrants) ?? null;
  const signal = resolveSignal(sceneAnchor?.signal, scene.id, replays);
  const tmp = new Vector3();
  const roots = entrants.map((e) => e.rootPosAt(0, tmp).toArray() as [number, number, number]);
  const input: AnchorInput = {
    eventId: scene.id,
    signal,
    roots,
    lanes: entrants.map((e) => {
      e.root.updateMatrixWorld(true);
      return e.root.matrixWorld.clone();
    }),
    statics: header.static_geoms ?? [],
    physics: header.physics ?? {},
  };
  const anchor = resolveAnchor(sceneAnchor, input);
  if (!anchor) return null;
  const target = new Vector3();
  for (const r of roots) target.add(tmp.set(r[0], r[1], r[2]));
  target.divideScalar(Math.max(1, roots.length));
  const starter = new Starter({
    header,
    assets: a.assets,
    factory: a.factory,
    anchor,
    signal,
    tier: a.stage.tier,
    backend: a.stage.backend,
    target,
    wind: windOf(header.physics ?? {}),
  });
  starter.addTo(a.stage.scene);
  if (!a.stage.scene.environment) {
    const env = nightProbe(a.stage.renderer);
    if (env) applyProbe(starter.group, env);
  }
  a.clock.preroll = starter.preroll;
  return starter;
}

function releaseDof(): void {
  setDof(false);
  setFocus(null);
  dofOwned = false;
}

const plugin: AppPlugin = {
  name: 'starter',
  order: 60,
  setup(a) {
    app = a;
  },
  onScene(a, scene, entrants) {
    current?.dispose();
    current = null;
    a.clock.preroll = 0;
    if (entrants.length) {
      try {
        current = build(a, scene, entrants);
      } catch (err) {
        console.error('[starter] could not build the start official', err);
        a.clock.preroll = 0;
      }
    }
    window.__olyStarter = current;
  },
  teardownScene() {
    if (dofOwned) releaseDof();
    current?.dispose();
    current = null;
    window.__olyStarter = null;
  },
  update(T) {
    if (!current || !app) return;
    const cam = app.stage.camera;
    current.updatePose(T);
    const shot = (hashShot() ?? app.director.requested) as StarterShot;
    if (STARTER_SHOTS.includes(shot)) {
      current.frame(shot, T, cam);
      app.stage.setFocus(current.group.position, shot === 'starter_wide' ? 9 : 4);
      // close-ups: the official sharp, the stands behind him soft
      current.bodyWorld('torso_link', focusPoint).z += 0.2;
      const close = shot !== 'starter_wide';
      if (close) {
        // re-asserted every frame: the director's cinema pass would otherwise pull focus back
        // to its own subject behind the official
        setFocus(focusPoint);
        setDof(true, { aperture: 1.5, range: 1.4 });
        dofOwned = true;
      } else if (dofOwned) releaseDof();
    } else if (dofOwned) releaseDof();
    current.updateFx(T, cam, app.bus, app.stage.keyDir);
  },
};

export default plugin;
