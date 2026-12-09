// Event scene discovery: every web/src/events/<event_id>/index.ts default-exports an
// EventSceneFactory. Unknown ids fall back to the generic scene.
import type { EventScene, EventSceneFactory } from '../core/types';

type EventModule = { default: EventSceneFactory };

const modules = import.meta.glob<EventModule>('./*/index.ts');

export const GENERIC_ID = 'generic';

/** Event ids with a dedicated scene module (excluding the generic fallback). */
export function listEventScenes(): string[] {
  return Object.keys(modules)
    .map((k) => k.slice(2, -'/index.ts'.length))
    .filter((id) => id !== GENERIC_ID)
    .sort();
}

export function hasEventScene(id: string): boolean {
  return `./${id}/index.ts` in modules;
}

export async function getEventScene(id: string): Promise<EventScene> {
  const loader = modules[`./${id}/index.ts`] ?? modules[`./${GENERIC_ID}/index.ts`];
  const mod = await loader();
  const scene = mod.default(id);
  if (!scene || typeof scene.build !== 'function') throw new Error(`events/${id}: default export is not an EventSceneFactory`);
  return scene;
}
