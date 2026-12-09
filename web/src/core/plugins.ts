// App plugins: subsystems (stage environment + post-processing, starter + audio, ...) live in
// their own directory and register by exporting a default AppPlugin from `src/<dir>/plugin.ts`.
// The app discovers them with import.meta.glob, so adding a subsystem never edits app.ts.
import type { App } from '../app';
import type { Entrant } from '../entrants/entrant';
import type { EventScene } from './types';

export interface AppPlugin {
  /** unique name, used in logs */
  name: string;
  /** lower runs first in every hook (default 100) */
  order?: number;
  /** once, after the stage exists and before replays load */
  setup?(app: App): void | Promise<void>;
  /** after every scene build (event switch, roster change, drop); entrants are dressed and placed */
  onScene?(app: App, scene: EventScene, entrants: Entrant[]): void | Promise<void>;
  /** before the previous scene is torn down */
  teardownScene?(app: App): void;
  /** every frame, after entrants, scene, timeline and director have updated for broadcast time T */
  update?(T: number, dt: number): void;
}

type PluginModule = { default: AppPlugin };

export function discoverPlugins(): AppPlugin[] {
  const mods = import.meta.glob<PluginModule>('../*/plugin.ts', { eager: true });
  return Object.values(mods)
    .map((m) => m.default)
    .filter((p): p is AppPlugin => !!p && typeof p.name === 'string')
    .sort((a, b) => (a.order ?? 100) - (b.order ?? 100));
}
