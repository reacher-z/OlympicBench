// Director plugin: makes the auto-directed broadcast the default camera when the URL names
// none, and hands the app to the director so it can find a postfx pipeline among plugins.
import type { App } from '../app';
import type { AppPlugin } from '../core/plugins';
import { DEFAULT_RIG } from './director';

const plugin: AppPlugin = {
  name: 'director',
  order: 10,
  setup(app: App) {
    app.state.cam ??= DEFAULT_RIG;
    app.director.attach(app);
  },
};

export default plugin;
