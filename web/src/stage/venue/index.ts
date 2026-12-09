// Venue selection: EventScene.environment picks the builder; the generic fallback scene
// (which always says 'stadium') is mapped by event id. `#env=<kind>` overrides for look-dev.
import type { EventScene } from '../../core/types';
import { buildAquatics } from './aquatics';
import { buildOutdoor } from './outdoor';
import { buildStadium } from './stadium';
import { buildVelodrome } from './velodrome';
import type { Venue, VenueContext, VenueKind } from './types';

export const VENUE_KINDS: readonly VenueKind[] = ['stadium', 'aquatics', 'velodrome', 'outdoor'];

const BY_EVENT: Record<string, VenueKind> = {
  swimming: 'aquatics',
  cycling: 'velodrome',
  triathlon: 'outdoor',
};

type Builder = (ctx: VenueContext) => Venue;
const builders: Partial<Record<VenueKind, Builder>> = { stadium: buildStadium, aquatics: buildAquatics, velodrome: buildVelodrome, outdoor: buildOutdoor };

export function registerVenue(kind: VenueKind, build: Builder): void {
  builders[kind] = build;
}

export function venueKindFor(scene: EventScene, override?: string | null): VenueKind {
  if (override && (VENUE_KINDS as readonly string[]).includes(override)) return override as VenueKind;
  // the generic fallback scene always reports 'stadium'; those events have a known home
  if (scene.environment === 'stadium' && BY_EVENT[scene.id]) return BY_EVENT[scene.id];
  return (VENUE_KINDS as readonly string[]).includes(scene.environment) ? scene.environment : 'stadium';
}

export function buildVenue(kind: VenueKind, ctx: VenueContext): Venue {
  const build = builders[kind] ?? buildStadium;
  return build(ctx);
}
