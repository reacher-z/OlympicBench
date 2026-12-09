// The cycling scene builds its own velodrome around the recorded course (the home straight is
// the course itself), so the stage runtime must not wrap a second, generic velodrome around
// it. This registers the 'velodrome' venue builder with the stage: while a cycling scene is
// built it hands the runtime that scene's venue description (lights, haze, glow sources, post
// look, environment probe, look-dev cameras) and no extra geometry; any other use of the
// 'velodrome' environment still gets the stage's own builder.
import { registerVenue } from '../../stage/venue/index';
import type { Venue, VenueContext } from '../../stage/venue/types';
import { buildVelodrome } from '../../stage/venue/velodrome';

export type VelodromeProvider = (ctx: VenueContext) => Venue | null;

let provider: VelodromeProvider | null = null;

/** Installs (or clears, with null) the venue provider of the live cycling scene. */
export function provideVelodrome(p: VelodromeProvider | null): void {
  provider = p;
}

/** The venue the stage builds for the 'velodrome' environment. */
export function velodromeFor(ctx: VenueContext): Venue {
  return (provider && provider(ctx)) ?? buildVelodrome(ctx);
}

registerVenue('velodrome', velodromeFor);
