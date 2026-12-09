// Hammer throw: circles inside tall U-shaped rope-net cages, the hammer drawn per FK body
// (handle, five steel wire links, head), spin trails during the turns, flight trails,
// landing divots and distance arcs. See events/throws/.
import type { EventScene } from '../../core/types';
import { ThrowsEventScene } from '../throws/scene';

export default function createHammerScene(): EventScene {
  return new ThrowsEventScene('hammer_throw');
}
