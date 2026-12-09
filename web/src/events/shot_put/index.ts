// Shot put: concrete circles with the toe board, iron shots with chalk marks, flight
// trails, landing dents with turf and dust, distance arcs. See events/throws/.
import type { EventScene } from '../../core/types';
import { ThrowsEventScene } from '../throws/scene';

export default function createShotPutScene(): EventScene {
  return new ThrowsEventScene('shot_put');
}
