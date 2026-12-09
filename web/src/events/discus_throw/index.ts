// Discus throw: concrete circles in rope-net safety cages, true distance arcs around the
// circle centre (the physics measures radial distance minus the circle radius), detailed
// discs with a printed spin stripe, flight trails, landing FX. See events/throws/.
import type { EventScene } from '../../core/types';
import { ThrowsEventScene } from '../throws/scene';

export default function createDiscusScene(): EventScene {
  return new ThrowsEventScene('discus_throw');
}
