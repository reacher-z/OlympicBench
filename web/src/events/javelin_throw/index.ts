// Javelin throw: parallel runways with the curved throwing arc, the 28.96-degree sector
// and straight 1 m distance lines (the physics measures the tip's x), detailed javelins,
// team-colour flight trails, landing divots and distance graphics. See events/throws/.
import type { EventScene } from '../../core/types';
import { ThrowsEventScene } from '../throws/scene';

export default function createJavelinScene(): EventScene {
  return new ThrowsEventScene('javelin_throw');
}
