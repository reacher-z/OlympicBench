// 100 m sprint: 8-lane home straight with starting blocks, distance boards, photo-finish
// tower and live trackside clock. Finish at x = 25 m on the G1-scaled course.
import type { EventScene } from '../../core/types';
import { TrackEventScene } from './kit/scene';

export class SprintScene extends TrackEventScene {
  constructor(id = 'sprint_100m') {
    super({
      id,
      laneWidth: 1.22,
      finishX: 25,
      blocks: true,
      markerStyle: 'board',
      finish: 'clock',
      wetness: 0.55,
      preferred: ['low_start', 'rail', 'photo_finish', 'wide', 'follow'],
    });
  }
}

export default function createSprintScene(id: string): EventScene {
  return new SprintScene(id);
}
