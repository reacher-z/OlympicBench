// The OlympicBench events (ids match src/olympics/events/<id>): the 13 v1 events, then the
// 6 winter and precision events added in v1.3.
export interface EventInfo {
  id: string;
  name: string;
}

export const EVENTS: readonly EventInfo[] = [
  { id: 'sprint_100m', name: '100m Sprint' },
  { id: 'hurdles_110m', name: '110m Hurdles' },
  { id: 'race_walk', name: 'Race Walk' },
  { id: 'long_jump', name: 'Long Jump' },
  { id: 'high_jump', name: 'High Jump' },
  { id: 'pole_vault', name: 'Pole Vault' },
  { id: 'javelin_throw', name: 'Javelin Throw' },
  { id: 'discus_throw', name: 'Discus Throw' },
  { id: 'hammer_throw', name: 'Hammer Throw' },
  { id: 'shot_put', name: 'Shot Put' },
  { id: 'swimming', name: 'Swimming' },
  { id: 'cycling', name: 'Cycling' },
  { id: 'triathlon', name: 'Triathlon' },
  { id: 'alpine_skiing', name: 'Alpine Skiing Slalom' },
  { id: 'ski_jumping', name: 'Ski Jumping' },
  { id: 'freestyle_skiing', name: 'Freestyle Skiing Big Air' },
  { id: 'curling', name: 'Curling' },
  { id: 'golf_drive', name: 'Golf Long Drive' },
  { id: 'shooting_pistol', name: '10m Air Pistol' },
];

export function eventName(id: string): string {
  return EVENTS.find((e) => e.id === id)?.name ?? id.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}
