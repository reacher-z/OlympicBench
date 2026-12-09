// Shared water module (swimming pool, triathlon open water). See water.ts.
export { Water, PREROLL_S } from './water';
export { WaterSurface } from './surface';
export { RippleSim, type Drop } from './ripples';
export { CausticsMap, createCausticsLight } from './caustics';
export { SplashParticles } from './particles';
export { WaterInteractor, G1_PROBES, classifyCrossing, rng, type ProbeSpec } from './interact';
export { UnderwaterFX } from './underwater';
export { POOL_LOOK, waterTier, type WaterLook, type WaterOptions, type WaterRect } from './types';
export { type DirectedShot, type WaterHost, isWaterHost } from './host';
