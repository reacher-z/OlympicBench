// Sky domes: night (navy zenith, sodium-orange city glow on the horizon, sparse stars) and a
// procedural dusk sky (sun disc, warm horizon band, violet zenith). Both are unlit, fog-free
// and drawn first so the haze/bloom pipeline sits on top.
import { BackSide, Color, Mesh, MeshBasicNodeMaterial, SphereGeometry, Vector3 } from 'three/webgpu';
import {
  dot,
  exp,
  float,
  floor,
  fract,
  max,
  mix,
  mx_noise_float,
  normalize,
  positionLocal,
  pow,
  sin,
  smoothstep,
  uniform,
  vec3,
} from 'three/tsl';

export interface NightSkyOptions {
  zenith?: Color;
  horizon?: Color;
  glow?: Color;
  stars?: number;
  radius?: number;
  /**
   * Light pollution of a floodlit bowl (0 = clear country sky): the haze above the stadium
   * scatters the floodlights back down, so the sky is a warm grey-sodium glow over the roof
   * line that deepens to navy only near the zenith, with slow cloud texture and no stars.
   */
  pollution?: number;
}

export function nightSky(o: NightSkyOptions = {}): Mesh {
  const geo = new SphereGeometry(o.radius ?? 1200, 48, 24).rotateX(Math.PI / 2);
  const mat = new MeshBasicNodeMaterial({ side: BackSide, depthWrite: false });
  mat.fog = false;
  const zen = uniform(o.zenith ?? new Color('#03060f'));
  const hor = uniform(o.horizon ?? new Color('#141c30'));
  const glow = uniform(o.glow ?? new Color('#4a2c1e'));
  const d = normalize(positionLocal);
  const h = d.z.max(-0.2);
  const t = smoothstep(-0.05, 0.55, h);
  const base = mix(hor, zen, pow(t, float(0.6)));
  const cityGlow = glow.mul(exp(h.max(0).mul(-9))).mul(0.9);
  let col = base.add(cityGlow);
  const polluted = o.pollution ?? 0;
  if (polluted > 0) {
    // lit haze dome: brightest just above the roof ring (20-35 deg), warm sodium grey,
    // fading to a deep navy zenith; low-frequency cloud banks catch the light
    const k = float(polluted);
    const dome = vec3(0.13, 0.105, 0.085).mul(smoothstep(0.92, 0.18, h).pow(1.6));
    const halo = vec3(0.1, 0.085, 0.07).mul(exp(h.sub(0.42).div(0.16).pow(2).negate()));
    const cloud = mx_noise_float(vec3(d.x.mul(2.6), d.y.mul(2.6), h.mul(5.0))).mul(0.5).add(0.5);
    const cloud2 = mx_noise_float(vec3(d.x.mul(7.0), d.y.mul(7.0), h.mul(11.0))).mul(0.5).add(0.5);
    const banks = smoothstep(0.35, 0.8, cloud.mul(0.7).add(cloud2.mul(0.3)));
    const navy = vec3(0.006, 0.01, 0.024);
    col = mix(navy, navy.add(dome).add(halo), k).mul(banks.mul(0.55).add(0.7));
  }
  if ((o.stars ?? 0.01) > 0 && polluted < 1) {
    // stars: hashed cells on the dome
    const g = d.mul(700);
    const cell = floor(g);
    const rnd = fract(sin(dot(cell, vec3(12.9898, 78.233, 37.719))).mul(43758.5453));
    const inCell = fract(g).sub(0.5).length();
    const starOn = smoothstep(1 - (o.stars ?? 0.01), 1.0, rnd).mul(smoothstep(0.08, 0.4, h)).mul(smoothstep(0.35, 0.0, inCell));
    const tw = fract(rnd.mul(7.13)).mul(0.6).add(0.4);
    col = col.add(vec3(0.75, 0.82, 1.0).mul(starOn.mul(tw).mul(2.2 * (1 - polluted))));
  }
  mat.colorNode = col;
  const mesh = new Mesh(geo, mat);
  mesh.name = 'sky:night';
  mesh.renderOrder = -10;
  mesh.frustumCulled = false;
  return mesh;
}

export interface DuskSkyOptions {
  sunDir: Vector3;
  radius?: number;
}

export function duskSky(o: DuskSkyOptions): Mesh {
  const geo = new SphereGeometry(o.radius ?? 1200, 64, 32).rotateX(Math.PI / 2);
  const mat = new MeshBasicNodeMaterial({ side: BackSide, depthWrite: false });
  mat.fog = false;
  const sun = uniform(o.sunDir.clone().normalize());
  const d = normalize(positionLocal);
  const h = d.z;
  const cosSun = max(dot(d, sun), 0);
  const zen = vec3(0.05, 0.06, 0.16);
  const mid = vec3(0.26, 0.19, 0.34);
  const hor = vec3(0.85, 0.4, 0.21);
  const below = vec3(0.12, 0.08, 0.1);
  const up = smoothstep(0.0, 0.5, h);
  const sky = mix(mix(hor, mid, smoothstep(0.0, 0.12, h)), zen, pow(up, float(0.8)));
  const towardSun = pow(cosSun, float(8)).mul(exp(h.max(0).mul(-7))).mul(0.9);
  const halo = pow(cosSun, float(90)).mul(1.5);
  const disc = smoothstep(0.9993, 0.9997, cosSun).mul(14.0);
  const col = mix(below, sky, smoothstep(-0.04, 0.01, h))
    .add(vec3(1.3, 0.6, 0.25).mul(towardSun))
    .add(vec3(1.4, 0.85, 0.5).mul(halo))
    .add(vec3(1.6, 1.1, 0.7).mul(disc));
  // high cirrus streaks catching the light
  // stretched along the horizon: low frequency across azimuth, high in elevation
  const streak = mx_noise_float(vec3(d.x.mul(2.2), d.y.mul(2.2), h.mul(38.0))).mul(0.5).add(0.5);
  const cirrus = smoothstep(0.55, 0.85, streak).mul(smoothstep(0.03, 0.12, h)).mul(smoothstep(0.45, 0.15, h));
  mat.colorNode = col.add(vec3(1.0, 0.55, 0.42).mul(cirrus).mul(towardSun.mul(1.5).add(0.12)));
  const mesh = new Mesh(geo, mat);
  mesh.name = 'sky:dusk';
  mesh.renderOrder = -10;
  mesh.frustumCulled = false;
  return mesh;
}
