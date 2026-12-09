// Additive light materials (beams, halos, motes, lasers, speed lines, flashes): One/One
// blending with alpha 0, so the post pipeline's G-buffer (normals, roughness, velocity, all
// scaled by the fragment alpha) never sees them, and no haze is added on top of the light.
import { AddEquation, CustomBlending, DoubleSide, FrontSide, MeshBasicNodeMaterial, OneFactor } from 'three/webgpu';

export function glowMaterial(name: string, doubleSided = false): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ name, side: doubleSided ? DoubleSide : FrontSide });
  m.transparent = true;
  m.blending = CustomBlending;
  m.blendSrc = OneFactor;
  m.blendDst = OneFactor;
  m.blendEquation = AddEquation;
  m.opacity = 0;
  m.depthWrite = false;
  m.fog = false;
  return m;
}
